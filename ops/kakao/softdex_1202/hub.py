"""Hub transfers of the Soft/Dex policy work (user 2026-12-02: every transfer between servers goes through the Hub).

  hub.py listed  <repo> <repo type> <path in repo>            exit 0 when the path holds a non-empty .hdf5 on the Hub (one listing
                                                              call). The Isaac uploader commits VERIFY.txt before the folder;
                                                              the folder (hdf5 and records) is one commit, so an hdf5 there
                                                              means the folder is whole (2026-12-02: a path with only
                                                              VERIFY.txt was fetched and its training failed).
  hub.py fetch   <repo> <repo type> <path in repo> <folder>   download every file of the path into the folder, check them
  hub.py upload  <repo> <repo type> <path in repo> <folder> [ignored name ...]   upload the folder once, check the listing

fetch: files arrive in <folder>.incoming (same file system) and are moved into <folder> only when the size and sha256 of
every file equal the Hub's listing; FETCHED.json in the folder records them. upload: one commit, then the listing is
compared with the local files (size; sha256 where the Hub lists one), HUB_UPLOADED.json is written into the folder and a
second commit adds UPLOAD_COMPLETE.json to the path (the sign for a reader that the path is whole). Nothing is retried:
an error ends the command with exit 1. Login (user 2026-12-02): the Mayfull token, read from $B/.env by path inside this
process and never printed; the default login file of this account belongs to another person and is not used.
Targets (user 2026-12-03, private storage nearly full): hub_targets.json next to this file maps a requested repository to the
one actually written, with its visibility; a public target is written only after ops/common/secret_scan.py finds no secret in
any file of the upload (otherwise nothing is uploaded, exit 1). HUB_UPLOADED.json records the repository written."""
import hashlib, json, os, sys, time
from pathlib import Path

from huggingface_hub import HfApi

# the secret scanner of the TrackMixGen checkout this script runs from (ops/common/secret_scan.py, ops/README.md)
SCANNER = Path(__file__).resolve().parents[2] / "common" / "secret_scan.py"
if not SCANNER.is_file():
    sys.exit(f"secret scanner not found: {SCANNER}; run this script from its place in a TrackMixGen checkout (ops/README.md)")
sys.path.insert(0, str(SCANNER.parent))
from secret_scan import scan  # noqa: E402

ENV_FILE = os.path.join(os.environ["TMG_HOME"], ".env")


def load_token():
    tok = None
    with open(ENV_FILE) as f:
        for line in f:
            s = line.strip()
            if s.startswith("export "):
                s = s[len("export "):].strip()
            if s.startswith("HF_TOKEN="):
                tok = s.split("=", 1)[1].strip().strip('"').strip("'")
    if not tok:
        raise RuntimeError(f"HF_TOKEN not found in {ENV_FILE}")
    return tok


api = HfApi(token=load_token())
OWN_RECORDS = ("HUB_UPLOADED.json", "FETCHED.json", "UPLOAD_COMPLETE.json")
TARGETS_FILE = Path(__file__).with_name("hub_targets.json")
TARGETS = json.loads(TARGETS_FILE.read_text()) if TARGETS_FILE.exists() else {}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def listing(repo, kind, path):
    """{path relative to ``path``: {size, sha256 or None}} of the files under ``path``; {} when the path does not exist."""
    out = {}
    try:
        for e in api.list_repo_tree(repo, path_in_repo=path, repo_type=kind, recursive=True):
            if getattr(e, "size", None) is not None:
                lfs = getattr(e, "lfs", None)
                out[e.path[len(path) + 1:]] = {"size": e.size, "sha256": lfs.sha256 if lfs else None}
    except Exception as e:
        if "NotFound" in type(e).__name__:
            return {}
        raise
    return out


def local_files(folder, ignored=()):
    folder = Path(folder)
    return {str(p.relative_to(folder)): p for p in sorted(folder.rglob("*"))
            if p.is_file() and not any(name in str(p.relative_to(folder)) for name in ignored)}


def differences(local, remote):
    return [name for name, p in local.items()
            if name not in remote or remote[name]["size"] != p.stat().st_size
            or (remote[name]["sha256"] and remote[name]["sha256"] != sha256(p))]


def fetch(repo, kind, path, folder):
    folder, incoming = Path(folder), Path(str(folder) + ".incoming")
    remote = {n: r for n, r in listing(repo, kind, path).items() if n != "UPLOAD_COMPLETE.json"}
    if not remote:
        sys.exit(f"nothing listed at {repo}/{path}")
    print(f"fetch {repo}/{path}: {len(remote)} files, {sum(r['size'] for r in remote.values()) / 1e9:.1f} GB", flush=True)
    incoming.mkdir(parents=True, exist_ok=True)
    for name in remote:
        api.hf_hub_download(repo, f"{path}/{name}", repo_type=kind, local_dir=str(incoming))
    got = local_files(incoming / path)
    bad = differences(got, remote) + [n for n in remote if n not in got]
    if bad:
        sys.exit(f"MISMATCH after download: {bad}")
    for name, p in got.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        os.replace(p, folder / name)
    (folder / "FETCHED.json").write_text(json.dumps({"repo": repo, "path": path, "time": time.time(), "files": remote}, indent=1))
    print(f"fetched and verified {len(remote)} files (size; sha256 of the LFS files) into {folder}", flush=True)


def upload(repo, kind, path, folder, ignored):
    ignored = tuple(ignored) + OWN_RECORDS
    local = local_files(folder, ignored)
    requested, target = repo, TARGETS.get(repo, {"repo": repo, "private": True})
    repo, private = target["repo"], bool(target.get("private", True))
    scanned = None
    if not private:
        hits = scan(list(local.values()))
        for h in hits:
            print(f"SECRET {h[0]}:{h[1]}: {h[2]} {h[3]}", flush=True)
        if hits:
            sys.exit(f"SECRET SCAN: {len(hits)} hits in the files of {folder}; nothing uploaded to the public {repo}")
        scanned = f"clean: {len(local)} files (text files read, tensors/binaries skipped)"
        print(f"secret scan {scanned}", flush=True)
    print(f"upload {folder} -> {repo}/{path} ({'private' if private else 'PUBLIC'}; requested {requested}): {len(local)} files, "
          f"{sum(p.stat().st_size for p in local.values()) / 1e9:.2f} GB", flush=True)
    api.create_repo(repo, repo_type=kind, private=private, exist_ok=True)
    if bool(api.repo_info(repo, repo_type=kind).private) != private:
        sys.exit(f"{repo} visibility is not {'private' if private else 'public'}; nothing uploaded")
    api.upload_folder(folder_path=str(folder), path_in_repo=path, repo_id=repo, repo_type=kind,
                      ignore_patterns=[f"*{name}*" for name in ignored], commit_message=path)
    remote = listing(repo, kind, path)
    bad = differences(local, remote)
    if bad:
        sys.exit(f"MISMATCH after upload: {bad}")
    record = {"repo": repo, "requested_repo": requested, "private": private, "secret_scan": scanned, "path": path, "time": time.time(), "verified": True,
              "files": {n: {"size": p.stat().st_size, "sha256": sha256(p), "hub_sha256": remote[n]["sha256"]} for n, p in local.items()}}
    text = json.dumps(record, indent=1)
    api.upload_file(path_or_fileobj=text.encode(), path_in_repo=f"{path}/UPLOAD_COMPLETE.json", repo_id=repo, repo_type=kind,
                    commit_message=f"{path}: complete")
    (Path(folder) / "HUB_UPLOADED.json").write_text(text)
    print(f"uploaded and verified {len(local)} files", flush=True)


if __name__ == "__main__":
    cmd, repo, kind, path, *rest = sys.argv[1:]
    if cmd == "listed":
        sys.exit(0 if any(n.endswith(".hdf5") and r["size"] for n, r in listing(repo, kind, path).items()) else 3)
    {"fetch": lambda: fetch(repo, kind, path, rest[0]), "upload": lambda: upload(repo, kind, path, rest[0], rest[1:])}[cmd]()
