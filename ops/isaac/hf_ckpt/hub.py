"""Hub transfers of the Soft/Dex policy work (user 2026-12-02: every transfer between servers goes through the Hub).

  hub.py listed  <repo> <repo type> <path in repo>            exit 0 when the path holds files on the Hub (one listing call)
  hub.py fetch   <repo> <repo type> <path in repo> <folder>   download every file of the path into the folder, check them
  hub.py complete <repo> <repo type> <prefix>                 print the paths under the prefix that hold UPLOAD_COMPLETE.json (one listing call)
  hub.py upload  <repo> <repo type> <path in repo> <folder> [ignored name ...]   upload the folder once, check the listing

fetch: files arrive in <folder>.incoming (same file system) and are moved into <folder> only when the size and sha256 of
every file equal the Hub's listing; FETCHED.json in the folder records them. upload: one commit, then the listing is
compared with the local files (size; sha256 where the Hub lists one), HUB_UPLOADED.json is written into the folder and a
second commit adds UPLOAD_COMPLETE.json to the path (the sign for a reader that the path is whole). Nothing is retried:
an error ends the command with exit 1. The token is read by huggingface_hub (HF_TOKEN_PATH), never here."""
import hashlib, json, os, sys, time
from pathlib import Path

from huggingface_hub import HfApi

api = HfApi()
OWN_RECORDS = ("HUB_UPLOADED.json", "FETCHED.json", "UPLOAD_COMPLETE.json")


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
        for e in api.list_repo_tree(repo, path_in_repo=path or None, repo_type=kind, recursive=True):
            if getattr(e, "size", None) is not None:
                lfs = getattr(e, "lfs", None)
                out[e.path[len(path) + 1 if path else 0:]] = {"size": e.size, "sha256": lfs.sha256 if lfs else None}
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
    print(f"upload {folder} -> {repo}/{path}: {len(local)} files, {sum(p.stat().st_size for p in local.values()) / 1e9:.2f} GB", flush=True)
    api.create_repo(repo, repo_type=kind, private=True, exist_ok=True)
    api.upload_folder(folder_path=str(folder), path_in_repo=path, repo_id=repo, repo_type=kind,
                      ignore_patterns=[f"*{name}*" for name in ignored], commit_message=path)
    remote = listing(repo, kind, path)
    bad = differences(local, remote)
    if bad:
        sys.exit(f"MISMATCH after upload: {bad}")
    record = {"repo": repo, "path": path, "time": time.time(), "verified": True,
              "files": {n: {"size": p.stat().st_size, "sha256": sha256(p), "hub_sha256": remote[n]["sha256"]} for n, p in local.items()}}
    text = json.dumps(record, indent=1)
    api.upload_file(path_or_fileobj=text.encode(), path_in_repo=f"{path}/UPLOAD_COMPLETE.json", repo_id=repo, repo_type=kind,
                    commit_message=f"{path}: complete")
    (Path(folder) / "HUB_UPLOADED.json").write_text(text)
    print(f"uploaded and verified {len(local)} files", flush=True)


if __name__ == "__main__":
    cmd, repo, kind, path, *rest = sys.argv[1:]
    if cmd == "complete":
        print("\n".join(sorted(n[:-len("/UPLOAD_COMPLETE.json")] for n in listing(repo, kind, path) if n.endswith("/UPLOAD_COMPLETE.json"))))
        sys.exit(0)
    if cmd == "listed":
        sys.exit(0 if listing(repo, kind, path) else 3)
    {"fetch": lambda: fetch(repo, kind, path, rest[0]), "upload": lambda: upload(repo, kind, path, rest[0], rest[1:])}[cmd]()
