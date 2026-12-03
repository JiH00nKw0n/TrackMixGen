"""After a π0.5 Soft/Dex run's upload (user 2026-12-03: "mimicgen cp-gen이랑 동일하게"): verify it against the Hub the way
hf_ckpt_mover.py does, then delete the run's local checkpoints/ folder.
Condition (as the MimicGen mover): HUB_UPLOADED.json says verified; every local file of the upload is listed at the Hub path
with the same size and the same LFS sha256 (large files) or git blob sha1 (small files); every file under checkpoints/ is
among them; and the local files have not changed since the upload record (same size and sha256 as HUB_UPLOADED.json).
Then checkpoints/ is removed, one line goes to the DELETIONS log, and checkpoints.HF_UPLOADED.json records what was verified.
The small run files (train_result.json, SELECTED.json, logs, HUB_UPLOADED.json, ...) stay. Any mismatch or error: nothing is
deleted, exit 1. The Mayfull token is read from $B/.env inside this process.
  python pi05sd_verify_delete.py <run folder>"""
import datetime, hashlib, json, os, shutil, sys
from pathlib import Path

B = Path(os.environ["TMG_HOME"]); RUNS = B / "tmg_data" / "runs"
DEL = B / "logs" / "DELETIONS_20261203_pi05_softdex.log"
OWN = ("HUB_UPLOADED.json", "FETCHED.json", "UPLOAD_COMPLETE.json")


def token():
    for line in open(B / ".env"):
        s = line.strip().removeprefix("export ").strip()
        if s.startswith("HF_TOKEN="):
            return s.split("=", 1)[1].strip().strip("\"'")
    raise RuntimeError("HF_TOKEN missing in .env")


def digest(p, kind):
    if kind == "sha1":
        h = hashlib.sha1(b"blob %d\0" % p.stat().st_size)
    else:
        h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def main(run):
    run = Path(run).resolve()
    assert str(run).startswith(str(RUNS)) and run.parent.name == "pi05" and run.parent.parent.name == "image_highres", run
    rec = json.loads((run / "HUB_UPLOADED.json").read_text())
    if not rec.get("verified"):
        sys.exit("HUB_UPLOADED.json does not say verified; nothing deleted")
    repo, path = rec["repo"], rec["path"]
    local = {str(p.relative_to(run)): p for p in sorted(run.rglob("*")) if p.is_file() and not any(o in p.name for o in OWN)}
    ck = run / "checkpoints"
    ck_files = {k for k in local if k.startswith("checkpoints/")}
    if not ck_files:
        sys.exit("no files under checkpoints/; nothing to delete")
    missing_rec = [k for k in ck_files if k not in rec["files"]]
    if missing_rec:
        sys.exit(f"checkpoint files not in the upload record: {missing_rec[:3]}; nothing deleted")
    from huggingface_hub import HfApi
    api = HfApi(token=token())
    remote = {e.path[len(path) + 1:]: e for e in api.list_repo_tree(repo, path_in_repo=path, recursive=True) if getattr(e, "size", None) is not None}
    problems, verified = [], []
    for name, p in local.items():
        if name not in rec["files"]:
            continue                                  # written after the upload (e.g. a later log); not part of it
        r, size = remote.get(name), p.stat().st_size
        if r is None:
            problems.append(f"missing {name}"); continue
        if r.size != size or rec["files"][name]["size"] != size:
            problems.append(f"size {name}"); continue
        lfs = getattr(r, "lfs", None)
        if lfs:
            s = digest(p, "sha256")
            if s != lfs.sha256 or s != rec["files"][name]["sha256"]:
                problems.append(f"sha256 {name}"); continue
            verified.append({"path": name, "size": size, "sha256": s})
        else:
            s = digest(p, "sha1")
            if s != r.blob_id:
                problems.append(f"blob sha1 {name}"); continue
            verified.append({"path": name, "size": size, "git_sha1": s})
    if problems:
        sys.exit(f"VERIFY FAILED, nothing deleted: {problems[:5]}")
    mb = sum(local[k].stat().st_size for k in ck_files) / 2**20
    shutil.rmtree(ck)
    (run / "checkpoints.HF_UPLOADED.json").write_text(json.dumps({"repo": repo, "path": path, "deleted_at": str(datetime.datetime.now()),
                                                                   "local_checkpoints": str(ck), "verified_files": verified}, indent=1))
    with open(DEL, "a") as f:
        f.write(f"{datetime.datetime.now():%F %T} removed {ck} ({mb:.0f} MB): uploaded and verified ({len(verified)} files, sizes + "
                f"sha256/sha1) at hf://{repo}/{path} [pi05 softdex, as the MimicGen mover]\n")
    print(f"verified {len(verified)} files; removed {ck} ({mb:.0f} MB)")


if __name__ == "__main__":
    main(sys.argv[1])
