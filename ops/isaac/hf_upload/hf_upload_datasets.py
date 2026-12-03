"""Soft/Dex datasets to the private Hub dataset repos (user 2026-12-02: "올려"). One upload per dataset folder, straight from
the files (no copy, no archive), no retry: a failure is recorded and the next folder goes on. Afterwards the remote listing
(size and sha256 of every file) is compared with the local files. A folder with a finished record is skipped on a rerun.
The token is read by huggingface_hub from HF_TOKEN_PATH; it is never read or printed here."""
import hashlib, json, os, sys, time, traceback
from pathlib import Path
from huggingface_hub import HfApi

DATA, OPS, OUT = Path("/data/datasets"), Path("/ops"), Path("/out")
OWNER = "Mayfull"
RESOLUTIONS = {"image": "128", "image_highres": "224"}
# job id: generator, task, selection, method, generation, repo, verification id
JOBS = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines() if line.strip()]
api = HfApi()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def log(*a):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), *a, flush=True)


def upload(job, obs):
    folder = DATA / job["generator"] / job["task"] / "ours" / job["selection"] / job["method"] / job["generation"] / obs
    repo, dest = f"{OWNER}/{job['repo']}", f"{job['task']}/{RESOLUTIONS[obs]}"
    record = OUT / f"{job['repo']}__{job['task']}__{RESOLUTIONS[obs]}.json"
    if record.exists() and json.loads(record.read_text()).get("verified"):
        return log(f"{repo}/{dest}: already uploaded and verified, skipped")
    files = sorted(p for p in folder.iterdir() if p.is_file() and "before_replacement" not in p.name)
    if not any(p.suffix == ".hdf5" for p in files):
        raise FileNotFoundError(f"no dataset file in {folder}")
    local = {p.name: {"size": p.stat().st_size, "sha256": sha256(p)} for p in files}
    verify = OPS / f"verify_{job['verify']}.txt"
    local["VERIFY.txt"] = {"size": verify.stat().st_size, "sha256": sha256(verify)}
    result = {"repo": repo, "path": dest, "source": str(folder), "files": local, "started": time.time(), "verified": False}
    log(f"{repo}/{dest}: {len(local)} files, {sum(v['size'] for v in local.values()) / 1e9:.1f} GB, upload starts")
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=str(verify), path_in_repo=f"{dest}/VERIFY.txt", repo_id=repo, repo_type="dataset",
                    commit_message=f"{dest}: verification summary")
    api.upload_folder(folder_path=str(folder), path_in_repo=dest, repo_id=repo, repo_type="dataset",
                      ignore_patterns=["*before_replacement*"], commit_message=f"{dest}: dataset and its records")
    remote = {}
    for entry in api.list_repo_tree(repo, path_in_repo=dest, repo_type="dataset"):
        if hasattr(entry, "size"):
            lfs = getattr(entry, "lfs", None)
            remote[entry.path.split("/")[-1]] = {"size": entry.size, "sha256": lfs.sha256 if lfs else None}
    problems = [name for name, want in local.items() if name not in remote or remote[name]["size"] != want["size"]
                or (remote[name]["sha256"] is not None and remote[name]["sha256"] != want["sha256"])]
    unchecked = [name for name in local if name in remote and remote[name]["sha256"] is None]
    result.update(remote=remote, problems=problems, sha256_not_listed=unchecked, verified=not problems,
                  seconds=time.time() - result["started"], private=api.repo_info(repo, repo_type="dataset").private)
    record.write_text(json.dumps(result, indent=1))
    log(f"{repo}/{dest}: {'VERIFIED' if not problems else 'MISMATCH ' + str(problems)} in {result['seconds'] / 60:.0f} min "
        f"(sha256 compared for {len(local) - len(unchecked)} files, size only for {unchecked}); private={result['private']}")


failed = 0
for obs in RESOLUTIONS:                                   # the 128x128 files first: the policies training now read them
    for job in JOBS:
        try:
            upload(job, obs)
        except Exception as e:                            # recorded, not retried
            failed += 1
            log(f"FAILED {job['repo']} {job['task']} {RESOLUTIONS[obs]}: {type(e).__name__}: {str(e)[:300]}")
            traceback.print_exc()
log(f"finished: {failed} failed")
