#!/usr/bin/env python3
"""Move finished pi0.5 MimicGen checkpoints from Kakao to the private HF repo Mayfull/pi05-mimicgen-ckpts (user 2026-12-02 14:35 KST).

A run qualifies when train_result.json exists, eval/test_h600/<step>/eval_summary.json covers >= 300 test scenes and is at least
30 minutes old, checkpoints/<step> exists and has not changed for 30 minutes, and no process on Kakao nodes 0-2 refers to the run
(tmg serve/eval with its path, or a tmg train with its task/selection/method/generation/seed).
Per run: one create_commit (no retry), then list_repo_tree and compare every file (size + lfs sha256, or git blob sha1 for small
files). Only when all match is the local checkpoints/<step> folder removed; the run dir, eval results and logs stay.
A failed run gets a .failed marker and is never tried again. The HF token is read from $B/.env inside this process, never printed.

  python hf_ckpt_mover.py --dry-run   # list candidates, touch nothing, no network
  python hf_ckpt_mover.py --once      # one pass
  python hf_ckpt_mover.py             # pass every 15 minutes
"""
import argparse, datetime, glob, hashlib, json, logging, os, shutil, subprocess, sys, time
from pathlib import Path

# the secret scanner of the TrackMixGen checkout this script runs from (ops/common/secret_scan.py, ops/README.md)
SCANNER = Path(__file__).resolve().parents[2] / "common" / "secret_scan.py"
if not SCANNER.is_file():
    sys.exit(f"secret scanner not found: {SCANNER}; run this script from its place in a TrackMixGen checkout (ops/README.md)")
sys.path.insert(0, str(SCANNER.parent))
from secret_scan import scan  # noqa: E402

B = os.environ["TMG_HOME"]
RUNS_ROOT = f"{B}/tmg_data/runs"
# Repository paths: <prefix><task>/<kind>/seed<seed> (state keys <prefix with / as __><task>__<kind>__seed<seed>__<step>).
# MimicGen has no prefix, CP-Gen goes under cpgen/. The kind of a run is the named kind of its (selection, method,
# generation) in KINDS, one name per dataset, so runs on different data never share a path: the official files of the
# first upload (baseline) and their regenerated replacements (official_regen, pinned per task in the generation configs),
# SkillMix (skillmix) and SkillMix with nearest candidates (skillmix_nearest). Any other combination gets
# <selection>-<method>-<generation> (hyphens, so it never equals a named kind).
GENERATORS = {"mimicgen": "", "cpgen": "cpgen/"}
KINDS = {
    ("mimicgen", "official", "none", "hub_baseline_highres"): "baseline",
    ("mimicgen", "official", "none", "hub_baseline_highres_regen"): "official_regen",
    ("mimicgen", "ours", "skillmix", "hub_highres"): "skillmix",
    ("mimicgen", "nearest", "skillmix_nearest", "hub_highres_nearest"): "skillmix_nearest",   # runs made before 2026-12-19
    ("mimicgen", "nearest", "skillmix_nearest", "hub_highres"): "skillmix_nearest",   # Stack Three: the same file since then
    ("cpgen", "official", "none", "hub_rerender_baseline"): "baseline",
    ("cpgen", "ours", "skillmix", "hub_rerender"): "skillmix",
    ("cpgen", "ours", "skillmix_nearest", "hub_rerender"): "skillmix_nearest",
}


def kind_of(generator, selection, method, generation):
    """The path kind of a run (KINDS, else <selection>-<method>-<generation>)."""
    return KINDS.get((generator, selection, method, generation), f"{selection}-{method}-{generation}")


REPO = "Mayfull/pi05-mimicgen-ckpts-public"  # 2026-12-03 (user): private storage nearly full; new uploads go to this PUBLIC
                                             # repo after ops/common/secret_scan.py finds no secret (earlier uploads stay private)
LOGDIR = f"{B}/logs/hf_ckpt_upload"
STATE = f"{LOGDIR}/state"
DELETIONS = f"{B}/logs/DELETIONS_20261202_vla_ckpts_to_hf.log"
ENV_FILE = f"{B}/.env"
POLL_S = 900
UNREACHABLE_OK = {2}  # 2026-12-02: ssh to node 2 from node 1 fails (rc 255); all pi0.5 queue lanes run on node 0
HF_HOME = f"{LOGDIR}/hf_home"  # small HF/xet metadata dir; xet chunk cache disabled; nothing is staged or copied
SETTLE_S = 1800
MIN_TEST_SCENES = 300
META_FILES = ["train_result.json", "provenance.json"]  # plus resolved_config*

log = logging.getLogger("hfmove")


def now():
    return time.time()


def run_info(run):
    # RUNS_ROOT/<generator>/<task>/ours/<selection>/<method>/<generation>/image_highres/pi05/seed<seed>
    rel = os.path.relpath(run, RUNS_ROOT).split(os.sep)
    generator, task, _scene, sel, meth, gen, _obs, _pol, seeddir = rel
    return dict(generator=generator, prefix=GENERATORS[generator], kind=kind_of(generator, sel, meth, gen), task=task,
                selection=sel, method=meth, generation=gen, seed=seeddir[len("seed"):])


def test_scenes(summary):
    try:
        a = json.load(open(summary))
        return int(((a.get("by_split", {}) or {}).get("test") or a.get("all") or {}).get("n", 0))
    except Exception:
        return 0


def newest_mtime(path):
    m = os.path.getmtime(path)
    for root, dirs, files in os.walk(path):
        for f in files:
            m = max(m, os.path.getmtime(os.path.join(root, f)))
    return m


def candidates():
    out = []
    runs = [r for g in GENERATORS for r in glob.glob(f"{RUNS_ROOT}/{g}/*/ours/*/*/*/image_highres/pi05/seed2026[0-9][0-9]")]
    for run in sorted(runs):
        if not os.path.isfile(f"{run}/train_result.json"):
            continue
        for summary in sorted(glob.glob(f"{run}/eval/test_h600/[0-9]*/eval_summary.json")):
            step = os.path.basename(os.path.dirname(summary))
            ck = f"{run}/checkpoints/{step}"
            info = run_info(run)
            key = f"{info['prefix'].replace('/', '__')}{info['task']}__{info['kind']}__seed{info['seed']}__{step}"
            if not os.path.isdir(ck):
                continue
            if os.path.exists(f"{STATE}/{key}.failed") or os.path.exists(f"{STATE}/{key}.done"):
                continue
            if not os.path.isfile(f"{ck}/pretrained_model/model.safetensors"):
                continue
            if test_scenes(summary) < MIN_TEST_SCENES:
                continue
            if now() - os.path.getmtime(summary) < SETTLE_S or now() - newest_mtime(ck) < SETTLE_S:
                continue
            out.append(dict(info, run=run, step=step, ckpt=ck, summary=summary, key=key))
    return out


def process_table():
    """Full command lines on this node (node 1). GOLDEN RULE (user 2026-12-03): no ssh from a Kakao script to another server, so
    runs on other nodes are covered by the settle times instead: the test summary and the checkpoint folder unchanged for
    SETTLE_S, which a running pipeline does not leave (it writes its log and results continuously). None when ps fails."""
    lines = []
    cmd = "ps -eww -o args"
    try:
        lines += subprocess.run(cmd.split(), capture_output=True, text=True, timeout=60, check=True).stdout.splitlines()
    except Exception as e:
        log.warning("process check failed: %r; skipping this pass", e)
        return None
    return [l for l in lines if "hf_ckpt_mover" not in l]


def busy(c, procs):
    for l in procs:
        if c["run"] in l:
            return l
        if "pi05" in l and all(t in l for t in (f"task={c['task']}", f"selection={c['selection']}", f"method={c['method']}",
                                                     f"generation={c['generation']}", f"seed={c['seed']}")):
            return l
    return None


def git_blob_sha1(path):
    h = hashlib.sha1(b"blob %d\0" % os.path.getsize(path))
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def plan_files(c):
    """[(repo path, local path)] for the checkpoint folder plus the run's small metadata files."""
    base = f"{c['prefix']}{c['task']}/{c['kind']}/seed{c['seed']}"
    files = []
    for root, dirs, fs in os.walk(c["ckpt"]):
        for f in sorted(fs):
            lp = os.path.join(root, f)
            files.append((f"{base}/{c['step']}/{os.path.relpath(lp, c['ckpt'])}", lp))
    for name in META_FILES + sorted(os.path.basename(p) for p in glob.glob(f"{c['run']}/resolved_config*")):
        if os.path.isfile(f"{c['run']}/{name}"):
            files.append((f"{base}/{name}", f"{c['run']}/{name}"))
    ev = os.path.dirname(c["summary"])
    for name in ("eval_summary.json", "episodes.jsonl"):
        if os.path.isfile(f"{ev}/{name}"):
            files.append((f"{base}/eval/test_h600/{c['step']}/{name}", f"{ev}/{name}"))
    if os.path.isfile(f"{c['run']}/episodes.jsonl"):
        files.append((f"{base}/episodes.jsonl", f"{c['run']}/episodes.jsonl"))
    return base, files


def local_snapshot(files):
    return {rp: (os.path.getsize(lp), os.path.getmtime(lp)) for rp, lp in files}


def ckpt_file_set(ckpt):
    return sorted(os.path.relpath(os.path.join(r, f), ckpt) for r, _, fs in os.walk(ckpt) for f in fs)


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


def mark(key, kind, payload):
    with open(f"{STATE}/{key}.{kind}", "w") as f:
        json.dump(payload, f, indent=1)


def process(api, c):
    from huggingface_hub import CommitOperationAdd
    key = c["key"]
    base, files = plan_files(c)
    ck_set = ckpt_file_set(c["ckpt"])
    snap = local_snapshot(files)
    total = sum(s for s, _ in snap.values())
    log.info("%s: disk free before upload %.1f GB", key, disk_free_gb())
    log.info("%s: uploading %d files, %.2f GB -> %s/%s", key, len(files), total / 1e9, REPO, base)
    hits = scan([lp for _, lp in files])
    if hits:
        for h in hits:
            log.error("%s: SECRET %s:%d: %s %s", key, h[0], h[1], h[2], h[3])
        log.error("%s: SECRET SCAN found %d hits; nothing uploaded to the public repo, marked failed", key, len(hits))
        mark(key, "failed", dict(stage="secret-scan", hits=[list(h) for h in hits], at=str(datetime.datetime.now())))
        return False
    log.info("%s: secret scan clean (%d files)", key, len(files))
    t0 = now()
    try:
        api.create_commit(repo_id=REPO, repo_type="model",
                          operations=[CommitOperationAdd(path_in_repo=rp, path_or_fileobj=lp) for rp, lp in files],
                          commit_message=f"{key}: checkpoint {c['step']} + run metadata ({os.path.relpath(c['run'], RUNS_ROOT)})")
    except Exception as e:
        log.error("%s: UPLOAD FAILED (%s); marked failed, not retried, local files kept", key, repr(e)[:500])
        mark(key, "failed", dict(stage="upload", error=repr(e)[:2000], at=str(datetime.datetime.now())))
        return False
    log.info("%s: upload done in %.0f s; disk free %.1f GB; HF_HOME uses %.1f MB; verifying", key, now() - t0, disk_free_gb(),
             dir_mb(HF_HOME))
    try:
        remote = {f.path: f for f in api.list_repo_tree(REPO, repo_type="model", path_in_repo=base, recursive=True)
                  if hasattr(f, "size")}
    except Exception as e:
        log.error("%s: LISTING FAILED (%s); marked failed, local files kept", key, repr(e)[:500])
        mark(key, "failed", dict(stage="verify-list", error=repr(e)[:2000], at=str(datetime.datetime.now())))
        return False
    problems, verified = [], []
    for rp, lp in files:
        rf = remote.get(rp)
        size = os.path.getsize(lp)
        if rf is None:
            problems.append(f"missing {rp}"); continue
        if rf.size != size:
            problems.append(f"size {rp}: local {size} remote {rf.size}"); continue
        lfs = getattr(rf, "lfs", None)
        rsha = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs else None
        if lfs:
            local = sha256(lp)
            if rsha != local:
                problems.append(f"sha256 {rp}: local {local} remote {rsha}"); continue
            verified.append(dict(path=rp, size=size, sha256=local))
        else:
            local = git_blob_sha1(lp)
            if rf.blob_id != local:
                problems.append(f"blob sha1 {rp}: local {local} remote {rf.blob_id}"); continue
            verified.append(dict(path=rp, size=size, git_sha1=local))
    if local_snapshot(files) != snap or ckpt_file_set(c["ckpt"]) != ck_set:
        problems.append("local files changed during upload")
    if problems:
        log.error("%s: VERIFY FAILED, nothing deleted: %s", key, "; ".join(problems)[:2000])
        mark(key, "failed", dict(stage="verify", problems=problems, at=str(datetime.datetime.now())))
        return False
    mb = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(c["ckpt"]) for f in fs) / 2**20
    record = dict(repo=f"https://huggingface.co/{REPO}", repo_path=f"{base}/{c['step']}", run_files_path=base,
                  local_checkpoint=c["ckpt"], deleted_at=str(datetime.datetime.now()), verified_files=verified)
    shutil.rmtree(c["ckpt"])
    with open(f"{c['run']}/checkpoints/HF_UPLOADED.json", "w") as f:
        json.dump(record, f, indent=1)
    with open(DELETIONS, "a") as f:
        f.write(f"{datetime.datetime.now():%F %T} removed {c['ckpt']} ({mb:.0f} MB): uploaded and verified "
                f"({len(verified)} files, sizes + sha256/sha1) at hf://{REPO}/{base}/{c['step']}\n")
    mark(key, "done", record)
    log.info("%s: verified %d files; removed %s (%.0f MB); disk free %.1f GB; HF_HOME %.1f MB", key, len(verified), c["ckpt"], mb,
             disk_free_gb(), dir_mb(HF_HOME))
    return True


def dir_mb(path):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs) / 2**20


def disk_free_gb():
    return shutil.disk_usage(B).free / 1e9


def one_pass(api, dry):
    cs = candidates()
    if not cs:
        return
    procs = process_table()
    if procs is None:
        return
    for c in cs:
        b = busy(c, procs)
        if b:
            log.info("%s: skipped, process still alive: %s", c["key"], b[:200]); continue
        if dry:
            base, files = plan_files(c)
            log.info("DRY %s: %d files %.2f GB -> %s", c["key"], len(files), sum(os.path.getsize(l) for _, l in files) / 1e9, base)
            continue
        free0 = disk_free_gb()
        process(api, c)
        log.info("disk free %.0f GB -> %.0f GB", free0, disk_free_gb())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    os.makedirs(STATE, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout)] if a.dry_run else
                        [logging.FileHandler(f"{LOGDIR}/mover.log"), logging.StreamHandler(sys.stdout)])
    for noisy in ("huggingface_hub", "httpx", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    api = None
    if not a.dry_run:
        os.makedirs(HF_HOME, exist_ok=True)
        os.environ.update(HF_HUB_DISABLE_PROGRESS_BARS="1", HF_HOME=HF_HOME, HF_XET_CHUNK_CACHE_SIZE_BYTES="0",
                          HF_HUB_DISABLE_TELEMETRY="1")
        from huggingface_hub import HfApi
        api = HfApi(token=load_token())
        try:
            api.create_repo(REPO, repo_type="model", private=False, exist_ok=True)
            if api.repo_info(REPO, repo_type="model").private:
                log.error("repo %s is not public; stopping, nothing uploaded", REPO); return 2
        except Exception as e:
            log.error("repo create/check failed (%s); stopping, nothing uploaded", repr(e)[:500]); return 2
        log.info("mover pid %d started; repo %s public (secret scan before each upload); disk free %.0f GB", os.getpid(), REPO, disk_free_gb())
        with open(f"{LOGDIR}/mover.pid", "w") as f:
            f.write(str(os.getpid()))
    while True:
        one_pass(api, a.dry_run)
        if a.dry_run or a.once:
            return 0
        time.sleep(POLL_S)


if __name__ == "__main__":
    sys.exit(main())
