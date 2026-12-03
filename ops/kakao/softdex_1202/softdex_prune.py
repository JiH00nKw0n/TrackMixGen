"""Disk prune of the Soft/Dex policy runs on Kakao (user 2026-12-02: "앞으로도 이전 학습 상태 파일은 자동으로 지우게", "응 지워").
Runs on node 1 (shared disk) as one nohup loop, every 10 minutes. Only our Soft/Dex runs are touched:
<B>/tmg_data/runs/{softmimicgen,dexmimicgen}/<task>/ours/<selection>/<method>/<generation>/image/{bc_rnn,diffusion_policy}/seed<seed>.
 1. training_state.pt stays only in a run's newest checkpoint folder; the older ones lose it once the newest one's
    training_state.pt is complete (unchanged for 5 minutes). Model weights are never touched. A finished run
    (train_result.json) that is not uploaded is pruned too, but only while its queue marker state/<key>.running is absent:
    the queue holds that marker from the start of training until its upload has ended, so no upload of the run is running
    or starting (coordinator 2026-12-02: the finished DP runs waiting for upload filled the disk). The marker is checked
    again right before each deletion.
 2. After a verified upload: the run's checkpoints/ folder is removed when the run is listed in softdex_1202/uploaded.txt,
    its HUB_UPLOADED.json says verified, and every file now under checkpoints/ is in that record with the same size.
Every deletion is one line in <B>/logs/DELETIONS_20261202_softdex_disk.log (time, path, bytes, reason). No retries of a
failed deletion beyond the next round; errors are logged. Stop: touch softdex_1202/prune.stop."""
import json, os, re, shutil, sys, time
from pathlib import Path

B = Path(os.environ.get("PRUNE_ROOT") or os.environ["TMG_HOME"]);  # PRUNE_ROOT: local test only
Q = B / "softdex_1202"; RUNS = B / "tmg_data" / "runs"
LOG = B / "logs" / "DELETIONS_20261202_softdex_disk.log"; STATUS = Q / "status.txt"
POLL = 600; SETTLE = 300
STEP = re.compile(r"^\d+$")


def note(path, line):
    with open(path, "a") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {line}\n")


def our_runs():
    for gen in ("softmimicgen", "dexmimicgen"):
        for policy in ("bc_rnn", "diffusion_policy"):
            yield from sorted(RUNS.glob(f"{gen}/*/ours/*/*/*/image/{policy}/seed*"))


def size_of(p):
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else p.stat().st_size


def uploaded_runs():
    out = set()
    if (Q / "uploaded.txt").exists():
        for line in (Q / "uploaded.txt").read_text().splitlines():
            parts = line.split()
            if len(parts) > 1:
                out.add(os.path.normpath(parts[1]))
    return out


def queue_keys():
    """{(policy, generator, task, selection, method, generation): job id} from the queues' jobs files."""
    out = {}
    for policy in ("bc_rnn", "diffusion_policy"):
        jobs = Q / f"jobs_{policy}.txt"
        if jobs.exists():
            for line in jobs.read_text().splitlines():
                f = line.split()
                if len(f) >= 6 and not f[0].startswith("#"):
                    out[(policy, *f[1:6])] = f[0]
    return out


def marker_of(run, keys):
    """state/<policy>.<id>.seed<seed>.running of the run, or None when no jobs line names it."""
    gen, task, _, sel, method, generation, _, policy, seed = run.relative_to(RUNS).parts
    job = keys.get((policy, gen, task, sel, method, generation))
    return None if job is None else Q / "state" / f"{policy}.{job}.{seed}.running"


def prune_states(run, keys, uploaded):
    ck = run / "checkpoints"
    steps = sorted((d for d in ck.iterdir() if d.is_dir() and STEP.match(d.name)), key=lambda d: int(d.name)) if ck.is_dir() else []
    if len(steps) < 2:
        return
    finished = (run / "train_result.json").exists()
    marker = marker_of(run, keys) if finished else None
    if finished and (marker is None or marker.exists() or os.path.normpath(str(run)) in uploaded):
        return          # finished: only when its queue is not training/uploading it (rule 2 handles uploaded runs)
    newest = steps[-1] / "training_state.pt"
    if not newest.is_file() or time.time() - newest.stat().st_mtime < SETTLE:
        return                                    # the newest state is not complete yet: keep the older ones
    for d in steps[:-1]:
        f = d / "training_state.pt"
        if finished and marker.exists():
            return                                # the queue started the upload meanwhile
        if f.is_file():
            n = f.stat().st_size
            f.unlink()
            note(LOG, f"{f} {n} bytes deleted (training_state of a checkpoint older than the newest, {steps[-1].name}{'; run finished, not uploading' if finished else ''}; prune loop)")


def prune_uploaded(run, uploaded):
    ck, rec = run / "checkpoints", run / "HUB_UPLOADED.json"
    if not ck.is_dir() or os.path.normpath(str(run)) not in uploaded or not rec.is_file():
        return
    r = json.loads(rec.read_text())
    if not r.get("verified"):
        return
    files = r.get("files", {})
    local = {str(f.relative_to(run)): f.stat().st_size for f in ck.rglob("*") if f.is_file()}
    missing = [k for k, n in local.items() if k not in files or files[k].get("size") != n]
    if missing:
        note(STATUS, f"prune: {run} NOT deleted: {len(missing)} files under checkpoints/ not in HUB_UPLOADED.json with the same size (e.g. {missing[:2]})")
        return
    n = size_of(ck)
    shutil.rmtree(ck)
    note(LOG, f"{ck} {n} bytes deleted (run uploaded and verified: {r.get('repo')}/{r.get('path')}; prune loop)")


def main():
    (Q / "prune.pid").write_text(str(os.getpid()))
    note(STATUS, f"prune loop started pid {os.getpid()} (every {POLL // 60} minutes; log {LOG})")
    while not (Q / "prune.stop").exists():
        uploaded, keys = uploaded_runs(), queue_keys()
        for run in our_runs():
            try:
                prune_states(run, keys, uploaded)
                prune_uploaded(run, uploaded)
            except Exception as e:                 # logged, next round goes on
                note(STATUS, f"prune: {run}: {type(e).__name__}: {e}")
        if os.environ.get("PRUNE_ONCE"):           # local test only
            break
        time.sleep(POLL)
    note(STATUS, "prune loop stopped (prune.stop)")


if __name__ == "__main__":
    main()
