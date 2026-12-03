"""ckpt_upload.py <run folder> <state json> (A100 ops, 2026-12-03): upload one finished run's selected checkpoint to the private
Mayfull/mimicgen-policy-ckpts in the existing layout, then read back size and sha256 of every file.
  <policy folder>/<task>/<selection>-<method>/<generation>/<observation>/seed<s>/<sel>/
      SELECTED.json train_result.json validation.jsonl provenance.json resolved_config.yaml   (run files)
      checkpoint.json stats.json pretrained_model/...                                         (the selected checkpoint)
      eval/test_h600/<sel>/episodes.jsonl eval_summary.json                                    (its test)
Exit 0 only when every file is on the Hub with the local size and sha256. Prints no token."""
import hashlib, json, os, sys, tempfile
from pathlib import Path
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download
REPO = "Mayfull/mimicgen-policy-ckpts"
run, state = Path(sys.argv[1]), Path(sys.argv[2])
tok = next(l.split("=", 1)[1].strip().strip('"').strip("'") for l in open(os.path.join(os.environ["TMG_HOME"], ".env")) if l.strip().replace("export ", "").startswith("HF_TOKEN="))
sel = Path(json.load(open(run / "SELECTED.json"))["checkpoint"]).name
parts = run.parts; i = parts.index("runs")
gen_, task, scene, selection, method, generation, obs, policy, seed = parts[i + 1:i + 10]
prefix = f"{policy}/{task}/{selection}-{method}/{generation}/{obs}/{seed}/{sel}"
files = {}
for n in ["SELECTED.json", "train_result.json", "validation.jsonl", "provenance.json", "resolved_config.yaml"]:
    if (run / n).exists(): files[f"{prefix}/{n}"] = run / n
ck = run / "checkpoints" / sel
for f in ck.rglob("*"):
    if f.is_file() and not f.name.startswith("training_state"): files[f"{prefix}/{f.relative_to(ck)}"] = f
ev = sorted(run.glob(f"eval/test_h*/{sel}"))[-1]
for n in ["episodes.jsonl", "eval_summary.json"]:
    files[f"{prefix}/eval/{ev.parent.name}/{sel}/{n}"] = ev / n
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""): h.update(b)
    return h.hexdigest()
api = HfApi(token=tok)
assert api.repo_info(REPO).private, "the checkpoint repository must be private"
local = {k: (v.stat().st_size, sha(v)) for k, v in files.items()}
def remote_sha(k, x):
    lfs = getattr(x, "lfs", None) if x else None
    r = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs else None
    if x is not None and r is None:          # a small non-LFS file: download it and hash it
        with tempfile.TemporaryDirectory() as d: r = sha(hf_hub_download(REPO, k, token=tok, local_dir=d))
    return r
info = {x.path: x for x in api.get_paths_info(REPO, list(files))}
todo = [k for k, (size, h) in local.items() if k not in info or getattr(info[k], "size", None) != size or remote_sha(k, info[k]) != h]
if todo:                                     # upload only what the Hub lacks or holds differently (earlier uploads are reused)
    api.create_commit(REPO, [CommitOperationAdd(path_in_repo=k, path_or_fileobj=str(files[k])) for k in todo],
                      commit_message=f"{prefix}: selected checkpoint and test")
bad = []
info = {x.path: x for x in api.get_paths_info(REPO, list(files))}
for k, (size, h) in local.items():
    x = info.get(k); rsha = remote_sha(k, x)
    if x is None or getattr(x, "size", None) != size or rsha != h: bad.append(k)
rec = {"run": str(run), "repo": REPO, "prefix": prefix, "selected": sel, "files": len(files), "uploaded_now": len(todo), "bytes": sum(s for s, _ in local.values()), "mismatch": bad, "ok": not bad}
state.write_text(json.dumps(rec, indent=1)); print(json.dumps({k: rec[k] for k in ("prefix", "files", "uploaded_now", "bytes", "ok")}))
sys.exit(0 if not bad else 1)
