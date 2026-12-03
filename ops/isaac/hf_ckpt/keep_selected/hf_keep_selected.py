"""Keep only the Isaac-selected checkpoint of each Soft/Dex run in Mayfull/softdex-policy-ckpts (user approved 2026-12-03).
plan:  for every run fetched from the repo (FETCHED.json) whose Isaac test is finished (test eval_summary with n=300), list
       the run's checkpoints/<step>/ folders on the Hub and plan to delete all but the tested (= validation-selected) one.
apply: one create_commit per run with folder delete operations, from the plan file; no retry, a failure is recorded.
Token: huggingface_hub reads HF_TOKEN_PATH; never printed."""
import glob, json, os, sys, time
from huggingface_hub import HfApi, CommitOperationDelete
REPOS = ("Mayfull/softdex-policy-ckpts", "Mayfull/softdex-policy-ckpts-public")   # private (older runs), public (from 2026-12-03)
D = "/data/runs"; mode, planf = sys.argv[1], sys.argv[2]
api = HfApi()
failed_before = set()
for old in glob.glob(os.path.join(os.path.dirname(planf), "*.applied.json")):
    failed_before |= {r["hub_path"] for r in json.load(open(old)) if "error" in r}
def gates(run):
    """None when validation (10 of 10 checkpoints, each with a complete summary) and the test (n=300, one summary,
    checkpoint named) are both finished; otherwise the reason. User rule 2026-12-03: no deletion without both."""
    try:
        vals = sorted(glob.glob(f"{run}/eval/val_h*/*/eval_summary.json"))
        if len(vals) != 10: return f"validation {len(vals)}/10"
        for v in vals:
            a = json.load(open(v))["all"]
            if not a.get("n") or a.get("n_success") is None: return f"incomplete validation record {v}"
        tests = glob.glob(f"{run}/eval/test_h*/*/eval_summary.json")
        if len(tests) != 1: return f"{len(tests)} test records"
        j = json.load(open(tests[0])); a = j["all"]
        if a.get("n") != 300 or a.get("n_success") is None or not j.get("checkpoint"): return "incomplete test record"
    except Exception as e:
        return f"unreadable record: {type(e).__name__}"
    return None
if mode == "plan":
    plan = []
    for fj in sorted(glob.glob(f"{D}/*mimicgen/*/ours/*/*/*/image/*/seed*/FETCHED.json")):
        run = os.path.dirname(fj); f = json.load(open(fj))
        if f.get("repo") not in REPOS: continue
        REPO = f["repo"]
        if f["path"] in failed_before:
            print("SKIP (an earlier delete commit failed; not repeated):", f["path"]); continue
        why = gates(run)
        if why:
            print(f"KEEP ALL ({why}):", f["path"]); continue
        tests = glob.glob(f"{run}/eval/test_h*/*/eval_summary.json")
        j = json.load(open(tests[0])); sel = j["checkpoint"].rstrip("/").split("/")[-1]; a = j["all"]
        if a["n"] != 300:
            print("KEEP ALL (test n != 300):", f["path"], a["n"]); continue
        sizes = {}
        for e in api.list_repo_tree(REPO, path_in_repo=f"{f['path']}/checkpoints", recursive=True):
            if getattr(e, "size", None) is not None:
                step = e.path[len(f["path"]) + len("/checkpoints/"):].split("/")[0]
                sizes[step] = sizes.get(step, 0) + e.size
        if sel not in sizes:
            print("SKIP (selected checkpoint not on the Hub!):", f["path"], sel, sorted(sizes)); continue
        drop = sorted(s for s in sizes if s != sel)
        if not drop:
            continue                                   # already only the selected checkpoint
        vals = sorted(glob.glob(f"{run}/eval/val_h*/*/eval_summary.json"))
        plan.append(dict(run=run, repo=REPO, hub_path=f["path"], selected=sel, test=f"{a['n_success']}/{a['n']}", n_val=len(vals),
                         delete=[f"{f['path']}/checkpoints/{s}" for s in drop], delete_bytes=sum(sizes[s] for s in drop),
                         keep_bytes=sizes[sel]))
        print(f"PLAN {f['path']}: keep {sel} ({sizes[sel] / 1e9:.2f} GB, test {a['n_success']}/{a['n']}, val {len(vals)}/10), delete {len(drop)} folders {[s for s in drop]} ({sum(sizes[s] for s in drop) / 1e9:.2f} GB)")
    json.dump(dict(repos=REPOS, made=time.strftime("%FT%TZ", time.gmtime()), runs=plan), open(planf, "w"), indent=1)
    print(f"TOTAL {len(plan)} runs, {sum(len(p['delete']) for p in plan)} folders, {sum(p['delete_bytes'] for p in plan) / 1e9:.2f} GB; plan {planf}")
elif mode == "apply":
    plan = json.load(open(planf)); res = []
    for p in plan["runs"]:
        why = gates(p["run"])
        if why:                                        # checked again right before the commit
            print(f"REFUSED {p['hub_path']}: {why}"); res.append(dict(hub_path=p["hub_path"], refused=why)); continue
        try:
            ops = [CommitOperationDelete(path_in_repo=d + "/", is_folder=True) for d in p["delete"]]
            REPO = p.get("repo", REPOS[0])
            c = api.create_commit(REPO, repo_type="model", operations=ops, commit_message=f"{p['hub_path']}: keep only the Isaac-selected checkpoint {p['selected']}")
            left = sorted({e.path.split("/checkpoints/")[1].split("/")[0] for e in api.list_repo_tree(REPO, path_in_repo=f"{p['hub_path']}/checkpoints", recursive=True) if getattr(e, "size", None) is not None})
            ok = left == [p["selected"]]
            res.append(dict(repo=REPO, hub_path=p["hub_path"], commit=c.oid, left=left, ok=ok)); print(("OK " if ok else "CHECK ") + f"{p['hub_path']}: commit {c.oid[:10]}, checkpoints left {left}")
        except Exception as e:
            res.append(dict(hub_path=p["hub_path"], error=f"{type(e).__name__}: {str(e)[:300]}")); print(f"FAILED {p['hub_path']}: {type(e).__name__}: {str(e)[:300]}")
    json.dump(res, open(planf.replace(".json", ".applied.json"), "w"), indent=1)
