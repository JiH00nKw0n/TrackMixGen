"""Pair the attempts of the two conditions (A: skillmix_segment_seeds, B: skillmix_shared_weights) and check, in the data:
initial states, grasp-segment states and actions, insertion start state, and the weights. Also writes the per-attempt CSV."""
import csv, glob, json, sys
from pathlib import Path
import numpy as np, h5py

ROOT = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
POOL = {"A": ROOT / "mimicgen/square/ours/ours/skillmix_segment_seeds", "B": ROOT / "mimicgen/square/ours/ours/skillmix_shared_weights"}
GEN = sys.argv[3] if len(sys.argv) > 3 else "pool_robosuite_lowdim"

def attempts(cond):
    """attempt rows with the hdf5 states/actions of each attempt (k-th success in demo.hdf5, k-th failure in demo_failed.hdf5)."""
    out = {}
    for rec in sorted(glob.glob(str(POOL[cond] / GEN / "chunks/*/records/attempts.jsonl"))):
        chunk = Path(rec).parent.parent.name
        lines = [json.loads(l) for l in open(rec) if l.strip()]
        files = {}
        for name in ("demo.hdf5", "demo_failed.hdf5"):
            f = glob.glob(str(Path(rec).parent.parent / "*" / name))
            files[name] = h5py.File(f[0], "r") if f else None
        idx = {"demo.hdf5": 0, "demo_failed.hdf5": 0}
        for l in lines:
            name = "demo.hdf5" if l["success"] else "demo_failed.hdf5"
            h = files[name]
            key = f"demo_{idx[name]}"; idx[name] += 1
            g = h["data"][key] if h is not None and key in h["data"] else None
            npz = np.load(Path(rec).parent / l["npz"])
            out[(chunk, l["attempt"])] = {"line": l, "states": None if g is None else g["states"][()],
                                          "actions": None if g is None else g["actions"][()], "npz": dict(npz)}
    return out

A, B = attempts("A"), attempts("B")
keys = sorted(set(A) & set(B))
rows, checks = [], {"pairs": len(keys), "only_A": len(set(A) - set(B)), "only_B": len(set(B) - set(A))}
fails = {k: 0 for k in ("init_state", "grasp_states", "grasp_actions", "insert_start_state", "B_weights_equal_grasp", "A_weights_own",
                         "missing_states", "seeds", "insert_source_and_bounds", "insert_noise")}
flags = {}
noise_steps = 0
examples = []
for key in keys:
    a, b = A[key], B[key]
    for cond, x in (("A", a), ("B", b)):
        l = x["line"]; subs = l["subtasks"]; tf = l.get("term_first", {})
        z = x["npz"]; n0 = int(np.sum(z["seg_sub"][z["seg_of_step"]] == 0))
        grasp_in_segment = int(bool(np.asarray(z["term__grasp"])[:n0].any())) if "term__grasp" in z else -1
        m0, m1 = subs[0].get("mix", {}), subs[1].get("mix", {}) if len(subs) > 1 else {}
        rows.append({"scene_id": f"{key[0]}/{key[1]}", "condition": cond, "chunk": key[0], "attempt": key[1],
                     "selected_sources": json.dumps([s.get("src_demo_ind") for s in subs]),
                     "grasp_weights": json.dumps(m0.get("weights_applied_full") or m0.get("weights")),
                     "insertion_weights": json.dumps(m1.get("weights_applied_full") or m1.get("weights")),
                     "insertion_weights_own": json.dumps(m1.get("weights_own_full") or m1.get("weights")),
                     "grasp_success": grasp_in_segment, "grasp_signal_any_step": int(tf.get("grasp", -1) >= 0), "grasp_steps": n0, "insertion_success": int(bool(l["success"])),
                     "task_success": int(bool(l["success"])), "seeds": json.dumps(l.get("segment_seeds")), "n_steps": l["n_steps"],
                     "reached_insertion": int(len(subs) > 1), "share_conflict": m1.get("share_conflict", ""),
                     "share_removed_mass": m1.get("share_removed_mass", "")})
    if a["states"] is None or b["states"] is None:
        fails["missing_states"] += 1
        continue
    seg_a, seg_b = a["npz"]["seg_of_step"], b["npz"]["seg_of_step"]
    sub_a, sub_b = a["npz"]["seg_sub"], b["npz"]["seg_sub"]
    n0a = int(np.sum(sub_a[seg_a] == 0)); n0b = int(np.sum(sub_b[seg_b] == 0))
    fails["init_state"] += int(not np.array_equal(a["states"][0], b["states"][0]))
    same_grasp = n0a == n0b and np.array_equal(a["states"][:n0a], b["states"][:n0b])
    fails["grasp_states"] += int(not same_grasp)
    fails["grasp_actions"] += int(not (n0a == n0b and np.array_equal(a["actions"][:n0a], b["actions"][:n0b])))
    if len(a["states"]) > n0a and len(b["states"]) > n0b:
        fails["insert_start_state"] += int(not np.array_equal(a["states"][n0a], b["states"][n0b]))
    ma, mb = a["line"]["subtasks"], b["line"]["subtasks"]
    fails["seeds"] += int(a["line"].get("segment_seeds") != b["line"].get("segment_seeds"))
    if len(ma) > 1 and len(mb) > 1:
        fails["insert_source_and_bounds"] += int(any(ma[1][k] != mb[1][k] for k in ("src_demo_ind", "src_subtask_start", "src_subtask_end")))
        # noise draws of the insertion: executed minus pre-noise arm action, on steps where neither is clipped
        ea, pa = a["npz"]["a_exec"][n0a:, :6], a["npz"]["a_pre"][n0a:, :6]
        eb, pb = b["npz"]["a_exec"][n0b:, :6], b["npz"]["a_pre"][n0b:, :6]
        L = min(len(ea), len(eb))
        ok = (np.abs(ea[:L]) < 0.999).all(1) & (np.abs(eb[:L]) < 0.999).all(1) & (np.abs(pa[:L]) < 0.999).all(1) & (np.abs(pb[:L]) < 0.999).all(1)
        if ok.any():
            noise_steps += int(ok.sum())
            fails["insert_noise"] += int(not np.allclose((ea[:L] - pa[:L])[ok], (eb[:L] - pb[:L])[ok], atol=1e-5))
    if len(mb) > 1:
        m0b, m1b = mb[0]["mix"], mb[1]["mix"]
        g = np.array(m0b["weights_applied_full"], float); inc = m1b.get("incompatible", [])
        flag = m1b.get("share_conflict"); flags[flag] = flags.get(flag, 0) + 1
        if flag == "fallback_own":
            exp = np.array(m1b["weights_own_full"], float)
        else:
            exp = g.copy(); exp[inc] = 0.0; exp = exp / exp.sum()
        fails["B_weights_equal_grasp"] += int(not np.allclose(np.array(m1b["weights_reused_full"], float), exp, atol=1e-12, rtol=0))
    if len(ma) > 1:
        fails["A_weights_own"] += int("weights_reused_from" in ma[1]["mix"])
        if len(examples) < 5 and len(mb) > 1:
            examples.append({"scene": f"{key[0]}/{key[1]}", "grasp_w": [round(v, 3) for v in mb[0]["mix"]["weights_applied_full"]],
                             "A_insert_w": ma[1]["mix"]["weights"], "B_insert_w": [round(v, 3) for v in mb[1]["mix"]["weights_applied_full"]],
                             "A_grasp_w": ma[0]["mix"]["weights"], "selected_A": [s["src_demo_ind"] for s in ma], "selected_B": [s["src_demo_ind"] for s in mb],
                             "B_flag": mb[1]["mix"].get("share_conflict"), "B_removed": mb[1]["mix"].get("share_removed_mass")})
checks["failures"] = fails
checks["B_flags"] = flags
checks["insert_noise_steps_compared"] = noise_steps
checks["examples"] = examples
with open(OUT / "attempts.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
(OUT / "pair_check.json").write_text(json.dumps(checks, indent=1) + "\n")
print(json.dumps(checks))
