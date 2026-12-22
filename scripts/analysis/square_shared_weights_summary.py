"""Analysis of the Square shared-weights comparison from the paired per-attempt CSV (sw_check.py)."""
import csv, json, math, sys
from pathlib import Path
import numpy as np
from scipy import stats

IN = Path(sys.argv[1]); rows = list(csv.DictReader(open(IN / "attempts.csv")))
A = {r["scene_id"]: r for r in rows if r["condition"] == "A"}; B = {r["scene_id"]: r for r in rows if r["condition"] == "B"}
scenes = sorted(set(A) & set(B))

def wilson(k, n, z=1.959964):
    if n == 0: return [float("nan")] * 3
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [p, max(0.0, c - h), min(1.0, c + h)]

def newcombe_paired(a, b, c, d, z=1.959964):
    """Newcombe (1998) method 10: difference p2 - p1 of paired proportions (p1 = (a+b)/n first condition, p2 = (a+c)/n),
    a = both succeed, b = only first, c = only second, d = neither."""
    n = a + b + c + d
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n)[1:]; l2, u2 = wilson(a + c, n)[1:]
    diff = p2 - p1
    # correlation term phi
    den = (a + b) * (c + d) * (a + c) * (b + d)
    phi = 0.0 if den == 0 else (a * d - b * c) / math.sqrt(den)
    dl = math.sqrt(max(0.0, (p2 - l2) ** 2 - 2 * phi * (p2 - l2) * (u1 - p1) + (u1 - p1) ** 2))
    du = math.sqrt(max(0.0, (u2 - p2) ** 2 - 2 * phi * (u2 - p2) * (p1 - l1) + (p1 - l1) ** 2))
    return [diff, diff - dl, diff + du]

def mcnemar_exact(b, c):
    n = b + c
    return 1.0 if n == 0 else float(min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5)))

def boot_paired(xa, xb, n_boot=4000, seed=0):
    rng = np.random.default_rng(seed); xa, xb = np.asarray(xa, float), np.asarray(xb, float)
    idx = rng.integers(0, len(xa), size=(n_boot, len(xa))); d = (xb[idx] - xa[idx]).mean(1)
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]

def block(sel):
    out = {"scenes": len(sel)}
    for cond, R in (("A", A), ("B", B)):
        g = [int(R[s]["grasp_success"]) for s in sel]; t = [int(R[s]["task_success"]) for s in sel]
        gs = [s for s in sel if R[s]["grasp_success"] == "1"]
        out[cond] = {"overall": [sum(t), len(t), *wilson(sum(t), len(t))], "grasp": [sum(g), len(g), *wilson(sum(g), len(g))],
                     "insertion_given_grasp": [sum(int(R[s]["task_success"]) for s in gs), len(gs), *wilson(sum(int(R[s]["task_success"]) for s in gs), len(gs))]}
    for name, sub in (("overall", sel), ("insertion_given_grasp", [s for s in sel if A[s]["grasp_success"] == "1" and B[s]["grasp_success"] == "1"])):
        xa = [int(A[s]["task_success"]) for s in sub]; xb = [int(B[s]["task_success"]) for s in sub]
        a = sum(1 for x, y in zip(xa, xb) if x and y); b = sum(1 for x, y in zip(xa, xb) if x and not y)
        c = sum(1 for x, y in zip(xa, xb) if y and not x); d = len(sub) - a - b - c
        out[f"paired_{name}"] = {"n": len(sub), "both": a, "only_A": b, "only_B": c, "neither": d,
                                 "diff_B_minus_A_newcombe": newcombe_paired(a, b, c, d) if sub else None,
                                 "diff_bootstrap_ci": boot_paired(xa, xb) if sub else None, "mcnemar_exact_p": mcnemar_exact(b, c)}
    out["grasp_identical"] = all(A[s]["grasp_success"] == B[s]["grasp_success"] for s in sel)
    return out

flags = {}
for s in scenes:
    f = B[s]["share_conflict"] or "not_reached"
    flags[f] = flags.get(f, 0) + 1
res = {"paired_scenes": len(scenes), "only_A": len(set(A) - set(B)), "only_B": len(set(B) - set(A)), "B_flags": flags,
       "i_all": block(scenes), "ii_flag_none": block([s for s in scenes if B[s]["share_conflict"] in ("none", "")])}
# (ii) excludes scenes whose B flag is renormalized or fallback_own; scenes that never reached the insertion (no flag) stay in
res["ii_definition"] = "scenes whose B insertion flag is none, plus scenes that never reached the insertion (no flag)"
dom = {}
for cond, R in (("A", A), ("B", B)):
    for seg, col in (("grasp", "grasp_weights"), ("insertion", "insertion_weights")):
        ws = [json.loads(R[s][col]) for s in scenes if R[s][col] not in ("", "null")]
        mx = np.array([max(w) for w in ws if w])
        dom[f"{cond}|{seg}"] = {"n": int(mx.size), "max>=0.9": float(np.mean(mx >= 0.9)), "max>=0.99": float(np.mean(mx >= 0.99))}
res["dominance"] = dom
l1 = []
for s in scenes:
    r = B[s]
    if r["insertion_weights"] in ("", "null"): continue
    own = np.array(json.loads(r["insertion_weights_own"]), float); app = np.array(json.loads(r["insertion_weights"]), float)
    l1.append(float(np.abs(own - app).sum()))
l1 = np.array(l1)
res["insertion_weight_change"] = {"n_reached": int(l1.size), "share_L1_gt_1e-6": float(np.mean(l1 > 1e-6)),
                                  "L1_quantiles": {q: float(np.percentile(l1, q)) for q in (10, 25, 50, 75, 90)},
                                  "L1_hist": np.histogram(l1, bins=np.linspace(0, 2, 21))[0].tolist()}
(IN / "summary.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res))
