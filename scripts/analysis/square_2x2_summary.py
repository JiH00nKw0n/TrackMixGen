"""Square 2x2 summary from attempts_2x2.csv: success tables, paired effects (Newcombe 10, scene bootstrap, exact McNemar),
the interaction, the source-8 split and the scenes where weight sharing was possible."""
import csv, json, math, sys
from pathlib import Path
import numpy as np
from scipy import stats

IN = Path(sys.argv[1]); rows = list(csv.DictReader(open(IN / "attempts_2x2.csv")))
R = {c: {r["scene_id"]: r for r in rows if r["condition"] == c} for c in "ABCD"}
ALL = sorted(set.intersection(*(set(v) for v in R.values())))


def wilson(k, n, z=1.959964):
    if n == 0: return [float("nan")] * 3
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [p, max(0.0, c - h), min(1.0, c + h)]


def newcombe(a, b, c, d, z=1.959964):   # p2 - p1, p1 = (a+b)/n, p2 = (a+c)/n
    n = a + b + c + d
    if n == 0: return [float("nan")] * 3
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n)[1:]; l2, u2 = wilson(a + c, n)[1:]
    den = (a + b) * (c + d) * (a + c) * (b + d); phi = 0.0 if den == 0 else (a * d - b * c) / math.sqrt(den)
    dl = math.sqrt(max(0.0, (p2 - l2) ** 2 - 2 * phi * (p2 - l2) * (u1 - p1) + (u1 - p1) ** 2))
    du = math.sqrt(max(0.0, (u2 - p2) ** 2 - 2 * phi * (u2 - p2) * (p1 - l1) + (p1 - l1) ** 2))
    return [p2 - p1, p2 - p1 - dl, p2 - p1 + du]


def boot(fn, sel, n=4000, seed=0):
    rng = np.random.default_rng(seed); sel = np.array(sel)
    vals = [fn(sel[rng.integers(0, len(sel), len(sel))]) for _ in range(n)]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def succ(c, s, key="task_success"):
    return int(R[c][s][key])


def table(sel):
    out = {}
    for c in "ABCD":
        t = [succ(c, s) for s in sel]; g = [succ(c, s, "grasp_success") for s in sel]
        gs = [s for s in sel if R[c][s]["grasp_success"] == "1"]
        out[c] = {"overall": [sum(t), len(t), *wilson(sum(t), len(t))], "grasp": [sum(g), len(g), *wilson(sum(g), len(g))],
                  "task_given_grasp": [sum(succ(c, s) for s in gs), len(gs), *wilson(sum(succ(c, s) for s in gs), len(gs))]}
    return out


def effect(first, second, sel, metric="overall"):
    if metric == "task_given_grasp":
        sel = [s for s in sel if R[first][s]["grasp_success"] == "1" and R[second][s]["grasp_success"] == "1"]
    x = np.array([succ(first, s) for s in sel]); y = np.array([succ(second, s) for s in sel])
    a = int(((x == 1) & (y == 1)).sum()); b = int(((x == 1) & (y == 0)).sum()); c = int(((x == 0) & (y == 1)).sum()); d = len(sel) - a - b - c
    idx = {s: i for i, s in enumerate(sel)}
    bs = boot(lambda ss: float(np.mean([succ(second, s) - succ(first, s) for s in ss])), sel) if sel else [float("nan")] * 2
    p = 1.0 if b + c == 0 else float(min(1.0, 2 * stats.binom.cdf(min(b, c), b + c, 0.5)))
    return {"n": len(sel), f"only_{first}": b, f"only_{second}": c, "both": a, "neither": d,
            "diff_newcombe": newcombe(a, b, c, d), "diff_bootstrap": bs, "mcnemar_p": p}


def analysis(sel):
    res = {"scenes": len(sel), "table": table(sel), "effects": {}}
    for name, (f, s) in {"reference_sharing_C-A": ("A", "C"), "reference_sharing_D-B": ("B", "D"),
                         "weight_sharing_B-A": ("A", "B"), "weight_sharing_D-C": ("C", "D")}.items():
        res["effects"][name] = {m: effect(f, s, sel, m) for m in ("overall", "task_given_grasp")}
    inter = lambda ss: float(np.mean([(succ("D", s) - succ("C", s)) - (succ("B", s) - succ("A", s)) for s in ss]))
    res["interaction_(D-C)-(B-A)"] = {"estimate": inter(np.array(sel)) if sel else float("nan"), "bootstrap": boot(inter, sel) if sel else None}
    return res


def involves8(s):
    for c in "ABCD":
        r = R[c][s]
        if r["grasp_reference"] == "8" or r["insertion_reference"] == "8" or 8 in json.loads(r["insertion_sources_used"] or "[]"):
            return True
        gw = json.loads(r["grasp_weights"] or "null") or []
        if len(gw) > 8 and gw[8] > 0:
            return True
    return False


possible = [s for s in ALL if R["B"][s]["share_conflict"] in ("none", "renormalized") and R["D"][s]["share_conflict"] in ("none", "renormalized")
            and R["B"][s]["only_reference_compatible"] == "0" and R["D"][s]["only_reference_compatible"] == "0"]
no8 = [s for s in ALL if not involves8(s)]
flags = {c: {} for c in "ABCD"}
for c in "ABCD":
    for s in ALL:
        r = R[c][s]
        f = r["share_conflict"] or "n/a"; flags[c][f] = flags[c].get(f, 0) + 1
        flags[c]["only_reference_compatible"] = flags[c].get("only_reference_compatible", 0) + int(r["only_reference_compatible"])
        flags[c]["single_source_used"] = flags[c].get("single_source_used", 0) + int(len(json.loads(r["insertion_sources_used"] or "[]")) == 1)
res = {"scenes": len(ALL), "flags": flags, "all": analysis(ALL), "source8": {"scenes_involving_8": len(ALL) - len(no8), "without_8": analysis(no8)},
       "weight_sharing_possible": analysis(possible)}
(IN / "summary_2x2.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res))
