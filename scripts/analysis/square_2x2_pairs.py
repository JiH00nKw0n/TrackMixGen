"""Square 2x2 (reference per segment / shared x weights per segment / shared): pair the four pools scene by scene, check in
the data what must be identical, and write the per-attempt CSV of all four conditions.

    python scripts/analysis/square_2x2_pairs.py --pool A=<pool> --pool B=<pool> --pool C=<pool> --pool D=<pool> --out DIR
"""
import argparse, csv, glob, json
from pathlib import Path
import numpy as np, h5py


def attempts(pool: Path) -> dict:
    out = {}
    for rec in sorted(glob.glob(str(pool / "chunks/*/records/attempts.jsonl"))):
        chunk = Path(rec).parent.parent.name
        lines = [json.loads(l) for l in open(rec) if l.strip()]
        files = {n: (h5py.File(f[0], "r") if (f := glob.glob(str(Path(rec).parent.parent / "*" / n))) else None)
                 for n in ("demo.hdf5", "demo_failed.hdf5")}
        idx = {"demo.hdf5": 0, "demo_failed.hdf5": 0}
        for l in lines:
            name = "demo.hdf5" if l["success"] else "demo_failed.hdf5"
            key = f"demo_{idx[name]}"; idx[name] += 1
            h = files[name]
            g = h["data"][key] if h is not None and key in h["data"] else None
            z = dict(np.load(Path(rec).parent / l["npz"]))
            n0 = int(np.sum(z["seg_sub"][z["seg_of_step"]] == 0))
            out[(chunk, l["attempt"])] = {"line": l, "z": z, "n0": n0, "states": None if g is None else g["states"][()],
                                          "actions": None if g is None else g["actions"][()]}
    return out


def row(scene, cond, x):
    l, subs = x["line"], x["line"]["subtasks"]
    m0 = subs[0].get("mix", {}); m1 = subs[1].get("mix", {}) if len(subs) > 1 else {}
    n = len(m1.get("weights", []) or [])
    inc = m1.get("incompatible", [])
    w1 = m1.get("weights_applied_full") or m1.get("weights")
    return {"scene_id": scene, "condition": cond, "grasp_reference": subs[0].get("src_demo_ind"),
            "insertion_reference": subs[1].get("src_demo_ind") if len(subs) > 1 else "",
            "insertion_reference_drawn": subs[1].get("reference_drawn", subs[1].get("src_demo_ind")) if len(subs) > 1 else "",
            "grasp_weights": json.dumps(m0.get("weights_applied_full") or m0.get("weights")), "insertion_weights": json.dumps(w1),
            "insertion_weights_own": json.dumps(m1.get("weights_own_full") or m1.get("weights")),
            "insertion_incompatible": json.dumps(inc), "share_conflict": m1.get("share_conflict", ""),
            "only_reference_compatible": int(bool(n) and len(inc) == n - 1),
            "insertion_sources_used": json.dumps([j for j, v in enumerate(w1 or []) if v > 0]),
            "grasp_success": int(bool(np.asarray(x["z"]["term__grasp"])[:x["n0"]].any())),
            "task_success": int(bool(l["success"])), "seeds": json.dumps(l.get("segment_seeds")), "n_steps": l["n_steps"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", action="append", required=True)
    ap.add_argument("--out", required=True)
    ns = ap.parse_args()
    P = {s.split("=", 1)[0]: attempts(Path(s.split("=", 1)[1])) for s in ns.pool}
    keys = sorted(set.intersection(*(set(v) for v in P.values())))
    fails = {k: 0 for k in ("init", "grasp_states", "grasp_actions", "insert_start", "seeds", "missing", "C_D_reference",
                            "A_eq_C_when_same_ref", "B_eq_D_when_same_ref", "noise_A_C", "noise_B_D", "drawn_eq_A_pick")}
    same_ref, noise_steps, rows = 0, {"A_C": 0, "B_D": 0}, []
    for key in keys:
        scene = f"{key[0]}/{key[1]}"
        X = {c: P[c][key] for c in P}
        for c, x in X.items():
            rows.append(row(scene, c, x))
        if any(x["states"] is None for x in X.values()):
            fails["missing"] += 1; continue
        A = X["A"]; n0 = A["n0"]
        for c, x in X.items():
            if c == "A": continue
            fails["init"] += int(not np.array_equal(x["states"][0], A["states"][0]))
            fails["grasp_states"] += int(x["n0"] != n0 or not np.array_equal(x["states"][:n0], A["states"][:n0]))
            fails["grasp_actions"] += int(x["n0"] != n0 or not np.array_equal(x["actions"][:n0], A["actions"][:n0]))
            if len(x["states"]) > n0 and len(A["states"]) > n0:
                fails["insert_start"] += int(not np.array_equal(x["states"][n0], A["states"][n0]))
            fails["seeds"] += int(x["line"].get("segment_seeds") != A["line"].get("segment_seeds"))
        sa = A["line"]["subtasks"]
        if len(sa) < 2: continue
        for c in ("C", "D"):
            sc = X[c]["line"]["subtasks"]
            fails["C_D_reference"] += int(sc[1]["src_demo_ind"] != sc[0]["src_demo_ind"])
            fails["drawn_eq_A_pick"] += int(sc[1].get("reference_drawn") != sa[1]["src_demo_ind"])
        for p, q in (("A", "C"), ("B", "D")):
            ea, pa = X[p]["z"]["a_exec"][n0:, :6], X[p]["z"]["a_pre"][n0:, :6]
            eb, pb = X[q]["z"]["a_exec"][n0:, :6], X[q]["z"]["a_pre"][n0:, :6]
            L = min(len(ea), len(eb))
            ok = (np.abs(ea[:L]) < 0.999).all(1) & (np.abs(eb[:L]) < 0.999).all(1) & (np.abs(pa[:L]) < 0.999).all(1) & (np.abs(pb[:L]) < 0.999).all(1)
            if ok.any():
                noise_steps[f"{p}_{q}"] += int(ok.sum())
                fails[f"noise_{p}_{q}"] += int(not np.allclose((ea[:L] - pa[:L])[ok], (eb[:L] - pb[:L])[ok], atol=1e-5))
        if sa[1]["src_demo_ind"] == sa[0]["src_demo_ind"]:
            same_ref += 1
            for p, q in (("A", "C"), ("B", "D")):
                xp, xq = X[p], X[q]
                eq = (np.array_equal(xp["states"], xq["states"]) and np.array_equal(xp["actions"], xq["actions"])
                      and xp["line"]["success"] == xq["line"]["success"]
                      and xp["line"]["subtasks"][1]["mix"]["weights"] == xq["line"]["subtasks"][1]["mix"]["weights"])
                fails[f"{p}_eq_{q}_when_same_ref"] += int(not eq)
    out = Path(ns.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "attempts_2x2.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    flags = {c: {} for c in P}
    for r in rows:
        f = r["share_conflict"] or "n/a"; flags[r["condition"]][f] = flags[r["condition"]].get(f, 0) + 1
        k = "only_reference_compatible"; flags[r["condition"]][k] = flags[r["condition"]].get(k, 0) + int(r[k])
    res = {"scenes": len(keys), "failures": fails, "same_reference_scenes_in_A": same_ref, "noise_steps": noise_steps, "flags": flags}
    (out / "check_2x2.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
