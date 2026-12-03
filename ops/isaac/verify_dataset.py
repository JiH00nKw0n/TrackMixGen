"""Check a regenerated dataset pair (image, image_highres): first-frame continuity over every demo, states present, same demos.
Usage: verify_dataset.py <dataset folder .../pool_isaac_twosize>"""
import json, sys
from pathlib import Path
import h5py, numpy as np

root = Path(sys.argv[1])
def mad(a, b): return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())
summary = {}
for obs in ("image", "image_highres"):
    path = root / obs / "n1000_seed0.hdf5"
    if not path.exists(): print(f"{obs}: missing {path}"); continue
    with h5py.File(path, "r") as f:
        data = f["data"]; cams = json.loads(data.attrs["cameras"]); demos = sorted(data, key=lambda k: int(k.split("_")[1]))
        d01, d12, shapes, no_state, lengths = {c: [] for c in cams}, {c: [] for c in cams}, set(), 0, []
        for k in demos:
            d = data[k]; lengths.append(int(d["actions"].shape[0]))
            if "initial_state" not in d or "states" not in d: no_state += 1
            for c in cams:
                key = c if c in d["obs"] else f"{c}_image"; fr = d["obs"][key]
                shapes.add((c, tuple(fr.shape[1:])))
                first = fr[:3]
                d01[c].append(mad(first[0], first[1])); d12[c].append(mad(first[1], first[2]))
        summary[obs] = lengths
        print(f"{obs}: {len(demos)} demos, {sum(lengths)} steps, {path.stat().st_size / 1e9:.1f} GB, shapes {sorted(shapes)}, demos without state groups {no_state}")
        for c in cams:
            a, b = np.array(d01[c]), np.array(d12[c])
            flagged = [int(i) for i in np.nonzero((a > 3 * b) & (a > 15))[0]]
            if flagged:
                side = path.with_name(path.stem + ".DATASET.json")
                chosen = json.loads(side.read_text())["chosen"] if side.exists() else []
                print(f"   {c}: flagged demos (index, chunk, attempt, frame0-1): {[(i, chosen[i]['chunk'], chosen[i]['attempt'], round(float(a[i]), 1)) if i < len(chosen) else i for i in flagged[:12]]}")
            print(f"   {c}: frame0-1 median {np.median(a):.2f} (95th pct {np.percentile(a, 95):.2f}, max {a.max():.2f}); frame1-2 median {np.median(b):.2f}; demos with frame0-1 > 3 x frame1-2 and > 15: {int(((a > 3 * b) & (a > 15)).sum())}")
if len(summary) == 2: print("same demo lengths in both datasets:", summary["image"] == summary["image_highres"])
