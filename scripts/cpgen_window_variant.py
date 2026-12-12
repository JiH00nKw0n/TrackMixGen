"""A variant of a reviewed CP-Gen windows file that changes one constraint's window for chosen demonstrations only.

    python scripts/cpgen_window_variant.py revert --base configs/.../windows/mug_cleanup_1212.json \
        --report /data/sources/cpgen/mug_cleanup_win1212/source.windows.json --label place --demos 5 9 --out mug_cleanup_1212_r59.json
    python scripts/cpgen_window_variant.py carried_height --base ... --source /data/sources/cpgen/mug_cleanup/source.hdf5 \
        --label place --demos 5 9 --height-key obs/object --height-index 2 --out mug_cleanup_1212_h59.json

Window iteration (user, 2026-12-12): find which source's subtask window made generation worse and change only that one;
demonstration 0 never changes. Two rules:

* ``revert``: the window goes back to the one before the review (``windows_before_review`` of the windows report that
  ``cpgen_reviewed_windows.py`` wrote next to the reviewed source copy).
* ``carried_height``: the window start moves to the last step before the gripper's release at which the carried object is at
  least as high above its resting height as it is at demonstration 0's window start (resting height: ``rest_offset`` steps
  after the release); the end is kept. For object-object windows whose start sets how high the object arrives.

The output keeps every other window of the base file; ``reviewed_windows`` (run by ``cpgen_reviewed_windows.py``) checks it.
Runs in the CP-Gen image (h5py, numpy) or any Python with them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def release_step(gripper: np.ndarray) -> int:
    """First opening of the gripper (action > 0 -> <= 0) after its first closing."""
    closes = [i for i in range(1, len(gripper)) if gripper[i] > 0 >= gripper[i - 1]]
    opens = [i for i in range(1, len(gripper)) if gripper[i] <= 0 < gripper[i - 1]]
    if not closes:
        raise ValueError("the gripper never closes")
    later = [i for i in opens if i > closes[0]]
    if not later:
        raise ValueError("the gripper never opens after closing")
    return later[0]


def height_above_rest(f: h5py.File, demo: int, key: str, index: int, rest_offset: int) -> tuple[np.ndarray, int]:
    g = f[f"data/demo_{demo}"]
    z = np.asarray(g[key][()][:, index], dtype=float)
    rel = release_step(np.asarray(g["actions"][()][:, -1]))
    return z - z[min(len(z) - 1, rel + rest_offset)], rel


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("rule", choices=["revert", "carried_height"])
    ap.add_argument("--base", required=True, help="reviewed windows file the variant starts from")
    ap.add_argument("--label", required=True, help="the window (constraint label of the windows file) to change")
    ap.add_argument("--demos", type=int, nargs="+", required=True, help="demonstrations to change (never 0)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", help="revert: windows report (source.windows.json) holding windows_before_review")
    ap.add_argument("--source", help="carried_height: source.hdf5 of the task")
    ap.add_argument("--height-key", help="carried_height: observation holding the carried object's position")
    ap.add_argument("--height-index", type=int, help="carried_height: column of its height")
    ap.add_argument("--rest-offset", type=int, default=15, help="carried_height: steps after the release at which the object rests")
    args = ap.parse_args()
    if 0 in args.demos:
        raise SystemExit("demonstration 0's windows never change")
    base = Path(args.base)
    doc = json.loads(base.read_text())
    W = doc["windows"]
    labels = list(W["0"])
    k = labels.index(args.label)
    changes = {}
    if args.rule == "revert":
        before = json.loads(Path(args.report).read_text())["windows_before_review"]
        for j in args.demos:
            old, new = W[str(j)][args.label], [int(x) for x in before[str(j)][k]]
            W[str(j)][args.label] = new
            changes[str(j)] = {"from": old, "to": new}
        detail = {"report": str(args.report), "report_md5": md5(Path(args.report))}
    else:
        if not (args.source and args.height_key and args.height_index is not None):
            raise SystemExit("carried_height needs --source, --height-key and --height-index")
        with h5py.File(args.source, "r") as f:
            h0 = float(height_above_rest(f, 0, args.height_key, args.height_index, args.rest_offset)[0][W["0"][args.label][0]])
            for j in args.demos:
                h, rel = height_above_rest(f, j, args.height_key, args.height_index, args.rest_offset)
                s0, e0 = W[str(j)][args.label]
                lo = W[str(j)][labels[k - 1]][1] if k > 0 else 0
                cand = [t for t in range(lo, min(rel, e0)) if h[t] >= h0]
                s = max(cand) if cand else lo
                W[str(j)][args.label] = [int(s), int(e0)]
                changes[str(j)] = {"from": [s0, e0], "to": [int(s), int(e0)], "height_from_cm": round(100 * float(h[s0]), 1),
                                   "height_to_cm": round(100 * float(h[s]), 1), "release": rel, "previous_window_end": lo}
        detail = {"source": str(args.source), "height": f"{args.height_key}[:, {args.height_index}]", "rest_offset": args.rest_offset,
                  "demo0_height_cm": round(100 * h0, 1)}
    doc["variant"] = {"base": base.name, "base_md5": md5(base), "rule": args.rule, "label": args.label, "demos": args.demos,
                      "changes": changes, **detail}
    out = Path(args.out)
    out.write_text(json.dumps(doc))
    print(json.dumps({"out": str(out), "md5": md5(out), "changes": changes}))
    print("WINDOW_VARIANT_OK")


if __name__ == "__main__":
    main()
