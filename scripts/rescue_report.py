#!/usr/bin/env python3
"""Rescue rate of a mixing method from the pools of scripts/rescue_rate.sh: on how many of the scenes where the generator
fails with every single source demonstration does the method succeed.

  scripts/rescue_report.py --base <pool of source 0> <pool of source 1> ... --mix <pool of the method> [--bins 3] [--json out]

Every pool must have been made with the same chunk plan of one attempt per chunk (generation=test/rescue_pilot), so the
chunk ``seed<s>`` of every pool is the same scene. Per scene, from ``chunks/seed<s>/records/attempts.jsonl`` and
``CHUNK_DONE.json``:
- a run is complete when its chunk finished (``CHUNK_DONE.json``); an unfinished chunk is a failed run of the process (for
  example a reset that raised ``RandomizationError``), counted per pool and kept out of the rates;
- the scene is the same in every run when the initial object poses (``objects_init``; where the records keep none, the
  first subtask's reference object pose) agree; disagreements are counted;
- base-fail-all: every base run of the scene complete and failed; rescue: the method's run of such a scene succeeded.
Difficulty features of a scene, each split into ``--bins`` equal-count bins over the scenes: the largest distance in the
xy plane of an object from the robot base (the reach constraint's ``base_xy`` of the scene chain in the chunk spec), and
the gap of the first subtask's reference object to the nearest source demonstration in position (m) and in yaw (deg)
(``cur_obj_pose`` against each base run's ``src_obj_pose``). Standard library only (the host's python3 runs it).
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tmg.core.chunks import CHUNK_DONE, CHUNK_SPEC, CHUNKS_DIR, LOGS_DIR  # noqa: E402
from tmg.core.io_json import read_jsonl  # noqa: E402
from tmg.core.layout import ATTEMPTS_JSONL, RECORDS_DIR  # noqa: E402

POSE_TOL = 1e-6          # objects_init values are rounded in the records; equal scenes agree exactly


def read_run(chunk: Path) -> dict | None:
    """One run (chunk of one attempt): ``{success, objects_init, subtask0, elapsed_s}``, or None when it did not finish."""
    done, records = chunk / CHUNK_DONE, chunk / RECORDS_DIR / ATTEMPTS_JSONL
    if not done.exists() or not records.exists():
        return None
    lines = read_jsonl(records)
    if len(lines) != 1:
        raise ValueError(f"{chunk}: {len(lines)} attempts; the rescue pools have one attempt per chunk")
    line = lines[0]
    subtasks = line.get("subtasks") or []
    return {"success": bool(line["success"]), "objects_init": line.get("objects_init") or {},
            "subtask0": subtasks[0] if subtasks else None,
            "elapsed_s": float(json.loads(done.read_text()).get("elapsed_s", float("nan")))}


def read_pool(pool: Path) -> tuple[dict[str, dict | None], dict]:
    """``({chunk name: run or None}, {failed chunk name: first error line of its log})`` of every chunk folder."""
    runs, failures = {}, {}
    for chunk in sorted((pool / CHUNKS_DIR).iterdir()):
        run = read_run(chunk)
        runs[chunk.name] = run
        if run is None:
            log = pool / LOGS_DIR / f"{chunk.name}.log"
            text = log.read_text(errors="replace") if log.exists() else ""
            errors = [ln.strip() for ln in text.splitlines() if "Error" in ln or "Exception" in ln]
            failures[chunk.name] = errors[-1][:200] if errors else "no CHUNK_DONE.json"
    return runs, failures


def robot_base_xy(pool: Path) -> tuple[float, float] | None:
    """The reach constraint's ``base_xy`` of the nearest scene in the chain of the pool's first chunk spec."""
    for spec_path in sorted((pool / CHUNKS_DIR).glob(f"*/{CHUNK_SPEC}")):
        node = json.loads(spec_path.read_text()).get("scene")
        while node:
            rc = node.get("reach_constraint") or {}
            if rc.get("enabled") and rc.get("base_xy") is not None:
                return tuple(float(v) for v in rc["base_xy"])
            node = node.get("parent") if isinstance(node.get("parent"), dict) else None
        return None
    return None


def yaw(pose: list[float]) -> float:
    """Yaw (rad) of a 12-float record pose ``[px, py, pz, r00 .. r22]``."""
    return math.atan2(pose[6], pose[3])


def angle_gap(a: float, b: float) -> float:
    """Absolute difference of two angles, wrapped to [0, pi]."""
    return abs((a - b + math.pi) % (2 * math.pi) - math.pi)


def scene_poses(run: dict) -> dict:
    """The poses a run's scene is compared by: ``objects_init`` where the records have it (MimicGen), else the first
    subtask's reference object pose (``cur_obj_pose``; the Isaac Lab records keep no ``objects_init``)."""
    if run["objects_init"]:
        return run["objects_init"]
    pose = (run["subtask0"] or {}).get("cur_obj_pose")
    return {} if pose is None else {"subtask0_object": pose}


def same_scene(a: dict, b: dict) -> bool:
    """True when two runs start from the same scene (``scene_poses``: same objects at the same poses)."""
    a, b = scene_poses(a), scene_poses(b)
    return bool(a) and a.keys() == b.keys() and all(abs(x - y) <= POSE_TOL for k in a for x, y in zip(a[k], b[k]))


def rate(hits: int, total: int) -> dict:
    """``{n, of, pct}``."""
    return {"n": hits, "of": total, "pct": round(100.0 * hits / total, 1) if total else None}


def scene_features(base_runs: list[dict | None], mix_run: dict | None, base_xy) -> dict:
    """Difficulty features of one scene (None where the runs do not give them)."""
    runs = [r for r in base_runs + [mix_run] if r is not None]
    feats = {"max_base_dist_m": None, "nearest_src_pos_m": None, "nearest_src_yaw_deg": None}
    if not runs:
        return feats
    objects = runs[0]["objects_init"]
    if base_xy is not None and objects:
        feats["max_base_dist_m"] = max(math.hypot(p[0] - base_xy[0], p[1] - base_xy[1]) for p in objects.values())
    cur = next((r["subtask0"].get("cur_obj_pose") for r in runs if r["subtask0"]), None)
    srcs = [r["subtask0"]["src_obj_pose"] for r in base_runs
            if r is not None and r["subtask0"] and r["subtask0"].get("src_obj_pose") is not None]
    if cur is not None and srcs:
        feats["nearest_src_pos_m"] = min(math.dist(cur[:3], s[:3]) for s in srcs)
        feats["nearest_src_yaw_deg"] = math.degrees(min(angle_gap(yaw(cur), yaw(s)) for s in srcs))
    return feats


def bin_table(scenes: list[dict], feature: str, bins: int) -> list[dict]:
    """Equal-count bins of ``feature`` over the scenes that have it: base-any, method and rescue rates per bin."""
    have = sorted((s for s in scenes if s["features"][feature] is not None), key=lambda s: s["features"][feature])
    rows = []
    for b in range(bins):
        part = have[b * len(have) // bins:(b + 1) * len(have) // bins]
        if not part:
            continue
        fail_all = [s for s in part if s["base_fail_all"]]
        rows.append({"range": [round(part[0]["features"][feature], 4), round(part[-1]["features"][feature], 4)],
                     "scenes": len(part),
                     "base_any_success": rate(sum(s["base_any_success"] for s in part), len(part)),
                     "mix_success": rate(sum(bool(s["mix_success"]) for s in part if s["mix_success"] is not None),
                                         sum(s["mix_success"] is not None for s in part)),
                     "base_fail_all": len(fail_all),
                     "rescue": rate(sum(bool(s["mix_success"]) for s in fail_all if s["mix_success"] is not None),
                                    sum(s["mix_success"] is not None for s in fail_all))})
    return rows


def timing(runs: list[dict]) -> dict:
    """Mean and median wall time (s) of the runs, split by outcome."""
    out = {}
    for name, keep in (("success", True), ("failure", False)):
        times = [r["elapsed_s"] for r in runs if r["success"] == keep]
        out[name] = {"runs": len(times), "mean_s": round(statistics.fmean(times), 1) if times else None,
                     "median_s": round(statistics.median(times), 1) if times else None}
    return out


def report(base_pools: list[Path], mix_pool: Path, bins: int) -> dict:
    """The rescue report of one task (module docstring)."""
    base = [read_pool(p) for p in base_pools]
    mix_runs, mix_failures = read_pool(mix_pool)
    names = sorted(set(mix_runs).union(*(set(r) for r, _ in base)), key=lambda n: int(n.removeprefix("seed")))
    base_xy = robot_base_xy(mix_pool)
    scenes, mismatched = [], []
    for name in names:
        runs = [r.get(name) for r, _ in base]
        mix = mix_runs.get(name)
        present = [r for r in runs + [mix] if r is not None]
        if any(not same_scene(present[0], r) for r in present[1:]):
            mismatched.append(name)
        complete = all(r is not None for r in runs)
        scenes.append({"chunk": name, "base": [None if r is None else r["success"] for r in runs],
                       "mix_success": None if mix is None else mix["success"],
                       "base_complete": complete,
                       "base_any_success": any(r is not None and r["success"] for r in runs),
                       "base_fail_all": complete and not any(r["success"] for r in runs),
                       "features": scene_features(runs, mix, base_xy)})
    complete = [s for s in scenes if s["base_complete"]]
    fail_all = [s for s in scenes if s["base_fail_all"]]
    judged = [s for s in fail_all if s["mix_success"] is not None]
    all_base_runs = [r for runs, _ in base for r in runs.values() if r is not None]
    per_source = [rate(sum(1 for r in runs.values() if r and r["success"]), sum(1 for r in runs.values() if r))
                  for runs, _ in base]
    return {
        "base_pools": [str(p) for p in base_pools], "mix_pool": str(mix_pool), "robot_base_xy": base_xy,
        "scenes": len(scenes), "scenes_all_base_complete": len(complete),
        "unfinished_runs": {"mix": mix_failures, **{f"src{k}": f for k, (_, f) in enumerate(base) if f}},
        "scenes_with_unfinished_run": sum(1 for s in scenes if not s["base_complete"] or s["mix_success"] is None),
        "scene_mismatches": mismatched,
        "base_any_success": rate(sum(s["base_any_success"] for s in complete), len(complete)),
        "mix_success": rate(sum(bool(s["mix_success"]) for s in scenes if s["mix_success"] is not None),
                            sum(s["mix_success"] is not None for s in scenes)),
        "base_fail_all": len(fail_all),
        "rescue": rate(sum(bool(s["mix_success"]) for s in judged), len(judged)),
        "per_source_success": per_source,
        "single_source_mean_pct": round(statistics.fmean(p["pct"] for p in per_source if p["pct"] is not None), 1)
        if any(p["pct"] is not None for p in per_source) else None,
        "single_source_best_pct": max((p["pct"] for p in per_source if p["pct"] is not None), default=None),
        "base_success_mix_failure": sum(1 for s in scenes if s["base_any_success"] and s["mix_success"] is False),
        "bins": {f: bin_table(scenes, f, bins) for f in ("max_base_dist_m", "nearest_src_pos_m", "nearest_src_yaw_deg")},
        "timing": {"base": timing(all_base_runs), "mix": timing([r for r in mix_runs.values() if r])},
        "per_scene": scenes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", nargs="+", required=True, type=Path, help="pools of the single-source runs, source order")
    parser.add_argument("--mix", required=True, type=Path, help="pool of the mixing method")
    parser.add_argument("--bins", type=int, default=3, help="equal-count bins per difficulty feature")
    parser.add_argument("--json", type=Path, help="write the full report (with every scene) here")
    args = parser.parse_args()
    out = report(args.base, args.mix, args.bins)
    if args.json:
        args.json.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("per_scene", "base_pools")}, indent=1))


if __name__ == "__main__":
    main()
