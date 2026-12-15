"""Calibrate the far/high-yaw difficulty constraint for the rescue-rate experiment.

Samples the task's FULL ``ours`` scene (reach-constrained, no rendering, no stepping) many times, computes for each
reset the combined difficulty quantities used by ``tmg.generation.simulators.robosuite.make_difficulty_reset``:

    D = sum_o   min_i  dist_xy(object_o, source_i)        (position distance from the nearest source demonstration)
    A = mean_o  min_i  |wrap(yaw_o - yaw_i)|              (yaw distance from the nearest source demonstration)

and reports the statistics that define the restricted "top 50 %" scene:

    D_mean, D_std, A_mean, A_std, score_min = median over samples of  z(D) + z(A)

The source demonstrations' world placements come from the prepared source hdf5 (datagen_info/object_poses[:, 0]).
Also prints, for the accepted top-50 % subset, each object's x / y / yaw min-median-max (the exact restricted ranges).

    python scripts/rescue_calibrate.py --task threading --source /data/sources/mimicgen/threading/source.hdf5 \
        --samples 4000 [--robot Panda]

Run inside the robosuite image (needs robosuite, mimicgen, h5py). Reads the repo's task and ours scene configs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from tmg.generation.scene_check import make_env
from tmg.generation.simulators.robosuite import (
    _wrap_angle,
    interface_name,
    make_object_pose,
    register_env_class,
)

REPO = Path(__file__).resolve().parent.parent
TASK_DIR = REPO / "configs/experiment/generator/mimicgen/task"
SCENE_DIR = REPO / "configs/experiment/generator/mimicgen/scene"


def load_yaml(path: Path) -> dict:
    return dict(yaml.safe_load(path.read_text()) or {})


def source_poses(source: Path) -> dict:
    """``{object: (N, 3) array of (x, y, yaw)}`` from the prepared source hdf5 (initial step of every demo)."""
    import h5py

    out: dict[str, list] = {}
    with h5py.File(str(source), "r") as f:
        data = f["data"]
        demos = sorted(data.keys(), key=lambda k: int(k.split("_")[-1]))
        names = list(data[demos[0]]["datagen_info"]["object_poses"].keys())
        for name in names:
            rows = []
            for dm in demos:
                T = np.asarray(data[dm]["datagen_info"]["object_poses"][name][0])
                rows.append((float(T[0, 3]), float(T[1, 3]), float(np.arctan2(T[1, 0], T[0, 0]))))
            out[name] = np.asarray(rows, dtype=float)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--samples", type=int, default=4000)
    ap.add_argument("--robot", default="Panda")
    ap.add_argument("--seed", type=int, default=12345)
    args = ap.parse_args()

    task = load_yaml(TASK_DIR / f"{args.task}.yaml")
    scene = load_yaml(SCENE_DIR / "ours.yaml")
    src = source_poses(Path(args.source))

    env_name = register_env_class(task, scene)
    iface = interface_name(task)
    object_pose = make_object_pose(iface)
    env = make_env(env_name, args.robot)
    np.random.seed(args.seed)

    from robosuite.utils import RandomizationError

    Ds, As, rows = [], [], []
    done = 0
    for _ in range(args.samples):
        try:
            env.reset()
        except RandomizationError:
            continue
        poses = object_pose(env)
        dist_sum, ang = 0.0, []
        for k, P in src.items():
            x, y, yaw = poses[k]
            dist_sum += float(np.min(np.hypot(P[:, 0] - x, P[:, 1] - y)))
            ang.append(float(np.min(np.abs(_wrap_angle(P[:, 2] - yaw)))))
        Ds.append(dist_sum)
        As.append(float(np.mean(ang)))
        rows.append({k: poses[k] for k in poses})
        done += 1
    env.close()

    Ds, As = np.asarray(Ds), np.asarray(As)
    d_mean, d_std = float(Ds.mean()), float(Ds.std() + 1e-9)
    a_mean, a_std = float(As.mean()), float(As.std() + 1e-9)
    scores = (Ds - d_mean) / d_std + (As - a_mean) / a_std
    score_min = float(np.median(scores))

    stats = {"D_mean": round(d_mean, 6), "D_std": round(d_std, 6), "A_mean": round(a_mean, 6),
             "A_std": round(a_std, 6), "score_min": round(score_min, 6)}
    accept = scores >= score_min
    print(f"CALIB task={args.task} resets_done={done} accepted_fraction={float(accept.mean()):.3f}")
    print("STATS " + json.dumps(stats))
    print(f"D[min/med/max]={Ds.min():.3f}/{np.median(Ds):.3f}/{Ds.max():.3f}  "
          f"A_deg[min/med/max]={np.degrees(As.min()):.1f}/{np.degrees(np.median(As)):.1f}/{np.degrees(As.max()):.1f}")
    # exact restricted ranges: per object, over the accepted top-50 % subset
    for name in src:
        xs = np.array([r[name][0] for r in rows])[accept]
        ys = np.array([r[name][1] for r in rows])[accept]
        yw = np.degrees(np.array([r[name][2] for r in rows])[accept])
        axs = np.array([r[name][0] for r in rows])
        print(f"RANGE {name}: accepted x[{xs.min():.3f},{xs.max():.3f}] y[{ys.min():.3f},{ys.max():.3f}] "
              f"yawdeg[{yw.min():.1f},{yw.max():.1f}]  (full x[{axs.min():.3f},{axs.max():.3f}])")
    # source poses block ready to paste into the scene yaml
    print("SRCPOSES " + json.dumps({k: [[round(float(a), 5) for a in row] for row in v.tolist()] for k, v in src.items()}))


if __name__ == "__main__":
    main()
