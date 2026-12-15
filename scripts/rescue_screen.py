#!/usr/bin/env python3
"""Scenes far from every source demonstration, chosen by their chunk seed (rescue-rate experiment, scripts/rescue_rate.sh).

  screen  (in the robosuite image) for each candidate seed, the scene a one-attempt MimicGen chunk with that seed starts
          from: MimicGen's own generate_dataset runs up to the attempt's first reset and stops there (DataGenerator.generate
          is replaced by a function that resets, reads the datagen info and stops), so the environment is built and seeded
          exactly as in a chunk. One json line per seed: the initial object poses (``objects_init``, as the attempt records
          round them), the pose of the first subtask's reference object and every source demonstration's pose of that
          object at the start of the first subtask; or the error of a scene that could not be drawn (``RandomizationError``).
            python scripts/rescue_screen.py screen generator=mimicgen task=threading scene=ours_hard \
                --first-seed 100001 --count 3000 --workers 16 --out <file.jsonl>
  select  (standard library; --by pos ranks by position alone, for a task whose reset draws no yaw) per screened scene the gap to the nearest source demonstration in position (m) and in yaw
          (deg), each the minimum over the sources (as scripts/rescue_report.py), their percentile ranks among the
          drawn scenes, and the ``--n`` scenes whose smaller rank is largest (far in position AND in yaw); writes the
          seeds (one per line) and a summary (candidate and selected ranges, thresholds, failed draws).
            python3 scripts/rescue_screen.py select <file.jsonl> --n 100 --seeds-out <seeds.txt> --summary-out <sum.json>
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


PART = 25                 # seeds per screening process


class _Screened(Exception):
    """Raised by the replacement of DataGenerator.generate once the first reset is read."""


def _screen_worker(args) -> list[dict]:
    """Screen ``seeds`` with the composed ``overrides`` (one process; the scene class is registered here)."""
    overrides, seeds = args
    import numpy as np

    import mimicgen.scripts.generate_dataset as gd
    from mimicgen.configs import config_factory
    from mimicgen.datagen.data_generator import DataGenerator
    from robosuite.utils import RandomizationError

    from tmg.config import compose, resolved
    from tmg.core.chunks import Chunk
    from tmg.core.records import POSE_DECIMALS
    from tmg.core.poses import pose_to_list
    from tmg.generation.generators import make_generator
    from tmg.generation.simulators.robosuite import register_env_class

    def rounded(pose) -> list[float]:
        return [round(v, POSE_DECIMALS) for v in pose_to_list(np.asarray(pose))]

    found: dict = {}

    def first_reset(self, env, env_interface, **_):
        """DataGenerator.generate up to its first reset (``env.reset()``), then stop."""
        env.reset()
        poses = env_interface.get_datagen_info().object_poses
        obj = self.task_spec[0]["object_ref"]
        found.update(objects_init={k: rounded(v) for k, v in poses.items()}, ref_object=obj,
                     cur_obj_pose=rounded(poses[obj]),
                     src_obj_poses=[rounded(info.object_poses[obj][int(self.src_subtask_indices[k][0][0])])
                                    for k, info in enumerate(self.src_dataset_infos)])
        raise _Screened

    DataGenerator.generate = first_reset
    plain = resolved(compose("generate", list(overrides)))
    generator = make_generator(plain)
    register_env_class(plain["task"], plain["scene"])
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        for seed in seeds:
            folder = Path(tmp) / f"seed{seed}"
            spec = generator.prepare_chunk(Chunk(index=0, seed=int(seed), attempts=1), folder)
            ext = json.loads(Path(spec.generator_config).read_text())
            ext.pop("meta", None)
            mg_config = config_factory(ext["name"], config_type=ext["type"])
            with mg_config.values_unlocked():            # as MimicGen's generate_dataset main() loads a config file
                mg_config.update(ext)
                for subtask in set(mg_config.task.task_spec.keys()) - set(ext["task"]["task_spec"].keys()):
                    del mg_config.task.task_spec[subtask]
            found.clear()
            stdout = sys.stdout                          # generate_dataset redirects print output into its log file
            try:
                gd.generate_dataset(mg_config=mg_config, auto_remove_exp=True)
                line = {"seed": int(seed), "ok": False, "error": "generation ran without a first reset"}
            except _Screened:
                line = {"seed": int(seed), "ok": True, **found}
            except RandomizationError as error:
                line = {"seed": int(seed), "ok": False, "error": f"RandomizationError: {error}"}
            finally:
                sys.stdout = stdout
            out.append(line)
    return out


def screen(args) -> None:
    """``screen``: the scene of every candidate seed, ``--workers`` processes, json lines in seed order."""
    from multiprocessing import get_context

    seeds = list(range(args.first_seed, args.first_seed + args.count))
    overrides = [*args.overrides, "method=none", "selection=official", "generation=test/rescue_pilot",
                 "generation.protocol.num_source_demos=null"]
    # small parts, each in a fresh process (maxtasksperchild=1): a process never holds more than PART environments' leftovers
    parts = [(overrides, seeds[i:i + PART]) for i in range(0, len(seeds), PART)]
    with get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        lines = sorted((ln for part in pool.imap_unordered(_screen_worker, parts) for ln in part), key=lambda ln: ln["seed"])
    Path(args.out).write_text("".join(json.dumps(ln) + "\n" for ln in lines))
    print(f"screened {len(lines)} seeds, {sum(not ln['ok'] for ln in lines)} failed draws -> {args.out}")


def yaw(pose) -> float:
    """Yaw (rad) of a 12-float record pose ``[px, py, pz, r00 .. r22]``."""
    return math.atan2(pose[6], pose[3])


def gaps(line: dict) -> tuple[float, float]:
    """(position gap m, yaw gap deg) of the first subtask's object to the nearest source, each minimized over sources."""
    cur, srcs = line["cur_obj_pose"], line["src_obj_poses"]
    pos = min(math.dist(cur[:3], s[:3]) for s in srcs)
    turn = min(abs((yaw(cur) - yaw(s) + math.pi) % (2 * math.pi) - math.pi) for s in srcs)
    return pos, math.degrees(turn)


def quantiles(values: list[float]) -> dict:
    """min, 10/25/50/75/90 % and max of the values."""
    q = statistics.quantiles(values, n=20, method="inclusive")
    return {"min": round(min(values), 4), "p10": round(q[1], 4), "p25": round(q[4], 4), "p50": round(q[9], 4),
            "p75": round(q[14], 4), "p90": round(q[17], 4), "max": round(max(values), 4)}


def percentile_ranks(values: list[float]) -> list[float]:
    """Rank of each value among all, scaled to [0, 1] (ties share the lower rank)."""
    order = sorted(values)
    return [order.index(v) / max(len(values) - 1, 1) for v in values]


def select(args) -> None:
    """``select``: the ``--n`` scenes far from the sources in both position and yaw."""
    lines = [json.loads(ln) for f in args.screened for ln in Path(f).read_text().splitlines() if ln.strip()]
    ok = [ln for ln in lines if ln["ok"]]
    pos, turn = zip(*(gaps(ln) for ln in ok))
    rp, ry = percentile_ranks(list(pos)), percentile_ranks(list(turn))
    rank = (lambda i: rp[i]) if args.by == "pos" else (lambda i: min(rp[i], ry[i]))
    scored = sorted(range(len(ok)), key=lambda i: (-rank(i), ok[i]["seed"]))[:args.n]
    chosen = sorted(scored, key=lambda i: ok[i]["seed"])
    if len(chosen) < args.n:
        raise SystemExit(f"only {len(chosen)} drawn scenes for --n {args.n}")
    Path(args.seeds_out).write_text("".join(f"{ok[i]['seed']}\n" for i in chosen))
    errors: dict[str, int] = {}
    for ln in lines:
        if not ln["ok"]:
            key = ln["error"].split(":")[0]
            errors[key] = errors.get(key, 0) + 1
    summary = {
        "screened": [str(f) for f in args.screened], "candidates": len(lines), "drawn": len(ok),
        "failed_draws": len(lines) - len(ok), "failed_by_error": errors, "selected": len(chosen),
        "ref_object": ok[0]["ref_object"],
        "nearest_source_definition": "position and yaw gaps each minimized over the source demonstrations, first subtask's "
                                     "reference object; selection by the position rank (--by pos) or the smaller of the two ranks (--by pos_yaw)",
        "candidate_pos_m": quantiles(list(pos)), "candidate_yaw_deg": quantiles(list(turn)),
        "selected_pos_m": quantiles([pos[i] for i in chosen]), "selected_yaw_deg": quantiles([turn[i] for i in chosen]),
        "selected_by": args.by, "selected_min_rank": round(min(rank(i) for i in chosen), 4),
        "seeds_out": str(args.seeds_out),
    }
    Path(args.summary_out).write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("screen", help="draw the scene of every candidate seed (robosuite image)")
    s.add_argument("overrides", nargs="+", help="config choices: generator=mimicgen task=<task> scene=<scene> cluster=...")
    s.add_argument("--first-seed", type=int, required=True)
    s.add_argument("--count", type=int, required=True)
    s.add_argument("--workers", type=int, default=8)
    s.add_argument("--out", required=True)
    c = sub.add_parser("select", help="choose the scenes far from the sources")
    c.add_argument("screened", nargs="+", type=Path)
    c.add_argument("--n", type=int, required=True)
    c.add_argument("--seeds-out", type=Path, required=True)
    c.add_argument("--summary-out", type=Path, required=True)
    c.add_argument("--by", choices=["pos_yaw", "pos"], default="pos_yaw",
                   help="pos_yaw: far in position AND yaw (smaller of the two ranks); pos: position only (a task whose "
                        "reset draws no yaw)")
    args = parser.parse_args()
    screen(args) if args.command == "screen" else select(args)


if __name__ == "__main__":
    main()
