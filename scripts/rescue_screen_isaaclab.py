#!/usr/bin/env python3
"""``scripts/rescue_screen.py screen`` for the Isaac Lab generators: the scene each candidate seed gives a one-attempt chunk,
drawn in one Isaac Sim process (rescue-rate experiment, scripts/rescue_rate.sh).

The chunk process (tmg.generation.generators.isaaclab.entrypoint, the official generate_dataset.py with our grafts) is
started for the first candidate seed, so the environment is built exactly as in a chunk. The official script seeds
``random``, ``numpy`` and ``torch`` with the chunk seed, resets the environment and then builds its data source; that
builder is replaced here by the screening loop, which for every candidate seed repeats what a one-attempt chunk does up to
its attempt: seed the three generators, ``env.reset()``, then the attempt's own reset (the recorder reset and
``env.reset(env_ids=[0])`` of AutoData's ``_reset_environment_for_generation``; AutoData only, i.e. DexMimicGen), and reads the first reference object's pose (relative to the environment origin). The process ends after the
last seed without generating anything. One json line per seed, as ``rescue_screen.py screen`` writes them; the source
poses are each source demonstration's pose of that object at its first step (``obs/<object>_pos``, ``obs/<object>_rot``,
quaternion w x y z; the scene's object rotation by Isaac Lab's own ``matrix_from_quat``). ``rescue_screen.py select`` chooses from them. Whether these scenes are the chunks' scenes is checked
against real chunks of the same seeds (the attempt records' ``cur_obj_pose``), not assumed.

  make python GENERATOR=dexmimicgen CLUSTER=isaac ISAAC_GPU=1 \\
    ARGS="/opt/tmg/scripts/rescue_screen_isaaclab.py generator=dexmimicgen task=pick_place scene=ours cluster=isaac \\
          --first-seed 100001 --count 2000 --out /data/<file>.jsonl"
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def pose_list(pos, rot) -> list[float]:
    """Record pose ``[px, py, pz, r00 .. r22]`` (rounded as the attempt records) of a position and a 3x3 rotation."""
    import numpy as np

    from tmg.core.records import POSE_DECIMALS

    return [round(float(v), POSE_DECIMALS) for v in [*np.asarray(pos, dtype=float).reshape(3), *np.asarray(rot, dtype=float).reshape(-1)]]


def quat_wxyz_to_matrix(q):
    """3x3 rotation of a w-x-y-z quaternion (the source files' ``obs/<object>_rot``)."""
    import numpy as np

    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def source_poses(source: Path, obj: str) -> list[list[float]]:
    """Each source demonstration's pose of ``obj`` at its first step."""
    import h5py

    from tmg.generation.generators._sources import demo_keys

    with h5py.File(str(source), "r") as f:
        return [pose_list(f["data"][k]["obs"][f"{obj}_pos"][0], quat_wxyz_to_matrix(f["data"][k]["obs"][f"{obj}_rot"][0]))
                for k in demo_keys(f)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("overrides", nargs="+", help="config choices: generator=<isaac lab generator> task=<task> scene=<scene> cluster=...")
    parser.add_argument("--first-seed", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    from dataclasses import asdict

    from tmg.config import compose, resolved
    from tmg.core.chunks import CHUNK_SPEC, Chunk, write_json
    from tmg.generation.generators import make_generator
    from tmg.generation.generators.isaaclab import entrypoint

    plain = resolved(compose("generate", [*args.overrides, "method=none", "generation=test/rescue_pilot"]))
    generator = make_generator(plain)
    obj = str(plain["task"]["reference_objects"][0])
    sources = source_poses(generator.source_path(), obj)
    seeds = list(range(args.first_seed, args.first_seed + args.count))
    folder = Path(tempfile.mkdtemp(prefix="rescue_screen_")) / f"seed{seeds[0]}"
    spec = generator.prepare_chunk(Chunk(index=0, seed=seeds[0], attempts=1), folder)
    spec_path = write_json(folder / CHUNK_SPEC, asdict(spec))

    def screen(*a, **kw):
        """Replaces the script's data-source builder: the screening loop, then the process ends."""
        import random

        import numpy as np
        import torch
        from isaaclab.utils.math import matrix_from_quat

        env = kw.get("env", a[0] if a else None)
        ids = torch.tensor([0], dtype=torch.int64, device=env.device)
        asset = env.scene[obj]
        with open(args.out, "w") as out:
            for seed in seeds:
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                env.reset()
                env.recorder_manager.reset(env_ids=ids)
                env.reset(env_ids=ids)
                pos = (asset.data.root_pos_w[0] - env.scene.env_origins[0]).cpu().numpy()
                # the simulator's own quaternion convention (Isaac Lab 3.0 stores x-y-z-w; the source files w-x-y-z)
                pose = pose_list(pos, matrix_from_quat(asset.data.root_quat_w[0:1])[0].cpu().numpy())
                out.write(json.dumps({"seed": seed, "ok": True, "ref_object": obj, "cur_obj_pose": pose,
                                      "src_obj_poses": sources, "objects_init": {obj: pose}}) + "\n")
                out.flush()
        print(f"[rescue_screen_isaaclab] screened {len(seeds)} seeds -> {args.out}", flush=True)
        os._exit(0)                 # leave without the generation and without Isaac Sim's slow shutdown

    install = entrypoint.install

    def install_with_screen(namespace: dict, chunk_spec: dict) -> None:
        install(namespace, chunk_spec)
        if "build_datastream" not in namespace:
            raise RuntimeError("the official script has no build_datastream to replace; this screen supports AutoData only")
        namespace["build_datastream"] = screen

    entrypoint.install = install_with_screen
    entrypoint.main(["--spec", str(spec_path)])
    raise SystemExit("the official script returned before the screening loop ran")


if __name__ == "__main__":
    main()
