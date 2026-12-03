"""Checks of finished dataset files before they are published or trained on. Nothing is changed or deleted.

    python -m tmg.data.dataset_check pool     --file <dataset.hdf5> --pool <pool folder> --resolution 84 --demos 1000 \\
                                              --renderer egl --selection official --method none --first-chunk-seed 30001 --out <json>
    python -m tmg.data.dataset_check rerender --file <output.hdf5> --source <source.hdf5> --resolution 224 --demos 1000 \\
                                              --renderer egl --out <json>
    python -m tmg.data.dataset_check curated  --file <dataset.hdf5> --resolution <84|224> --demos 1000 --trace <union|pool> \\
                                              [--union <union.hdf5>] [--source <the 84 file> --renderer egl] --out <json>

``pool``      a dataset made from a pool: the demo count, the scene XML (``model_file``) and the states on every demo, the
              camera frames, and the pool's renderer, selection, method and first chunk seed.
``rerender``  a file of ``tmg rerender``: equal to its source except the camera images, the camera size in ``env_args``
              and the rerender record; the record names the source's md5, the image size and the renderer, and says that
              every demo was verified against its stored frames with its own scene XML.
``curated``   a baseline dataset: the demo count; every demo traces to where it came from (``--trace union``: the
              candidate of the union file, ``union_demo`` with ``part`` and ``part_demo``, no candidate twice, and with
              ``--union`` the same origin in that file; ``--trace pool``: ``chunk`` and ``attempt`` of its own pool, no
              attempt twice); ``model_file`` on every demo; the camera frames at ``--resolution``. With ``--source`` (the
              84x84 file a 224x224 one was rendered from) also everything ``rerender`` checks.

Exit code 0 only when every check holds; the json lists each check with its numbers. A mode is an entry of ``MODES``: its
arguments and the function that returns its checks.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from tmg.config import load_plain
from tmg.core.io_json import read_json
from tmg.core.layout import RESOLVED_CONFIG, indexed_keys
from tmg.core.provenance import file_md5
from tmg.data.images import camera_obs_key
from tmg.data.rerender import MODEL_ATTR, RERENDER_ATTR
from tmg.data.union import BASE_DEMO_ATTR, PART_ATTR, PART_DEMO_ATTR, UNION_ATTR

Checks = dict[str, dict]
POOL_DONE = "DONE.json"
TRACES = {                                   # --trace: the demo attributes that say where a demonstration came from
    "union": (BASE_DEMO_ATTR, PART_ATTR, PART_DEMO_ATTR),
    "pool": ("chunk", "attempt"),
}
SHOWN = 5                                    # examples listed per failed check


def text(value) -> str:
    """An hdf5 string attribute as str."""
    return value.decode() if isinstance(value, bytes) else str(value)


def demo_keys(f: h5py.File) -> list[str]:
    return indexed_keys(k for k in f["data"] if k.startswith("demo_"))


def cameras_of(f: h5py.File) -> list[str]:
    return [str(c) for c in json.loads(text(f["data"].attrs.get("cameras", "[]")))]


# checks of one file ---------------------------------------------------------------------------------------------------
def check_count(f: h5py.File, demos: int) -> dict:
    n = len(demo_keys(f))
    return {"value": n, "expected": int(demos), "ok": n == int(demos)}


def check_model_file(f: h5py.File) -> dict:
    keys = demo_keys(f)
    missing = [k for k in keys if not text(f["data"][k].attrs.get(MODEL_ATTR, ""))]
    return {"value": len(keys) - len(missing), "missing": missing[:SHOWN], "ok": bool(keys) and not missing}


def check_states(f: h5py.File) -> dict:
    keys = demo_keys(f)
    missing = [k for k in keys if "states" not in f["data"][k]]
    return {"value": len(keys) - len(missing), "missing": missing[:SHOWN], "ok": bool(keys) and not missing}


def check_images(f: h5py.File, resolution: int) -> dict:
    """Every camera of every demo: uint8 frames of ``resolution`` x ``resolution`` x 3, one per action."""
    cams, bad = cameras_of(f), []
    for k in demo_keys(f):
        demo = f["data"][k]
        for cam in cams:
            key = camera_obs_key(demo["obs"], cam)
            if key not in demo["obs"]:
                bad.append(f"{k}/{cam}: no frames")
                continue
            frames = demo["obs"][key]
            if tuple(frames.shape[1:]) != (int(resolution), int(resolution), 3) or frames.dtype != np.uint8 \
                    or frames.shape[0] != len(demo["actions"]):
                bad.append(f"{k}/{cam}: {frames.shape} {frames.dtype}, {len(demo['actions'])} actions")
    return {"cameras": cams, "resolution": int(resolution), "bad": bad[:SHOWN], "count": len(bad), "ok": bool(cams) and not bad}


def check_trace(f: h5py.File, trace: str, union: Path | None = None) -> dict:
    """Every demo carries the attributes of ``TRACES[trace]``, no origin occurs twice, and with ``union`` (``--trace
    union``) each demo's candidate exists in that union file with the same ``part`` and ``part_demo`` and the file's
    parts record is the one the dataset carries."""
    attrs = TRACES[trace]
    keys, missing, origins = demo_keys(f), [], {}
    for k in keys:
        values = tuple(text(f["data"][k].attrs[a]) if a in f["data"][k].attrs else "" for a in attrs)
        if not all(values):
            missing.append(k)
        else:
            origins.setdefault(values, []).append(k)
    repeated = [f"{'/'.join(v)}: {ks}" for v, ks in origins.items() if len(ks) > 1]
    out = {"attributes": list(attrs), "traced": len(keys) - len(missing), "missing": missing[:SHOWN], "repeated": repeated[:SHOWN],
           "ok": bool(keys) and not missing and not repeated}
    if union is not None:
        if trace != "union":
            return {**out, "union": str(union), "ok": False, "problem": "--union needs --trace union"}
        wrong = []
        with h5py.File(union, "r") as u:
            for values, ks in origins.items():
                candidate = u["data"].get(values[0])
                there = None if candidate is None else tuple(text(candidate.attrs.get(a, "")) for a in attrs[1:])
                if there != values[1:]:
                    wrong.append(f"{ks[0]}: {values} is {there} in the union")
            same_record = UNION_ATTR in f["data"].attrs and text(f["data"].attrs[UNION_ATTR]) == text(u["data"].attrs.get(UNION_ATTR, ""))
            candidates = len(demo_keys(u))
        out.update(union=str(union), candidates=candidates, not_in_union=wrong[:SHOWN], same_parts_record=same_record,
                   ok=out["ok"] and not wrong and same_record)
    return out


# a re-rendered file against its source --------------------------------------------------------------------------------
def same(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return bool(np.array_equal(a, b, equal_nan=True)) if a.dtype.kind == "f" else bool(np.array_equal(a, b))


def attrs_diff(a, b, skip=()) -> list[str]:
    keys = (set(a.attrs) | set(b.attrs)) - set(skip)
    return sorted(k for k in keys if k not in a.attrs or k not in b.attrs or not same(a.attrs[k], b.attrs[k]))


def check_equal_except_images(s: h5py.File, o: h5py.File, resolution: int) -> dict:
    """``o`` holds the demos, groups, datasets and attributes of ``s`` with equal values, except the camera images
    (``resolution`` x ``resolution``, one frame per source frame), ``data.attrs["env_args"]`` and the rerender record."""
    problems = []
    images = {f"obs/{camera_obs_key(s['data'][k]['obs'], c)}" for k in demo_keys(s)[:1] for c in cameras_of(s)}
    ks, ko = demo_keys(s), demo_keys(o)
    if ks != ko:
        problems.append(f"demos differ: {len(ks)} in the source, {len(ko)} in the output")
    for k in ks if ks == ko else []:
        gs, go = s["data"][k], o["data"][k]
        names_s, names_o = [], []
        gs.visit(names_s.append)
        go.visit(names_o.append)
        if sorted(names_s) != sorted(names_o):
            problems.append(f"{k}: members differ")
            continue
        if attrs_diff(gs, go):
            problems.append(f"{k}: attrs {attrs_diff(gs, go)}")
        for name in names_s:
            a, b = gs[name], go[name]
            if isinstance(a, h5py.Group):
                if attrs_diff(a, b):
                    problems.append(f"{k}/{name}: attrs {attrs_diff(a, b)}")
            elif name in images:
                if tuple(b.shape) != (a.shape[0], int(resolution), int(resolution), 3) or b.dtype != np.uint8:
                    problems.append(f"{k}/{name}: shape {b.shape} {b.dtype}")
            elif not same(a[()], b[()]):
                problems.append(f"{k}/{name}: values differ")
    skip = ("env_args", RERENDER_ATTR)
    if attrs_diff(s["data"], o["data"], skip=skip):
        problems.append(f"data attrs {attrs_diff(s['data'], o['data'], skip=skip)}")
    others_s, others_o = sorted(set(s.keys()) - {"data"}), sorted(set(o.keys()) - {"data"})
    if others_s != others_o:
        problems.append(f"top groups {others_s} vs {others_o}")
    for g in others_s if others_s == others_o else []:
        for name in s[g]:
            if name not in o[g] or not same(s[g][name][()], o[g][name][()]):
                problems.append(f"{g}/{name} differs")
    return {"problems": problems[:20], "count": len(problems), "ok": not problems}


def rerender_checks(source: Path, output: Path, *, resolution: int, demos: int, renderer: str) -> Checks:
    """The checks of the ``rerender`` mode (module docstring)."""
    checks: Checks = {}
    with h5py.File(source, "r") as s, h5py.File(output, "r") as o:
        checks["equal_except_images"] = check_equal_except_images(s, o, resolution)
        record = json.loads(text(o["data"].attrs.get(RERENDER_ATTR, "{}")))
        env = json.loads(text(o["data"].attrs.get("env_args", "{}")))
    source_md5 = file_md5(source)
    recorded = (record.get("source") or {}).get("md5")
    v = record.get("verification") or {}
    size = [int(resolution), int(resolution)]
    checks["record_source_md5"] = {"record": recorded, "source": source_md5, "ok": recorded == source_md5}
    checks["record_size_renderer"] = {"image_size": record.get("image_size"), "renderer": record.get("renderer"),
                                      "ok": list(record.get("image_size") or []) == size and record.get("renderer") == renderer}
    checks["verified_every_demo"] = {"demos": v.get("demos"), "without_model_file": v.get("demos_without_model_file"),
                                     "by_camera": v.get("by_camera"),
                                     "ok": v.get("demos") == int(demos) and v.get("demos_without_model_file") == 0}
    checks["no_scene_model_estimate"] = {"ok": bool(record) and "scene_model" not in record}
    kw = env.get("env_kwargs") or {}
    checks["env_args_camera_size"] = {"heights": kw.get("camera_heights"), "widths": kw.get("camera_widths"),
                                      "ok": kw.get("camera_heights") == int(resolution) and kw.get("camera_widths") == int(resolution)}
    return checks


# modes ----------------------------------------------------------------------------------------------------------------
def pool_mode(args) -> Checks:
    with h5py.File(args.file, "r") as f:
        checks = {"demos": check_count(f, args.demos), "model_file": check_model_file(f), "states": check_states(f),
                  "images": check_images(f, args.resolution)}
    cfg = load_plain(Path(args.pool) / RESOLVED_CONFIG)
    render = (cfg.get("cluster") or {}).get("render")
    checks["renderer"] = {"value": render, "expected": args.renderer, "ok": render == args.renderer}
    done = read_json(Path(args.pool) / POOL_DONE)
    plan = done.get("plan") or []
    selection, method = (cfg.get("selection") or {}).get("name"), (cfg.get("method") or {}).get("name")
    checks["pool"] = {"attempts": done.get("attempts"), "successes": done.get("successes"),
                      "chunk_seeds": [plan[0]["seed"], plan[-1]["seed"]] if plan else None, "selection": selection, "method": method,
                      "ok": selection == args.selection and method == args.method and bool(plan)
                            and plan[0]["seed"] == args.first_chunk_seed}
    return checks


def rerender_mode(args) -> Checks:
    with h5py.File(args.file, "r") as f:
        checks = {"demos": check_count(f, args.demos), "model_file": check_model_file(f), "images": check_images(f, args.resolution)}
    return {**checks, **rerender_checks(args.source, args.file, resolution=args.resolution, demos=args.demos, renderer=args.renderer)}


def curated_mode(args) -> Checks:
    with h5py.File(args.file, "r") as f:
        checks = {"demos": check_count(f, args.demos), "trace": check_trace(f, args.trace, args.union),
                  "model_file": check_model_file(f), "images": check_images(f, args.resolution)}
    if args.source is not None:
        if not args.renderer:
            raise SystemExit("--source needs --renderer (the renderer the rerender record must name)")
        checks.update(rerender_checks(args.source, args.file, resolution=args.resolution, demos=args.demos, renderer=args.renderer))
    return checks


@dataclass(frozen=True)
class Mode:
    """One mode: its help line, its own arguments (besides ``--file``, ``--resolution``, ``--demos``, ``--out``) and the
    function that returns its checks."""

    help: str
    arguments: Callable[[argparse.ArgumentParser], None]
    run: Callable[[argparse.Namespace], Checks]


def _pool_arguments(p) -> None:
    p.add_argument("--pool", required=True, type=Path, help="the pool folder the dataset was made from")
    p.add_argument("--renderer", required=True, help="the renderer the pool must have used (cluster.render)")
    p.add_argument("--selection", required=True, help="selection name of the pool")
    p.add_argument("--method", required=True, help="method name of the pool")
    p.add_argument("--first-chunk-seed", required=True, type=int, help="seed of the pool's first chunk")


def _rerender_arguments(p) -> None:
    p.add_argument("--source", required=True, type=Path, help="the file the images were rendered from")
    p.add_argument("--renderer", required=True, help="the renderer the rerender record must name")


def _curated_arguments(p) -> None:
    p.add_argument("--trace", required=True, choices=sorted(TRACES), help="where the demos come from: the union's candidates, or a pool")
    p.add_argument("--union", type=Path, default=None, help="the union file of the candidates (with --trace union)")
    p.add_argument("--source", type=Path, default=None, help="for a re-rendered file: the 84x84 file it was rendered from")
    p.add_argument("--renderer", default=None, help="with --source: the renderer the rerender record must name")


MODES: dict[str, Mode] = {
    "pool": Mode("a dataset made from a pool", _pool_arguments, pool_mode),
    "rerender": Mode("a re-rendered file against its source", _rerender_arguments, rerender_mode),
    "curated": Mode("a baseline dataset: count, origin of every demo, scene XML, images", _curated_arguments, curated_mode),
}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m tmg.data.dataset_check", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = p.add_subparsers(dest="mode", required=True)
    for name, mode in MODES.items():
        sub = modes.add_parser(name, help=mode.help)
        sub.add_argument("--file", required=True, type=Path, help="the dataset file to check")
        sub.add_argument("--resolution", required=True, type=int, help="camera frame size the file must have")
        sub.add_argument("--demos", required=True, type=int, help="demonstrations the file must hold")
        sub.add_argument("--out", required=True, type=Path, help="json report")
        mode.arguments(sub)
    return p


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    checks = MODES[args.mode].run(args)
    ok = all(c["ok"] for c in checks.values())
    report = {"mode": args.mode, "file": str(args.file), "ok": ok, "checks": checks, "md5": file_md5(args.file),
              "bytes": Path(args.file).stat().st_size}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, default=str))
    print(f"[dataset_check] {args.mode} {'OK' if ok else 'FAILED'}: "
          + ", ".join(f"{k}={'ok' if c['ok'] else 'FAIL'}" for k, c in checks.items()), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
