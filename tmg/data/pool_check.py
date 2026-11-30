"""``tmg check_pool``: can the dataset step read a pool's camera frames, checked before a larger pool is run.

A pilot pool (``generation=test/pilot50``) is generated first; this command reads its finished chunks and reports what
``tmg dataset`` would find. The frames are read through the dataset writer's own loader
(``tmg.data.dataset.stored_camera_frames``) with the generator's ``demo_layout()``, so the check looks where the dataset
step looks: in the generator's demonstration file (MimicGen, CP-Gen, SoftMimicGen) or in ``records/images_%06d.npz``
(the AutoData stack of DexMimicGen, whose ``generated.hdf5`` holds no camera frames). Nothing here names a generator.

The report (printed as JSON, written to ``output``) holds, besides the counts::

    checks.<name>: {"ok": bool, "problems": [...]}      ``ok`` of the report is true when every check is
    pool_finished              the pool has ``DONE.json`` and no unfinished chunk folder
    has_successes              at least one successful attempt (there is nothing to read frames from otherwise)
    chunk_records              no chunk error: the attempt records are complete and readable (``validate_records``) and the
                               chunk result carries no sanity error (``sanity_verdict.errors``, written by the adapters
                               that judge their records per chunk; absent otherwise)
    record_version             every attempt line has ``require_record_version`` (not checked when that is null; a line
                               without ``record_version`` counts as version 1)
    demos_match_records        the demonstration files list the successes of the records, with the same step counts
    frames_for_every_success   layouts with the frames in the records: every success has its ``images_%06d.npz``
    cameras_present            sampled demos: every camera of the observation is stored, one frame per recorded step
    frame_format               sampled demos: frames are ``(T, H, W, 3)`` uint8
    frame_size                 sampled demos: frames have ``observation.image_size``, or are larger in both directions (the
                               dataset step then resizes them, ``resized_by_dataset``); smaller frames would be upsampled
    frames_not_blank           sampled demos: no camera whose frames are one constant value
    reference_cameras          with ``reference_config``: the camera settings (``reference_keys``) equal the reference's

The sampled demos are ``sample`` successes drawn uniformly over the pool (``seed``; null reads every success).
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
from omegaconf import OmegaConf

from tmg.config import resolved
from tmg.core.chunks import CHUNK_DONE, CHUNKS_DIR, POOL_DONE, chunk_is_done, read_json, write_json
from tmg.core.records import RECORDS_DIR, read_attempts, validate_records
from tmg.data.dataset import (
    Candidate,
    DatasetError,
    DemoLayout,
    candidate_records_dir,
    candidates,
    needs_resize,
    recorded_frames_file,
    select,
    stored_camera_frames,
)

UNVERSIONED_RECORD = 1              # version of an attempt line that carries no ``record_version``
SANITY_VERDICT = "sanity_verdict"   # key of a chunk result (``CHUNK_DONE.json``) with the adapter's record verdict
LISTED_PROBLEMS = 20                # problems listed per check; the rest are counted

CHECKS = ("pool_finished", "has_successes", "chunk_records", "record_version", "demos_match_records",
          "frames_for_every_success", "cameras_present", "frame_format", "frame_size", "frames_not_blank")
REFERENCE_CHECK = "reference_cameras"


def chunk_report(chunk: Path) -> dict:
    """One finished chunk: attempts, successes, the record versions of its attempt lines and its errors (incomplete or
    unreadable records, sanity errors of the chunk result)."""
    done = read_json(chunk / CHUNK_DONE)
    records = chunk / RECORDS_DIR
    lines = read_attempts(records)
    errors = [str(e) for e in (done.get(SANITY_VERDICT) or {}).get("errors") or []]
    validation = validate_records(records, int(done.get("attempts", len(lines))))
    if not validation["ok"]:
        errors.append(str(validation["error"]))
    versions = Counter(int(line.get("record_version", UNVERSIONED_RECORD)) for line in lines)
    return {"chunk": chunk.name, "attempts": len(lines), "successes": sum(1 for line in lines if line.get("success")),
            "record_versions": {str(v): n for v, n in sorted(versions.items())}, "errors": errors}


def frame_stats(frames: np.ndarray) -> dict:
    """Shape, dtype, mean and standard deviation of one camera's stored frames."""
    return {"shape": [int(v) for v in frames.shape], "dtype": str(frames.dtype),
            "mean": float(frames.mean()) if frames.size else 0.0, "std": float(frames.std()) if frames.size else 0.0}


def frame_problems(frames: np.ndarray, image_size) -> dict[str, str]:
    """What is wrong with one camera's stored frames, as ``{check name: problem}`` (empty when nothing is).

    The size rule follows the dataset step, which resizes any stored size to ``image_size``: equal is right, larger in
    both directions is resized down as intended (Arena's 512x512 head camera), anything else would be upsampled.
    """
    out = {}
    if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[-1] != 3:
        out["frame_format"] = f"frames are {frames.dtype} {tuple(frames.shape)}, expected uint8 (T, H, W, 3)"
        return out
    if needs_resize(frames, image_size):
        want = tuple(int(v) for v in image_size)
        if frames.shape[1] < want[0] or frames.shape[2] < want[1]:
            out["frame_size"] = f"frames are {frames.shape[1]}x{frames.shape[2]}, smaller than image_size {want[0]}x{want[1]}"
    if frames.size and frames.min() == frames.max():
        out["frames_not_blank"] = f"every pixel of every frame is {int(frames.min())}"
    return out


def read_sample(pool: Path, sample: list[Candidate], cameras: list[str], image_size, layout: DemoLayout) -> tuple[list[dict], dict]:
    """Read the stored frames of the sampled demos through the dataset's loader.

    Returns:
        ``(demos, problems)``: per demo ``{chunk, demo_key, attempt, n_steps, cameras: {camera: frame_stats + key +
        resized_by_dataset}}`` and ``{check name: [problem, ...]}`` of the frame checks.
    """
    demos, problems = [], {}
    for c in sample:
        where = f"{c['chunk']}/{c['demo_key']}"
        entry = {k: c[k] for k in ("chunk", "demo_key", "attempt", "n_steps")}
        entry["cameras"] = {}
        with h5py.File(c["demo_file"], "r") as f:
            try:
                for cam, key, frames in stored_camera_frames(c, f["data"][c["demo_key"]], cameras, layout,
                                                             candidate_records_dir(pool, c)):
                    entry["cameras"][cam] = {"key": key, **frame_stats(frames),
                                             "resized_by_dataset": needs_resize(frames, image_size)}
                    for check, problem in frame_problems(frames, image_size).items():
                        problems.setdefault(check, []).append(f"{where} {cam}: {problem}")
            except DatasetError as error:        # a missing camera, a missing frames file, a wrong frame count
                problems.setdefault("cameras_present", []).append(str(error))
        demos.append(entry)
    return demos, problems


def inspect_pool(pool: Path, *, layout: DemoLayout, observation: dict, sample: int | None = 5, seed: int = 0,
                 require_record_version: int | None = None) -> dict:
    """The report of ``tmg check_pool`` for one pool folder (module docstring), without the reference comparison.

    Args:
        pool: the pool folder (``<pool>/chunks/seed*``).
        layout: the generator's ``demo_layout()``: where its chunks keep demonstrations and frames.
        observation: the observation config (``cameras``, ``image_size``) the dataset step would be run with.
        sample: successful demos whose frames are read (uniform over the pool); None reads every success.
        seed: seed of that draw.
        require_record_version: version every attempt line must have, or None for no requirement.
    """
    pool = Path(pool)
    cameras = [str(c) for c in (observation.get("cameras") or [])]
    image_size = [int(v) for v in observation["image_size"]] if observation.get("image_size") else None
    problems: dict[str, list[str]] = {name: [] for name in CHECKS}
    folders = sorted((pool / CHUNKS_DIR).glob("seed*"))
    unfinished = [p.name for p in folders if not chunk_is_done(p)]
    chunks = [chunk_report(p) for p in folders if chunk_is_done(p)]
    if not (pool / POOL_DONE).exists():
        problems["pool_finished"].append(f"no {POOL_DONE}")
    if unfinished:
        problems["pool_finished"].append(f"unfinished chunks: {unfinished}")
    for chunk in chunks:
        problems["chunk_records"] += [f"{chunk['chunk']}: {error}" for error in chunk["errors"]]
    versions: Counter = Counter()
    for chunk in chunks:
        versions.update(chunk["record_versions"])
    if require_record_version is not None:
        problems["record_version"] += [f"{n} attempt records have version {v}, required {int(require_record_version)}"
                                       for v, n in sorted(versions.items()) if v != str(int(require_record_version))]
    try:
        cands = candidates(pool, layout)
    except DatasetError as error:
        cands = []
        problems["demos_match_records"].append(str(error))
    successes = sum(chunk["successes"] for chunk in chunks)
    if not successes:
        problems["has_successes"].append("no successful attempt in the finished chunks")
    if cameras:
        for c in cands:
            frames_file = recorded_frames_file(c, layout, candidate_records_dir(pool, c))
            if frames_file is not None and not frames_file.exists():
                problems["frames_for_every_success"].append(f"{c['chunk']} attempt {c['attempt']}: no {frames_file.name}")
    drawn = cands if sample is None or int(sample) >= len(cands) else select(cands, int(sample), seed)
    demos, frame_checks = read_sample(pool, drawn, cameras, image_size, layout)
    for name, found in frame_checks.items():
        problems[name] += found
    report = {
        "pool": str(pool), "pool_done": (pool / POOL_DONE).exists(),
        "chunks": {"finished": len(chunks), "unfinished": unfinished},
        "attempts": sum(chunk["attempts"] for chunk in chunks), "successes": successes,
        "chunk_errors": problems["chunk_records"], "record_versions": dict(sorted(versions.items())),
        "cameras": cameras, "image_size": image_size,
        "frames_in": "records" if layout.images_from_records else "demonstration file",
        "sampled": demos,
        "checks": {name: check_entry(found) for name, found in problems.items()},
    }
    report["ok"] = all(check["ok"] for check in report["checks"].values())
    return report


def check_entry(problems: list[str]) -> dict:
    """``{"ok", "problems"}`` of one check; at most ``LISTED_PROBLEMS`` problems are listed, the rest counted."""
    listed = list(problems[:LISTED_PROBLEMS])
    if len(problems) > LISTED_PROBLEMS:
        listed.append(f"... and {len(problems) - LISTED_PROBLEMS} more")
    return {"ok": not problems, "problems": listed}


def config_value(plain: dict, dotted: str):
    """``plain["a"]["b"]`` for ``"a.b"``; None when a key on the way is absent."""
    value = plain
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def compare_reference(plain: dict, reference: Path, keys: list[str]) -> dict:
    """Compare the camera settings ``keys`` (dotted config paths) of this command's config with those of a reference
    ``resolved_config.yaml`` (of a pool or of a dataset made from one, for example the published one a new pool must match).

    Returns:
        ``{"path", "keys", "differences": {key: {"pool": value, "reference": value}}}``.

    Raises:
        DatasetError: the reference file does not exist.
    """
    reference = Path(reference).expanduser()
    if not reference.is_file():
        raise DatasetError(f"reference config {reference} does not exist")
    other = OmegaConf.to_container(OmegaConf.load(reference), resolve=True)
    differences = {key: {"pool": config_value(plain, key), "reference": config_value(other, key)} for key in keys
                   if config_value(plain, key) != config_value(other, key)}
    return {"path": str(reference), "keys": list(keys), "differences": differences}


def check_pool(cfg) -> dict:
    """Run ``tmg check_pool`` (see the module docstring): print the report as JSON and write it to ``output``.

    Args:
        cfg: composed ``check_pool`` config (``pool``, ``output``, ``sample``, ``seed``, ``require_record_version``,
            ``reference_config``, ``reference_keys``).

    Returns:
        The report; its ``ok`` decides the exit code of the command.

    Raises:
        DatasetError: the pool folder or the reference config does not exist.
    """
    plain = resolved(cfg)
    pool = Path(str(plain["pool"])).expanduser()
    if not pool.is_dir():
        raise DatasetError(f"pool {pool} does not exist")
    from tmg.generation.generators import make_generator

    layout = DemoLayout.from_mapping(make_generator(plain).demo_layout())
    report = inspect_pool(pool, layout=layout, observation=plain["observation"], sample=plain.get("sample"),
                          seed=int(plain["seed"]), require_record_version=plain.get("require_record_version"))
    report.update(generator=plain["generator"]["name"], task=plain["task"]["name"], observation=plain["observation"]["name"],
                  reference=None)
    if plain.get("reference_config"):
        report["reference"] = compare_reference(plain, plain["reference_config"], list(plain["reference_keys"]))
        report["checks"][REFERENCE_CHECK] = check_entry([f"{key}: {d['pool']!r} here, {d['reference']!r} in the reference"
                                                         for key, d in report["reference"]["differences"].items()])
        report["ok"] = report["ok"] and report["checks"][REFERENCE_CHECK]["ok"]
    if plain.get("output"):
        write_json(Path(str(plain["output"])).expanduser(), report)
    print(json.dumps(report, indent=2, sort_keys=True, default=str), flush=True)
    return report
