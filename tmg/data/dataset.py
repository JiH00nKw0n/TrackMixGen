"""``tmg dataset``: one training dataset (common hdf5) from the successful attempts of a generation pool.

Input is a finished pool of (generator, task, scene, method, generation) and an ``observation`` choice: ``image``
stores the cameras and the robot state, ``low_dim`` stores the robot state and the task's object state keys and
no images (it can be built from a pool generated without cameras). Every chunk holds the generator's
own demonstration file with the successful attempts in order (MimicGen: ``<experiment>/demo.hdf5``; Isaac Lab
generators: ``generated.hdf5``) and our attempt records (``records/attempts.jsonl`` and ``attempt_%06d.npz``, all
attempts). Where each generator keeps images, actions and states, and whether the pre-noise labels come from
the records (Isaac Lab, whose recorder only stores executed actions), is the adapter's ``demo_layout()``
(``DemoLayout``). The k-th demonstration of a chunk is the k-th successful attempt of that chunk; the writer
checks that their step counts agree, so a mismatch is an error rather than a silently shifted label.

Output layout (``<output>``, robomimic-compatible plus our extras)::

    data.attrs: env_args (json of the generator's env meta), total, task, generator, scene, method, observation,
                cameras (json list), robot_state_keys (json list), object_state_keys (json list),
                label (which action the policy learns)
    data/demo_<j>/
        obs/<camera>_image      (T, H, W, 3) uint8      cameras of the observation config, as rendered during generation
        obs/<key>               (T, d) float32          every robot state and object state key of the observation config
        obs/robot_state         (T, D) float32          the robot state keys concatenated in config order
        obs/object_state        (T, E) float32          the object state keys concatenated (absent for ``image``)
        actions                 (T, A) float32          the pool's action label (method.labels decides pre-noise or executed)
        actions_executed        (T, A) float32          what the generator executed (noisy, clipped)
        actions_pre_noise       (T, A) float32          clipped pre-noise arm action + gripper
        states                  (T, S) float64          simulator states (for replay and for the first-state reset)
        subtask_of_step         (T,)   int16            subtask index of each step (from the segment table)
        src_demo_inds           (K,)   int64            source demonstration chosen for each subtask
        attrs: chunk, attempt, num_samples, pool, and the demo attributes the generator's layout declares for replay
               (``DemoLayout.replay_attrs``; MimicGen and CP-Gen: model_file, the scene XML)
        initial_state/...       nested groups            Isaac Lab generators only (``DemoLayout.replay_groups``): the
        states/...              (T, ...) per leaf        recorder's scene state at reset and per step (articulation,
                                                         rigid_object, deformable_object or deformable / <asset> / <field>),
                                                         copied unchanged (keys, dtypes, gzip filters) for replay; every
                                                         leaf of a per-step group (``DemoLayout.per_step_groups``: states)
                                                         must have T entries
    mask/train                  (N,)   bytes            every demo key (one split; validation is by rollout)

Selection is uniform without replacement among all successes of the pool (``seed``), or of every pool that
``select_from`` names (generation names of pools next to this one, the pool's own among them: a pool stopped early and the
fill pool that generated its missing successes); every chosen demo then records the pool it came from (``attrs.pool``,
the sidecar's ``chosen``). The source pools must have been generated under the same settings apart from their chunk plan
(``source_settings_differences``), and no two of their demonstrations, refill pools included, may start from the same
state with the same first actions (``tmg.data.duplicates``). With a ``curation`` a curator instead scores
``curation.candidates`` uniformly drawn successes of those pools and the dataset keeps ``size`` of them by score
(``tmg.data.curation``; the sidecar's ``curation_record`` block lists every candidate's score). The generator may then
replace the files the chosen demos are read from (``prepare_selection``: CP-Gen's noisy-state replay renders new
images and states; actions and records stay those of the chunk). The sidecar
``<stem>.DATASET.json`` lists the chosen (chunk, demo, attempt) triples and the pool's ``DONE.json`` summary;
``<stem>.resolved_config.yaml`` and the folder's ``provenance.json`` record the configuration.

Two kinds of ``generation`` have no pool of their own: ``generation.hub`` downloads a published dataset file
(``fetch_hub_dataset``), and ``generation.union`` joins existing dataset files into one candidate set and curates it
(``build_union_dataset``, ``tmg.data.union``).
"""
from __future__ import annotations

import json
import shutil
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import TypedDict

import h5py
import numpy as np

from tmg.config import dump_yaml, load_plain, resolved
from tmg.core.chunks import CHUNKS_DIR, PLAN_KEYS, POOL_DONE, chunk_is_done, read_json, write_json
from tmg.core.layout import DATASET_SIDECAR, RESOLVED_CONFIG, dataset_name, dataset_names, indexed_keys, part_file, sidecar
from tmg.core.provenance import write_provenance
from tmg.core.records import (
    IMAGES_FORMAT,
    LABELS_FORMAT,
    NPZ_FORMAT,
    RECORDS_DIR,
    read_attempts,
    record_file,
    sized_images_format,
)
from tmg.core.rollouts import task_state_keys
from tmg.data.curation import CurationError, DemoTable, build_curator, check_same_settings, enabled, keep
from tmg.data.images import camera_obs_key, resize_frames
from tmg.data.union import (
    UnionError,
    by_part,
    check_parts,
    parts_of,
    read_candidates,
    total_size,
    union_block,
    write_subset,
    write_union,
)

SIDECAR = DATASET_SIDECAR
# names of a published dataset record that must equal the command's (``fetch_hub_dataset``)
RECORD_NAMES = ("task", "generator", "scene", "selection", "method", "observation")
REPLACEMENTS = "REPLACEMENTS.json"      # sidecar of a dataset built with exclude_first_frame_jump (``replace_first_frame_jumps``)


@dataclass(frozen=True)
class DemoLayout:
    """Where a generator's chunk output keeps what the dataset needs (``adapter.demo_layout()``)."""

    demo_glob: str                    # glob under the chunk folder of the demonstration hdf5
    image_key: str                    # obs key pattern of a camera, with ``{cam}`` (MimicGen: "{cam}_image")
    actions_key: str = "actions"      # dataset of the generator's action labels
    states_key: str | None = "states" # simulator states, or None when the generator keeps none in that layout
    labels_from_records: bool = False # pre-noise labels in ``records/labels_%06d.npz`` instead of the attempt npz
    images_from_records: bool = False # camera frames in ``records/images_%06d.npz`` (AutoData keeps no camera group)
    # further image sizes ``(height, width)`` whose frames the records hold as recorded during generation
    # (``records/images_<h>x<w>_%06d.npz``; ``generator.extra_image_sizes()``, set by ``build_dataset``)
    sized_images: tuple[tuple[int, int], ...] = ()
    success_only_file: bool = True    # the file lists successes in attempt order
    # nested state groups of the demo copied whole into the dataset demo for replay (Isaac Lab: initial_state, states);
    # () for generators whose states are one flat dataset (``states_key``: MimicGen, CP-Gen)
    replay_groups: tuple[str, ...] = ()
    # the replay groups that hold one entry per step: every leaf dataset must have as many entries as the demo has steps
    per_step_groups: tuple[str, ...] = ()
    # attributes of the generator's demo that a replay needs, copied to the dataset demo (MimicGen and CP-Gen: model_file,
    # the scene XML with the fixtures placed at reset); a demo without one is reported once per dataset
    replay_attrs: tuple[str, ...] = ()

    def __post_init__(self):
        for name in ("replay_groups", "per_step_groups", "replay_attrs"):
            object.__setattr__(self, name, tuple(str(g) for g in getattr(self, name)))
        object.__setattr__(self, "sized_images", tuple(tuple(int(v) for v in size) for size in self.sized_images))
        if self.states_key and "states" in self.replay_groups:
            raise ValueError("demo_layout(): a flat states_key and a replay group 'states' would write the same name")
        if set(self.per_step_groups) - set(self.replay_groups):
            raise ValueError(f"demo_layout(): per_step_groups {self.per_step_groups} must be among replay_groups {self.replay_groups}")

    def step_record_formats(self) -> tuple[str, ...]:
        """The per-attempt record files besides the attempt npz that the dataset reads, every array of which holds one
        entry per step: the labels (``labels_from_records``), the camera frames (``images_from_records``) and the frames
        of every further image size (``sized_images``)."""
        formats = [LABELS_FORMAT] if self.labels_from_records else []
        formats += [IMAGES_FORMAT] if self.images_from_records else []
        return tuple(formats + [sized_images_format(size) for size in self.sized_images])

    @classmethod
    def from_mapping(cls, m: dict) -> DemoLayout:
        """From an adapter's ``demo_layout()`` dict. Keys this class does not know are reported on stdout and ignored:
        a misspelt key in an adapter would otherwise silently leave the default in place."""
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(m) - known)
        if unknown:
            print(f"[tmg] WARNING demo_layout() has unknown keys {unknown}; known: {sorted(known)}", flush=True)
        return cls(**{k: m[k] for k in known if k in m})


MIMICGEN_LAYOUT = DemoLayout(demo_glob="*/demo.hdf5", image_key="{cam}_image", replay_attrs=("model_file",))


def generator_layout(generator) -> DemoLayout:
    """The ``DemoLayout`` of a generator adapter's pools: its ``demo_layout()`` with the further image sizes the generation
    recorded (``generator.extra_image_sizes()``: the generation's choice, not the generator's static layout)."""
    return replace(DemoLayout.from_mapping(generator.demo_layout()), sized_images=generator.extra_image_sizes())


class Candidate(TypedDict):
    """One successful attempt of the pool, as ``candidates`` lists it and ``select`` chooses it."""

    chunk: str              # chunk folder name (``seed<seed>``)
    demo_file: str          # the generator's demonstration file holding the demo
    demo_key: str           # ``demo_<k>`` inside that file
    attempt: int            # attempt index in the chunk (names the record files)
    n_steps: int            # steps of the demonstration (checked against the records)
    src_demo_inds: list[int] | None   # source demonstration per subtask, from the attempt record when it has them


class DatasetError(RuntimeError):
    """The pool cannot provide the requested dataset (too few successes, inconsistent records)."""


def chunk_demo_file(chunk: Path, layout: DemoLayout = MIMICGEN_LAYOUT) -> Path | None:
    """The generator's demonstration file of a chunk (the first match of ``layout.demo_glob``, MimicGen's
    ``*/demo.hdf5`` by default), or None when the chunk wrote none (no success)."""
    hits = sorted(chunk.glob(layout.demo_glob))
    return hits[0] if hits else None


def successes_of_chunk(chunk: Path) -> list[dict]:
    """Attempt records of the chunk's successful attempts, in attempt order (= demonstration order)."""
    return [r for r in read_attempts(chunk / RECORDS_DIR) if r.get("success")]


def chunk_candidates(chunk: Path, layout: DemoLayout = MIMICGEN_LAYOUT, invalid: dict | None = None) -> list[Candidate]:
    """Every success of one chunk as ``{chunk, demo_file, demo_key, attempt, n_steps, src_demo_inds}``, the k-th demo of the
    demonstration file paired with the k-th successful attempt record. A successful attempt whose record says ``invalid``
    (an Isaac Lab attempt of a mixing method with a subtask whose scene could not be read, so it was not mixed as the method
    says) keeps its place in the demo order and is left out; its reason is counted in ``invalid``.

    Raises:
        DatasetError: the chunk's demonstration count or step counts disagree with its attempt records.
    """
    out = []
    records = successes_of_chunk(chunk)
    demo_file = chunk_demo_file(chunk, layout)
    if not records:
        return out
    if demo_file is None:
        raise DatasetError(f"{chunk.name}: {len(records)} successful attempts but no demonstration file ({layout.demo_glob})")
    with h5py.File(demo_file, "r") as f:
        keys = indexed_keys(f["data"].keys())
        if len(keys) != len(records):
            raise DatasetError(f"{chunk.name}: {demo_file.name} has {len(keys)} demos, records list {len(records)} successes")
        for key, rec in zip(keys, records):
            if rec.get("invalid"):          # exported by the generator, but not a demonstration of the pool's method
                if invalid is not None:
                    invalid[str(rec["invalid"])] = invalid.get(str(rec["invalid"]), 0) + 1
                continue
            n = int(f["data"][key][layout.actions_key].shape[0])
            if n != int(rec["n_steps"]):
                raise DatasetError(f"{chunk.name}/{key}: {n} steps in {demo_file.name}, {rec['n_steps']} in the records "
                                   f"(attempt {rec['attempt']})")
            out.append({"chunk": chunk.name, "demo_file": str(demo_file), "demo_key": key,
                        "attempt": int(rec["attempt"]), "n_steps": n, "src_demo_inds": rec.get("src_demo_inds")})
    return out


def candidates(pool: Path, layout: DemoLayout = MIMICGEN_LAYOUT) -> list[Candidate]:
    """Every success of the pool's finished chunks (``chunk_candidates``), in chunk and attempt order.

    Raises:
        DatasetError: a chunk's demonstration count or step counts disagree with its attempt records.
    """
    out, invalid = [], {}
    for chunk in sorted(p for p in (Path(pool) / CHUNKS_DIR).glob("seed*") if chunk_is_done(p)):
        out += chunk_candidates(chunk, layout, invalid)
    for reason, count in invalid.items():
        print(f"[tmg] WARNING {count} successful attempts of {pool} are marked invalid ({reason}) and left out of the dataset",
              flush=True)
    return out


def select(cands: list[Candidate], size: int, seed: int) -> list[Candidate]:
    """``size`` candidates drawn uniformly without replacement with ``np.random.default_rng(seed)``."""
    if len(cands) < size:
        raise DatasetError(f"the source pools have {len(cands)} successes, dataset needs {size}")
    rng = np.random.default_rng(int(seed))
    idx = np.sort(rng.choice(len(cands), size=size, replace=False))
    return [cands[i] for i in idx]


def demo_table(cands: list[Candidate], layout: DemoLayout, state_keys: list[str]) -> DemoTable:
    """The candidates as a curator reads them (``tmg.data.curation.DemoTable``): per candidate the observation keys
    ``state_keys`` of the generator's demonstration file concatenated, and its action labels.

    Raises:
        DatasetError: a state key is not in the pool's demonstrations.
    """
    states, actions, widths = [], [], None
    open_files: dict[str, h5py.File] = {}
    try:
        for c in cands:
            src = open_files.get(c["demo_file"])
            if src is None:
                src = open_files[c["demo_file"]] = h5py.File(c["demo_file"], "r")
            demo = src["data"][c["demo_key"]]
            missing = [k for k in state_keys if k not in demo["obs"]]
            if missing:
                raise DatasetError(f"{c['chunk']}/{c['demo_key']}: curation state keys {missing} not in the pool")
            parts = [np.asarray(demo["obs"][k], dtype=np.float32) for k in state_keys]
            parts = [a.reshape(a.shape[0], -1) for a in parts]
            widths = widths or [a.shape[1] for a in parts]
            states.append(np.concatenate(parts, axis=1))
            a = np.asarray(demo[layout.actions_key], dtype=np.float32)
            actions.append(a.reshape(a.shape[0], -1))
    finally:
        for f in open_files.values():
            f.close()
    return DemoTable(states=states, actions=actions, state_keys=list(state_keys), state_widths=widths)


def base_dataset_path(plain: dict) -> str:
    """The uncurated dataset of a curation's candidate set: ``curation.base_dataset`` when given, else the file of
    ``size=<curation.candidates>`` and the same seed next to ``output``. A base policy whose rollouts a curator reads
    (Demo-SCORE) must have been trained on it."""
    curation = plain["curation"]
    if curation.get("base_dataset"):
        return str(curation["base_dataset"])
    return str(Path(plain["output"]).parent / dataset_name(int(curation["candidates"]), int(plain["seed"])))


def score_and_keep(table: DemoTable, plain: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    """Score a candidate set with the command's curator and keep ``size`` of it: ``(kept indices ascending, the score of
    every candidate, the record of the choice)``. The record holds the curator's settings, the keep rule, the candidate
    count, the threshold and what ``keep`` says about the choice; the caller adds the per-candidate ``scores`` list, since
    only it knows where a candidate came from. A ``threshold`` rule that had to fill the dataset from below the curator's
    threshold prints a warning and marks the record ``filled``.
    """
    size, seed = int(plain["size"]), int(plain["seed"])
    curation = dict(plain["curation"])
    curator = build_curator(curation, seed=seed, context={"base_dataset": base_dataset_path(plain)})
    scores = curator.scores(table)
    rule = str((curation.get("keep") or {}).get("rule"))
    kept, info = keep(scores, size, seed, rule)
    if info.get("below_threshold_kept"):
        print(f"[tmg] WARNING curation {curation.get('name')!r}: {info['above_threshold']} of {len(table)} candidates "
              f"score above the curator's threshold, the dataset needs {size}; {info['below_threshold_kept']} kept "
              f"demonstrations are at or below the threshold (rule {rule!r})", flush=True)
    record = {"name": curation.get("name"), **curator.describe(), "keep": rule, "candidates": len(table),
              "threshold": scores.threshold, **info, **scores.about}
    return kept, np.asarray(scores.values, dtype=float), record


def wanted_candidates(plain: dict) -> int:
    """``curation.candidates`` of a command with a curation.

    Raises:
        DatasetError: the value is missing.
    """
    curation = dict(plain["curation"])
    if curation.get("candidates") is None:
        raise DatasetError(f"curation {curation.get('name')!r} needs curation.candidates (the size of the candidate set)")
    return int(curation["candidates"])


def choose(cands: list[Candidate], plain: dict, layout: DemoLayout) -> tuple[list[Candidate], dict | None]:
    """The candidates the dataset keeps and, with a curation, its record for the sidecar.

    ``curation`` off: ``select`` (the uniform draw), record None. Otherwise (``tmg.data.curation``): the candidate set is
    the uniform draw of ``curation.candidates`` successes with the dataset seed, the curator scores it from the task's
    ``curation.state_groups`` keys and the actions, and ``curation.keep.rule`` picks exactly ``size`` of them
    (``score_and_keep``).
    """
    size, seed = int(plain["size"]), int(plain["seed"])
    curation = dict(plain.get("curation") or {})
    if not enabled(curation):
        return select(cands, size, seed), None
    wanted = wanted_candidates(plain)
    if wanted <= size or wanted > len(cands):
        raise DatasetError(f"curation {curation.get('name')!r}: curation.candidates={wanted} must be larger than the dataset "
                           f"size {size} and at most the {len(cands)} successes of the pool")
    considered = select(cands, wanted, seed)
    table = demo_table(considered, layout, task_state_keys(plain["task"], curation.get("state_groups")))
    kept, values, record = score_and_keep(table, plain)
    record["scores"] = [{"chunk": c["chunk"], "attempt": c["attempt"], "score": round(float(v), 6)}
                        for c, v in zip(considered, values)]
    return [considered[int(i)] for i in kept], record


def check_reuse(output: Path, plain: dict) -> None:
    """An existing dataset file is kept only when it was made with the current curation settings
    (``tmg.data.curation.check_same_settings`` against the file's ``resolved_config.yaml`` sidecar; a file without that
    sidecar counts as uncurated) and, for a union generation, from the same parts (``generation.union``)."""
    saved = sidecar(output, RESOLVED_CONFIG)
    made_with = load_plain(saved) if saved.exists() else {}
    try:
        check_same_settings(made_with.get("curation"), plain.get("curation"), f"dataset {output}")
    except CurationError as error:
        raise DatasetError(str(error)) from error
    if union_block(made_with) != union_block(plain):
        raise DatasetError(f"dataset {output} was made with another generation.union block ({union_block(made_with)}); it is "
                           f"not reused. Rebuild it (overwrite=true) or write to another path")


def _subtask_of_step(z) -> np.ndarray:
    """Subtask index per step from the segment arrays of an attempt npz."""
    seg_sub = np.asarray(z["seg_sub"], dtype=np.int64)
    seg_of_step = np.asarray(z["seg_of_step"], dtype=np.int64)
    valid = (seg_of_step >= 0) & (seg_of_step < len(seg_sub))
    out = np.full(len(seg_of_step), -1, dtype=np.int16)
    out[valid] = seg_sub[seg_of_step[valid]]
    return out


def candidate_pool(pool: Path, c: Candidate) -> Path:
    """The pool a candidate came from: the one it names (``pool_candidates``), else ``pool``."""
    return Path(c.get("pool") or pool)


def candidate_records_dir(pool: Path, c: Candidate) -> Path:
    """``<pool>/chunks/<chunk>/records`` of a candidate; a candidate of another pool (``pool_candidates``) names its own."""
    return candidate_pool(pool, c) / CHUNKS_DIR / c["chunk"] / RECORDS_DIR


@dataclass(frozen=True)
class FirstFrameJump:
    """The rule by which a demonstration's first stored frame counts as not showing its own first scene.

    Measure, per camera, on the frames as the pool stores them (uint8): ``d01`` = mean absolute difference of frame 0
    against frame 1 and ``d12`` = of frame 1 against frame 2. The demonstration jumps when for any camera
    ``d01 > threshold`` and ``d01 > ratio * d12``: frame 0 differs from frame 1 by far more than one control step moves
    the picture. (The first observation of a freshly started Isaac Sim process can be such a frame: attempt 0 of a
    chunk process, measured 2026-11-30/12-01.) A demonstration of fewer than three frames is never said to jump.
    """

    threshold: float
    ratio: float

    @classmethod
    def from_mapping(cls, settings: Mapping | None) -> FirstFrameJump | None:
        """From ``exclude_first_frame_jump`` of the dataset command; no rule (None) while its ``threshold`` is null.

        Raises:
            ValueError: a threshold without a ratio.
        """
        if not settings or settings.get("threshold") is None:
            return None
        if settings.get("ratio") is None:
            raise ValueError("exclude_first_frame_jump.threshold is set, so exclude_first_frame_jump.ratio must be too")
        return cls(threshold=float(settings["threshold"]), ratio=float(settings["ratio"]))

    @staticmethod
    def differences(frames: np.ndarray) -> tuple[float, float] | None:
        """``(d01, d12)`` of ``(T, H, W, 3)`` uint8 frames; None with fewer than three frames."""
        if len(frames) < 3:
            return None
        first = np.asarray(frames[:3]).astype(np.int16)
        return float(np.abs(first[0] - first[1]).mean()), float(np.abs(first[1] - first[2]).mean())

    def jumps(self, differences: Mapping[str, tuple[float, float] | None]) -> bool:
        """Whether any camera of ``{camera: (d01, d12)}`` jumps."""
        return any(d is not None and d[0] > self.threshold and d[0] > self.ratio * d[1] for d in differences.values())


def first_frame_differences(pool: Path, c: Candidate, cameras: list[str], layout: DemoLayout) -> dict:
    """``{camera: [d01, d12]}`` of a candidate's stored frames (``FirstFrameJump.differences``; rounded for the manifest)."""
    with h5py.File(c["demo_file"], "r") as f:
        demo = f["data"][c["demo_key"]]
        out = {}
        for cam, _, frames in stored_camera_frames(c, demo, cameras, layout, candidate_records_dir(pool, c)):
            d = FirstFrameJump.differences(frames)
            out[cam] = None if d is None else [round(d[0], 2), round(d[1], 2)]
        return out


def pool_candidates(pools: list[Path], layout: DemoLayout, role: str) -> list[Candidate]:
    """The successes of finished pools, in pool, chunk and attempt order, each naming its pool (``pool``). ``role`` names
    the pools in the error (``source``: the pools a dataset selects from; ``refill``: those that replace demonstrations).

    Raises:
        DatasetError: a pool is not finished.
    """
    out = []
    for pool in pools:
        if not (Path(pool) / POOL_DONE).exists():
            raise DatasetError(f"{role} pool {pool} is not finished (no {POOL_DONE})")
        out += [{**c, "pool": str(pool)} for c in candidates(Path(pool), layout)]
    return out


CONDITION_GROUPS = ("generator", "task", "scene", "selection", "method", "generation")


def _differences(a, b, prefix: str = "") -> list[str]:
    """Dotted keys whose values differ between two nested dicts (a key on one side only counts)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for key in sorted(set(a) | set(b), key=str):
            out += _differences(a.get(key), b.get(key), f"{prefix}.{key}" if prefix else str(key))
        return out
    return [] if a == b else [prefix]


def source_settings_differences(pools: list[Path]) -> list[str]:
    """How the pools' generation settings differ, ``[]`` when they are the same: every condition group of the resolved
    config each pool's runner wrote (``resolved_config.yaml``) is compared with the first pool's, the generation group
    without its chunk plan and run controls (``PLAN_KEYS``). A pool stopped early and the fill pool that adds its missing
    successes differ only there; anything else (another scene, protocol, reset render or rule file) would mix two kinds
    of demonstrations in one dataset.
    """
    from omegaconf import OmegaConf

    def settings(pool: Path) -> dict:
        path = Path(pool) / RESOLVED_CONFIG
        if not path.exists():
            raise DatasetError(f"source pool {pool} has no {RESOLVED_CONFIG}: its settings cannot be compared")
        plain = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
        groups = {g: plain.get(g) for g in CONDITION_GROUPS}
        groups["generation"] = {k: v for k, v in (groups["generation"] or {}).items() if k not in PLAN_KEYS}
        return groups

    first = settings(pools[0])
    return [f"{Path(pool).name}: {key}" for pool in pools[1:] for key in _differences(first, settings(pool))]


def replace_first_frame_jumps(chosen: list[Candidate], refill: list[Candidate], rule: FirstFrameJump, differences) -> tuple[list, dict]:
    """The selection with every demonstration whose first frame jumps replaced by the next refill candidate that does not.

    A replacement takes the place of the demonstration it replaces, so the other demonstrations keep their index.
    ``differences(candidate) -> {camera: (d01, d12)}`` is measured once per candidate.

    Returns:
        ``(selection, manifest)``; the manifest names the rule, every replaced demonstration with its replacement and
        both measurements, and the refill candidates passed over because they jump themselves.

    Raises:
        DatasetError: the refill candidates run out.
    """
    spare = iter(refill)
    out, replaced, passed_over = [], [], []

    def named(c: Candidate, d: dict) -> dict:
        return {**({"pool": c["pool"]} if c.get("pool") else {}), "chunk": c["chunk"], "demo_key": c["demo_key"],
                "attempt": c["attempt"], "n_steps": c["n_steps"], "differences": d}

    for index, c in enumerate(chosen):
        d = differences(c)
        if not rule.jumps(d):
            out.append(c)
            continue
        for r in spare:
            dr = differences(r)
            if not rule.jumps(dr):
                out.append(r)
                replaced.append({"index": index, "excluded": named(c, d), "replacement": named(r, dr)})
                break
            passed_over.append(named(r, dr))
        else:
            raise DatasetError(f"{len(replaced) + 1} or more demonstrations' first frame jumps and the refill pools hold only "
                               f"{len(refill)} successes ({len(passed_over)} of them jump too): generate more refill successes")
    manifest = {"rule": {"threshold": rule.threshold, "ratio": rule.ratio},
                "metric": "mean absolute uint8 difference per camera at the pool's stored size: d01 = frame 0 against 1, "
                          "d12 = frame 1 against 2; a demonstration jumps when d01 > threshold and d01 > ratio * d12 for any camera",
                "checked": len(chosen), "replaced": replaced, "refill_candidates": len(refill), "refill_passed_over": passed_over}
    return out, manifest


def recorded_frames_file(c: Candidate, layout: DemoLayout, records: Path, image_size=None) -> Path | None:
    """The records file that holds the candidate's camera frames: the file of ``image_size`` when the pool recorded that
    size as a further one (``layout.sized_images``, ``records/images_<h>x<w>_%06d.npz``), else ``records/images_%06d.npz``
    when the layout keeps the frames in the records, else None (they are in the generator's demonstration file)."""
    if image_size and tuple(int(v) for v in image_size) in layout.sized_images:
        return record_file(records, sized_images_format(image_size), c["attempt"])
    return record_file(records, IMAGES_FORMAT, c["attempt"]) if layout.images_from_records else None


def stored_camera_frames(c: Candidate, demo, cameras: list[str], layout: DemoLayout, records: Path, image_size=None):
    """Yield ``(camera, obs key, frames)`` per camera, the frames as the pool stores them (no resize).

    Frames come from the records when the layout says so (AutoData: ``records/images_%06d.npz``) or when the pool
    recorded ``image_size`` as a further image size (``recorded_frames_file``), else from the generator's
    demonstration file under ``layout.image_key`` or Arena's ``camera_obs/<cam>``. This is the one place that knows where
    a generator keeps its images: the dataset writer (``_camera_frames``) and the pool check (``tmg.data.pool_check``)
    both read through it.

    Raises:
        DatasetError: a camera is missing or its frame count disagrees with the records.
    """
    frames_npz = None
    frames_path = recorded_frames_file(c, layout, records, image_size) if cameras else None
    if frames_path is not None:
        if not frames_path.exists():
            raise DatasetError(f"{c['chunk']}/{c['demo_key']}: no recorded images {frames_path.name}")
        frames_npz = np.load(frames_path)
    for cam in cameras:
        key = layout.image_key.format(cam=cam)
        if frames_npz is not None:
            if cam not in frames_npz:
                raise DatasetError(f"{c['chunk']}/{c['demo_key']}: camera {cam} not in the recorded images")
            arr = np.asarray(frames_npz[cam])
        else:
            stored = camera_obs_key(demo["obs"], cam, layout.image_key)
            if stored is None:
                raise DatasetError(f"{c['chunk']}/{c['demo_key']}: camera {cam} not in the pool; generate with "
                                   f"generation.protocol.camera_names set (e.g. generation=test/pilot20_images)")
            arr = np.asarray(demo["obs"][stored])
        if len(arr) != c["n_steps"]:
            raise DatasetError(f"{c['chunk']}/{c['demo_key']}: {len(arr)} image frames vs {c['n_steps']} recorded steps")
        yield cam, key, arr


def needs_resize(frames: np.ndarray, image_size) -> bool:
    """True when the dataset step resizes stored ``(T, H, W, 3)`` frames: ``image_size`` is set and differs from theirs."""
    return bool(image_size) and tuple(frames.shape[1:3]) != tuple(int(v) for v in image_size)


def _camera_frames(c: Candidate, demo, cameras: list[str], observation: dict, layout: DemoLayout, records: Path):
    """Yield ``(obs key, (T, H, W, 3) uint8 frames)`` per camera of the observation config: the stored frames
    (``stored_camera_frames``; those recorded at ``observation.image_size`` when the pool has them), resized to
    ``observation.image_size`` when their size differs (Arena's 512x512 head camera -> 128x128).

    Raises:
        DatasetError: a camera is missing or its frame count disagrees with the records.
    """
    for _, key, arr in stored_camera_frames(c, demo, cameras, layout, records, observation.get("image_size")):
        if needs_resize(arr, observation.get("image_size")):
            arr = resize_frames(arr, observation["image_size"])     # e.g. Arena's 512x512 head camera -> 128x128
        yield key, arr


def _state_groups(c: Candidate, demo, obs, state_keys: list[str], object_keys: list[str]) -> None:
    """Write every robot and object state key and their concatenations ``robot_state`` / ``object_state`` (the
    latter only when the observation has object keys) into the demo's ``obs`` group."""
    for group, keys in (("robot_state", state_keys), ("object_state", object_keys)):
        if group == "object_state" and not keys:
            continue
        parts = []
        for key in keys:
            if key not in demo["obs"]:
                raise DatasetError(f"{c['chunk']}/{c['demo_key']}: {group} key {key} not in the pool")
            arr = np.asarray(demo["obs"][key], dtype=np.float32)
            if key not in obs:
                obs.create_dataset(key, data=arr)
            parts.append(arr.reshape(arr.shape[0], -1))
        obs.create_dataset(group, data=np.concatenate(parts, axis=1) if parts else np.zeros((c["n_steps"], 0), np.float32))


def _action_triplet(c: Candidate, demo, z, layout: DemoLayout, label: str | None, records: Path):
    """``(actions, actions_executed, actions_pre_noise)`` of one demo as float32 arrays.

    ``actions`` is the generator's label from the demonstration file, except for layouts whose recorder only stores
    executed actions (Isaac Lab): then ``records/labels_%06d.npz`` holds both forms and the pre-noise one is the
    label when the pool's ``method.labels`` is ``pre_noise``.
    """
    actions = np.asarray(demo[layout.actions_key], dtype=np.float32)
    if layout.labels_from_records:
        lab = np.load(record_file(records, LABELS_FORMAT, c["attempt"]))
        a_exec, a_label = np.asarray(lab["actions_executed"], dtype=np.float32), np.asarray(lab["actions_pre_noise"], dtype=np.float32)
        if label == "pre_noise":
            actions = a_label                 # the Isaac Lab recorder only stores executed actions
    else:
        a_exec, a_label = np.asarray(z["a_exec"], dtype=np.float32), np.asarray(z["a_label"], dtype=np.float32)
    if len(a_exec) != len(actions):
        raise DatasetError(f"{c['chunk']}/{c['demo_key']}: {len(a_exec)} recorded steps vs {len(actions)} actions")
    return actions, a_exec, a_label


def leaf_lengths(group, prefix: str = "") -> dict:
    """``{path: first-axis length}`` of every dataset under an hdf5 group."""
    out = {}
    for key, item in group.items():
        path = f"{prefix}/{key}" if prefix else key
        if isinstance(item, h5py.Dataset):
            out[path] = int(item.shape[0]) if item.ndim else 0
        else:
            out.update(leaf_lengths(item, path))
    return out


def _copy_replay(c: Candidate, demo, g, layout: DemoLayout, missing: dict) -> None:
    """Copy what a replay of the demo needs, as the layout declares it.

    The nested state groups ``layout.replay_groups`` go into the dataset demo ``g`` unchanged: h5py's group copy keeps every
    key, shape, dtype, attribute and the source's gzip filter, so the per-step deformable states (Towel: 5,989 nodes,
    about 12.8 MB per demo already compressed, 2026-11-27) are not recompressed. Every leaf of a per-step group
    (``layout.per_step_groups``) must have one entry per step of the demo (``DatasetError``): a replay indexes it by step.
    The attributes ``layout.replay_attrs`` are copied as they are. A group or attribute the demo lacks is counted in
    ``missing`` (the caller warns once per dataset)."""
    for name in layout.replay_groups:
        if not isinstance(demo.get(name), h5py.Group):
            missing[f"group {name!r}"] = missing.get(f"group {name!r}", 0) + 1
            continue
        if name in layout.per_step_groups:
            wrong = {path: n for path, n in leaf_lengths(demo[name]).items() if n != int(c["n_steps"])}
            if wrong:
                path, n = next(iter(wrong.items()))
                raise DatasetError(f"{c['chunk']}/{c['demo_key']}: replay group {name!r} has {len(wrong)} per-step datasets "
                                   f"whose length is not the demo's {c['n_steps']} steps, e.g. {name}/{path}: {n}")
        demo.file.copy(demo[name], g, name=name)
    for name in layout.replay_attrs:
        if name in demo.attrs:
            g.attrs[name] = demo.attrs[name]
        else:
            missing[f"attribute {name!r}"] = missing.get(f"attribute {name!r}", 0) + 1


def write_dataset(path: Path, chosen: list[Candidate], *, pool: Path, observation: dict, meta: dict,
                  layout: DemoLayout = MIMICGEN_LAYOUT) -> dict:
    """Write the common hdf5 (layout in the module docstring) atomically (``.part`` then rename).

    Args:
        path: destination file.
        chosen: selected candidates (``select``).
        pool: the pool folder (records are read from ``<pool>/chunks/<chunk>/records``; a candidate that names its own
            pool is read from there and records it in ``attrs.pool``).
        observation: the observation config (``cameras``, ``robot_state``, ``object_state``).
        meta: values for ``data.attrs`` besides ``env_args``/``total``.
        layout: where the generator keeps images, actions, states and labels.

    Returns:
        ``{"demos": N, "steps": total steps, "image_shape": [...] or None}``.
    """
    cameras = [str(c) for c in (observation.get("cameras") or [])]
    state_keys = [str(k) for k in (observation.get("robot_state") or [])]
    object_keys = [str(k) for k in (observation.get("object_state") or [])]
    if not cameras and not object_keys:
        raise DatasetError(f"observation {observation.get('name')!r} has neither cameras nor object_state keys: the policy "
                           "would see only the robot state (low_dim needs task.object_state)")
    part = part_file(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    missing_replay: dict[str, int] = {}
    total_steps = 0
    image_shape = None
    env_args = None
    with h5py.File(part, "w") as out:
        data = out.create_group("data")
        open_files: dict[str, h5py.File] = {}
        try:
            for j, c in enumerate(chosen):
                src = open_files.get(c["demo_file"])
                if src is None:
                    src = open_files[c["demo_file"]] = h5py.File(c["demo_file"], "r")
                    if env_args is None:
                        env_args = src["data"].attrs.get("env_args")
                demo = src["data"][c["demo_key"]]
                records = candidate_records_dir(pool, c)
                z = np.load(record_file(records, NPZ_FORMAT, c["attempt"]))
                g = data.create_group(f"demo_{j}")
                obs = g.create_group("obs")
                for key, arr in _camera_frames(c, demo, cameras, observation, layout, records):
                    image_shape = list(arr.shape[1:])
                    obs.create_dataset(key, data=arr.astype(np.uint8), compression="gzip", compression_opts=1,
                                       chunks=(1, *arr.shape[1:]))
                _state_groups(c, demo, obs, state_keys, object_keys)
                actions, a_exec, a_label = _action_triplet(c, demo, z, layout, meta.get("label"), records)
                g.create_dataset("actions", data=actions)
                g.create_dataset("actions_executed", data=a_exec)
                g.create_dataset("actions_pre_noise", data=a_label)
                if layout.states_key and layout.states_key in demo:
                    g.create_dataset("states", data=np.asarray(demo[layout.states_key], dtype=np.float64))
                g.create_dataset("subtask_of_step", data=_subtask_of_step(z))
                g.create_dataset("src_demo_inds", data=np.asarray(c["src_demo_inds"] if c["src_demo_inds"] is not None
                                                                  else demo["src_demo_inds"], dtype=np.int64))
                g.attrs["chunk"], g.attrs["attempt"] = c["chunk"], int(c["attempt"])
                g.attrs["num_samples"], g.attrs["pool"] = int(c["n_steps"]), str(candidate_pool(pool, c))
                # e.g. the demo's scene XML (MimicGen and CP-Gen: model_file): fixtures placed at reset (Square's peg, the
                # Cleanup tasks' drawer) live only in the XML, not in `states`, so without it a demo cannot be replayed or
                # re-rendered faithfully (2026-11-27: the 11-23 Stack Three re-render drew 94 demos with the default
                # camera because the dataset had no model_file)
                _copy_replay(c, demo, g, layout, missing_replay)
                total_steps += int(c["n_steps"])
        finally:
            for f in open_files.values():
                f.close()
        for what, count in missing_replay.items():          # once per dataset, not once per demo
            print(f"[tmg] WARNING {count} of {len(chosen)} demos have no replay {what} in the generator's demo file; "
                  f"those demos cannot be replayed faithfully from the dataset", flush=True)
        data.attrs["env_args"] = env_args if env_args is not None else "{}"
        data.attrs["total"] = total_steps
        data.attrs["cameras"] = json.dumps(cameras)
        data.attrs["robot_state_keys"] = json.dumps(state_keys)
        data.attrs["object_state_keys"] = json.dumps(object_keys)
        for k, v in meta.items():
            data.attrs[k] = v if isinstance(v, (int, float)) else str(v)
        out.create_group("mask").create_dataset("train", data=np.array([f"demo_{j}".encode() for j in range(len(chosen))]))
    part.replace(path)
    return {"demos": len(chosen), "steps": total_steps, "image_shape": image_shape}


def build_dataset(cfg) -> dict:
    """Run ``tmg dataset`` (see the module docstring).

    Args:
        cfg: composed ``dataset`` config (``pool``, ``output``, ``size``, ``seed``, ``overwrite``).

    Returns:
        The sidecar summary written to ``<stem>.DATASET.json`` next to the file.
    """
    plain = resolved(cfg)
    pool, output = Path(plain["pool"]), Path(plain["output"])
    summary_path = sidecar(output, SIDECAR)
    if output.exists() and not plain.get("overwrite", False):
        check_reuse(output, plain)
        print(f"[tmg] dataset exists, keeping it: {output}")
        return read_json(summary_path) if summary_path.exists() else {"path": str(output)}
    if union_block(plain):
        return build_union_dataset(plain, output)
    if (plain.get("generation") or {}).get("hub"):
        if enabled(plain.get("curation")):
            raise DatasetError(f"generation {plain['generation']['name']!r} downloads a published dataset file; a curation "
                               f"({plain['curation'].get('name')!r}) needs a pool to choose from. Use curation=none")
        return fetch_hub_dataset(plain, output)
    if not (pool / POOL_DONE).exists():
        raise DatasetError(f"pool {pool} is not finished (no {POOL_DONE}); finished chunks would be used only partially")
    from tmg.data.duplicates import DuplicateCheck
    from tmg.generation.generators import make_generator

    generator = make_generator(plain)
    layout = generator_layout(generator)
    sources = source_pools(pool, plain.get("select_from"))
    refill_pools = [pool.parent / str(name) for name in (plain.get("refill_from") or [])]
    if set(sources) & set(refill_pools):
        raise DatasetError(f"a pool is both a source and a refill pool: {sorted(str(p) for p in set(sources) & set(refill_pools))}")
    if len(sources) > 1:
        differences = source_settings_differences(sources)
        if differences:
            raise DatasetError("the source pools were generated under different settings:\n  " + "\n  ".join(differences))
    cands = pool_candidates(sources, layout, "source") if plain.get("select_from") else candidates(pool, layout)
    refill = pool_candidates(refill_pools, layout, "refill")
    duplicates = None
    check = DuplicateCheck.from_mapping(plain.get("duplicate_check"))
    if check is not None:                # every success of every source and refill pool, not only the chosen ones
        duplicates = check.run(pool, cands + refill, layout)
    # demonstrations whose first frame does not show their first scene, replaced by successes of further pools of the
    # same settings (decided on the frames as the pool stores them, so every observation gets the same demonstrations)
    rule = FirstFrameJump.from_mapping(plain.get("exclude_first_frame_jump"))
    if rule is not None and enabled(plain.get("curation")):
        raise DatasetError(f"curation {plain['curation'].get('name')!r} and exclude_first_frame_jump: the replacements are "
                           f"drawn from refill pools without the curator's scores. Use one of them")
    chosen, curated = choose(cands, plain, layout)
    jump_manifest = None
    if rule is not None:
        cameras = [str(c) for c in (plain["task"].get("cameras") or [])]
        if not cameras:
            raise DatasetError("exclude_first_frame_jump needs the task's cameras in the pool")
        chosen, jump_manifest = replace_first_frame_jumps(chosen, refill, rule,
                                                          lambda c: first_frame_differences(pool, c, cameras, layout))
        jump_manifest["refill_pools"] = [str(p) for p in refill_pools]
        print(f"[tmg] first-frame jumps: {len(jump_manifest['replaced'])} of {jump_manifest['checked']} demonstrations replaced "
              f"(rule {jump_manifest['rule']}, {jump_manifest['refill_candidates']} refill successes)", flush=True)
    # CP-Gen: the authors' noisy-state replay re-renders the chosen successes; the candidates then point at those files
    to_write, prepared = generator.prepare_selection(chosen, pool=pool, output=output, observation=plain["observation"])
    meta = dataset_meta(plain)
    stats = write_dataset(output, to_write, pool=pool, observation=plain["observation"], meta=meta, layout=layout)
    summary = {"path": str(output), "pool": str(pool), "candidates": len(cands), **stats, **meta,
               "chosen": [{k: c[k] for k in ("pool", "chunk", "demo_key", "attempt", "n_steps") if k in c} for c in chosen],
               "pool_done": read_json(pool / POOL_DONE)}
    if plain.get("select_from"):
        summary["source_pools"] = {str(p): {"candidates": sum(1 for c in cands if c["pool"] == str(p)),
                                            "chosen": sum(1 for c in chosen if c.get("pool") == str(p)),
                                            "pool_done": read_json(p / POOL_DONE)} for p in sources}
    if duplicates is not None:
        summary["duplicates"] = duplicates
    if prepared is not None:
        summary["prepared"] = prepared
    if curated is not None:
        summary["curation_record"] = curated
    if jump_manifest is not None:        # also on its own next to the file: which demonstrations were replaced, and by which
        summary["first_frame_jump"] = jump_manifest
        write_json(sidecar(output, REPLACEMENTS), jump_manifest)
    write_json(summary_path, summary)
    dump_yaml(plain, sidecar(output, RESOLVED_CONFIG))
    write_provenance(output.parent, extra={"command": "dataset", "output": str(output)})
    print(f"[tmg] dataset {output}: {stats['demos']} demos, {stats['steps']} steps, images {stats['image_shape']} "
          f"from {len(cands)} successes")
    return summary


def dataset_meta(plain: dict) -> dict:
    """What ``data.attrs`` and the sidecar say about the command that made a dataset."""
    return {"task": plain["task"]["name"], "generator": plain["generator"]["name"], "scene": plain["scene"]["name"],
            "method": plain["method"]["name"], "generation": plain["generation"]["name"],
            "observation": plain["observation"]["name"],
            "label": str(plain["method"].get("labels", "executed")), "seed": int(plain["seed"]),
            "curation": str((plain.get("curation") or {}).get("name", "none"))}


def build_union_dataset(plain: dict, output: Path, observer_of=None) -> dict:
    """``generation.union`` (``tmg.data.union``): the union of the parts' dataset files, or a curated subset of it.

    ``curation`` off: ``size`` must be the sum of the parts; every demonstration of every part is written, with the
    low-dimensional state columns the curators read. With a curation: ``curation.candidates`` must be that sum, the
    candidate set is the union file (``base_dataset_path``: ``size=<candidates>``, the same seed, next to the output),
    and the kept demonstrations are copied from it. ``observer_of`` replaces the state observer in tests. Returns the
    sidecar summary.

    Raises:
        DatasetError: sizes that do not fit, a missing union file, or what ``tmg.data.union`` refuses.
    """
    size, seed = int(plain["size"]), int(plain["seed"])
    curation = dict(plain.get("curation") or {})
    name = plain["generation"]["name"]
    meta = dataset_meta(plain)
    try:
        parts = parts_of(plain)
        total = total_size(parts)
        if not enabled(curation):
            if size != total:
                raise DatasetError(f"generation {name!r} is the union of {[(p.name, p.size) for p in parts]}: {total} "
                                   f"demonstrations, the dataset path asks for size={size}; pass size={total}")
            checked = check_parts(parts, plain)
            stats = write_union(output, parts, plain, checked, **({"observer_of": observer_of} if observer_of else {}))
            chosen = stats.pop("chosen")
            summary = {"path": str(output), "union": checked["parts"], "candidates": total, **stats, **meta, "chosen": chosen}
        else:
            wanted = wanted_candidates(plain)
            if wanted != total or size >= total:
                raise DatasetError(f"curation {curation.get('name')!r} on generation {name!r}: the candidate set is the whole "
                                   f"union ({total} demonstrations), so curation.candidates must be {total} (got {wanted}) "
                                   f"and size smaller (got {size})")
            base = Path(base_dataset_path(plain))
            if not base.exists():
                raise DatasetError(f"the union dataset {base} does not exist; build it first (tmg dataset generation={name} "
                                   f"size={total} seed={seed} curation=none)")
            cands = read_candidates(base, task_state_keys(plain["task"], curation.get("state_groups")), parts)
            kept, values, record = score_and_keep(cands.table, plain)
            record["union_dataset"] = str(base)
            record["parts"] = by_part(cands.origin, kept)
            record["scores"] = [{**o, "score": round(float(v), 6)} for o, v in zip(cands.origin, values)]
            stats = write_subset(output, base, [cands.origin[int(i)]["demo"] for i in kept],
                                 {"curation": meta["curation"], "seed": seed})
            summary = {"path": str(output), "union": cands.record["parts"], "candidates": total, **stats, **meta,
                       "chosen": [cands.origin[int(i)] for i in kept], "curation_record": record}
    except UnionError as error:
        raise DatasetError(str(error)) from error
    write_json(sidecar(output, SIDECAR), summary)
    dump_yaml(plain, sidecar(output, RESOLVED_CONFIG))
    write_provenance(output.parent, extra={"command": "dataset", "output": str(output), "union": [p["path"] for p in summary["union"]]})
    print(f"[tmg] dataset {output}: {summary['demos']} demos, {summary['steps']} steps, images {summary['image_shape']} "
          f"from the union of {[(p['name'], p['demos']) for p in summary['union']]}", flush=True)
    return summary


def source_pools(pool: Path, select_from) -> list[Path]:
    """The pools a dataset selects from: ``pool`` alone, or the pools ``select_from`` names (generation names of pools next
    to ``pool``), which must include ``pool`` itself, since the dataset is filed under its generation.

    Raises:
        DatasetError: ``select_from`` leaves out the dataset's own pool or names a pool twice.
    """
    if not select_from:
        return [pool]
    names = [str(name) for name in select_from]
    if len(set(names)) != len(names):
        raise DatasetError(f"select_from names a pool twice: {names}")
    if pool.name not in names:
        raise DatasetError(f"select_from {names} leaves out {pool.name}, the generation the dataset is filed under")
    return [pool.parent / name for name in names]


def count_demos(path: Path) -> int:
    """Number of ``data/demo_*`` groups of a dataset file."""
    with h5py.File(path, "r") as f:
        if "data" not in f:
            raise DatasetError(f"{path} has no 'data' group: not a training dataset")
        return sum(1 for k in f["data"].keys() if k.startswith("demo_"))


def hub_revision(hub: dict, task: str) -> str | None:
    """The revision ``tmg dataset`` downloads ``hub.filename`` at: ``hub.revision`` (null: the default branch) or, for a
    repository whose files were replaced one task at a time, the commit ``hub.revisions`` pins for ``task``.

    Raises:
        DatasetError: ``hub.revisions`` pins no commit for ``task``, or ``hub.revision`` is set as well.
    """
    revisions = hub.get("revisions")
    if revisions is None:
        return hub.get("revision")
    if hub.get("revision") is not None:
        raise DatasetError(f"{hub['repo_id']}: hub.revision={hub['revision']} and hub.revisions are both set; the commit of "
                           f"each task comes from hub.revisions")
    if task not in revisions:
        raise DatasetError(f"{hub['repo_id']}: hub.revisions pins no commit for task {task!r} (pinned: {sorted(revisions)})")
    return str(revisions[task])


def fetch_hub_dataset(plain: dict, output: Path, download=None) -> dict:
    """``generation.hub``: download a published dataset file instead of building one from a pool.

    Downloads ``hub.filename`` of the Hugging Face repository ``hub.repo_id`` (``hub.repo_type``, ``hub_revision``) with
    ``huggingface_hub.hf_hub_download`` (cache under ``HF_HOME``), checks that it holds ``size`` demonstrations and copies
    it to ``output``. The file is filed under the generator, scene, selection, method and observation of the command, so
    those must be the ones the published files were made with: ``hub.made_with`` (a null value is not fixed by the
    repository) and, when ``hub.record`` names the published sidecar (``DATASET.json``: ``<stem>.DATASET.json`` next to
    the file), every name that record holds (``RECORD_NAMES``) or, where it holds none, the names of the dataset path it
    records (``path``, the record of ``tmg rerender``), read before the file is downloaded. ``download``
    replaces ``hf_hub_download`` in tests. Returns the sidecar summary.
    """
    hub = dict(plain["generation"]["hub"])
    wrong = {k: plain[k]["name"] for k, v in (hub.get("made_with") or {}).items() if v is not None and plain[k]["name"] != v}
    if wrong:
        raise DatasetError(f"{hub['repo_id']} was made with {dict(hub['made_with'])}; this command asks for {wrong} and "
                           f"would file the download under those names")
    if download is None:
        from huggingface_hub import hf_hub_download as download
    repo_id, filename = str(hub["repo_id"]), str(hub["filename"])
    revision = hub_revision(hub, plain["task"]["name"])
    fetch = dict(repo_id=repo_id, repo_type=str(hub.get("repo_type") or "dataset"), revision=revision)
    published = None                   # the published record's names, kept in our sidecar
    if hub.get("record"):
        record_name = sidecar(Path(filename), str(hub["record"])).as_posix()
        record = read_json(Path(download(filename=record_name, **fetch)))
        # the names the record states, else those of the dataset path it was written at (a `tmg rerender` record)
        named = {**(dataset_names(record["path"]) if record.get("path") else {}),
                 **{k: record[k] for k in (*RECORD_NAMES, "generation") if k in record}}
        if not set(RECORD_NAMES) & set(named):
            raise DatasetError(f"{repo_id}/{record_name} names neither the dataset nor its path; nothing to check")
        wrong = {k: {"published": named[k], "asked": plain[k]["name"]} for k in RECORD_NAMES
                 if k in named and named[k] != plain[k]["name"]}
        if wrong:
            raise DatasetError(f"{repo_id}/{filename} was made otherwise than this command asks ({record_name}): {wrong}")
        published = named
    print(f"[tmg] dataset from the Hugging Face Hub: {repo_id} / {filename}", flush=True)
    local = Path(download(filename=filename, **fetch))
    demos = count_demos(local)
    if demos != int(plain["size"]):
        raise DatasetError(f"{repo_id}/{filename} holds {demos} demonstrations, the dataset path asks for size="
                           f"{plain['size']}; pass size={demos}")
    output.parent.mkdir(parents=True, exist_ok=True)
    part = part_file(output)
    shutil.copyfile(local, part)
    part.replace(output)
    summary = {"path": str(output), "demos": demos,
               "hub": {"repo_id": repo_id, "filename": filename, "repo_type": hub.get("repo_type"), "revision": revision,
                       "record": published},
               "task": plain["task"]["name"], "generator": plain["generator"]["name"], "scene": plain["scene"]["name"],
               "method": plain["method"]["name"], "generation": plain["generation"]["name"],
               "observation": plain["observation"]["name"]}
    write_json(sidecar(output, SIDECAR), summary)
    dump_yaml(plain, sidecar(output, RESOLVED_CONFIG))
    write_provenance(output.parent, extra={"command": "dataset", "output": str(output), "hub": summary["hub"]})
    print(f"[tmg] dataset {output}: {demos} demos from {repo_id}/{filename}", flush=True)
    return summary
