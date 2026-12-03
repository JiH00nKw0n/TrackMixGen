"""``tmg rerender``: the camera images of an image dataset rendered again from its stored simulator states.

Input is a common hdf5 of ``tmg dataset`` (or one fetched from the Hub) that stores, per demonstration, the simulator
``states`` of every step and usually the scene XML (``model_file``). Output is a file equal to it in every group,
dataset and attribute except:

- ``data/<demo>/obs/<camera image>``: rendered again at ``observation.image_size`` (224x224 with
  ``observation=image_highres``) with the same storage settings (compression, one frame per chunk);
- ``data.attrs["env_args"]``: the camera size of ``env_kwargs`` is the new one;
- ``data.attrs["rerender"]``: a json record of the source file (name, md5, bytes, image size, Hub repository when the
  source was fetched from one), the new size, the renderer, the cameras and the verification numbers.

Rendering. Every step's state is restored in the environment the evaluation plays in
(``tmg.evaluation.rollout.scene_env``: the registered class of (task, scene), or the dataset's ``env_args`` with
``env_from_dataset``) with robomimic's ``reset_to`` and the observation is read back, so the cameras, the renderer
and the vertical flip are those of generation and evaluation (``tmg.evaluation.session.camera_frames``). A
demonstration with ``model_file`` loads that XML first (fixtures placed at reset live only there). One without it loads
the environment's own XML rebuilt for that demonstration from its stored states when the task says how
(``task.scene_model``, ``tmg.data.scene_model``: Square puts peg1 under the nut's final position), and otherwise restores
its states in a freshly reset environment.

Verification, before anything is written. For ``verify.frames`` evenly spaced steps of the verified demonstrations
(``verify.demos`` evenly spaced ones of those with and of those without ``model_file``; null = every demonstration)
the state is rendered at the SOURCE image size and compared with the stored frame. The run stops with the numbers when
a camera's mean absolute pixel difference over the verified demonstrations (and over each group of them, with and without
``model_file``, when both occur) exceeds ``verify.max_mean_abs_diff`` or a
single demonstration's exceeds ``verify.max_demo_mean_abs_diff``: the environment, the renderer or the restore does not
reproduce the dataset, and frames rendered at another size would be wrong in the same way without anyone seeing it
(2026-11-23: a re-render without the scene XML drew 94 Stack Three demonstrations with the default camera).

Work is resumable. ``<output stem>.rerender/`` holds ``plan.json`` (source md5, sizes, cameras, renderer, chunk
plan), ``verification.json`` and ``chunks/chunk_<i>.hdf5`` with the new frames of ``chunk`` demonstrations each,
written under ``.part`` and renamed when complete. A rerun with the same plan verifies and renders only what is
missing; another plan is refused (``overwrite=true`` starts over). The merge copies the source's objects and the
chunks' frames into ``<output>.part`` and renames it; the work folder is then removed unless ``keep_chunks``.

Processes. Verification and rendering each run in their own worker processes (``workers``), one environment per
process, so no process ever holds offscreen contexts of two image sizes.
"""
from __future__ import annotations

import json
import multiprocessing
import shutil
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import h5py
import numpy as np

from tmg.config import dump_yaml, resolved
from tmg.core import egl
from tmg.core.chunks import CHUNKS_DIR
from tmg.core.io_json import read_json, write_json
from tmg.core.layout import DATASET_SIDECAR, RESOLVED_CONFIG, indexed_keys, part_file, sidecar
from tmg.core.provenance import code_revision, file_md5, write_provenance
from tmg.core.workers import resolve_workers
from tmg.data.images import camera_obs_key
from tmg.data.scene_model import SceneModelError, SceneModelSpec, rebuild_model

WORK_DIR = "rerender"                 # <output stem>.rerender/ next to the output
PLAN = "plan.json"
VERIFICATION = "verification.json"
RERENDER_ATTR = "rerender"            # data.attrs key of the provenance record
MODEL_ATTR = "model_file"             # demo attribute holding the scene XML


class RerenderError(RuntimeError):
    """The dataset cannot be rendered again faithfully (verification failed, inconsistent source, another plan)."""


class StateRenderer(Protocol):
    """Renders the cameras of stored simulator states at one image size (one per worker process)."""

    def start_demo(self, model: str | None, states: np.ndarray) -> None:
        """Prepare for the ``states`` of one demonstration: its scene XML, or None when the dataset stores none."""

    def render(self, state: np.ndarray) -> dict[str, np.ndarray]:
        """``{camera: (H, W, 3) uint8}`` of one flat simulator state, as the dataset stores frames."""


def raw_mujoco(wrapped, attribute: str):
    """The ``mujoco`` struct behind robosuite's ``sim.model`` / ``sim.data`` wrapper (``_model`` / ``_data``), or the
    object itself when it is not wrapped."""
    return getattr(wrapped, attribute, wrapped)


class EnvStateRestorer:
    """Restores stored simulator states in the evaluation environment of a composed config and reads the observation back
    (``observe``). ``observation`` is the observation block the environment is built with (its cameras and image size; no
    cameras: nothing is rendered). A demonstration without a scene XML is restored in the environment's own XML rebuilt by
    ``task.scene_model`` when that is set (``tmg.data.scene_model``), else in a freshly reset environment. ``tmg rerender``
    renders with it (``EnvStateRenderer``); ``tmg dataset`` reads the low-dimensional state of a union's demonstrations
    (``tmg.data.union``)."""

    def __init__(self, plain: dict, observation: dict):
        from tmg.evaluation.rollout import scene_env
        from tmg.generation.simulators.robosuite import load_scene_chain

        scene = load_scene_chain(plain["scene"], plain["generator"]["name"])
        self.env = scene_env(plain, plain["task"], scene, observation)
        self.scene_model = SceneModelSpec.from_mapping(plain["task"].get("scene_model"))
        self._base_model: str | None = None
        if self.scene_model:
            # the XML the environment builds at reset, before any demonstration loads its own
            self.env.reset()
            self._base_model = self.env.env.sim.model.get_xml()
        self._model: str | None = None

    def body_poses(self, model: str, state: np.ndarray, bodies: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """``BodyProbe``: world poses of ``bodies`` with ``model`` loaded and ``state`` restored."""
        self.env.reset_to({"states": np.asarray(state), "model": model})
        sim = self.env.env.sim
        try:
            ids = {b: sim.model.body_name2id(b) for b in bodies}
        except (KeyError, ValueError) as e:
            raise SceneModelError(f"scene_model: a body of {bodies} is not in the simulator ({e})") from e
        return {b: (np.array(sim.data.body_xpos[i]), np.array(sim.data.body_xmat[i]).reshape(3, 3)) for b, i in ids.items()}

    def start_demo(self, model: str | None, states: np.ndarray) -> None:
        if model is None and self.scene_model:
            model = rebuild_model(self._base_model, states, self.scene_model, self.body_poses)
        self._model = model
        if model is None:
            # no stored XML: the environment's own model after a reset, not whatever the previous demonstration loaded
            self.env.reset()

    def observe(self, state: np.ndarray) -> dict:
        """The observation dict of one flat simulator state (robomimic's ``reset_to``)."""
        payload = {"states": np.asarray(state)}
        if self._model is not None:        # robomimic loads the XML, then restores the state; later steps keep the model
            payload["model"], self._model = self._model, None
        return self.env.reset_to(payload)

    def observe_after_step(self, state: np.ndarray) -> dict:
        """The observation of ``state`` as a generator read it right after the simulator step that produced the state.

        A MuJoCo step computes the kinematics of the positions it starts from and then integrates the positions with the
        new velocities; robosuite's ``step`` ends there, without a forward pass. Sensors that read body and site poses
        (end-effector position and quaternion, object poses) therefore still hold the kinematics of the substep before,
        while the stored state holds the integrated positions. This reading restores the state, takes the positions back
        by one simulator timestep along the stored velocities (``mj_integratePos`` with the negative timestep, the
        inverse of the step's integration), runs the forward pass and reads the observation. The demonstration's model
        must be loaded (``observe`` of the same demonstration was called before).
        """
        import mujoco

        sim = self.env.env.sim
        sim.set_state_from_flattened(np.asarray(state))
        model, data = raw_mujoco(sim.model, "_model"), raw_mujoco(sim.data, "_data")
        mujoco.mj_integratePos(model, data.qpos, data.qvel, -float(model.opt.timestep))
        sim.forward()
        return self.env.get_observation()

    def close(self) -> None:
        """Release the simulator."""
        self.env.env.close()


class EnvStateRenderer(EnvStateRestorer):
    """``StateRenderer`` on the evaluation environment of a composed config, with cameras of ``image_size``."""

    def __init__(self, plain: dict, image_size):
        observation = {**plain["observation"], "image_size": [int(v) for v in image_size]}
        self.cameras = [str(c) for c in observation["cameras"]]
        super().__init__(plain, observation)

    def render(self, state: np.ndarray) -> dict[str, np.ndarray]:
        from tmg.evaluation.session import camera_frames

        return {cam: frame.transpose(1, 2, 0) for cam, frame in camera_frames(self.observe(state), self.cameras).items()}


@dataclass(frozen=True)
class EnvRendererFactory:
    """``factory(image_size) -> EnvStateRenderer`` of one composed config; picklable, so worker processes build
    their own environment from it."""

    plain: dict

    def __call__(self, image_size) -> StateRenderer:
        return EnvStateRenderer(self.plain, image_size)


RendererFactory = Callable[[tuple[int, int]], StateRenderer]


@dataclass(frozen=True)
class Source:
    """What ``tmg rerender`` reads from the source file before any rendering."""

    path: Path
    md5: str
    bytes: int
    demos: tuple[str, ...]               # demo keys in index order
    with_model: frozenset[str]           # the demos that store their scene XML
    cameras: tuple[str, ...]
    image_keys: dict[str, str]           # camera -> key in a demo's obs group
    image_size: tuple[int, int]          # (height, width) of the stored frames
    env_args: dict


@dataclass(frozen=True)
class VerifyLimits:
    """``verify`` block of the command config."""

    demos: int | None = None             # evenly spaced demos per group (with / without model_file); None = every demo
    frames: int = 4                      # evenly spaced steps compared per verified demo
    max_mean_abs_diff: float = 3.0       # per camera, mean over the verified demos (0-255 scale)
    max_demo_mean_abs_diff: float = 8.0  # per camera, any single demo

    @classmethod
    def from_mapping(cls, m: dict | None) -> VerifyLimits:
        m = dict(m or {})
        return cls(demos=None if m.get("demos") is None else int(m["demos"]), frames=int(m.get("frames", cls.frames)),
                   max_mean_abs_diff=float(m.get("max_mean_abs_diff", cls.max_mean_abs_diff)),
                   max_demo_mean_abs_diff=float(m.get("max_demo_mean_abs_diff", cls.max_demo_mean_abs_diff)))


def _text(value) -> str:
    """An hdf5 string attribute as str (h5py returns bytes for fixed-length ones)."""
    return value.decode() if isinstance(value, bytes) else str(value)


def demo_model(demo: h5py.Group) -> str | None:
    """The scene XML a demonstration stores (``model_file``), or None."""
    return _text(demo.attrs[MODEL_ATTR]) if MODEL_ATTR in demo.attrs else None


def read_source(path: Path) -> Source:
    """Read the demo list, cameras, stored image size and ``env_args`` of the source file and hash it.

    Raises:
        RerenderError: no cameras, a demonstration without ``states``, or frames of differing sizes.
    """
    path = Path(path)
    with h5py.File(path, "r") as f:
        data = f["data"]
        cameras = tuple(str(c) for c in json.loads(_text(data.attrs.get("cameras", "[]"))))
        if not cameras:
            raise RerenderError(f"{path}: data.attrs['cameras'] lists no camera; nothing to render")
        demos = tuple(indexed_keys(k for k in data if k.startswith("demo_")))
        if not demos:
            raise RerenderError(f"{path}: no demonstrations")
        image_keys = {cam: camera_obs_key(data[demos[0]]["obs"], cam) for cam in cameras}
        sizes, with_model = set(), set()
        for key in demos:
            g = data[key]
            if "states" not in g:
                raise RerenderError(f"{path}: {key} stores no simulator states; it cannot be rendered again")
            for cam in cameras:
                frames = g["obs"][image_keys[cam]]
                if len(frames) != len(g["states"]):
                    raise RerenderError(f"{path}: {key} has {len(frames)} {cam} frames and {len(g['states'])} states")
                sizes.add(tuple(int(v) for v in frames.shape[1:3]))
            if MODEL_ATTR in g.attrs:
                with_model.add(key)
        if len(sizes) != 1:
            raise RerenderError(f"{path}: frames of several sizes {sorted(sizes)}")
        env_args = json.loads(_text(data.attrs.get("env_args", "{}")))
    return Source(path=path, md5=file_md5(path), bytes=path.stat().st_size, demos=demos, with_model=frozenset(with_model),
                  cameras=cameras, image_keys=image_keys, image_size=next(iter(sizes)), env_args=env_args)


def evenly_spaced(items: list, n: int | None) -> list:
    """``n`` items spread evenly over ``items`` (first and last included); all of them when ``n`` is None or not smaller."""
    if n is None or n >= len(items):
        return list(items)
    if n < 1:
        return []
    return [items[i] for i in np.unique(np.linspace(0, len(items) - 1, n).round().astype(int))]


def verification_demos(source: Source, n: int | None) -> list[str]:
    """The demos to verify, in file order: ``n`` evenly spaced ones of those with a scene XML and ``n`` of those without
    (a group restored differently is never left unchecked); every demo when ``n`` is None."""
    groups = ([k for k in source.demos if k in source.with_model], [k for k in source.demos if k not in source.with_model])
    chosen = {k for group in groups for k in evenly_spaced(group, n)}
    return [k for k in source.demos if k in chosen]


def mean_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute difference of two uint8 frames on the 0-255 scale.

    Raises:
        RerenderError: the shapes differ.
    """
    if a.shape != b.shape:
        raise RerenderError(f"rendered frame {a.shape} vs stored frame {b.shape}")
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


# ---- worker processes --------------------------------------------------------------------------------------------------
_RENDERER: StateRenderer | None = None     # the one renderer of this worker process


def _start_worker(factory: RendererFactory, image_size: tuple[int, int]) -> None:
    """Process initializer: build this worker's renderer."""
    global _RENDERER
    _RENDERER = factory(image_size)


def _verify_demos(source: str, keys: list[str], cameras: list[str], image_keys: dict[str, str], frames: int) -> list[dict]:
    """Render ``frames`` evenly spaced stored states of each demo with this worker's renderer and compare them with the
    stored frames; one row ``{"demo", "has_model", "frames", "mean_abs_diff": {camera: value}}`` per demo."""
    rows = []
    with h5py.File(source, "r") as f:
        for key in keys:
            g = f["data"][key]
            model = demo_model(g)
            _RENDERER.start_demo(model, np.asarray(g["states"]))
            steps = evenly_spaced(list(range(len(g["states"]))), frames)
            diffs = {cam: [] for cam in cameras}
            for t in steps:
                rendered = _RENDERER.render(g["states"][t])
                for cam in cameras:
                    diffs[cam].append(mean_abs_diff(rendered[cam], g["obs"][image_keys[cam]][t]))
            rows.append({"demo": key, "has_model": model is not None, "frames": len(steps),
                         "mean_abs_diff": {cam: float(np.mean(v)) for cam, v in diffs.items()}})
    return rows


def storage_like(src: h5py.Dataset, shape: tuple[int, ...]) -> dict:
    """``create_dataset`` settings that store frames of ``shape`` the way ``src`` stores its own: the same filters, and
    the same number of whole frames per chunk."""
    chunks = None if src.chunks is None else (min(int(src.chunks[0]), int(shape[0])), *shape[1:])
    return {"compression": src.compression, "compression_opts": src.compression_opts, "shuffle": src.shuffle,
            "fletcher32": src.fletcher32, "chunks": chunks}


def copy_attrs(src: h5py.HLObject, dst: h5py.HLObject) -> None:
    """Copy every attribute with its stored type."""
    for name in src.attrs:
        dst.attrs.create(name, src.attrs[name], dtype=src.attrs.get_id(name).dtype)


def _render_chunk(source: str, chunk_file: str, keys: list[str], cameras: list[str], image_keys: dict[str, str]) -> dict:
    """Render every step of the chunk's demos with this worker's renderer into ``chunk_file`` (``data/<demo>/obs/<image
    key>``, one demo in memory at a time; ``.part`` until complete). Returns ``{"chunk", "demos", "steps"}``."""
    chunk_file = Path(chunk_file)
    part = part_file(chunk_file)
    steps = 0
    with h5py.File(source, "r") as f, h5py.File(part, "w") as out:
        for key in keys:
            g = f["data"][key]
            states = np.asarray(g["states"])
            _RENDERER.start_demo(demo_model(g), states)
            frames: dict[str, np.ndarray] = {}
            for t, state in enumerate(states):
                for cam, frame in _RENDERER.render(state).items():
                    if cam not in frames:
                        frames[cam] = np.empty((len(states), *frame.shape), dtype=np.uint8)
                    frames[cam][t] = frame
            obs = out.create_group(f"data/{key}/obs")
            for cam in cameras:
                stored = g["obs"][image_keys[cam]]
                copy_attrs(stored, obs.create_dataset(image_keys[cam], data=frames[cam], **storage_like(stored, frames[cam].shape)))
            steps += len(states)
    part.replace(chunk_file)
    return {"chunk": chunk_file.name, "demos": len(keys), "steps": steps}


def run_tasks(function: Callable, tasks: Iterable[tuple], *, factory: RendererFactory, image_size: tuple[int, int], workers: int,
              in_process: bool = False) -> Iterator:
    """Yield ``function(*task)`` for every task as it finishes, each call in a worker process whose renderer was built by
    ``factory(image_size)``. The processes are spawned (no state of this process, in particular no graphics context, is
    inherited) and end with the stage. ``in_process`` runs the tasks one after the other in this process instead
    (tests with a fake renderer; a real environment must not share a process with one of another image size).
    """
    tasks = list(tasks)
    if in_process:
        _start_worker(factory, image_size)
        for task in tasks:
            yield function(*task)
        return
    with ProcessPoolExecutor(max_workers=max(1, min(int(workers), len(tasks) or 1)), mp_context=multiprocessing.get_context("spawn"),
                             initializer=_start_worker, initargs=(factory, image_size)) as pool:
        for future in as_completed([pool.submit(function, *task) for task in tasks]):
            yield future.result()


# ---- verification ------------------------------------------------------------------------------------------------------
def judge_verification(rows: list[dict], cameras: Iterable[str], limits: VerifyLimits) -> dict:
    """Summary of the verification rows: per camera the mean and the largest per-demo difference (and its demo), the demos
    over the per-demo limit, and ``passed``."""
    by_camera, failed = {}, []
    for cam in cameras:
        values = [(r["mean_abs_diff"][cam], r["demo"]) for r in rows]
        worst, worst_demo = max(values)
        by_camera[cam] = {"mean": float(np.mean([v for v, _ in values])), "max_demo": float(worst), "worst_demo": worst_demo}
        failed += [{"demo": d, "camera": cam, "mean_abs_diff": float(v)} for v, d in values if v > limits.max_demo_mean_abs_diff]
    # the camera mean also per group (with / without model_file): demos restored differently are judged on their own, so a
    # group of rebuilt scenes cannot hide behind many stored ones
    by_group = {}
    for name, has_model in (("with_model_file", True), ("without_model_file", False)):
        group = [r for r in rows if r["has_model"] == has_model]
        if group and len(group) < len(rows):
            by_group[name] = {cam: float(np.mean([r["mean_abs_diff"][cam] for r in group])) for cam in cameras}
    passed = not failed and all(c["mean"] <= limits.max_mean_abs_diff for c in by_camera.values()) \
        and all(v <= limits.max_mean_abs_diff for g in by_group.values() for v in g.values())
    verdict = {"passed": passed, "demos": len(rows), "demos_without_model_file": sum(1 for r in rows if not r["has_model"]),
               "frames_per_demo": limits.frames, "by_camera": by_camera, "failed_demos": failed, "limits": asdict(limits)}
    return {**verdict, "by_group": by_group} if by_group else verdict


def describe_verification(v: dict) -> str:
    """One line per camera: the numbers ``tmg rerender`` prints and puts into its error."""
    lines = [f"{cam}: mean abs pixel diff {c['mean']:.2f} (limit {v['limits']['max_mean_abs_diff']}), worst demo "
             f"{c['worst_demo']} {c['max_demo']:.2f} (limit {v['limits']['max_demo_mean_abs_diff']})" for cam, c in v["by_camera"].items()]
    lines += [f"{group.replace('_', ' ')}: " + ", ".join(f"{cam} mean {m:.2f}" for cam, m in means.items())
              for group, means in v.get("by_group", {}).items()]
    return "\n".join(f"[tmg]   {line}" for line in lines)


def batches(items: list, size: int) -> list[list]:
    """``items`` in consecutive lists of at most ``size``."""
    return [items[i:i + size] for i in range(0, len(items), int(size))]


def verify_source(source: Source, limits: VerifyLimits, *, factory: RendererFactory, workers: int, chunk: int,
                  in_process: bool = False) -> dict:
    """Render stored states at the source image size and compare them with the stored frames (module docstring).

    Raises:
        RerenderError: the differences exceed the limits; the message carries the numbers.
    """
    keys = verification_demos(source, limits.demos)
    tasks = [(str(source.path), batch, list(source.cameras), source.image_keys, limits.frames) for batch in batches(keys, chunk)]
    rows = [row for result in run_tasks(_verify_demos, tasks, factory=factory, image_size=source.image_size, workers=workers,
                                        in_process=in_process) for row in result]
    rows.sort(key=lambda r: source.demos.index(r["demo"]))
    verdict = judge_verification(rows, source.cameras, limits)
    size = "x".join(str(v) for v in source.image_size)
    print(f"[tmg] verification: {verdict['demos']} demos ({verdict['demos_without_model_file']} without model_file), "
          f"{limits.frames} frames each, stored states rendered at {size} vs the stored frames\n{describe_verification(verdict)}",
          flush=True)
    if not verdict["passed"]:
        worst = ", ".join(f"{d['demo']}/{d['camera']} {d['mean_abs_diff']:.1f}" for d in verdict["failed_demos"][:10])
        raise RerenderError(f"{source.path}: rendering the stored states at {size} does not reproduce the stored images, so "
                            f"frames at another size would be wrong too; nothing was written.\n{describe_verification(verdict)}"
                            + (f"\n[tmg]   demos over the limit ({len(verdict['failed_demos'])}): {worst}" if worst else ""))
    return verdict


# ---- plan, merge -------------------------------------------------------------------------------------------------------
def chunk_name(index: int) -> str:
    """``chunk_<index, 4 digits>.hdf5``."""
    return f"chunk_{int(index):04d}.hdf5"


def make_plan(source: Source, image_size, renderer: str, chunk: int, limits: VerifyLimits, scene_model: dict | None = None) -> dict:
    """Everything that decides the output and the layout of the work folder; a rerun must find the same plan.
    ``scene_model`` (``SceneModelSpec.as_dict``) is part of it only when set, so plans made without one stay valid."""
    plan = {"source": {"file": source.path.name, "md5": source.md5, "bytes": source.bytes, "image_size": list(source.image_size)},
            "image_size": [int(v) for v in image_size], "renderer": str(renderer), "cameras": list(source.cameras),
            "verify": asdict(limits), "chunks": [{"name": chunk_name(i), "demos": keys} for i, keys in enumerate(batches(list(source.demos), chunk))]}
    return {**plan, "scene_model": scene_model} if scene_model else plan


def copy_replacing(src: h5py.Group, dst: h5py.Group, replacements: dict[str, h5py.Dataset]) -> None:
    """Copy the group ``src`` into the empty group ``dst`` (attributes included), taking the object at each hdf5 path of
    ``replacements`` from there instead. Objects without a replacement below them are copied whole by hdf5 (stored
    chunks, filters and attributes as they are)."""
    parents = {p[:i] for p in replacements for i in range(1, len(p)) if p[i] == "/"} | {"/"}
    copy_attrs(src, dst)
    for name in src:
        path = f"{src.name.rstrip('/')}/{name}"
        if path in replacements:
            replacements[path].file.copy(replacements[path], dst, name=name)
        elif path in parents:
            copy_replacing(src[name], dst.create_group(name), replacements)
        else:
            src.copy(name, dst, name=name)


def merge(source: Source, work: Path, plan: dict, output: Path, record: dict) -> dict:
    """Write ``output``: the source file with the chunks' frames in place of its camera images, the new camera size in
    ``env_args`` and ``record`` as ``data.attrs["rerender"]``. Returns ``{"demos", "steps", "image_shape"}``."""
    from tmg.evaluation.envs import resized_env_meta

    part = part_file(output)
    chunk_files = [h5py.File(work / CHUNKS_DIR / c["name"], "r") for c in plan["chunks"]]
    try:
        replacements = {f"/data/{key}/obs/{source.image_keys[cam]}": f["data"][key]["obs"][source.image_keys[cam]]
                        for f, c in zip(chunk_files, plan["chunks"]) for key in c["demos"] for cam in source.cameras}
        with h5py.File(source.path, "r") as src, h5py.File(part, "w") as out:
            copy_replacing(src, out, replacements)
            data = out["data"]
            if source.env_args:
                data.attrs["env_args"] = json.dumps(resized_env_meta(source.env_args, plan["image_size"]), indent=4)
            data.attrs[RERENDER_ATTR] = json.dumps(record, sort_keys=True)
            steps = sum(len(data[key]["states"]) for key in source.demos)
            shape = [int(v) for v in data[source.demos[0]]["obs"][source.image_keys[source.cameras[0]]].shape[1:]]
    finally:
        for f in chunk_files:
            f.close()
    part.replace(output)
    return {"demos": len(source.demos), "steps": int(steps), "image_shape": shape}


def source_hub(source: Path) -> dict | None:
    """The Hub repository a fetched source came from (``hub`` of its ``DATASET.json`` sidecar), or None."""
    path = sidecar(source, DATASET_SIDECAR)
    return (read_json(path).get("hub") or None) if path.exists() else None


def rerender_file(source_path: Path, output: Path, *, image_size, renderer: str, factory: RendererFactory, workers: int = 1,
                  chunk: int = 20, limits: VerifyLimits | None = None, overwrite: bool = False, keep_chunks: bool = False,
                  in_process: bool = False, scene_model: dict | None = None) -> dict:
    """Verify, render and merge (module docstring).

    Args:
        source_path: the image dataset to read.
        output: the file to write; an existing one is kept unless ``overwrite``.
        image_size: ``(height, width)`` of the new frames.
        renderer: the offscreen renderer of this run, recorded in the output.
        factory: ``factory(image_size)`` builds a worker's ``StateRenderer``.
        workers: worker processes of each stage.
        chunk: demonstrations per chunk file (and per verification task).
        limits: verification settings (default ``VerifyLimits()``).
        overwrite: discard an existing output and work folder.
        keep_chunks: keep the work folder after the merge.
        in_process: run the stages in this process (``run_tasks``).
        scene_model: ``SceneModelSpec.as_dict`` of the renderer's scene reconstruction (demos without ``model_file``),
            recorded in the plan and the output; None when the task has none.

    Returns:
        The summary written to ``<output stem>.DATASET.json``.

    Raises:
        RerenderError: verification failed, the source is inconsistent, or the work folder holds another plan.
    """
    source_path, output = Path(source_path), Path(output)
    limits = limits or VerifyLimits()
    image_size = tuple(int(v) for v in image_size)
    if source_path.resolve() == output.resolve():
        raise RerenderError(f"source and output are the same file ({output}); choose another observation or output")
    summary_path, work = sidecar(output, DATASET_SIDECAR), sidecar(output, WORK_DIR)
    if overwrite:
        shutil.rmtree(work, ignore_errors=True)
        output.unlink(missing_ok=True)
    if output.exists():
        print(f"[tmg] rerender: output exists, keeping it: {output}")
        return read_json(summary_path) if summary_path.exists() else {"path": str(output)}
    source = read_source(source_path)
    plan = make_plan(source, image_size, renderer, chunk, limits, scene_model)
    if (work / PLAN).exists() and read_json(work / PLAN) != plan:
        raise RerenderError(f"{work} was started with another plan (source file, image size, renderer, verification, chunk "
                            f"size or scene reconstruction differ from this command); pass overwrite=true to discard it")
    (work / CHUNKS_DIR).mkdir(parents=True, exist_ok=True)
    write_json(work / PLAN, plan)
    print(f"[tmg] rerender {source.path} ({len(source.demos)} demos, {len(source.demos) - len(source.with_model)} without "
          f"model_file, cameras {list(source.cameras)}): {'x'.join(map(str, source.image_size))} -> "
          f"{'x'.join(map(str, image_size))}, renderer {renderer}, {workers} workers"
          + (f"; scene XML of demos without model_file rebuilt by {scene_model}" if scene_model else ""), flush=True)

    if (work / VERIFICATION).exists():
        verdict = read_json(work / VERIFICATION)
        print(f"[tmg] verification already passed for this plan\n{describe_verification(verdict)}", flush=True)
    else:
        verdict = verify_source(source, limits, factory=factory, workers=workers, chunk=chunk, in_process=in_process)
        write_json(work / VERIFICATION, verdict)

    todo = [c for c in plan["chunks"] if not (work / CHUNKS_DIR / c["name"]).exists()]
    print(f"[tmg] rendering {len(todo)} of {len(plan['chunks'])} chunks", flush=True)
    tasks = [(str(source.path), str(work / CHUNKS_DIR / c["name"]), c["demos"], list(source.cameras), source.image_keys) for c in todo]
    for n, done in enumerate(run_tasks(_render_chunk, tasks, factory=factory, image_size=image_size, workers=workers,
                                       in_process=in_process), start=1):
        print(f"[tmg]   {done['chunk']}: {done['demos']} demos, {done['steps']} steps ({n}/{len(todo)})", flush=True)

    record = {**{k: plan[k] for k in ("image_size", "renderer", "cameras", "scene_model") if k in plan},
              "source": {**plan["source"], "hub": source_hub(source.path)},
              "verification": {k: verdict[k] for k in ("demos", "demos_without_model_file", "frames_per_demo", "by_camera", "by_group")
                               if k in verdict},
              "revision": code_revision()}
    stats = merge(source, work, plan, output, record)
    summary = {"path": str(output), **stats, "rerender": {**record, "source": {**record["source"], "path": str(source.path)}}}
    write_json(summary_path, summary)
    if not keep_chunks:
        shutil.rmtree(work)
    print(f"[tmg] rerender {output}: {stats['demos']} demos, {stats['steps']} steps, images {stats['image_shape']}", flush=True)
    return summary


def rerender(cfg) -> dict:
    """Run ``tmg rerender`` (module docstring; ``configs/command/rerender.yaml``).

    Raises:
        RerenderError: the process does not render with the configured renderer, the source's cameras are not those
            of the observation, or ``rerender_file`` refuses.
    """
    plain = resolved(cfg)
    source, output = Path(plain["source"]), Path(plain["output"])
    observation = plain["observation"]
    if not observation.get("cameras") or not observation.get("image_size"):
        raise RerenderError(f"observation={observation['name']} has no cameras or no image size; rerender needs an image observation")
    renderer = egl.renderer()
    if renderer != str(plain["renderer"]):
        raise RerenderError(f"this process renders with {renderer!r} ({egl.RENDER_ENV}), the command asks for "
                            f"{plain['renderer']!r}; start it through `make rerender` in the simulator image")
    if not source.exists():
        raise FileNotFoundError(f"source dataset {source} does not exist (fetch or build it with `tmg dataset` first)")
    with h5py.File(source, "r") as f:
        stored = json.loads(_text(f["data"].attrs.get("cameras", "[]")))
    if stored != [str(c) for c in observation["cameras"]]:
        raise RerenderError(f"{source} stores the cameras {stored}, observation={observation['name']} names {observation['cameras']}")
    # the environment of `tmg eval`: the registered scene class, or the source's own env_args (eval's `dataset=`)
    env_plain = {**plain, "dataset": str(source) if plain.get("env_from_dataset") else None}
    cluster = plain["cluster"]
    scene_model = SceneModelSpec.from_mapping(plain["task"].get("scene_model"))   # refuses a malformed block before any work
    workers, explained = resolve_workers(plain.get("workers", "auto"), int(cluster.get("max_workers", 16)))
    print(f"[tmg] rerender workers: {explained}", flush=True)
    summary = rerender_file(source, output, image_size=observation["image_size"], renderer=renderer,
                            factory=EnvRendererFactory(env_plain), workers=workers, chunk=int(plain["chunk"]),
                            limits=VerifyLimits.from_mapping(plain.get("verify")), overwrite=bool(plain.get("overwrite", False)),
                            keep_chunks=bool(plain.get("keep_chunks", False)),
                            scene_model=scene_model.as_dict() if scene_model else None)
    dump_yaml(plain, sidecar(output, RESOLVED_CONFIG))
    write_provenance(output.parent, extra={"command": "rerender", "output": str(output), "source": str(source)})
    return summary
