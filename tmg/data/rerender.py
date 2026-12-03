"""``tmg rerender``: the camera images of an image dataset rendered again from its stored simulator states.

Input is a common hdf5 of ``tmg dataset`` (or one fetched from the Hub) that stores, per demonstration, the simulator
state of every step (``StateLayout``: MimicGen and CP-Gen one flat ``states`` array and usually the scene XML
``model_file``; the Isaac Lab generators the recorder's nested ``initial_state`` and ``states`` groups). Output is a file
equal to it in every group, dataset and attribute except:

- ``data/<demo>/obs/<camera image>``: rendered again at ``observation.image_size`` (224x224 with
  ``observation=image_highres``) with the same storage settings (compression, one frame per chunk);
- ``data.attrs["env_args"]``: the camera size of ``env_kwargs`` is the new one (robosuite; an Isaac Lab ``env_args``
  names no camera size and is copied as it is);
- ``data.attrs["rerender"]``: a json record of the source file (name, md5, bytes, image size, Hub repository when the
  source was fetched from one), the new size, the renderer, the cameras and the verification numbers.

Rendering. The state each stored frame shows (``StateLayout.frame_state``) is written into the simulator, never an
action: no physics step is taken, so nothing is generated again. The simulator side is a ``StateRenderer``; ``rerender``
picks it by the generator's simulator. Isaac Lab: ``tmg.evaluation.isaaclab_replay`` (the evaluation environment, the
scene state written with the environment's ``reset_to``, the camera terms read back). robosuite, below: every
step's state is restored in the environment the evaluation plays in
(``tmg.evaluation.rollout.scene_env``: the registered class of (task, scene), or the dataset's ``env_args`` with
``env_from_dataset``) with robomimic's ``reset_to`` and the observation is read back, so the cameras, the renderer
and the vertical flip are those of generation and evaluation (``tmg.evaluation.session.camera_frames``). A
demonstration with ``model_file`` loads that XML first (fixtures placed at reset live only there). One without it loads
the environment's own XML rebuilt for that demonstration from its stored states when the task says how
(``task.scene_model``, ``tmg.data.scene_model``: Square puts peg1 under the nut's final position), and otherwise restores
its states in a freshly reset environment.

Verification, before anything is written. For ``verify.frames`` evenly spaced steps of the verified demonstrations
(``verify.demos`` evenly spaced ones of those with and of those without ``model_file``; null = every demonstration)
the state is rendered at the SOURCE image size and compared with the stored frame (``verify.frames`` null = every step);
the mean absolute pixel difference and the fraction of identical pixel values are reported per camera. The run stops with the numbers when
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

import importlib
import json
import multiprocessing
import shutil
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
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
from tmg.core.workers import cap_simulator_workers, resolve_workers
from tmg.data.images import camera_obs_key
from tmg.evaluation.envs import resized_env_meta
from tmg.data.scene_model import SceneModelError, SceneModelSpec, rebuild_model

WORK_DIR = "rerender"                 # <output stem>.rerender/ next to the output
PLAN = "plan.json"
VERIFICATION = "verification.json"
RENDER_INFO = "render.json"           # what the render workers said about their cameras (``StateRenderer.describe``)
RERENDER_ATTR = "rerender"            # data.attrs key of the provenance record
MODEL_ATTR = "model_file"             # demo attribute holding the scene XML
FRAME_STATES = ("of_step", "before_step")


class RerenderError(RuntimeError):
    """The dataset cannot be rendered again faithfully (verification failed, inconsistent source, another plan)."""


class StateRenderer(Protocol):
    """Renders the cameras of stored simulator states at one image size (one per worker process)."""

    def start_demo(self, model: str | None, states: Sequence) -> None:
        """Prepare for the frame states of one demonstration (``StateLayout.states``): its scene XML, or None when the
        dataset stores none."""

    def render(self, state) -> dict[str, np.ndarray]:
        """``{camera: (H, W, 3) uint8}`` of one frame state (a flat array, or a nested mapping of arrays), as the
        dataset stores frames. A renderer may also have ``describe() -> dict`` (how its cameras produce the size;
        recorded in the output)."""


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
EnvArgsOf = Callable[[dict, Sequence[int]], dict]      # (env_args of the source, new image size) -> env_args of the output


def _text(value) -> str:
    """An hdf5 string attribute as str (h5py returns bytes for fixed-length ones)."""
    return value.decode() if isinstance(value, bytes) else str(value)


def _leaves(group: h5py.Group, prefix: tuple[str, ...] = ()) -> dict[tuple[str, ...], h5py.Dataset]:
    """``{path: dataset}`` of every dataset below an hdf5 group, in the file's order."""
    out = {}
    for key, item in group.items():
        out.update(_leaves(item, (*prefix, key)) if isinstance(item, h5py.Group) else {(*prefix, key): item})
    return out


def _nested(leaves: dict[tuple[str, ...], np.ndarray]) -> dict:
    """The nested mapping of ``{path: value}``."""
    out: dict = {}
    for path, value in leaves.items():
        node = out
        for key in path[:-1]:
            node = node.setdefault(key, {})
        node[path[-1]] = value
    return out


class GroupFrameStates(Sequence):
    """The frame states of one demonstration whose states are nested groups (Isaac Lab's recorder): item ``t`` is the
    nested mapping ``{group: {asset: {field: array}}}`` of frame ``t`` with a leading axis of one entry, the shape the
    recorder gives a state at reset and the simulator's ``reset_to`` takes."""

    def __init__(self, steps: dict[tuple[str, ...], np.ndarray], initial: dict[tuple[str, ...], np.ndarray] | None):
        self.steps, self.initial = steps, initial
        self._frames = len(next(iter(steps.values())))

    def __len__(self) -> int:
        return self._frames

    def __getitem__(self, t: int) -> dict:
        t = range(self._frames)[t]
        if self.initial is None:                    # frame t shows the state of step t
            return _nested({path: arr[t:t + 1] for path, arr in self.steps.items()})
        if t == 0:                                  # frame 0 shows the state at reset
            return _nested({path: arr[0:1] for path, arr in self.initial.items()})
        return _nested({path: arr[t - 1:t] for path, arr in self.steps.items()})      # frame t: the state step t started from


@dataclass(frozen=True)
class StateLayout:
    """Where a demonstration keeps the simulator state each of its stored frames was rendered from
    (``generator.replay.states``; the default is the robosuite generators' layout).

    ``steps`` names the per-step states: one ``(T, S)`` dataset (MimicGen, CP-Gen) or a group whose leaves have ``T``
    entries each (Isaac Lab's recorder: ``articulation`` / ``rigid_object`` / ``deformable_object`` / <asset> / <field>).
    ``frame_state`` says which state frame ``t`` shows: ``of_step`` the entry ``t`` (robomimic stores the state an
    observation was taken in); ``before_step`` the state step ``t`` started from, i.e. ``initial`` (the state at reset)
    for frame 0 and the entry ``t - 1`` after (Isaac Lab records the observation before the action and the state after
    it; the last entry, the state after the last action, has no frame)."""

    steps: str = "states"
    initial: str | None = None                # group of the state at reset; required by ``before_step``
    frame_state: str = "of_step"
    scene_attr: str | None = MODEL_ATTR       # demo attribute with the scene description (robosuite XML), or None

    def __post_init__(self):
        if self.frame_state not in FRAME_STATES:
            raise ValueError(f"replay.states.frame_state must be one of {FRAME_STATES}, got {self.frame_state!r}")
        if (self.frame_state == "before_step") != (self.initial is not None):
            raise ValueError("replay.states: frame_state before_step needs `initial` (the state at reset), and of_step takes none")

    @classmethod
    def from_mapping(cls, m: dict | None) -> StateLayout:
        m = dict(m or {})
        unknown = sorted(set(m) - {"steps", "initial", "frame_state", "scene_attr"})
        if unknown:
            raise ValueError(f"replay.states has unknown keys {unknown}")
        return cls(**m)

    def scene(self, demo: h5py.Group) -> str | None:
        """The scene description the demonstration stores (``scene_attr``), or None."""
        return _text(demo.attrs[self.scene_attr]) if self.scene_attr and self.scene_attr in demo.attrs else None

    def _groups(self, demo: h5py.Group, where: str) -> tuple[dict, dict | None]:
        """``(per-step leaves, reset leaves or None)`` as hdf5 datasets, checked against each other.

        Raises:
            RerenderError: the demonstration lacks the states, or its leaves disagree in keys or length.
        """
        if self.steps not in demo:
            raise RerenderError(f"{where} stores no simulator states ({self.steps!r}); it cannot be rendered again")
        steps = {(): demo[self.steps]} if isinstance(demo[self.steps], h5py.Dataset) else _leaves(demo[self.steps])
        lengths = {int(d.shape[0]) if d.ndim else 0 for d in steps.values()}
        if len(lengths) != 1:
            raise RerenderError(f"{where}: the per-step states under {self.steps!r} have {sorted(lengths)} entries"
                                if steps else f"{where}: {self.steps!r} holds no state")
        if self.initial is None:
            return steps, None
        if self.initial not in demo:
            raise RerenderError(f"{where} stores no state at reset ({self.initial!r}), which its first frame shows")
        initial = {(): demo[self.initial]} if isinstance(demo[self.initial], h5py.Dataset) else _leaves(demo[self.initial])
        if set(initial) != set(steps):
            differ = sorted("/".join(p) for p in set(initial) ^ set(steps))
            raise RerenderError(f"{where}: {self.initial!r} and {self.steps!r} do not hold the same state fields: {differ}")
        for path, d in initial.items():
            if d.ndim == 0 or d.shape[0] < 1 or d.shape[1:] != steps[path].shape[1:]:
                raise RerenderError(f"{where}: {self.initial}/{'/'.join(path)} has shape {d.shape}, the per-step states {steps[path].shape}")
        return steps, initial

    def frames(self, demo: h5py.Group, where: str = "demo") -> int:
        """How many frames the stored states cover (one per step)."""
        steps, _ = self._groups(demo, where)
        return len(next(iter(steps.values())))

    def states(self, demo: h5py.Group, where: str = "demo") -> Sequence:
        """The state of every frame, in memory: the ``(T, S)`` array itself for one flat dataset with ``of_step``, else a
        ``GroupFrameStates`` (item ``t``: nested mapping of arrays with a leading axis of one)."""
        steps, initial = self._groups(demo, where)
        if initial is None and set(steps) == {()}:
            return np.asarray(steps[()])
        return GroupFrameStates({p: np.asarray(d) for p, d in steps.items()}, None if initial is None else {p: np.asarray(d) for p, d in initial.items()})


@dataclass(frozen=True)
class Source:
    """What ``tmg rerender`` reads from the source file before any rendering."""

    path: Path
    md5: str
    bytes: int
    demos: tuple[str, ...]               # demo keys in index order
    with_model: frozenset[str]           # the demos that store their scene description (robosuite XML)
    cameras: tuple[str, ...]
    image_keys: dict[str, str]           # camera -> key in a demo's obs group
    image_size: tuple[int, int]          # (height, width) of the stored frames
    env_args: dict
    layout: StateLayout = field(default_factory=StateLayout)


@dataclass(frozen=True)
class VerifyLimits:
    """``verify`` block of the command config."""

    demos: int | None = None             # evenly spaced demos per group (with / without model_file); None = every demo
    frames: int | None = 4               # evenly spaced steps compared per verified demo; None = every step
    max_mean_abs_diff: float = 3.0       # per camera, mean over the verified demos (0-255 scale)
    max_demo_mean_abs_diff: float = 8.0  # per camera, any single demo
    skip_frames: tuple[int, ...] = ()    # frame indices never compared (a stored frame known not to show its state)

    @classmethod
    def from_mapping(cls, m: dict | None) -> VerifyLimits:
        m = dict(m or {})
        return cls(demos=None if m.get("demos") is None else int(m["demos"]), frames=None if m.get("frames", cls.frames) is None else int(m["frames"]) if "frames" in m else cls.frames,
                   max_mean_abs_diff=float(m.get("max_mean_abs_diff", cls.max_mean_abs_diff)),
                   max_demo_mean_abs_diff=float(m.get("max_demo_mean_abs_diff", cls.max_demo_mean_abs_diff)),
                   skip_frames=tuple(int(t) for t in (m.get("skip_frames") or ())))

    def as_plan(self) -> dict:
        """The limits as the plan and the verdict record them; ``skip_frames`` only when set, so plans made before it
        existed stay valid."""
        out = asdict(self)
        out["skip_frames"] = list(self.skip_frames)
        if not self.skip_frames:
            del out["skip_frames"]
        return out


def read_source(path: Path, layout: StateLayout | None = None) -> Source:
    """Read the demo list, cameras, stored image size and ``env_args`` of the source file and hash it.

    Raises:
        RerenderError: no cameras, a demonstration without the states of ``layout``, or frames of differing sizes.
    """
    path, layout = Path(path), layout or StateLayout()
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
            n_states = layout.frames(g, f"{path}: {key}")
            for cam in cameras:
                frames = g["obs"][image_keys[cam]]
                if len(frames) != n_states:
                    raise RerenderError(f"{path}: {key} has {len(frames)} {cam} frames and {n_states} states")
                sizes.add(tuple(int(v) for v in frames.shape[1:3]))
            if layout.scene(g) is not None:
                with_model.add(key)
        if len(sizes) != 1:
            raise RerenderError(f"{path}: frames of several sizes {sorted(sizes)}")
        env_args = json.loads(_text(data.attrs.get("env_args", "{}")))
    return Source(path=path, md5=file_md5(path), bytes=path.stat().st_size, demos=demos, with_model=frozenset(with_model),
                  cameras=cameras, image_keys=image_keys, image_size=next(iter(sizes)), env_args=env_args, layout=layout)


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


def identical_fraction(a: np.ndarray, b: np.ndarray) -> float:
    """Fraction of the pixel values (every channel of every pixel) that are equal in two uint8 frames.

    Raises:
        RerenderError: the shapes differ.
    """
    if a.shape != b.shape:
        raise RerenderError(f"rendered frame {a.shape} vs stored frame {b.shape}")
    return float((a == b).mean())


# ---- worker processes --------------------------------------------------------------------------------------------------
_RENDERER: StateRenderer | None = None     # the one renderer of this worker process


def _start_worker(factory: RendererFactory, image_size: tuple[int, int]) -> None:
    """Process initializer: build this worker's renderer."""
    global _RENDERER
    _RENDERER = factory(image_size)


def _verify_demos(source: str, keys: list[str], cameras: list[str], image_keys: dict[str, str], frames: int | None,
                  layout: StateLayout, skip_frames: tuple[int, ...] = ()) -> list[dict]:
    """Render ``frames`` evenly spaced frame states of each demo (None: every one) with this worker's renderer and compare
    them with the stored frames (never the ``skip_frames``); one row per demo: ``{"demo", "has_model", "frames", "mean_abs_diff": {camera: value},
    "identical_fraction": {camera: value}, "worst_frame": {camera: [step, mean abs diff]}, "seconds"}``."""
    rows = []
    with h5py.File(source, "r") as f:
        for key in keys:
            g = f["data"][key]
            started = time.monotonic()
            model, states = layout.scene(g), layout.states(g, key)
            _RENDERER.start_demo(model, states)
            steps = evenly_spaced([t for t in range(len(states)) if t not in skip_frames], frames)
            if not steps:
                raise RerenderError(f"{source}: {key} has no frame left to verify ({len(states)} frames, skip_frames {list(skip_frames)})")
            diffs, same = {cam: [] for cam in cameras}, {cam: [] for cam in cameras}
            for t in steps:
                rendered = _RENDERER.render(states[t])
                for cam in cameras:
                    stored = g["obs"][image_keys[cam]][t]
                    diffs[cam].append(mean_abs_diff(rendered[cam], stored))
                    same[cam].append(identical_fraction(rendered[cam], stored))
            rows.append({"demo": key, "has_model": model is not None, "frames": len(steps),
                         "mean_abs_diff": {cam: float(np.mean(v)) for cam, v in diffs.items()},
                         "identical_fraction": {cam: float(np.mean(v)) for cam, v in same.items()},
                         "worst_frame": {cam: [int(steps[int(np.argmax(v))]), float(np.max(v))] for cam, v in diffs.items()},
                         "seconds": time.monotonic() - started})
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


def _render_chunk(source: str, chunk_file: str, keys: list[str], cameras: list[str], image_keys: dict[str, str],
                  layout: StateLayout) -> dict:
    """Render every frame state of the chunk's demos with this worker's renderer into ``chunk_file`` (``data/<demo>/obs/
    <image key>``, one demo in memory at a time; ``.part`` until complete). Returns ``{"chunk", "demos", "steps",
    "seconds", "render"}`` (``render``: the renderer's ``describe()``, or None)."""
    chunk_file = Path(chunk_file)
    part = part_file(chunk_file)
    steps, started = 0, time.monotonic()
    with h5py.File(source, "r") as f, h5py.File(part, "w") as out:
        for key in keys:
            g = f["data"][key]
            states = layout.states(g, key)
            _RENDERER.start_demo(layout.scene(g), states)
            frames: dict[str, np.ndarray] = {}
            for t in range(len(states)):
                for cam, frame in _RENDERER.render(states[t]).items():
                    if cam not in frames:
                        frames[cam] = np.empty((len(states), *frame.shape), dtype=np.uint8)
                    frames[cam][t] = frame
            obs = out.create_group(f"data/{key}/obs")
            for cam in cameras:
                stored = g["obs"][image_keys[cam]]
                copy_attrs(stored, obs.create_dataset(image_keys[cam], data=frames[cam], **storage_like(stored, frames[cam].shape)))
            steps += len(states)
    part.replace(chunk_file)
    describe = getattr(_RENDERER, "describe", None)
    return {"chunk": chunk_file.name, "demos": len(keys), "steps": steps, "seconds": time.monotonic() - started,
            "render": describe() if describe else None}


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
        if all("identical_fraction" in r for r in rows):
            by_camera[cam]["identical_fraction"] = float(np.mean([r["identical_fraction"][cam] for r in rows]))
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
               "frames_per_demo": limits.frames, "by_camera": by_camera, "failed_demos": failed, "limits": limits.as_plan()}
    return {**verdict, "by_group": by_group} if by_group else verdict


def describe_verification(v: dict) -> str:
    """One line per camera: the numbers ``tmg rerender`` prints and puts into its error."""
    lines = [f"{cam}: mean abs pixel diff {c['mean']:.2f} (limit {v['limits']['max_mean_abs_diff']}), worst demo "
             f"{c['worst_demo']} {c['max_demo']:.2f} (limit {v['limits']['max_demo_mean_abs_diff']})"
             + (f", identical pixel values {100 * c['identical_fraction']:.1f} %" if "identical_fraction" in c else "")
             for cam, c in v["by_camera"].items()]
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
    tasks = [(str(source.path), batch, list(source.cameras), source.image_keys, limits.frames, source.layout, limits.skip_frames) for batch in batches(keys, chunk)]
    rows = [row for result in run_tasks(_verify_demos, tasks, factory=factory, image_size=source.image_size, workers=workers,
                                        in_process=in_process) for row in result]
    rows.sort(key=lambda r: source.demos.index(r["demo"]))
    verdict = judge_verification(rows, source.cameras, limits)
    verdict["demo_rows"] = rows       # per demo: both measures, the worst frame and the seconds (verification.json; not in the output record)
    size = "x".join(str(v) for v in source.image_size)
    print(f"[tmg] verification: {verdict['demos']} demos ({verdict['demos_without_model_file']} without model_file), "
          f"{'every frame' if limits.frames is None else f'{limits.frames} frames each'}, stored states rendered at {size} vs the stored frames\n{describe_verification(verdict)}",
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
    ``scene_model`` (``SceneModelSpec.as_dict``) is part of it only when set, and the source's state layout only when it is
    not the default one, so plans made without them stay valid."""
    plan = {"source": {"file": source.path.name, "md5": source.md5, "bytes": source.bytes, "image_size": list(source.image_size)},
            "image_size": [int(v) for v in image_size], "renderer": str(renderer), "cameras": list(source.cameras),
            "verify": limits.as_plan(), "chunks": [{"name": chunk_name(i), "demos": keys} for i, keys in enumerate(batches(list(source.demos), chunk))]}
    if source.layout != StateLayout():
        plan["states"] = asdict(source.layout)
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


def merge(source: Source, work: Path, plan: dict, output: Path, record: dict, env_args_of: EnvArgsOf | None = resized_env_meta) -> dict:
    """Write ``output``: the source file with the chunks' frames in place of its camera images, ``env_args_of(env_args,
    image size)`` as ``env_args`` (default: robosuite's camera size in ``env_kwargs``; None: copied as it is) and ``record`` as ``data.attrs["rerender"]``. Returns
    ``{"demos", "steps", "image_shape"}``."""
    part = part_file(output)
    chunk_files = [h5py.File(work / CHUNKS_DIR / c["name"], "r") for c in plan["chunks"]]
    try:
        replacements = {f"/data/{key}/obs/{source.image_keys[cam]}": f["data"][key]["obs"][source.image_keys[cam]]
                        for f, c in zip(chunk_files, plan["chunks"]) for key in c["demos"] for cam in source.cameras}
        with h5py.File(source.path, "r") as src, h5py.File(part, "w") as out:
            copy_replacing(src, out, replacements)
            data = out["data"]
            if source.env_args and env_args_of is not None:
                data.attrs["env_args"] = json.dumps(env_args_of(source.env_args, plan["image_size"]), indent=4)
            data.attrs[RERENDER_ATTR] = json.dumps(record, sort_keys=True)
            steps = sum(len(data[key]["obs"][source.image_keys[source.cameras[0]]]) for key in source.demos)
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
                  in_process: bool = False, scene_model: dict | None = None, layout: StateLayout | None = None,
                  env_args_of: EnvArgsOf | None = resized_env_meta, max_chunks: int | None = None,
                  notes: dict | None = None) -> dict:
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
        layout: where the source keeps the state of each frame (default: the robosuite layout).
        env_args_of: the output's ``env_args`` from the source's and the new image size (default: robosuite's camera
            size in ``env_kwargs``); None copies them.
        notes: what a reader of the output must know beyond the numbers (e.g. stored frames that were not verified and
            why); written as ``notes`` of the output's ``rerender`` record.
        max_chunks: check runs: verify, render at most this many of the missing chunks and stop before the merge (the
            chunks stay in the work folder and a later run continues with the rest); None renders all and merges.

    Returns:
        The summary written to ``<output stem>.DATASET.json``; for a ``max_chunks`` run that left chunks to render,
        ``{"path": None, "partial": {...}}`` (the chunks done, their demos, steps and seconds, the verification).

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
    source = read_source(source_path, layout)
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
    if max_chunks is not None:
        todo = todo[:max(0, int(max_chunks))]
    tasks = [(str(source.path), str(work / CHUNKS_DIR / c["name"]), c["demos"], list(source.cameras), source.image_keys, source.layout)
             for c in todo]
    rendered = []
    for n, done in enumerate(run_tasks(_render_chunk, tasks, factory=factory, image_size=image_size, workers=workers,
                                       in_process=in_process), start=1):
        rendered.append(done)
        if done.get("render") and not (work / RENDER_INFO).exists():
            write_json(work / RENDER_INFO, done["render"])
        print(f"[tmg]   {done['chunk']}: {done['demos']} demos, {done['steps']} steps in {done['seconds']:.0f} s "
              f"({done['seconds'] / max(1, done['demos']):.1f} s per demo; {n}/{len(todo)})", flush=True)
    missing = [c["name"] for c in plan["chunks"] if not (work / CHUNKS_DIR / c["name"]).exists()]
    if missing:        # only a max_chunks run gets here: every other run rendered all chunks or raised
        partial = {"chunks": [d["chunk"] for d in rendered], "demos": sum(d["demos"] for d in rendered),
                   "steps": sum(d["steps"] for d in rendered), "seconds": sum(d["seconds"] for d in rendered),
                   "chunks_left": len(missing), "work": str(work),
                   "verification": {k: verdict[k] for k in ("demos", "frames_per_demo", "by_camera") if k in verdict}}
        print(f"[tmg] rerender stopped after {len(rendered)} chunks (max_chunks); {len(missing)} left, nothing merged: {work}", flush=True)
        return {"path": None, "partial": partial}

    render_info = read_json(work / RENDER_INFO) if (work / RENDER_INFO).exists() else None
    record = {**{k: plan[k] for k in ("image_size", "renderer", "cameras", "scene_model", "states") if k in plan},
              **({"render": render_info} if render_info else {}), **({"notes": notes} if notes else {}),
              "source": {**plan["source"], "hub": source_hub(source.path)},
              "verification": {**{k: verdict[k] for k in ("demos", "demos_without_model_file", "frames_per_demo", "by_camera", "by_group")
                                  if k in verdict},
                               **({"skip_frames": list(limits.skip_frames)} if limits.skip_frames else {})},
              "revision": code_revision()}
    stats = merge(source, work, plan, output, record, env_args_of)
    summary = {"path": str(output), **stats, "rerender": {**record, "source": {**record["source"], "path": str(source.path)}}}
    write_json(summary_path, summary)
    if not keep_chunks:
        shutil.rmtree(work)
    print(f"[tmg] rerender {output}: {stats['demos']} demos, {stats['steps']} steps, images {stats['image_shape']}", flush=True)
    return summary


@dataclass(frozen=True)
class ReplayBackend:
    """The simulator side of ``tmg rerender`` for one composed config (``REPLAY_BACKENDS``)."""

    factory: RendererFactory            # builds a worker's ``StateRenderer`` for an image size
    renderer: str | None                # the renderer this process draws with; must be the command's ``renderer``
    layout: StateLayout                 # where the generator's datasets keep the state of each frame
    env_args_of: EnvArgsOf | None       # the output's ``env_args`` (None: the source's, unchanged)


def replay_layout(plain: dict) -> StateLayout:
    """``generator.replay.states`` of a composed config (absent: the robosuite layout)."""
    return StateLayout.from_mapping((plain["generator"].get("replay") or {}).get("states"))


def robosuite_backend(plain: dict) -> ReplayBackend:
    """MimicGen and CP-Gen: the evaluation environment of ``tmg eval`` (the registered scene class, or the source's own
    ``env_args`` with ``env_from_dataset``), the container's renderer (``TMG_RENDER``), camera size in ``env_kwargs``."""
    env_plain = {**plain, "dataset": str(plain["source"]) if plain.get("env_from_dataset") else None}
    return ReplayBackend(factory=EnvRendererFactory(env_plain), renderer=egl.renderer(), layout=replay_layout(plain),
                         env_args_of=resized_env_meta)


# generator.simulator -> "module:function" taking the composed config (plain) and returning its ReplayBackend; imported
# only when used, and importable without the simulator (the factory starts it inside the worker processes)
REPLAY_BACKENDS = {"robosuite": "tmg.data.rerender:robosuite_backend",
                   "isaaclab": "tmg.evaluation.isaaclab_replay:isaaclab_backend"}


def replay_backend(plain: dict) -> ReplayBackend:
    """The backend of the composed config's generator.

    Raises:
        RerenderError: no backend draws stored states for that simulator.
    """
    simulator = str(plain["generator"].get("simulator") or "robosuite")
    if simulator not in REPLAY_BACKENDS:
        raise RerenderError(f"generator {plain['generator'].get('name')!r} simulates in {simulator!r}; tmg rerender has backends for {sorted(REPLAY_BACKENDS)}")
    module, _, function = REPLAY_BACKENDS[simulator].partition(":")
    return getattr(importlib.import_module(module), function)(plain)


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
    backend = replay_backend(plain)
    if backend.renderer != str(plain["renderer"]):
        raise RerenderError(f"this process renders with {backend.renderer!r}, the command asks for {plain['renderer']!r}; "
                            f"start it through `make rerender` in the simulator image ({egl.RENDER_ENV} for the robosuite images)")
    if not source.exists():
        raise FileNotFoundError(f"source dataset {source} does not exist (fetch or build it with `tmg dataset` first)")
    with h5py.File(source, "r") as f:
        stored = json.loads(_text(f["data"].attrs.get("cameras", "[]")))
    if stored != [str(c) for c in observation["cameras"]]:
        raise RerenderError(f"{source} stores the cameras {stored}, observation={observation['name']} names {observation['cameras']}")
    cluster, generator = plain["cluster"], plain["generator"]
    scene_model = SceneModelSpec.from_mapping(plain["task"].get("scene_model"))   # refuses a malformed block before any work
    workers, explained = resolve_workers(plain.get("workers", "auto"), int(cluster.get("max_workers", 16)))
    # one render process of an Isaac Lab generator is one Isaac Sim: the same cap as its chunk processes
    workers, explained = cap_simulator_workers(workers, explained, str(generator.get("simulator") or ""), cluster,
                                               requested=plain.get("workers"), default_cap=generator.get("default_max_workers"))
    print(f"[tmg] rerender workers: {explained}", flush=True)
    # a task whose stored frames do not all show their state says which and why (task.replay.stale_frames): those frames are
    # left out of the verification, drawn from their state like every other frame, and the output's record says so
    stale = dict((plain["task"].get("replay") or {}).get("stale_frames") or {})
    verify = {**(plain.get("verify") or {}), **({"skip_frames": stale["frames"]} if stale.get("frames") else {})}
    notes = {"stale_source_frames": stale} if stale.get("frames") else None
    summary = rerender_file(source, output, image_size=observation["image_size"], renderer=backend.renderer,
                            factory=backend.factory, workers=workers, chunk=int(plain["chunk"]),
                            limits=VerifyLimits.from_mapping(verify), notes=notes, overwrite=bool(plain.get("overwrite", False)),
                            keep_chunks=bool(plain.get("keep_chunks", False)),
                            scene_model=scene_model.as_dict() if scene_model else None, layout=backend.layout,
                            env_args_of=backend.env_args_of, max_chunks=plain.get("max_chunks"))
    if summary.get("path") is None:         # a max_chunks check run: nothing was merged, so there is no dataset to describe
        return summary
    dump_yaml(plain, sidecar(output, RESOLVED_CONFIG))
    write_provenance(output.parent, extra={"command": "rerender", "output": str(output), "source": str(source)})
    return summary
