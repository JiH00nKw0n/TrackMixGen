"""In-memory frame dataset shared by every policy backend.

The common hdf5 (``tmg.data.dataset``) is loaded once into RAM (``TrajectoryStore``): the images of a camera are
one uint8 array (all steps, H, W, 3) with the demos back to back, read with the decompression on several threads
(``tmg.data.h5read``); robot state and actions are float32 per demo. ``FrameDataset`` indexes every (demo, step)
pair and builds one LeRobot-style item per step:

    observation.images.<camera>   (n_obs, 3, H, W) uint8        frames at ``obs_delta`` offsets, edge-padded
    observation.state             (n_obs, D) float32            the robot state
    observation.environment_state (n_obs, E) float32            the object state; only in low-dim datasets
    action                        (horizon, A) float32          actions at ``action_delta`` offsets, edge-padded
    action_is_pad                 (horizon,) bool               True where the offset fell outside the demo
    index, episode_index, frame_index                           ints (for logging)
    task                          str                           the task instruction, when the dataset was given one (π0)

Offsets follow LeRobot's ``observation_delta_indices`` / ``action_delta_indices`` convention (0 is the
current step; negative offsets look back). Padding repeats the first or last frame of the demo, as
LeRobot's dataset does. Images are converted to float in [0, 1] by the training loop, one batch at a time, not
here, so the whole dataset fits in memory as uint8 (1,000 demos x 200 steps x 2 cameras: about 8.5 GB at 84x84,
61 GiB at 224x224) and nothing between the read and the first batch holds a second copy of it.

``collate`` stacks items into torch tensors and ``to_device`` moves a batch; ``compute_stats`` gives the
per-key statistics the LeRobot normalizers expect (``min``, ``max``, ``mean``, ``std``; images per channel on
the [0, 1] scale with shape (3, 1, 1), from value counts of the uint8 frames: ``channel_stats``). numpy only;
torch is imported lazily so the module is testable without it.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np

from tmg.core.features import ACTION, ACTION_IS_PAD, ENV_STATE, STATE, TASK, image_feature, is_image_key
from tmg.core.layout import indexed_keys
from tmg.data.h5read import read_datasets
from tmg.data.images import camera_obs_key

BYTE_VALUES = 256                  # distinct values of a uint8 channel
STATS_BLOCK_BYTES = 256 * 2**20    # frames gathered at a time for the image statistics


@dataclass
class TrajectoryStore:
    """Every demo of a common hdf5 held in RAM."""

    frames: dict[str, np.ndarray]                # camera -> (all steps, H, W, 3) uint8, the demos back to back
    state: list[np.ndarray]                      # per-demo (T, D) float32
    actions: list[np.ndarray]                    # per-demo (T, A) float32
    lengths: np.ndarray                          # (N,) steps per demo
    cameras: list[str]
    attrs: dict = field(default_factory=dict)
    env_state: list[np.ndarray] | None = None    # per-demo (T, E) float32 object state (low-dim datasets), else None

    @classmethod
    def load(cls, path: Path, *, cameras: Sequence[str] | None = None, action_key: str = "actions",
             demos: Iterable[str] | None = None, workers: int = 1) -> TrajectoryStore:
        """Read a dataset file.

        Args:
            path: the common hdf5.
            cameras: cameras to load (default: all listed in ``data.attrs['cameras']``).
            action_key: ``actions`` (the method's label), ``actions_executed`` or ``actions_pre_noise``.
            demos: demo keys to load (default: all, in index order).
            workers: threads that decompress the image chunks (``tmg.data.h5read.read_datasets``).

        Raises:
            ValueError: a camera of a demo does not have one frame per action.
        """
        state, actions = [], []
        env_state: list[np.ndarray] | None = None
        with h5py.File(path, "r") as f:
            data = f["data"]
            attrs = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in data.attrs.items()}
            cams = list(cameras) if cameras is not None else list(json.loads(attrs.get("cameras", "[]")))
            groups = [data[key] for key in (list(demos) if demos is not None else indexed_keys(data.keys()))]
            if json.loads(attrs.get("object_state_keys", "[]")):
                env_state = []
            for g in groups:
                state.append(np.asarray(g["obs"]["robot_state"], dtype=np.float32))
                if env_state is not None:
                    env_state.append(np.asarray(g["obs"]["object_state"], dtype=np.float32))
                actions.append(np.asarray(g[action_key], dtype=np.float32))
            lengths = np.asarray([len(a) for a in actions], dtype=np.int64)
            starts = demo_starts(lengths)
            frames: dict[str, np.ndarray] = {}
            reads = []
            for cam in cams if groups else ():
                # the dataset stores a camera under the generator's own obs key: MimicGen "<cam>_image", Isaac Lab "<cam>"
                sets = [g["obs"][camera_obs_key(g["obs"], cam)] for g in groups]
                short = next((d for d, n in zip(sets, lengths) if d.shape[0] != n), None)
                if short is not None:
                    raise ValueError(f"{path}: {short.name} has {short.shape[0]} frames for a demo of other length")
                frames[cam] = np.empty((int(lengths.sum()), *sets[0].shape[1:]), dtype=np.uint8)
                reads += [(d, frames[cam][s:s + n]) for d, s, n in zip(sets, starts, lengths)]
            read_datasets(reads, workers)
        return cls(frames=frames, state=state, actions=actions, lengths=lengths, cameras=cams if groups else [],
                   attrs=attrs, env_state=env_state)

    @property
    def starts(self) -> np.ndarray:
        """(N,) index of every demo's first step in the back-to-back order of ``frames``."""
        return demo_starts(self.lengths)

    def demo_frames(self, cam: str, demo: int) -> np.ndarray:
        """The (T, H, W, 3) frames of one demo: a view into ``frames[cam]``."""
        start = int(self.starts[demo])
        return self.frames[cam][start:start + int(self.lengths[demo])]

    @property
    def num_demos(self) -> int:
        return len(self.lengths)

    @property
    def num_frames(self) -> int:
        return int(self.lengths.sum())

    @property
    def nbytes(self) -> int:
        """Bytes of the arrays held (images, states, actions)."""
        vectors = [*self.state, *self.actions, *(self.env_state or [])]
        return sum(int(a.nbytes) for a in [*self.frames.values(), *vectors])

    @property
    def state_dim(self) -> int:
        return int(self.state[0].shape[1]) if self.state else 0

    @property
    def action_dim(self) -> int:
        return int(self.actions[0].shape[1]) if self.actions else 0

    @property
    def env_state_dim(self) -> int:
        """Width of the object state, 0 when the dataset has none (image datasets)."""
        return int(self.env_state[0].shape[1]) if self.env_state else 0

    @property
    def image_shape(self) -> tuple[int, int, int] | None:
        """(H, W, 3) of the first camera, or None without cameras."""
        if not self.cameras:
            return None
        return tuple(int(v) for v in self.frames[self.cameras[0]].shape[1:])


def demo_starts(lengths: np.ndarray) -> np.ndarray:
    """(N,) index of every demo's first step when the demos of ``lengths`` steps lie back to back."""
    lengths = np.asarray(lengths, dtype=np.int64)
    return np.cumsum(lengths) - lengths


def padded_indices(t: int, length: int, deltas: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Step indices ``t + delta`` clipped into ``[0, length)`` and a mask of the clipped (padded) ones."""
    raw = t + np.asarray(deltas, dtype=np.int64)
    clipped = np.clip(raw, 0, length - 1)
    return clipped, raw != clipped


class FrameDataset:
    """One item per (demo, step) with temporal stacking by delta offsets (see the module docstring)."""

    def __init__(self, store: TrajectoryStore, *, obs_delta: Sequence[int] | None = (0,), action_delta: Sequence[int] = (0,),
                 drop_n_last_frames: int = 0, task: str | None = None):
        """Args:
            store: the loaded trajectories.
            obs_delta: offsets of the observation frames relative to the current step (LeRobot convention); None
                means a single frame without a time axis (policies whose config has no observation deltas, e.g. π0).
            action_delta: offsets of the action targets.
            drop_n_last_frames: do not start items on the last n steps of a demo (LeRobot's sampler option).
            task: language instruction attached to every item as ``task`` (π0); None adds no key.
        """
        self.store = store
        self.obs_delta = None if obs_delta is None else tuple(int(d) for d in obs_delta)
        self.task = task
        self.action_delta = tuple(int(d) for d in action_delta)
        self._start_of = store.starts
        self._demo_of = np.concatenate([np.full(max(n - drop_n_last_frames, 0), i, dtype=np.int64)
                                        for i, n in enumerate(store.lengths)]) if store.num_demos else np.zeros(0, np.int64)
        self._step_of = np.concatenate([np.arange(max(n - drop_n_last_frames, 0), dtype=np.int64)
                                        for n in store.lengths]) if store.num_demos else np.zeros(0, np.int64)
        self._global_index = self._start_of[self._demo_of] + self._step_of

    def __len__(self) -> int:
        return len(self._demo_of)

    def __getitem__(self, i: int) -> dict:
        """The item of flat index ``i`` as numpy arrays (keys in the module docstring)."""
        d, t = int(self._demo_of[i]), int(self._step_of[i])
        n = int(self.store.lengths[d])
        obs_idx, _ = padded_indices(t, n, self.obs_delta if self.obs_delta is not None else (0,))
        act_idx, act_pad = padded_indices(t, n, self.action_delta)
        frame_idx = int(self._start_of[d]) + obs_idx
        item = {image_feature(cam): np.ascontiguousarray(self.store.frames[cam][frame_idx].transpose(0, 3, 1, 2))
                for cam in self.store.cameras}
        item[STATE] = self.store.state[d][obs_idx]
        if self.store.env_state is not None:
            item[ENV_STATE] = self.store.env_state[d][obs_idx]
        if self.obs_delta is None:                       # single frame: drop the time axis
            item = {k: v[0] for k, v in item.items()}
        if self.task is not None:
            item[TASK] = self.task
        item[ACTION] = self.store.actions[d][act_idx]
        item[ACTION_IS_PAD] = act_pad
        item["index"], item["episode_index"], item["frame_index"] = int(self._global_index[i]), d, t
        return item

    def batches(self, batch_size: int, rng: np.random.Generator):
        """Endless generator of index arrays: uniform shuffles of the whole index, cut into batches."""
        n = len(self)
        while True:
            perm = rng.permutation(n)
            for s in range(0, n - batch_size + 1, batch_size):
                yield perm[s:s + batch_size]


def collate(items: Sequence[dict]):
    """Stack items into a batch of torch tensors (images uint8, floats float32, pads bool, ints int64)."""
    import torch

    out = {}
    for key in items[0]:
        vals = [it[key] for it in items]
        if isinstance(vals[0], str):
            out[key] = list(vals)
        elif isinstance(vals[0], (int, np.integer)):
            out[key] = torch.as_tensor(np.asarray(vals, dtype=np.int64))
        else:
            out[key] = torch.from_numpy(np.stack(vals))
    return out


def image_to_float(key: str, value):
    """``value`` as float32 in [0, 1] when it is a uint8 image tensor under an ``observation.images.<cam>`` key, else as is."""
    import torch

    if is_image_key(key) and isinstance(value, torch.Tensor) and value.dtype == torch.uint8:
        return value.float() / 255.0
    return value


def images_to_float(batch: dict) -> dict:
    """A copy of ``batch`` with every uint8 image tensor converted by ``image_to_float``."""
    return {key: image_to_float(key, v) for key, v in batch.items()}


def to_device(batch: dict, device, *, images_to_float: bool = True) -> dict:
    """Move a collated batch to ``device``; uint8 images become float32 in [0, 1] when requested."""
    import torch

    out = {}
    for key, v in batch.items():
        if not isinstance(v, torch.Tensor):
            out[key] = v
            continue
        v = v.to(device, non_blocking=True)
        out[key] = image_to_float(key, v) if images_to_float else v
    return out


def channel_stats(frames: np.ndarray, indices: np.ndarray | None = None) -> dict:
    """``min``, ``max``, ``mean`` and ``std`` per channel of uint8 ``(N, H, W, C)`` frames on the [0, 1] scale.

    The values of every channel are counted (256 bins) over blocks of ``STATS_BLOCK_BYTES`` and the statistics follow
    from the counts in float64, so no float copy of the frames is made and the memory in use is one block. The counts
    are exact for any number of pixels (a float32 running sum of [0, 1] values stops growing at 2**24).

    Args:
        frames: the frames, uint8.
        indices: the frames to use (default: all).

    Returns:
        ``{"min", "max", "mean", "std"}`` as float32 arrays of shape (C, 1, 1); ``std`` is the population value.
    """
    if frames.dtype != np.uint8:
        raise TypeError(f"channel_stats counts uint8 values, got {frames.dtype}")
    channels = frames.shape[-1]
    order = np.arange(len(frames)) if indices is None else np.asarray(indices)
    per_block = max(1, STATS_BLOCK_BYTES // max(int(np.prod(frames.shape[1:])), 1))
    counts = np.zeros((channels, BYTE_VALUES), dtype=np.int64)
    for s in range(0, len(order), per_block):
        block = frames[s:s + per_block] if indices is None else frames[order[s:s + per_block]]
        for c in range(channels):
            counts[c] += np.bincount(block[..., c].ravel(), minlength=BYTE_VALUES)
    values = np.arange(BYTE_VALUES, dtype=np.float64) / (BYTE_VALUES - 1)
    total = counts.sum(axis=1)
    mean = counts @ values / total
    std = np.sqrt((counts * (values[None] - mean[:, None]) ** 2).sum(axis=1) / total)
    seen = counts > 0
    lowest, highest = values[seen.argmax(axis=1)], values[BYTE_VALUES - 1 - seen[:, ::-1].argmax(axis=1)]
    return {k: v.astype(np.float32).reshape(channels, 1, 1) for k, v in
            {"min": lowest, "max": highest, "mean": mean, "std": std}.items()}


def compute_stats(store: TrajectoryStore, *, max_image_frames: int = 20000, seed: int = 0) -> dict:
    """Per-key statistics in the format LeRobot's normalizers read.

    Args:
        store: the loaded trajectories.
        max_image_frames: images are sampled (uniformly over all frames) up to this many per camera.
        seed: sampling seed.

    Returns:
        ``{key: {"min", "max", "mean", "std"}}`` as float32 arrays; vector keys have shape (D,), images (3, 1, 1)
        on the [0, 1] scale. Vector keys also carry ``q01`` and ``q99``, their 1st and 99th percentiles over all
        frames, which LeRobot's QUANTILES normalization reads (π0.5 maps q01..q99 to [-1, 1]).
    """
    def vec_stats(arr: np.ndarray) -> dict:
        q01, q99 = np.percentile(arr, [1.0, 99.0], axis=0)
        return {"min": arr.min(0).astype(np.float32), "max": arr.max(0).astype(np.float32),
                "mean": arr.mean(0).astype(np.float32), "std": arr.std(0).astype(np.float32),
                "q01": q01.astype(np.float32), "q99": q99.astype(np.float32)}

    stats = {STATE: vec_stats(np.concatenate(store.state)), ACTION: vec_stats(np.concatenate(store.actions))}
    if store.env_state is not None:
        stats[ENV_STATE] = vec_stats(np.concatenate(store.env_state))
    rng = np.random.default_rng(seed)
    for cam in store.cameras:
        frames = store.frames[cam]
        sample = np.sort(rng.choice(len(frames), size=max_image_frames, replace=False)) if len(frames) > max_image_frames else None
        stats[image_feature(cam)] = channel_stats(frames, sample)
    return stats
