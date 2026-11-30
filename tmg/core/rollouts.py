"""Per-step records of evaluation rollouts: ``<eval output>/rollouts/episode_%06d.npz`` (numpy only).

``tmg eval`` writes one file per played scene when ``rollouts.record`` is on, and the curators that learn from policy
rollouts (``tmg.data.curation.demo_score``) read them. One file holds the low-dimensional state the simulator returned at
every step the policy acted on, in the key order of ``keys``, and whether the episode succeeded::

    states   (T, D) float32     the observation keys of ``keys`` concatenated, one row per policy step
    success  ()     bool        the task predicate at the end of the episode
    keys     (K,)   str         the observation keys, in concatenation order
    reset_index, checkpoint     which scene, which checkpoint
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROLLOUTS_DIR = "rollouts"
EPISODE_FORMAT = "episode_{:06d}.npz"


@dataclass
class Rollout:
    """One recorded episode."""
    states: np.ndarray           # (T, D)
    success: bool
    keys: list[str]
    reset_index: int


def task_state_keys(task: dict, groups) -> list[str]:
    """The observation keys of the task's state groups in order, e.g. ``["robot_state", "object_state"]`` gives the
    task's ``robot_state`` keys followed by its ``object_state`` keys.

    Raises:
        KeyError: the task config has no such group, or the groups hold no key.
    """
    keys = []
    for group in groups or []:
        if task.get(group) is None:
            raise KeyError(f"task {task.get('name')!r} has no {group!r} keys (asked for the state groups {list(groups)})")
        keys.extend(str(k) for k in task[group])
    if not keys:
        raise KeyError(f"state groups {list(groups or [])} of task {task.get('name')!r} hold no observation key")
    return keys


def state_row(obs: dict, keys: list[str]) -> np.ndarray:
    """The observation keys of one step concatenated in order (float32, flat).

    Raises:
        KeyError: the observation lacks one of the keys.
    """
    missing = [k for k in keys if k not in obs]
    if missing:
        raise KeyError(f"observation has no key {missing}; it has {sorted(obs)}")
    return np.concatenate([np.asarray(obs[k], dtype=np.float32).reshape(-1) for k in keys])


def episode_file(folder: Path, reset_index: int) -> Path:
    """``<folder>/rollouts/episode_%06d.npz`` of one scene of an evaluation output folder."""
    return Path(folder) / ROLLOUTS_DIR / EPISODE_FORMAT.format(int(reset_index))


def write_rollout(folder: Path, *, reset_index: int, states: list, success: bool, keys: list[str], checkpoint: str) -> Path:
    """Write one episode under the evaluation output ``folder`` (``.part`` then rename); returns the path."""
    path = episode_file(folder, reset_index)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    rows = np.stack(states).astype(np.float32) if len(states) else np.zeros((0, 0), np.float32)
    with open(part, "wb") as f:
        np.savez(f, states=rows, success=np.bool_(success), keys=np.array(list(keys)), reset_index=np.int64(reset_index),
                 checkpoint=np.array(str(checkpoint)))
    part.replace(path)
    return path


def read_rollouts(folder: Path) -> list[Rollout]:
    """Every recorded episode of an evaluation output folder, by scene index; episodes without a step are skipped.

    Raises:
        FileNotFoundError: the folder holds no recorded rollout (the evaluation ran without ``rollouts.record=true``).
    """
    files = sorted((Path(folder) / ROLLOUTS_DIR).glob("episode_*.npz"))
    if not files:
        raise FileNotFoundError(f"no recorded rollouts under {Path(folder) / ROLLOUTS_DIR}; evaluate the checkpoint with "
                                f"rollouts.record=true")
    out = []
    for path in files:
        with np.load(path) as z:
            states = np.asarray(z["states"], dtype=np.float32)
            if len(states):
                out.append(Rollout(states=states, success=bool(z["success"]), keys=[str(k) for k in z["keys"]],
                                   reset_index=int(z["reset_index"])))
    return out
