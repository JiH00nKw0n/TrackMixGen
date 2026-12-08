"""Per-step records of evaluation rollouts: ``<eval output>/rollouts/episode_%06d.npz`` (numpy only).

``tmg eval`` writes one file per played scene when ``rollouts.record`` is on, and the curators that learn from policy
rollouts (``tmg.data.curation.demo_score``) read them. One file holds the low-dimensional state the simulator returned at
every step the policy acted on, in the key order of ``keys``, and whether the episode succeeded::

    states   (T, D) float32     the observation keys of ``keys`` concatenated, one row per policy step
    success  ()     bool        the task predicate at the end of the episode
    keys     (K,)   str         the observation keys, in concatenation order
    reset_index, checkpoint     which scene, which checkpoint
    sim_states (T, S) float64   with ``rollouts.sim_states``: the simulator state at each of those steps (MuJoCo
                                ``get_state`` flattened: time, qpos, qvel), from which object poses and joints are read
    actions  (T, A) float32     with ``rollouts.sim_states``: the action the policy returned at each step
    split                       the scene's split in its scene file (val | test)
    resets                      the scene file the scene came from
    dataset                     the dataset the checkpoint was trained on (``dataset.path`` of its run), "" when unknown

``split``, ``resets`` and ``dataset`` let a reader refuse rollouts it must not learn from: rollouts of the test scenes
of the final table, or of a policy trained on another dataset (``check_rollouts``). ``missing_rollouts`` compares the
recorded files with the episode log, since a rerun of a finished evaluation plays no scene and records none.
"""
from __future__ import annotations

from dataclasses import dataclass, field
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
    meta: dict = field(default_factory=dict)   # split, resets, dataset, checkpoint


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


META_KEYS = ("split", "resets", "dataset", "checkpoint")
TEST_SPLIT = "test"


def write_rollout(folder: Path, *, reset_index: int, states: list, success: bool, keys: list[str], checkpoint: str,
                  split: str = "", resets: str = "", dataset: str = "", sim_states: list | None = None,
                  actions: list | None = None) -> Path:
    """Write one episode under the evaluation output ``folder`` (``.part`` then rename); returns the path. ``split``,
    ``resets`` and ``dataset`` are the scene's split, its scene file and the dataset the checkpoint was trained on."""
    path = episode_file(folder, reset_index)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    rows = np.stack(states).astype(np.float32) if len(states) else np.zeros((0, 0), np.float32)
    extra = {}
    if sim_states is not None:
        extra["sim_states"] = np.stack(sim_states).astype(np.float64) if len(sim_states) else np.zeros((0, 0))
    if actions is not None:
        extra["actions"] = np.stack(actions).astype(np.float32) if len(actions) else np.zeros((0, 0), np.float32)
    with open(part, "wb") as f:
        np.savez(f, states=rows, success=np.bool_(success), keys=np.array(list(keys)), reset_index=np.int64(reset_index),
                 checkpoint=np.array(str(checkpoint)), split=np.array(str(split)), resets=np.array(str(resets)),
                 dataset=np.array(str(dataset)), **extra)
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
                                   reset_index=int(z["reset_index"]),
                                   meta={k: (str(z[k]) if k in z else "") for k in META_KEYS}))
    return out


def recorded_indices(folder: Path) -> set[int]:
    """Scene indices that have a rollout file under the evaluation output ``folder``."""
    return {int(p.stem.split("_")[1]) for p in (Path(folder) / ROLLOUTS_DIR).glob("episode_*.npz")}


def missing_rollouts(folder: Path, episode_indices) -> list[int]:
    """Scene indices of the episode log that have no rollout file, sorted. Not empty when the folder was evaluated before
    without ``rollouts.record`` and evaluated again with it: finished scenes are not played again."""
    return sorted(set(int(i) for i in episode_indices) - recorded_indices(folder))


def check_rollouts(folder: Path, episodes: list[Rollout], *, dataset: str | None = None) -> None:
    """Refuse rollouts a curator must not learn from.

    Raises:
        ValueError: an episode has no split recorded or is of the test split (the test scenes of the final table must
            stay unseen by anything that shapes the training data), or, with ``dataset``, the policy that produced an
            episode was trained on another dataset.
    """
    splits = sorted({r.meta.get("split", "") for r in episodes})
    if "" in splits:
        raise ValueError(f"{folder}: rollouts carry no split; record them again with this version of tmg eval")
    if TEST_SPLIT in splits:
        raise ValueError(f"{folder}: rollouts of the test split ({sum(r.meta['split'] == TEST_SPLIT for r in episodes)} of "
                         f"{len(episodes)} episodes); a curator may read only scenes that are not test scenes")
    if dataset is not None:
        trained_on = sorted({r.meta.get("dataset", "") for r in episodes})
        if trained_on != [str(dataset)]:
            raise ValueError(f"{folder}: the policy of these rollouts was trained on {trained_on}, the candidate set is "
                             f"{dataset}; train the base policy on the uncurated dataset of the candidate set")
