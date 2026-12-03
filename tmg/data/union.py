"""A dataset that is the union of existing dataset files (``generation.union``), and its curated subsets.

A curation baseline needs more candidates than the dataset keeps (1,500 for a dataset of 1,000). When the pool of an
existing dataset is gone (a published dataset made elsewhere), the candidates cannot be drawn from one pool. A union
generation names the parts instead, each a dataset file of the same generator, task, scene, selection, method and
observation under its own generation name::

    generation.union.parts:
      official: {generation: hub_baseline, size: 1000, seed: 0}     # the existing dataset (here: fetched from the Hub)
      topup:    {generation: pool_topup,   size: 500,  seed: 0}     # successes of a new pool made under the same settings

Every part is built first with its own ``tmg dataset`` command (a download, or a pool's successes; CP-Gen's noisy-state
replay has then run on each, so all candidates are in the form the policies train on). ``tmg dataset`` with the union
generation then writes

* the union itself (``curation=none``, ``size`` = the sum of the parts): every demonstration of every part, in part
  order, each group copied as stored, with ``part`` and ``part_demo`` attributes saying where it came from. This file is
  the candidate set of the curation baselines and the dataset Demo-SCORE's base policy trains on;
* a curated dataset (``curation=deminf | demo_score``, ``curation.candidates`` = the union's size): the curator scores
  the union file's demonstrations and the kept ones are copied from it. The sidecar's ``curation_record`` lists every
  candidate with its part and its score, and the candidates and kept demonstrations per part.

State columns. A curator reads low-dimensional states (the task's ``curation.state_groups`` keys), which an image dataset
does not store (no object state). The union step therefore restores every stored simulator state in the evaluation
environment (``tmg.data.rerender.EnvStateRestorer``, the restore ``tmg rerender`` uses) and stores the observation keys
of ``union.states.groups`` per demonstration as ``curation_states`` (key order and widths in ``data.attrs``). The
rollouts Demo-SCORE learns from are recorded from the same environment's observation, so demonstrations and rollouts
share their state columns by construction. Where a demonstration stores one of these keys itself (the robot state), the
stored values must be reproduced within ``union.states.max_diff``, or the step stops: the environment does not reproduce
the dataset. A stored row counts as reproduced when it equals one of the two readings a simulator gives for its state
(``stored_row_differences``): the observation at the state, or the observation as it is read right after the simulator
step that produced the state (``observe_after_step``). robosuite's ``step`` ends on the integration, so its pose
sensors (end-effector position and quaternion) then still hold the kinematics of the substep before, and a generator
records exactly that next to the state; at 1.4 rad/s the quaternion of the two readings differs by 1.4e-3.

Checks before anything is written (``check_parts``): every part exists with its ``size`` demonstrations; its
``data.attrs`` name the task, generator, scene, method and observation of the command, and the parts agree in cameras,
robot state keys, environment class and camera size; the settings listed in ``union.same_settings`` are equal in the
parts' ``resolved_config.yaml`` sidecars; and no two demonstrations start from the same simulator state (a top-up pool
generated with the chunk seeds of the existing pool would repeat its attempts).
"""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import h5py
import numpy as np

from tmg.config import load_plain
from tmg.core.layout import RESOLVED_CONFIG, Condition, dataset_path, indexed_keys, part_file, sidecar
from tmg.core.provenance import file_md5
from tmg.core.rollouts import state_row, task_state_keys
from tmg.data.curation import DemoTable

UNION_ATTR = "union"                          # data.attrs: json record of the parts
STATES = "curation_states"                    # per demo: (T, D) float32, the restored state keys concatenated
STATE_KEYS_ATTR = "curation_state_keys"       # data.attrs: json list of the observation keys of the state columns
STATE_WIDTHS_ATTR = "curation_state_widths"   # data.attrs: json list of the columns of each key
PART_ATTR, PART_DEMO_ATTR = "part", "part_demo"   # demo attrs: the part's name and the demo's key in the part's file
BASE_DEMO_ATTR = "union_demo"                 # demo attr of a curated dataset: the demo's key in the union file
MATCHED_ATTRS = ("task", "generator", "scene", "method", "observation")   # data.attrs that must name the command's choices
SHARED_ATTRS = ("cameras", "robot_state_keys", "label")                    # data.attrs the parts must agree in


class UnionError(RuntimeError):
    """The parts cannot form the union (missing or inconsistent parts, repeated demonstrations, states not reproduced)."""


class StateObserver(Protocol):
    """Restores stored simulator states and returns the observation (``tmg.data.rerender.EnvStateRestorer``). An
    observer with a ``close()`` method is closed when its part is done. One with ``observe_after_step(state)`` also gives
    the observation as a generator read it right after the simulator step that produced the state
    (``stored_row_differences``)."""

    def start_demo(self, model: str | None, states: np.ndarray) -> None:
        ...

    def observe(self, state: np.ndarray) -> Mapping:
        ...


@dataclass(frozen=True)
class Part:
    """One entry of ``generation.union.parts``."""

    name: str
    generation: str              # generation name of the part's dataset folder
    size: int
    seed: int
    path: Path                   # the part's dataset file

    def command(self) -> str:
        """The command line choices that build this part (for error messages)."""
        return f"generation={self.generation} size={self.size} seed={self.seed}"


def union_block(plain: dict) -> dict | None:
    """``generation.union`` of a composed config, or None when the generation is not a union."""
    return (plain.get("generation") or {}).get("union") or None


def parts_of(plain: dict) -> list[Part]:
    """The parts of the command's union generation, in config order. A part's file is its ``path`` when given, else the
    dataset of the command's condition and observation under the part's generation name, size and seed.

    Raises:
        UnionError: no parts, or a part without ``generation``/``size``.
    """
    block = union_block(plain) or {}
    specs = dict(block.get("parts") or {})
    if not specs:
        raise UnionError(f"generation {plain['generation'].get('name')!r}: union.parts lists no part")
    condition = Condition.from_plain(plain)
    out = []
    for name, spec in specs.items():
        spec = dict(spec or {})
        missing = [k for k in ("generation", "size") if spec.get(k) is None]
        if missing:
            raise UnionError(f"union part {name!r} needs {missing}")
        generation, size, seed = str(spec["generation"]), int(spec["size"]), int(spec.get("seed", 0))
        path = spec.get("path") or dataset_path(plain["paths"]["datasets"],
                                                Condition(**{**asdict(condition), "generation": generation}),
                                                plain["observation"]["name"], size, seed)
        out.append(Part(name=str(name), generation=generation, size=size, seed=seed, path=Path(path)))
    return out


def total_size(parts: list[Part]) -> int:
    return sum(p.size for p in parts)


def _text(value) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def dotted(mapping: Mapping, key: str):
    """``mapping["a"]["b"]`` for ``"a.b"``; None when any level is missing."""
    value = mapping
    for name in key.split("."):
        if not isinstance(value, Mapping) or name not in value:
            return None
        value = value[name]
    return value


def setting_differences(configs: dict[str, dict], keys: list[str]) -> list[str]:
    """For every dotted key of ``keys`` whose value differs between the parts' resolved configs: one line naming the key
    and each part's value."""
    names = list(configs)
    out = []
    for key in keys:
        values = [dotted(configs[n], key) for n in names]
        if any(v != values[0] for v in values[1:]):
            out.append(f"{key}: " + ", ".join(f"{n}={v!r}" for n, v in zip(names, values)))
    return out


def start_signature(state: np.ndarray, decimals: int) -> bytes:
    """A demonstration's first simulator state as a comparable value (rounded, so equal starts compare equal)."""
    return np.round(np.asarray(state, dtype=np.float64), int(decimals)).tobytes()


def check_parts(parts: list[Part], plain: dict) -> dict:
    """The checks of the module docstring. Returns ``{"env_name", "parts": [{name, generation, size, seed, path, demos,
    steps, hub}]}``.

    Raises:
        UnionError: a part is missing or does not fit (the message names the part and what differs).
    """
    block = union_block(plain) or {}
    wanted = {k: str(plain[k]["name"]) for k in MATCHED_ATTRS}
    shared: dict[str, tuple[str, str]] = {}                # attr -> (part, value)
    env: tuple[str, str, object] | None = None
    seen: dict[bytes, str] = {}
    configs: dict[str, dict] = {}
    rows = []
    decimals = int(block.get("duplicate_decimals", 9))
    for part in parts:
        if not part.path.exists():
            raise UnionError(f"union part {part.name!r}: {part.path} does not exist; build it first (tmg dataset "
                             f"{part.command()}, same task, scene, selection, method and observation)")
        with h5py.File(part.path, "r") as f:
            data = f["data"]
            demos = indexed_keys(k for k in data if k.startswith("demo_"))
            if len(demos) != part.size:
                raise UnionError(f"union part {part.name!r}: {part.path} holds {len(demos)} demonstrations, the part says {part.size}")
            wrong = {k: _text(data.attrs[k]) for k, v in wanted.items() if k in data.attrs and _text(data.attrs[k]) != v}
            if wrong:
                raise UnionError(f"union part {part.name!r}: {part.path} was made with {wrong}, the command asks for "
                                 f"{ {k: wanted[k] for k in wrong} }")
            for k in SHARED_ATTRS:
                if k not in data.attrs:
                    continue
                first = shared.setdefault(k, (part.name, _text(data.attrs[k])))
                if first[1] != _text(data.attrs[k]):
                    raise UnionError(f"union parts differ in {k}: {first[0]}={first[1]}, {part.name}={_text(data.attrs[k])}")
            env_args = json.loads(_text(data.attrs.get("env_args", "{}")))
            kwargs = env_args.get("env_kwargs") or {}
            this = (part.name, str(env_args.get("env_name")), (kwargs.get("camera_heights"), kwargs.get("camera_widths")))
            env = env or this
            if this[1:] != env[1:]:
                raise UnionError(f"union parts differ in environment or camera size: {env[0]}={env[1:]}, {part.name}={this[1:]}")
            steps = 0
            for key in demos:
                demo = data[key]
                if "states" not in demo:
                    raise UnionError(f"union part {part.name!r}: {key} stores no simulator states")
                steps += len(demo["states"])
                signature = start_signature(demo["states"][0], decimals)
                if signature in seen:
                    raise UnionError(f"union part {part.name!r}: {key} starts from the same simulator state as {seen[signature]}; "
                                     f"the parts repeat an attempt (a top-up pool needs chunk seeds of its own, "
                                     f"generation.seed_offset)")
                seen[signature] = f"{part.name}/{key}"
        config = sidecar(part.path, RESOLVED_CONFIG)
        if config.exists():
            configs[part.name] = load_plain(config)
        hub = None
        summary = sidecar(part.path, "DATASET.json")
        if summary.exists():
            hub = json.loads(summary.read_text()).get("hub")
        rows.append({"name": part.name, "generation": part.generation, "size": part.size, "seed": part.seed,
                     "path": str(part.path), "demos": len(demos), "steps": int(steps), "hub": hub})
    keys = [str(k) for k in (block.get("same_settings") or [])]
    if keys:
        missing = [p.name for p in parts if p.name not in configs]
        if missing:
            raise UnionError(f"union parts {missing} have no {RESOLVED_CONFIG} sidecar; union.same_settings cannot be checked")
        differences = setting_differences(configs, keys)
        if differences:
            raise UnionError("union parts were made with other settings (union.same_settings):\n  " + "\n  ".join(differences))
    return {"env_name": env[1] if env else None, "parts": rows}


def parts_identity(rows: list[dict]) -> list[dict]:
    """What identifies the parts of a union file (compared between the union file and a later command)."""
    return [{k: row[k] for k in ("name", "generation", "size", "seed", "path")} for row in rows]


def stored_row_differences(observer: StateObserver, states: np.ndarray, stored: np.ndarray, at_state: np.ndarray,
                           read: Callable[[Mapping], np.ndarray], max_diff: float) -> tuple[np.ndarray, np.ndarray]:
    """How far each stored row of an observation key is from what the simulator gives for its state.

    A stored row was read either at its state (after a reset or a restore, which run the forward pass) or right after the
    simulator step that produced the state, when the pose sensors still hold the kinematics of the substep before. It is
    reproduced when it equals one of these two readings. The second reading is taken only for the rows whose first one is
    outside ``max_diff``, and only from an observer that has ``observe_after_step``.

    Args:
        states: ``(T, S)`` stored simulator states.
        stored: ``(T, W)`` the key as the demonstration stores it.
        at_state: ``(T, W)`` the key observed at each state.
        read: the key's row of an observation dict.

    Returns:
        ``(difference (T,), difference at the state (T,))``: per row the largest absolute difference to the nearer
        reading, and to the reading at the state alone.
    """
    at = np.abs(stored - at_state).max(axis=1) if stored.size else np.zeros(len(stored))
    best = at.copy()
    after_step = getattr(observer, "observe_after_step", None)
    if after_step is not None:
        for t in np.flatnonzero(at > float(max_diff)):
            best[t] = min(best[t], float(np.abs(stored[t] - read(after_step(states[t]))).max()))
    return best, at


def restored_states(observer: StateObserver, demo: h5py.Group, keys: list[str], *, max_diff: float, where: str):
    """``(rows (T, D) float32, widths per key)``: the observation keys ``keys`` of every stored state of ``demo`` restored
    by ``observer`` (the observation at the state).

    Raises:
        UnionError: a key the demonstration stores itself is not reproduced within ``max_diff``
            (``stored_row_differences``).
    """
    from tmg.data.rerender import StateLayout

    states = np.asarray(demo["states"])
    observer.start_demo(StateLayout().scene(demo), states)     # the robosuite layout: flat states, scene XML in model_file
    rows, widths = [], None
    for state in states:
        obs = observer.observe(state)
        if widths is None:
            widths = [int(np.asarray(obs[k]).size) for k in keys if k in obs]
        rows.append(state_row(obs, keys))
    rows = np.stack(rows).astype(np.float32)
    start = 0
    for key, width in zip(keys, widths):
        if key in demo["obs"]:
            stored = np.asarray(demo["obs"][key], dtype=np.float32).reshape(len(states), -1)
            diff, at_state = stored_row_differences(observer, states, stored, rows[:, start:start + width],
                                                    lambda obs, key=key: state_row(obs, [key]), max_diff)
            if diff.size and float(diff.max()) > float(max_diff):
                t = int(diff.argmax())
                twice = int((at_state > float(max_diff)).sum()) if hasattr(observer, "observe_after_step") else 0
                raise UnionError(f"{where}: the restored {key} differs from the stored one by {float(diff.max()):.3g} at step {t} "
                                 f"(limit union.states.max_diff={max_diff}; {float(at_state[t]):.3g} from the observation at the "
                                 f"state; {twice} of {len(states)} steps were also compared with the observation after a simulator "
                                 f"step); the environment does not reproduce the dataset")
        start += width
    return rows, widths


def env_observer(plain: dict, part: Part) -> StateObserver:
    """The observer of a part: the evaluation environment of the command without cameras (nothing is rendered), rebuilt
    from the part's ``env_args`` when ``union.states.env_from_dataset`` (CP-Gen)."""
    from tmg.data.rerender import EnvStateRestorer

    states = dict((union_block(plain) or {}).get("states") or {})
    env_plain = {**plain, "dataset": str(part.path) if states.get("env_from_dataset") else None,
                 "robot": states.get("robot", "Panda")}
    return EnvStateRestorer(env_plain, {**plain["observation"], "cameras": []})


def write_union(output: Path, parts: list[Part], plain: dict, checked: dict,
                observer_of: Callable[[dict, Part], StateObserver] = env_observer) -> dict:
    """Write the union file atomically (module docstring). ``observer_of(plain, part)`` gives the state observer of a
    part (tests pass a stand-in). Returns ``{"demos", "steps", "image_shape", "chosen"}``."""
    block = union_block(plain)
    states_cfg = dict(block.get("states") or {})
    keys = task_state_keys(plain["task"], states_cfg.get("groups"))
    max_diff = float(states_cfg.get("max_diff", 1e-3))
    every = int(states_cfg.get("progress_every", 100))
    part = part_file(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        stats = _write_union(part, parts, plain, checked, observer_of, keys, max_diff, every)
    except BaseException:
        part.unlink(missing_ok=True)      # a refused union leaves nothing behind
        raise
    part.replace(output)
    return stats


def _write_union(part: Path, parts: list[Part], plain: dict, checked: dict, observer_of, keys: list[str], max_diff: float,
                 every: int) -> dict:
    """The body of ``write_union``: everything written to the temporary file ``part``."""
    from tmg.data.rerender import copy_attrs

    chosen, widths, total_steps, image_shape = [], None, 0, None
    with h5py.File(part, "w") as out:
        data = out.create_group("data")
        j = 0
        for index, p in enumerate(parts):
            observer = observer_of(plain, p)
            with h5py.File(p.path, "r") as src:
                if index == 0:
                    copy_attrs(src["data"], data)
                for key in indexed_keys(k for k in src["data"] if k.startswith("demo_")):
                    name = f"demo_{j}"
                    src.copy(src["data"][key], data, name=name)
                    demo = data[name]
                    rows, demo_widths = restored_states(observer, src["data"][key], keys, max_diff=max_diff,
                                                        where=f"union part {p.name!r} {key}")
                    if widths is not None and demo_widths != widths:
                        raise UnionError(f"union part {p.name!r} {key}: state widths {demo_widths}, earlier demos {widths}")
                    widths = demo_widths
                    if STATES in demo:
                        del demo[STATES]
                    demo.create_dataset(STATES, data=rows)
                    demo.attrs[PART_ATTR], demo.attrs[PART_DEMO_ATTR] = p.name, key
                    n = len(rows)
                    total_steps += n
                    chosen.append({"demo": name, "part": p.name, "part_demo": key, "n_steps": n,
                                   **{k: (int(demo.attrs[k]) if k == "attempt" else _text(demo.attrs[k]))
                                      for k in ("chunk", "attempt") if k in demo.attrs}})
                    j += 1
                    if every and j % every == 0:
                        print(f"[tmg] union: {j}/{total_size(parts)} demonstrations (part {p.name})", flush=True)
            close = getattr(observer, "close", None)
            if close is not None:
                close()                   # one environment at a time
        cameras = json.loads(_text(data.attrs.get("cameras", "[]")))
        if cameras:
            from tmg.data.images import camera_obs_key

            image_shape = [int(v) for v in data["demo_0"]["obs"][camera_obs_key(data["demo_0"]["obs"], cameras[0])].shape[1:]]
        data.attrs["generation"], data.attrs["seed"], data.attrs["curation"] = str(plain["generation"]["name"]), int(plain["seed"]), "none"
        data.attrs["total"] = total_steps
        data.attrs[UNION_ATTR] = json.dumps({"parts": [{**row, "md5": file_md5(Path(row["path"]))} for row in checked["parts"]]},
                                            sort_keys=True)
        data.attrs[STATE_KEYS_ATTR], data.attrs[STATE_WIDTHS_ATTR] = json.dumps(keys), json.dumps(widths)
        out.create_group("mask").create_dataset("train", data=np.array([f"demo_{i}".encode() for i in range(j)]))
    return {"demos": j, "steps": total_steps, "image_shape": image_shape, "chosen": chosen}


@dataclass
class UnionCandidates:
    """The demonstrations of a union file as a curator reads them, and where each came from."""

    table: DemoTable
    origin: list[dict]           # per demo: {demo, part, part_demo, chunk, attempt}, as the curation record lists it
    record: dict                 # the union file's ``union`` record (its parts)


def read_candidates(base: Path, keys: list[str], parts: list[Part]) -> UnionCandidates:
    """Every demonstration of the union file ``base`` with its stored state columns and its action labels.

    Raises:
        UnionError: ``base`` is not the union of ``parts`` (another part list, or no stored states), or its state columns
            are not ``keys``.
    """
    with h5py.File(base, "r") as f:
        data = f["data"]
        if UNION_ATTR not in data.attrs or STATE_KEYS_ATTR not in data.attrs:
            raise UnionError(f"{base} is not a union dataset (no {UNION_ATTR!r} record with stored state columns)")
        record = json.loads(_text(data.attrs[UNION_ATTR]))
        mine = [{"name": p.name, "generation": p.generation, "size": p.size, "seed": p.seed, "path": str(p.path)} for p in parts]
        if parts_identity(record["parts"]) != mine:
            raise UnionError(f"{base} is the union of {parts_identity(record['parts'])}, the command names {mine}")
        stored = json.loads(_text(data.attrs[STATE_KEYS_ATTR]))
        if stored != list(keys):
            raise UnionError(f"{base} stores the state keys {stored}, the curation asks for {list(keys)} "
                             f"(curation.state_groups and union.states.groups must name the same groups)")
        widths = [int(w) for w in json.loads(_text(data.attrs[STATE_WIDTHS_ATTR]))]
        states, actions, origin = [], [], []
        for key in indexed_keys(k for k in data if k.startswith("demo_")):
            demo = data[key]
            states.append(np.asarray(demo[STATES], dtype=np.float32))
            a = np.asarray(demo["actions"], dtype=np.float32)
            actions.append(a.reshape(a.shape[0], -1))
            origin.append({"demo": key, "part": _text(demo.attrs[PART_ATTR]), "part_demo": _text(demo.attrs[PART_DEMO_ATTR]),
                           **{k: (int(demo.attrs[k]) if k == "attempt" else _text(demo.attrs[k]))
                              for k in ("chunk", "attempt") if k in demo.attrs}})
    return UnionCandidates(table=DemoTable(states=states, actions=actions, state_keys=list(keys), state_widths=widths),
                           origin=origin, record=record)


def by_part(origin: list[dict], kept: list[int]) -> dict:
    """``{part: {"candidates": n, "kept": m}}`` of a curated choice (``kept``: indices into ``origin``)."""
    out: dict[str, dict] = {}
    for row in origin:
        out.setdefault(row["part"], {"candidates": 0, "kept": 0})["candidates"] += 1
    for i in kept:
        out[origin[int(i)]["part"]]["kept"] += 1
    return out


def write_subset(output: Path, base: Path, demos: list[str], attrs: dict) -> dict:
    """Write the demonstrations ``demos`` (keys of the union file ``base``) as ``demo_0, demo_1, ...`` of ``output``
    (groups copied as stored, ``union_demo`` naming the key in ``base``), with ``base``'s ``data.attrs`` and ``attrs`` on
    top. Returns ``{"demos", "steps", "image_shape"}``."""
    from tmg.data.images import camera_obs_key
    from tmg.data.rerender import copy_attrs

    part = part_file(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    steps, image_shape = 0, None
    with h5py.File(base, "r") as src, h5py.File(part, "w") as out:
        data = out.create_group("data")
        copy_attrs(src["data"], data)
        for j, key in enumerate(demos):
            src.copy(src["data"][key], data, name=f"demo_{j}")
            data[f"demo_{j}"].attrs[BASE_DEMO_ATTR] = key
            steps += len(data[f"demo_{j}"]["actions"])
        for k, v in attrs.items():
            data.attrs[k] = v if isinstance(v, (int, float)) else str(v)
        data.attrs["total"] = steps
        cameras = json.loads(_text(data.attrs.get("cameras", "[]")))
        if cameras and demos:
            image_shape = [int(v) for v in data["demo_0"]["obs"][camera_obs_key(data["demo_0"]["obs"], cameras[0])].shape[1:]]
        out.create_group("mask").create_dataset("train", data=np.array([f"demo_{j}".encode() for j in range(len(demos))]))
    part.replace(output)
    return {"demos": len(demos), "steps": steps, "image_shape": image_shape}
