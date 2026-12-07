"""The stage record of an evaluation episode: the first step at which each stage signal turned on.

``tmg eval`` writes it into every ``episodes.jsonl`` row as ``term_first`` (``{signal: step index, -1 when never}``, the
key and format of the generation records, ``tmg.core.records``), and ``eval_summary.json`` reports per signal the share of
episodes that reached it (``tmg.evaluation.session.reach_rates``), so a failed episode says how far the policy got (grasped but did not insert, or never grasped).

The signals of a task come from its configuration, read every step through MimicGen's environment interface of the task
(``task.datagen_interface``), the object the generators read object poses and termination signals from:

- ``task.subtask_term_signals`` (MimicGen): the interface's subtask termination signals, the call the MimicGen runtime
  records per generation step (``get_subtask_term_signals``);
- ``stage_checks`` of the task's stages file (``configs/experiment/generator/<generator>/stages/<task>.yaml``, for
  generators without termination signals, CP-Gen): a list of checks, each ``{type, name, ...}``. ``type: object_lifted``
  with ``object`` (a name of the interface's object poses) and ``height`` (m) is on while the object is more than
  ``height`` above its height at the episode start. ``type: joint_position`` with ``joint`` (a joint name of the
  simulation) and one of ``below``, ``at_most``, ``at_least``, ``above`` (its position, m or rad) is on while the joint
  position is below / at most / at least / above that value, and with ``max_speed`` also only while the joint moves
  slower than that. ``type: contact`` with ``a``
  and ``b``, each ``{geom: <geom name>}`` or ``{body: <body name>}`` (the geoms of the body and of the bodies below it),
  is on while a geom of ``a`` touches a geom of ``b``.

  Any check may name ``after``, another signal of the record: the check is then on only from the step on which that
  signal has been on (at this or an earlier step), for a state the episode starts in and should reach again later (a
  drawer that starts closed and is closed again after it was opened).

A task with neither has no stage record (``build_stage_record`` returns None) and its rows carry no ``term_first``.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import ClassVar

import numpy as np

from tmg.core.records import SignalLog
from tmg.generation.simulators.robosuite import env_interface, interface_name
from tmg.generation.simulators.scenes import load_task_stages


class TermSignals:
    """The subtask termination signals of the task's MimicGen interface."""

    def __init__(self, interface):
        self.interface = interface

    def begin(self) -> None:
        """Nothing to remember at the episode start."""

    def read(self) -> dict:
        return {str(name): bool(value) for name, value in self.interface.get_subtask_term_signals().items()}


class ObjectLifted:
    """``name`` is on while ``object`` is more than ``height`` (m) above its height at the episode start."""

    def __init__(self, interface, *, name: str, object: str, height: float):       # the keys of a stage_checks entry
        known = sorted(interface.get_object_poses())
        if object not in known:
            raise ValueError(f"stage check {name!r}: object {object!r} is not an object of the task's interface {known}")
        self.interface, self.name, self.object, self.height = interface, str(name), str(object), float(height)
        self._start = None

    def _z(self) -> float:
        return float(np.asarray(self.interface.get_object_poses()[self.object])[2, 3])

    def begin(self) -> None:
        self._start = self._z()

    def read(self) -> dict:
        return {self.name: self._z() - self._start > self.height}


class JointPosition:
    """``name`` is on while the position of ``joint`` is below ``below`` (or at most ``at_most``, at least ``at_least``,
    above ``above``), and, with ``max_speed``, the joint's speed is below it. The simulation is the environment's current one: restoring a scene
    with its model (``reset_to`` with ``model``, CP-Gen) builds a new one, so the joint's addresses are looked up again at
    every episode start."""

    TESTS: ClassVar[dict[str, Callable]] = {"below": float.__lt__, "at_most": float.__le__, "at_least": float.__ge__,
                                            "above": float.__gt__}

    def __init__(self, interface, *, name: str, joint: str, max_speed: float | None = None, **bound: float):
        if len(bound) != 1 or next(iter(bound)) not in self.TESTS:
            raise ValueError(f"stage check {name!r}: give exactly one of {sorted(self.TESTS)}, not {sorted(bound)}")
        self.interface, self.name, self.joint = interface, str(name), str(joint)
        (kind, value), = bound.items()
        self.test, self.bound, self.max_speed = self.TESTS[kind], float(value), max_speed
        self.begin()                                                 # checks the joint name now

    def begin(self) -> None:
        model = self.interface.env.sim.model
        try:
            model.joint_name2id(self.joint)
        except Exception as exc:  # the binding raises its own error type for an unknown name
            raise ValueError(f"stage check {self.name!r}: {self.joint!r} is not a joint of the simulation") from exc
        self.qpos, self.qvel = model.get_joint_qpos_addr(self.joint), model.get_joint_qvel_addr(self.joint)

    def read(self) -> dict:
        data = self.interface.env.sim.data
        q = float(data.qpos[self.qpos])
        on = self.test(q, self.bound)
        if self.max_speed is not None:
            on = on and abs(float(data.qvel[self.qvel])) < self.max_speed
        return {self.name: bool(on)}


def _geom_ids(model, name: str, side: Mapping) -> frozenset:
    """The geom ids of one side of a ``contact`` check: ``{geom: name}`` or ``{body: name}`` (the body's subtree)."""
    if set(side) == {"geom"}:
        try:
            return frozenset([int(model.geom_name2id(side["geom"]))])
        except Exception as exc:
            raise ValueError(f"stage check {name!r}: {side['geom']!r} is not a geom of the simulation") from exc
    if set(side) == {"body"}:
        try:
            root = int(model.body_name2id(side["body"]))
        except Exception as exc:
            raise ValueError(f"stage check {name!r}: {side['body']!r} is not a body of the simulation") from exc
        parents = np.asarray(model.body_parentid)

        def below(body: int) -> bool:
            while body != root and body != 0:
                body = int(parents[body])
            return body == root

        return frozenset(g for g, body in enumerate(np.asarray(model.geom_bodyid)) if below(int(body)))
    raise ValueError(f"stage check {name!r}: a contact side is {{geom: <name>}} or {{body: <name>}}, not {dict(side)}")


class Contact:
    """``name`` is on while a geom of side ``a`` touches a geom of side ``b`` (``_geom_ids``), in the environment's
    current simulation (the geom ids are looked up again at every episode start, as in ``JointPosition``)."""

    def __init__(self, interface, *, name: str, a: Mapping, b: Mapping):
        self.interface, self.name, self.sides = interface, str(name), (dict(a), dict(b))
        self.begin()                                                 # checks the names now

    def begin(self) -> None:
        model = self.interface.env.sim.model
        self.a, self.b = (_geom_ids(model, self.name, side) for side in self.sides)
        if not self.a or not self.b:
            raise ValueError(f"stage check {self.name!r}: a side has no geoms {self.sides}")

    def read(self) -> dict:
        data = self.interface.env.sim.data
        for i in range(int(data.ncon)):
            g1, g2 = int(data.contact[i].geom1), int(data.contact[i].geom2)
            if (g1 in self.a and g2 in self.b) or (g1 in self.b and g2 in self.a):
                return {self.name: True}
        return {self.name: False}


CHECKS: dict[str, Callable] = {"object_lifted": ObjectLifted, "joint_position": JointPosition,
                               "contact": Contact}       # stage_checks[i].type -> signal source


class StageRecord:
    """The stage signals of one episode at a time: ``begin`` after the scene is restored, ``step`` after every
    environment step, ``first_on`` for the row."""

    def __init__(self, sources: list, after: Mapping[str, str] | None = None):
        self.sources = list(sources)
        self.after = dict(after or {})            # signal -> the signal that must have been on first (``after``)
        self.log = SignalLog()
        self.reached: set[str] = set()

    def begin(self) -> None:
        self.log = SignalLog()
        self.reached = set()
        for source in self.sources:
            source.begin()

    def step(self) -> None:
        signals = {}
        for source in self.sources:
            signals.update(source.read())
        for name, first in self.after.items():
            if first not in signals:
                raise ValueError(f"stage check {name!r}: after {first!r}, which is not a signal of the record {sorted(signals)}")
            signals[name] = signals[name] and (first in self.reached or signals[first])
        self.reached.update(name for name, on in signals.items() if on)
        self.log.add(signals)

    def first_on(self) -> dict[str, int]:
        return self.log.first_on()


def build_check(interface, spec: Mapping):
    """The signal source of one ``stage_checks`` entry (without its ``after``, which ``StageRecord`` applies)."""
    options = dict(spec)
    options.pop("after", None)
    kind = options.pop("type", None)
    if kind not in CHECKS:
        raise ValueError(f"stage_checks: unknown type {kind!r}; known: {sorted(CHECKS)}")
    return CHECKS[kind](interface, **options)


def build_stage_record(task: Mapping, env, checks: list | None = None) -> StageRecord | None:
    """The stage record of ``task`` on the robosuite environment ``env`` (module docstring) with the ``stage_checks``
    entries ``checks``; None when the task has no stage signals."""
    with_terms = any(signal is not None for signal in task.get("subtask_term_signals") or [])
    checks = list(checks or [])
    if not with_terms and not checks:
        return None
    interface = env_interface(interface_name(task), env)
    sources = [TermSignals(interface)] if with_terms else []
    after = {str(spec["name"]): str(spec["after"]) for spec in checks if spec.get("after") is not None}
    return StageRecord(sources + [build_check(interface, spec) for spec in checks], after)


def stage_record_of(generator: str, task: Mapping, env) -> StageRecord | None:
    """``build_stage_record`` with the checks of the task's stages file."""
    return build_stage_record(task, env, load_task_stages(generator, str(task["name"])).get("stage_checks"))
