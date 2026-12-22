"""Execution-error robustness of generated demonstrations: open-loop replay with a shifted commanded target.

Question: are the successful demonstrations of one generator more robust to execution errors than those of another?
Every selected demonstration is replayed in the generation environment (rebuilt from the dataset's ``env_args``, low-dim,
nothing rendered) from its own first state, once as recorded (the reference) and then once per (error size, direction)
with the commanded end-effector target shifted during one or more subtask segments (the insertions).

Target shift. The recorded actions are OSC deltas: the controller's goal is ``ee_pos + scale(action)``. The reference
replay records the absolute goal ``g_t`` the controller computed at every step. A perturbed replay plays the recorded
actions unchanged before the first perturbed segment; from then on the position part of every action is recomputed from
the current end-effector position so that the goal is ``g_t + e_i`` inside perturbed segment ``i`` and ``g_t`` outside
(the error is removed when a segment ends; rotation and gripper stay as recorded). This is how MimicGen itself turns
target poses into delta actions, so ``e_i`` is a constant shift of the absolute target over the whole segment, not a
per-step drift. ``goal_err_mm`` (largest distance between the controller goal and ``g_t + e_i``; nonzero only when the
action had to be clipped) and ``clip_frac`` say whether clipping ate part of the shift; ``goal_err_pre_mm`` and
``clip_frac_pre`` are the same over the free-motion steps of the segments (before either replay touches anything).

Directions. ``e_i`` lies in the plane perpendicular to the insertion axis of segment ``i``, which is given in the frame of
the segment's target object (``--axis-local``, e.g. the ring axis of the Threading tripod); the ``--directions`` angles
are evenly spaced in that plane (angle 0 along the plane basis vector ``u``, below) and are turned into the world frame
with the target object's orientation at the segment start in the reference replay, so the object's rotation is accounted
for. ``reference`` rows report, in the object frame, the hand's motion over the 15 steps before the segment completed
(``stroke_local``) and over the 10 steps before its first contact (``approach_local``): the check that the given axis is
the one the demonstrations insert or approach along (use ``approach_local`` where the segment ends with another motion,
such as closing a lid or a drawer).

Realised error. For each perturbed segment the end effector of the perturbed replay is compared with the reference
just before the first contact of anything the hand carries (robot, held object) with anything else, such as the target
(the earlier of both replays' first contact; the reference completion step when there is none): ``pre_disp_mm`` is the size of that displacement, ``pre_err_mm`` its distance
from the intended ``e_i``, ``pre_steps`` how many segment steps the robot had to get there.

Segments come from the dataset's ``subtask_of_step`` (``--segment-rule stored``) or, for files without it, from the
reference replay's subtask termination signals (``--segment-rule signal``: from the step after the signal of subtask
``k-1`` first turned on to the step after that of subtask ``k``, or the end). Success is MimicGen's: the task success
check was on at any step of the replay (``success_any``); the state after the last action is ``success_final``.

Usage (simulator image; one single-threaded process per worker)::

    python -m tmg.analysis.perturb_replay run --dataset D.hdf5 --label official --task threading \
        --segment 1 --held-object needle --target-object tripod --axis-local 1 0 0 \
        --demos 200 --magnitudes-mm 0 1 2 3 4 5 --directions 16 --workers 32 --out OUT
    python -m tmg.analysis.perturb_replay summarize OUT_A/rollouts.csv OUT_B/rollouts.csv --out table.json

Several segments (``--segment 1 3 --held-object piece_1 piece_2 --target-object base piece_1 --axis-local 0 0 1 0 0 1``)
are perturbed together in each rollout, with the same angle in each segment's own plane. ``run`` writes into ``--out``:
``summarize`` reads the ``references.csv`` beside each ``rollouts.csv`` and leaves out demonstrations whose reference
or zero-shift replay failed (counted and listed). ``references.csv`` (one row per demonstration and segment: reference success, the zero-shift reconversion check,
segment bounds by both rules, contact and completion steps, insertion stroke) and ``rollouts.csv`` (one row per
perturbed rollout), and resumes: demonstrations already in ``references.csv`` are skipped. ``--reference-only`` stops
after the reference rows.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REFERENCE_FIELDS = ["label", "task", "plan", "demo", "segment", "rule", "steps", "seg_start", "seg_end", "stored_start",
                    "stored_end", "signal_start", "signal_end", "ref_contact", "ref_done", "stroke_local_x", "stroke_local_y",
                    "stroke_local_z", "approach_local_x", "approach_local_y", "approach_local_z", "ref_success_any", "ref_success_final", "zero_success_any", "zero_max_ee_dev_mm", "error"]
ROLLOUT_FIELDS = ["label", "task", "plan", "demo", "magnitude_mm", "direction", "angle_deg", "success_any", "success_final",
                  "clip_frac", "goal_err_mm", "clip_frac_pre", "goal_err_pre_mm", "pre_steps", "pre_disp_mm", "pre_err_mm", "pre_dir_err_deg", "metric_step", "error"]


# ----------------------------------------------------------------------------------------------- simulator-free parts
def plane_basis(axis) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal ``u, v`` spanning the plane perpendicular to ``axis`` (right-handed with it): ``u`` is the coordinate
    axis least aligned with ``axis`` projected onto the plane, so the basis is fixed by ``axis`` alone."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    ref = np.eye(3)[int(np.argmin(np.abs(a)))]
    u = ref - a * (ref @ a)
    u /= np.linalg.norm(u)
    return u, np.cross(a, u)


def plane_directions(axis, n: int) -> tuple[np.ndarray, np.ndarray]:
    """``n`` unit vectors evenly spaced in the plane perpendicular to ``axis`` (angle ``2 pi k / n`` from ``u``) and
    their angles in degrees."""
    u, v = plane_basis(axis)
    th = 2 * np.pi * np.arange(int(n)) / int(n)
    return np.cos(th)[:, None] * u + np.sin(th)[:, None] * v, np.degrees(th)


def select_demos(keys, n: int, seed: int) -> list[str]:
    """``n`` demo keys drawn uniformly without replacement with ``seed`` (all when there are fewer), in draw order.
    The keys are sorted first, so the draw does not depend on the file's key order."""
    keys = sorted(keys, key=lambda k: (len(k), k))
    if n >= len(keys):
        return keys
    idx = np.random.default_rng(seed).choice(len(keys), size=int(n), replace=False)
    return [keys[i] for i in idx]


def stored_segment(subtask_of_step, subtask: int) -> tuple[int, int] | None:
    """``[start, end)`` of the steps labelled ``subtask``; None when there are none.

    Raises:
        ValueError: the labelled steps are not contiguous.
    """
    steps = np.flatnonzero(np.asarray(subtask_of_step) == int(subtask))
    if steps.size == 0:
        return None
    if steps[-1] - steps[0] + 1 != steps.size:
        raise ValueError(f"subtask {subtask} is not one contiguous run of steps")
    return int(steps[0]), int(steps[-1]) + 1


def signal_segment(first_on: dict, signals: list, subtask: int, steps: int) -> tuple[int, int] | None:
    """``[start, end)`` of subtask ``subtask`` from the first step each termination signal turned on (``first_on``,
    -1 when never; ``signals`` the task's signal per subtask, None for the last): from the step after the previous
    subtask's signal to the step after this one's (the end when it has none). None when a needed signal never fired."""
    k = int(subtask)
    if k == 0:
        start = 0
    else:
        prev = first_on.get(str(signals[k - 1]), -1)
        if prev < 0:
            return None
        start = prev + 1
    own = signals[k] if k < len(signals) else None
    if own is None:
        end = int(steps)
    else:
        on = first_on.get(str(own), -1)
        if on < 0:
            return None
        end = on + 1
    return (start, end) if end > start else None


@dataclass(frozen=True)
class PositionScale:
    """The position part of a robosuite controller's action scaling: ``delta = (clip(a) - a_in) * scale + d_out``."""

    in_min: np.ndarray
    in_max: np.ndarray
    out_min: np.ndarray
    out_max: np.ndarray

    @classmethod
    def of_controller(cls, controller) -> PositionScale:
        def first3(v):      # robosuite stores a scalar or one value per action dimension (position first)
            return np.resize(np.atleast_1d(np.asarray(v, dtype=float)), 3)

        return cls(first3(controller.input_min), first3(controller.input_max), first3(controller.output_min), first3(controller.output_max))

    @property
    def scale(self) -> np.ndarray:
        return np.abs(self.out_max - self.out_min) / np.abs(self.in_max - self.in_min)

    def to_action(self, delta) -> tuple[np.ndarray, bool]:
        """The position action that commands ``delta`` (m), clipped to the input range; also whether it was clipped."""
        a = (np.asarray(delta, float) - (self.out_max + self.out_min) / 2.0) / self.scale + (self.in_max + self.in_min) / 2.0
        clipped = bool(np.any(a < self.in_min) or np.any(a > self.in_max))
        return np.clip(a, self.in_min, self.in_max), clipped

    def to_delta(self, action) -> np.ndarray:
        a = np.clip(np.asarray(action, float)[:3], self.in_min, self.in_max)
        return (a - (self.in_max + self.in_min) / 2.0) * self.scale + (self.out_max + self.out_min) / 2.0


def shift_at(t: int, segments: list[tuple[int, int]], offsets: list) -> tuple[np.ndarray | None, int]:
    """The target shift at step ``t`` and the index of the segment it lies in (-1 outside): None before the first
    segment (play the recorded action), ``offsets[i]`` inside segment ``i``, zero elsewhere after it (track ``g_t``)."""
    if not segments or t < min(s for s, _ in segments):
        return None, -1
    for i, (s, e) in enumerate(segments):
        if s <= t < e:
            return np.asarray(offsets[i], float), i
    return np.zeros(3), -1


def ramp_in_factor(t: int, start: int, ramp_in_steps: int) -> float:
    """Share of a segment's shift at step ``t`` when it ramps in linearly over ``ramp_in_steps`` steps from ``start``."""
    if ramp_in_steps <= 0:
        return 1.0
    return float(min(1.0, max(0.0, (t - start + 1) / float(ramp_in_steps))))


def direction_error_deg(actual, intended) -> float:
    """Angle (degrees) between the realised displacement and the intended shift; NaN when either is zero."""
    a, b = np.asarray(actual, float), np.asarray(intended, float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return float("nan")
    return float(np.degrees(np.arccos(np.clip(a @ b / (na * nb), -1.0, 1.0))))


def ramp_factor(t: int, trigger: int, ramp_steps: int) -> float:
    """Share of the shift kept at step ``t`` when it ends after step ``trigger``: 1 up to ``trigger``, then falling
    linearly to 0 over ``ramp_steps`` steps (0 at once when ``ramp_steps`` is 0)."""
    if t <= trigger:
        return 1.0
    if ramp_steps <= 0:
        return 0.0
    return max(0.0, 1.0 - (t - trigger) / float(ramp_steps))


def ci95(values) -> tuple[float, float, float]:
    """Mean and normal-approximation 95% interval (clipped to [0, 1]) of per-demonstration success fractions."""
    v = np.asarray(values, float)
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    m = float(v.mean())
    h = 1.96 * float(v.std(ddof=1)) / np.sqrt(v.size) if v.size > 1 else 0.0
    return m, max(0.0, m - h), min(1.0, m + h)


def summarize_rows(rows: list[dict]) -> list[dict]:
    """Success per (label, task, plan, magnitude): mean over demonstrations of the per-demonstration success fraction
    over directions, with its 95% interval, and the realised pre-contact error; rows with an error are counted apart."""
    groups: dict[tuple, dict[str, list[int]]] = {}
    pre: dict[tuple, list[tuple[float, float]]] = {}
    errors: dict[tuple, int] = {}
    for r in rows:
        key = (r["label"], r["task"], str(r["plan"]), float(r["magnitude_mm"]))
        if r.get("error"):
            errors[key] = errors.get(key, 0) + 1
            continue
        groups.setdefault(key, {}).setdefault(r["demo"], []).append(int(r["success_any"]))
        dirs = str(r.get("pre_dir_err_deg", "") or "").split("|")
        for i, (d, e) in enumerate(zip(str(r.get("pre_disp_mm", "")).split("|"), str(r.get("pre_err_mm", "")).split("|"))):
            if d not in ("", "nan") and e not in ("", "nan"):
                g = dirs[i] if i < len(dirs) and dirs[i] not in ("", "nan") else "nan"
                pre.setdefault(key, []).append((float(d), float(e), float(g)))
    out = []
    for key in sorted(groups):
        per_demo = [float(np.mean(v)) for v in groups[key].values()]
        m, lo, hi = ci95(per_demo)
        p = np.asarray(pre.get(key, [(np.nan, np.nan, np.nan)]))
        out.append({"label": key[0], "task": key[1], "plan": key[2], "magnitude_mm": key[3], "demos": len(per_demo),
                    "rollouts": int(sum(len(v) for v in groups[key].values())), "errors": errors.get(key, 0),
                    "success": m, "ci_low": lo, "ci_high": hi, "pre_disp_mm_mean": float(np.nanmean(p[:, 0])),
                    "pre_err_mm_mean": float(np.nanmean(p[:, 1])), "pre_err_mm_max": float(np.nanmax(p[:, 1])),
                    "pre_dir_err_deg_mean": float(np.nanmean(p[:, 2])) if np.isfinite(p[:, 2]).any() else float("nan"),
                    "pre_dir_err_deg_max": float(np.nanmax(p[:, 2])) if np.isfinite(p[:, 2]).any() else float("nan")})
    return out


def paired_difference(table: list[dict], a: str, b: str) -> list[dict]:
    """``success(a) - success(b)`` per (task, plan, magnitude) with a 95% interval from the two independent intervals."""
    idx = {(r["label"], r["task"], r["plan"], r["magnitude_mm"]): r for r in table}
    out = []
    for (label, task, plan, mm), ra in sorted(idx.items()):
        rb = idx.get((b, task, plan, mm))
        if label != a or rb is None:
            continue
        se = np.hypot((ra["ci_high"] - ra["ci_low"]) / 3.92, (rb["ci_high"] - rb["ci_low"]) / 3.92)
        d = ra["success"] - rb["success"]
        out.append({"task": task, "plan": plan, "magnitude_mm": mm, "diff": d, "ci_low": d - 1.96 * se, "ci_high": d + 1.96 * se})
    return out


def held_object(name: str | None) -> str | None:
    """The held-object name of a segment spec; None for ``none`` or empty (a grasp segment)."""
    return None if name is None or str(name).strip().lower() in ("", "none") else str(name)


# ------------------------------------------------------------------------------------------------------ simulator part
@dataclass(frozen=True)
class SegmentSpec:
    """One perturbed segment: subtask index, the object the robot holds (an environment attribute; ``none`` for a grasp
    segment), the target object (a name of the MimicGen interface's object poses: what it inserts into, or for a grasp
    segment the object grasped) and the insertion or approach axis in that object's frame."""

    subtask: int
    held: str
    target: str
    axis_local: tuple[float, float, float]


class Replayer:
    """The generation environment of one dataset (low-dim) and the replays of its demonstrations."""

    def __init__(self, dataset: Path, task: str, scene: str, generator: str, specs: list[SegmentSpec]):
        from tmg.config import compose, resolved
        from tmg.evaluation.rollout import scene_env
        from tmg.generation.simulators.robosuite import env_interface, interface_name

        plain = resolved(compose("resets", [f"generator={generator}", f"task={task}", f"scene={scene}", f"dataset={dataset}"]))
        self.task = plain["task"]
        observation = {"cameras": [], "image_size": [84, 84], "robot_state": list(self.task.get("robot_state") or []),
                       "object_state": list(self.task.get("object_state") or [])}
        self.env = scene_env(plain, self.task, plain["scene"], observation)
        self.env.reset()
        self.default_model = self.env.env.sim.model.get_xml()     # for files without a per-demo scene XML (below)
        self.scale = PositionScale.of_controller(self.robot.controller)
        self.signals = list(self.task.get("subtask_term_signals") or [])
        self.interface = env_interface(interface_name(self.task), self.env.env)
        self.specs = list(specs)

    # --- simulator access (one place, so the fake environment of the tests can stand in) ---
    @property
    def robot(self):
        """The current robot: restoring a scene XML rebuilds the robots and their controllers, so never keep one."""
        return self.env.env.robots[0]

    def _restore(self, states, model) -> None:
        """Every replay restores a scene XML, the demonstration's or else the environment's own: the simulator is then
        built afresh, so no solver state of an earlier replay carries over and replays are repeatable."""
        from tmg.evaluation.rollout import sync_controllers

        self.env.reset_to({"states": np.asarray(states[0]), "model": model or self.default_model})
        sync_controllers(self.env)

    def _ee(self) -> np.ndarray:
        sim = self.env.env.sim
        sim.forward()
        return np.array(sim.data.site_xpos[sim.model.site_name2id(self.robot.controller.eef_name)])

    def _goal(self) -> np.ndarray:
        return np.array(self.robot.controller.goal_pos, dtype=float)

    def _subtree(self, root_body: str) -> set[int]:
        """Body ids of ``root_body`` and of every body below it."""
        model = self.env.env.sim.model
        root = model.body_name2id(root_body)
        ids, parent = {root}, np.asarray(model.body_parentid)
        changed = True
        while changed:
            new = {int(b) for b in np.flatnonzero(np.isin(parent, list(ids)))} - ids
            ids |= new
            changed = bool(new)
        return ids

    def _carried(self, held: str) -> set[int]:
        """The bodies that move with the hand: the robot (arm and gripper) and the held object ``held`` (an attribute
        of the robosuite environment; ``none`` for a grasp segment, where the hand carries nothing yet)."""
        bodies = self._subtree(self.robot.robot_model.root_body)
        if held_object(held) is not None:
            bodies |= self._subtree(getattr(self.env.env, held).root_body)
        return bodies

    def _touch(self, carried: set[int]) -> bool:
        """Whether anything carried touches anything else (the target, another object, the table)."""
        sim = self.env.env.sim
        body = sim.model.geom_bodyid
        for i in range(sim.data.ncon):
            c = sim.data.contact[i]
            if (int(body[c.geom1]) in carried) != (int(body[c.geom2]) in carried):
                return True
        return False

    def _pose(self, name: str) -> np.ndarray:
        return np.asarray(self.interface.get_object_poses()[name], dtype=float)

    def _success(self) -> bool:
        return bool(self.env.is_success()["task"])

    # --- replays ---
    def reference(self, states, actions, model) -> dict:
        """Replay the recorded actions. Per step: the end effector before the action, the controller goal after it,
        whether each spec's held and target objects touch after it, the target poses; plus the first step each
        termination signal was on and success."""
        self._restore(states, model)
        carried = [self._carried(s.held) for s in self.specs]
        ee, goals, contact, poses, any_ok, first_ok, signal_log = [], [], [], [], False, -1, {}
        for t, a in enumerate(actions):
            ee.append(self._ee())
            poses.append([self._pose(s.target) for s in self.specs])
            self.env.step(np.asarray(a, dtype=float))
            goals.append(self._goal())
            contact.append([self._touch(c) for c in carried])
            for name, on in self.interface.get_subtask_term_signals().items():
                if on and str(name) not in signal_log:
                    signal_log[str(name)] = t
            ok = self._success()
            if ok and first_ok < 0:
                first_ok = t
            any_ok = any_ok or ok
        first_on = {str(s): signal_log.get(str(s), -1) for s in self.signals if s is not None}
        return {"ee": np.asarray(ee), "goal": np.asarray(goals), "contact": np.asarray(contact, dtype=bool).reshape(len(actions), -1),
                "poses": poses, "success_any": any_ok, "success_final": self._success(), "first_on": first_on,
                "first_success": first_ok}

    def _metric(self, name: str) -> bool:
        return bool(self.env.env._get_partial_task_metrics().get(name))

    def perturbed(self, states, actions, model, ref: dict, segments: list[tuple[int, int]], offsets: list,
                  contact_from: list[int], end_metric: str | None = None, ramp_steps: int = 5,
                  ramp_in_steps: int = 0) -> dict:
        """Replay with the commanded target shifted by ``offsets[i]`` (m, world) inside ``segments[i]`` (module
        docstring). ``contact_from[i]``: the reference's pre-contact step of segment ``i`` (where the realised
        displacement is read when this replay touches no earlier). With ``end_metric`` (a key of the environment's
        ``_get_partial_task_metrics``, e.g. Coffee's ``insertion``) the shift of a segment ends at the first step after
        which that check holds and returns to zero linearly over ``ramp_steps`` steps (``metric_step``: that step, -1 when
        never). With ``ramp_in_steps`` R > 0 the shift enters each segment gradually: ``(t - start + 1) / R`` of it at the
        segment's step t, the whole shift from step ``start + R - 1`` on (0: all of it at the first step)."""
        self._restore(states, model)
        carried = [self._carried(s.held) for s in self.specs]
        any_ok, clipped, seg_steps, goal_err, max_dev = False, 0, 0, 0.0, 0.0
        pre_clipped, pre_n, pre_goal_err = 0, 0, 0.0
        first_touch = [-1] * len(segments)
        free = [False] * len(segments)          # a contact counts only after the hand was free in the segment
        metric_step = [-1] * len(segments)
        ee_seen = []
        for t, a in enumerate(actions):
            ee_now = self._ee()
            ee_seen.append(ee_now)
            max_dev = max(max_dev, float(np.linalg.norm(ee_now - ref["ee"][t])))
            shift, inside = shift_at(t, segments, offsets)
            if inside >= 0 and ramp_in_steps > 0:
                shift = shift * ramp_in_factor(t, segments[inside][0], ramp_in_steps)
            if inside >= 0 and metric_step[inside] >= 0:
                shift = shift * ramp_factor(t, metric_step[inside], ramp_steps)
            act = np.array(a, dtype=float)
            if shift is not None:
                target = ref["goal"][t] + shift
                act[:3], was_clipped = self.scale.to_action(target - ee_now)
                if inside >= 0:
                    seg_steps += 1
                    clipped += int(was_clipped)
            self.env.step(act)
            if inside >= 0:
                err = float(np.linalg.norm(self._goal() - target))
                goal_err = max(goal_err, err)
                if first_touch[inside] < 0 and t < contact_from[inside]:        # free motion: neither replay touches yet
                    pre_n += 1
                    pre_clipped += int(was_clipped)
                    pre_goal_err = max(pre_goal_err, err)
                touching = self._touch(carried[inside])
                if first_touch[inside] < 0 and free[inside] and touching:
                    first_touch[inside] = t
                free[inside] = free[inside] or not touching
                if end_metric and metric_step[inside] < 0 and self._metric(end_metric):
                    metric_step[inside] = t
            any_ok = any_ok or self._success()
        pre_steps, pre_disp, pre_err, pre_dir = [], [], [], []
        for i, (s, e) in enumerate(segments):
            p = contact_from[i] if first_touch[i] < 0 else min(contact_from[i], first_touch[i])
            p = min(max(p, s), len(ee_seen) - 1)          # ee_seen[p]: the position after step p-1, before any contact
            d = ee_seen[p] - ref["ee"][p]
            pre_steps.append(p - s)
            pre_disp.append(1000 * float(np.linalg.norm(d)))
            pre_err.append(1000 * float(np.linalg.norm(d - np.asarray(offsets[i], float))))
            pre_dir.append(direction_error_deg(d, offsets[i]))
        return {"metric_step": metric_step, "success_any": any_ok, "success_final": self._success(), "clip_frac": clipped / max(seg_steps, 1),
                "goal_err_mm": 1000 * goal_err, "clip_frac_pre": pre_clipped / max(pre_n, 1), "goal_err_pre_mm": 1000 * pre_goal_err, "max_ee_dev_mm": 1000 * max_dev, "pre_steps": pre_steps,
                "pre_disp_mm": pre_disp, "pre_err_mm": pre_err, "pre_dir_err_deg": pre_dir}


def reference_contact_step(ref: dict, i: int, segment: tuple[int, int], done: int) -> int:
    """The first contact step of segment ``segment`` of spec ``i`` (its before-action position is the last one without
    contact): the first touch after the hand was free of contacts in the segment (a contact that lasts from the segment
    start, such as the grasped object still on the table, is not the approach), or ``done`` (the completion step) when
    there is none."""
    s, e = segment
    touch = np.asarray(ref["contact"][s:e, i], dtype=bool)
    free = np.flatnonzero(~touch)
    if free.size == 0:
        return int(done)
    hits = np.flatnonzero(touch[free[0]:])
    return int(s + free[0] + hits[0]) if hits.size else int(done)


def _read_demo(f, key: str) -> tuple[np.ndarray, np.ndarray, str | None, np.ndarray | None]:
    g = f["data"][key]
    actions = g["actions_executed"][()] if "actions_executed" in g else g["actions"][()]
    model = g.attrs.get("model_file")
    if isinstance(model, bytes):
        model = model.decode()
    sub = g["subtask_of_step"][()] if "subtask_of_step" in g else None
    return g["states"][()], actions, model, sub


_WORKER: dict = {}


INIT_FAILED = "worker initialisation failed"


def _init_worker(args: dict) -> None:
    """Build the worker's environment. A failure is kept and reported by every task of the worker instead of raised:
    a raising initializer makes ``multiprocessing.Pool`` start replacement workers without end."""
    _WORKER["args"] = args
    try:
        import h5py

        _WORKER["replayer"] = Replayer(Path(args["dataset"]), args["task"], args["scene"], args["generator"], args["specs"])
        _WORKER["file"] = h5py.File(args["dataset"], "r")
    except Exception:  # noqa: BLE001
        _WORKER["init_error"] = f"{INIT_FAILED}: " + traceback.format_exc(limit=4).replace("\n", " | ")


def _fmt(values, digits=4) -> str:
    return "|".join(f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in values)


def _one_demo(key: str) -> tuple[list[dict], list[dict]]:
    a = _WORKER["args"]
    specs: list[SegmentSpec] = a["specs"]
    base = {"label": a["label"], "task": a["task"], "plan": a["plan"], "demo": key}
    ref_rows = [dict(base, segment=s.subtask, rule=a["rule"], error="") for s in specs]
    rows: list[dict] = []
    if "init_error" in _WORKER:
        for rr in ref_rows:
            rr["error"] = _WORKER["init_error"]
        return ref_rows, rows
    rp, f = _WORKER["replayer"], _WORKER["file"]
    try:
        states, actions, model, sub = _read_demo(f, key)
        ref = rp.reference(states, actions, model)
        segments, contact_from, frames = [], [], []
        for i, (spec, rr) in enumerate(zip(specs, ref_rows)):
            stored = stored_segment(sub, spec.subtask) if sub is not None else None
            signal = signal_segment(ref["first_on"], rp.signals, spec.subtask, len(actions))
            seg = stored if a["rule"] == "stored" else signal
            own = rp.signals[spec.subtask] if spec.subtask < len(rp.signals) else None
            done = ref["first_on"].get(str(own), -1) if own is not None else ref["first_success"]
            rr.update(steps=len(actions), stored_start=stored[0] if stored else "", stored_end=stored[1] if stored else "",
                      signal_start=signal[0] if signal else "", signal_end=signal[1] if signal else "",
                      seg_start=seg[0] if seg else "", seg_end=seg[1] if seg else "", ref_done=done,
                      ref_success_any=int(ref["success_any"]), ref_success_final=int(ref["success_final"]))
            if seg is None:
                rr["error"] = f"no segment {spec.subtask} by rule {a['rule']}"
                continue
            done_step = done if done >= 0 else seg[1] - 1
            c = reference_contact_step(ref, i, seg, done_step)
            rot = ref["poses"][seg[0]][i][:3, :3]
            stroke = ref["ee"][min(done_step + 1, len(actions) - 1)] - ref["ee"][max(seg[0], done_step - 15)]    # last 15 steps
            sl = rot.T @ stroke / max(np.linalg.norm(stroke), 1e-9)
            approach = ref["ee"][c] - ref["ee"][max(seg[0], c - 10)]                      # the 10 steps before contact
            al = rot.T @ approach / max(np.linalg.norm(approach), 1e-9)
            rr.update(ref_contact=c, stroke_local_x=round(float(sl[0]), 4), stroke_local_y=round(float(sl[1]), 4),
                      stroke_local_z=round(float(sl[2]), 4), approach_local_x=round(float(al[0]), 4),
                      approach_local_y=round(float(al[1]), 4), approach_local_z=round(float(al[2]), 4))
            segments.append(seg)
            contact_from.append(c)
            frames.append(rot)
        if len(segments) != len(specs):
            return ref_rows, rows
        zero = rp.perturbed(states, actions, model, ref, segments, [np.zeros(3)] * len(specs), contact_from,
                            end_metric=a["end_metric"], ramp_steps=a["ramp_steps"])
        for rr in ref_rows:
            rr.update(zero_success_any=int(zero["success_any"]), zero_max_ee_dev_mm=round(zero["max_ee_dev_mm"], 6))
        if a["reference_only"] or (not (ref["success_any"] and zero["success_any"]) and not a["all_demos"]):
            return ref_rows, rows
        local = [plane_directions(s.axis_local, a["directions"]) for s in specs]
        for mm in a["magnitudes_mm"]:
            for d in ([0] if mm == 0 else range(a["directions"])):
                row = dict(base, magnitude_mm=mm, direction=d, angle_deg=round(float(local[0][1][d]), 3), error="")
                try:
                    if mm == 0:
                        res = zero
                    else:
                        offsets = [frames[i] @ local[i][0][d] * (mm / 1000.0) for i in range(len(specs))]
                        res = rp.perturbed(states, actions, model, ref, segments, offsets, contact_from,
                                           end_metric=a["end_metric"], ramp_steps=a["ramp_steps"],
                                           ramp_in_steps=a["ramp_in_steps"])
                    row.update(success_any=int(res["success_any"]), success_final=int(res["success_final"]),
                               clip_frac=round(res["clip_frac"], 4), goal_err_mm=round(res["goal_err_mm"], 4),
                               clip_frac_pre=round(res["clip_frac_pre"], 4), goal_err_pre_mm=round(res["goal_err_pre_mm"], 4),
                               pre_steps=_fmt(res["pre_steps"]), pre_disp_mm=_fmt(res["pre_disp_mm"]),
                               pre_err_mm=_fmt(res["pre_err_mm"]), metric_step=_fmt(res["metric_step"]),
                               pre_dir_err_deg=_fmt(res.get("pre_dir_err_deg", [])))
                except Exception:  # noqa: BLE001  a simulator failure is recorded, not a crash of the whole run
                    row["error"] = traceback.format_exc(limit=2).replace("\n", " | ")
                rows.append(row)
    except Exception:  # noqa: BLE001
        msg = traceback.format_exc(limit=3).replace("\n", " | ")
        for rr in ref_rows:
            rr["error"] = rr["error"] or msg
    return ref_rows, rows


def _append_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)
        fh.flush()


def _read_csv(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def parse_specs(ns: argparse.Namespace) -> list[SegmentSpec]:
    """One ``SegmentSpec`` per ``--segment``; ``--held-object``, ``--target-object`` and ``--axis-local`` (3 numbers per
    segment) must match it in count."""
    n = len(ns.segment)
    if len(ns.held_object) != n or len(ns.target_object) != n or len(ns.axis_local) != 3 * n:
        raise SystemExit("--held-object, --target-object and --axis-local (3 values each) must be given once per --segment")
    return [SegmentSpec(int(ns.segment[i]), ns.held_object[i], ns.target_object[i], tuple(float(x) for x in ns.axis_local[3 * i:3 * i + 3]))
            for i in range(n)]


def run(ns: argparse.Namespace) -> None:
    import multiprocessing

    import h5py

    out = Path(ns.out)
    out.mkdir(parents=True, exist_ok=True)
    specs = parse_specs(ns)
    with h5py.File(ns.dataset, "r") as f:
        keys = list(f["data"].keys())
    demos = select_demos(keys, ns.demos, ns.demo_seed)
    done = {r["demo"] for r in _read_csv(out / "references.csv")}
    todo = [k for k in demos if k not in done]
    plan = "+".join(str(s.subtask) for s in specs)
    args = {"dataset": str(ns.dataset), "label": ns.label, "task": ns.task, "scene": ns.scene, "generator": ns.generator,
            "specs": specs, "plan": plan, "rule": ns.segment_rule, "magnitudes_mm": [float(m) for m in ns.magnitudes_mm],
            "directions": int(ns.directions), "all_demos": bool(ns.all_demos), "reference_only": bool(ns.reference_only),
            "end_metric": ns.end_metric, "ramp_steps": int(ns.ramp_steps), "ramp_in_steps": int(ns.ramp_in_steps)}
    spec = {k: v for k, v in vars(ns).items() if k != "func"}
    spec.update(selected=demos, plan=plan, python=sys.executable,
                directions_local={s.subtask: plane_directions(s.axis_local, ns.directions)[0].round(6).tolist() for s in specs})
    (out / "spec.json").write_text(json.dumps(spec, indent=2, default=str) + "\n")
    print(f"[perturb] {ns.label} plan {plan}: {len(demos)} demos selected, {len(todo)} to do, {ns.workers} workers -> {out}", flush=True)
    if not todo:
        return
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(int(ns.workers), initializer=_init_worker, initargs=(args,)) as pool:
        for i, (ref_rows, rows) in enumerate(pool.imap_unordered(_one_demo, todo), 1):
            if any(str(r.get("error", "")).startswith(INIT_FAILED) for r in ref_rows):
                pool.terminate()
                raise SystemExit(f"[perturb] stopped: {ref_rows[0]['error']}")
            _append_csv(out / "rollouts.csv", ROLLOUT_FIELDS, rows)
            _append_csv(out / "references.csv", REFERENCE_FIELDS, ref_rows)     # last: a demo counts as done once its rollouts are in
            if i % 10 == 0 or i == len(todo):
                print(f"[perturb] {ns.label} plan {plan}: {i}/{len(todo)} demos", flush=True)


def excluded_demos(references: list[dict]) -> dict[tuple, set[str]]:
    """Per (label, task, plan) the demonstrations left out of the perturbed statistics: an error, or a failed
    reference or zero-shift replay (the demonstration does not replay as recorded)."""
    out: dict[tuple, set[str]] = {}
    for r in references:
        key = (r["label"], r["task"], str(r["plan"]))
        bad = bool(r.get("error")) or r.get("ref_success_any") != "1" or r.get("zero_success_any") != "1"
        if bad:
            out.setdefault(key, set()).add(r["demo"])
        else:
            out.setdefault(key, set())
    return out


def summarize(ns: argparse.Namespace) -> None:
    references = [r for p in ns.csv for r in _read_csv(Path(p).with_name("references.csv"))]
    excluded = excluded_demos(references)
    totals = {}
    for r in references:
        totals.setdefault((r["label"], r["task"], str(r["plan"])), set()).add(r["demo"])
    rows = [r for p in ns.csv for r in _read_csv(Path(p))
            if r["demo"] not in excluded.get((r["label"], r["task"], str(r["plan"])), set())]
    for key in sorted(totals):
        print(f"{key[0]:>18} {key[1]:>20} plan {key[2]:>4}: {len(totals[key])} demos, {len(excluded.get(key, ()))} left out "
              f"(reference or zero-shift replay failed): {sorted(excluded.get(key, ()))}")
    table = summarize_rows(rows)
    for r in table:
        print(f"{r['label']:>18} {r['task']:>20} plan {r['plan']:>4} {r['magnitude_mm']:>4.1f} mm  "
              f"{100 * r['success']:6.1f} % [{100 * r['ci_low']:5.1f}, {100 * r['ci_high']:5.1f}]  demos {r['demos']:>3}  "
              f"pre-contact disp {r['pre_disp_mm_mean']:.2f} mm err mean {r['pre_err_mm_mean']:.2f} max {r['pre_err_mm_max']:.2f}  errors {r['errors']}")
    diffs = []
    for a, b in (ns.diff or []):
        for d in paired_difference(table, a, b):
            diffs.append(dict(d, a=a, b=b))
            print(f"  {a} - {b} {d['task']} plan {d['plan']} {d['magnitude_mm']:.1f} mm: "
                  f"{100 * d['diff']:+.1f} pp [{100 * d['ci_low']:+.1f}, {100 * d['ci_high']:+.1f}]")
    if ns.out:
        Path(ns.out).write_text(json.dumps({"excluded": {"|".join(k): sorted(v) for k, v in excluded.items()},
                                            "table": table, "differences": diffs}, indent=2) + "\n")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python -m tmg.analysis.perturb_replay", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="replay demonstrations with shifted insertion targets")
    r.add_argument("--dataset", required=True, type=Path)
    r.add_argument("--label", required=True, help="name of the arm in the output rows (e.g. official, skillmix)")
    r.add_argument("--task", required=True)
    r.add_argument("--scene", default="ours")
    r.add_argument("--generator", default="mimicgen")
    r.add_argument("--segment", type=int, nargs="+", required=True, help="subtask indices whose segments get the target error")
    r.add_argument("--held-object", nargs="+", required=True,
                   help="per segment: the object the robot holds (environment attribute); none for a grasp segment")
    r.add_argument("--target-object", nargs="+", required=True, help="per segment: the object inserted into (its frame defines the plane)")
    r.add_argument("--axis-local", type=float, nargs="+", required=True, help="per segment: insertion axis in the target object's frame (3 numbers)")
    r.add_argument("--segment-rule", choices=("stored", "signal"), default="stored")
    r.add_argument("--demos", type=int, default=200)
    r.add_argument("--demo-seed", type=int, default=0)
    r.add_argument("--magnitudes-mm", type=float, nargs="+", default=[0, 1, 2, 3, 4, 5])
    r.add_argument("--directions", type=int, default=16)
    r.add_argument("--end-metric", default=None,
                   help="end each shift at the first step this partial-task check holds (e.g. coffee: insertion)")
    r.add_argument("--ramp-steps", type=int, default=5, help="steps over which an ended shift returns to zero")
    r.add_argument("--ramp-in-steps", type=int, default=0,
                   help="steps over which the shift enters each segment linearly (0: all of it at the segment's first step)")
    r.add_argument("--all-demos", action="store_true", help="also perturb demonstrations whose reference or zero-shift replay failed")
    r.add_argument("--reference-only", action="store_true", help="only the reference rows (zero-shift check, segments, strokes)")
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--out", required=True, type=Path)
    r.set_defaults(func=run)
    s = sub.add_parser("summarize", help="success vs error size per arm from rollouts.csv files")
    s.add_argument("csv", nargs="+")
    s.add_argument("--diff", nargs=2, action="append", default=None, metavar=("A", "B"),
                   help="also report success(A) - success(B); may be repeated")
    s.add_argument("--out", default=None)
    s.set_defaults(func=summarize)
    ns = p.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    ns.func(ns)


if __name__ == "__main__":
    main()
