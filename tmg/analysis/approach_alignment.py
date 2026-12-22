"""Alignment of the held object when it first reaches the target's entrance, over every generation attempt.

For each attempt of a pool (successes in ``demo.hdf5``, failures in ``demo_failed.hdf5``, every chunk) the stored
simulator states are restored one by one (no stepping) and, for one insertion of the task (``INSERTIONS``):

1. ``grasp``: the first state in which the grasp signal of the held object is on (MimicGen interface signal);
2. the entrance plane: a plane perpendicular to the target axis, ``plane_mm`` before the target's entrance on the
   approach side (the definitions below say where the entrance is; the distance comes from geometry, never from
   outcomes, and is the same for both arms);
3. ``cross``: the first state after ``grasp`` in which the held object's insertion point, having been beyond the plane
   on the approach side since the grasp, is at or past it (an object lifted from below the entrance first has to rise
   above the plane);
4. ``touch``: the first state after ``grasp`` (after the hand and held object were once free of contacts) in which
   anything carried (robot, held object) touches anything else.

Each attempt is classified: ``prior_failure`` (the task failed before this insertion's subtask: e.g. the first
insertion for TPA insertion 2), ``grasp_failure`` (the grasp signal never came on), ``not_reached`` (never crossed the
plane), ``early_collision`` (touched before crossing) or ``measured``. For ``measured`` attempts, at ``cross``:
``lateral_mm`` = distance of the insertion point from the target axis, ``angle_deg`` = angle between the held
object's axis and the target axis, both in the target object's frame; ``lat_u_mm``/``lat_v_mm`` the signed components.
``insertion_success`` = the insertion's completion check held in any later state (the last subtask: the attempt's
task success); ``final_success`` = the attempt succeeded.

Insertion definitions (``INSERTIONS``; entrance and axes from the MimicGen object models):

- ``threading``: target = the tripod ring: centre = mean of the ``tripod_obj_ring_*`` geoms, axis = tripod x (the ring
  lies in the tripod's y-z plane), entrance = the ring face on the approach side (+x; ring half-thickness 5 mm).
  Insertion point = the needle tip: ``needle_obj_needle`` centre minus its half length (60 mm) along needle y (the
  handle is at +y). Held axis = needle y.
- ``coffee``: target = the pod holder cup: axis point = mean of the ``*pod_holder_cup_body_hc_*`` geoms, axis = coffee
  machine z, entrance = the cup rim (top of those geoms). Insertion point = bottom centre of the pod (pod body centre
  minus ``env.pod_size[2]`` along pod z). Held axis = pod z.
- ``tpa_insert1``: target = the base's square hole (the 3x3 empty cells of its 5x5 pattern, centred on the base
  origin; inner half width 57 mm), axis = base z, entrance = the base top. Insertion point = centre of piece 1's bottom
  plate (its 3x3 layer, half width 51 mm: 6 mm clearance per side) = piece 1 origin in x-y; the plane test uses the
  plate's bottom. ``yaw_deg`` = rotation about the axis to the nearest quarter turn.
- ``tpa_insert2``: target = piece 1's ridge (its middle row, layers 1-2, along piece 1 y; half width 17 mm), axis =
  piece 1 z through the ridge centre (piece 1 origin), entrance = the ridge top. Insertion point = centre of piece 2's
  slot (the empty middle row of its two bottom layers, along piece 2 y; half width 20 mm: 3 mm clearance per side) =
  piece 2 origin in x-y; the plane test uses piece 2's bottom. ``lat_across_mm`` = the lateral component across the
  ridge (the one the clearance limits; the slot is open along the ridge), ``yaw_deg`` = slot-to-ridge rotation to the
  nearest half turn.

- ``mug_place``: target = the drawer's inner cavity, from the drawer link's wall boxes (the link moves with the drawer;
  its frame is the drawer frame): centre = middle of the inner wall faces, axis = link z, entrance = the top of the
  lowest inner wall (the side walls). Insertion point = the centre of the mug's bottom footprint (mesh vertices within
  3 mm of the lowest); the plane test uses the mug's lowest vertex. ``clearance_mm`` = smallest gap from the footprint
  to an inner wall face (negative: over or outside a wall). ``prior``: the drawer was opened first. Placement success =
  the task success (the mug inside the closed drawer).

``final_*`` columns hold the same quantities in the attempt's last stored state (sanity check of the definitions:
seated successes must be within the clearance).

``scan`` writes one CSV row per attempt; ``summarize`` (no simulator) prints counts, distributions (median with a
bootstrap 95% interval, quartiles, 90th percentile), insertion success by misalignment bin (Wilson intervals) and final
success per arm, the comparison on initial scenes both arms share, and the link to ``tmg.analysis.perturb_replay``
runs of the same demonstrations::

    python -m tmg.analysis.approach_alignment scan --pool POOL --task threading --insertion threading \
        --label official --plane-mm 10 --workers 32 --out official.csv
    python -m tmg.analysis.approach_alignment summarize --csv official.csv skillmix.csv --out summary.json
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FIELDS = ["label", "task", "insertion", "chunk", "file", "demo", "steps", "final_success", "scene_key", "category",
          "grasp_step", "cross_step", "touch_step", "touch_with", "lateral_mm", "lat_u_mm", "lat_v_mm", "angle_deg",
          "axial_mm_at_cross", "contact_at_cross", "lat_across_mm", "yaw_deg", "insertion_success", "insertion_step",
          "lateral_mm_at_insertion_done", "final_lateral_mm", "final_across_mm", "final_yaw_deg", "clearance_mm",
          "final_clearance_mm", "error"]
LATERAL_BINS = [0, 1, 2, 3, 5, math.inf]
ANGLE_BINS = [0, 2, 5, 10, 20, math.inf]


# ----------------------------------------------------------------------------------------------- simulator-free parts
def lateral_and_axial(point, origin, axis) -> tuple[float, float, np.ndarray]:
    """Distance of ``point`` from the line ``origin + s * axis`` (m), its signed coordinate along ``axis`` from ``origin``
    (m) and the perpendicular offset vector."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    d = np.asarray(point, float) - np.asarray(origin, float)
    s = float(d @ a)
    perp = d - s * a
    return float(np.linalg.norm(perp)), s, perp


def axis_angle_deg(u, v) -> float:
    """Angle between two lines (degrees, 0..90): the sign of either direction does not matter."""
    u = np.asarray(u, float) / np.linalg.norm(u)
    v = np.asarray(v, float) / np.linalg.norm(v)
    return float(np.degrees(np.arccos(min(1.0, abs(float(u @ v))))))


def yaw_deg(held_dir, target_dir, axis, period: float) -> float:
    """Rotation about ``axis`` between two directions projected on the plane perpendicular to it, folded to the
    object's symmetry ``period`` (degrees) and reported as the distance to the nearest symmetric pose (0..period/2)."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    h = np.asarray(held_dir, float) - a * float(np.asarray(held_dir, float) @ a)
    t = np.asarray(target_dir, float) - a * float(np.asarray(target_dir, float) @ a)
    ang = math.degrees(math.atan2(float(np.cross(t, h) @ a), float(t @ h))) % period
    return float(min(ang, period - ang))


def box_extent(center, rot, half, direction) -> float:
    """Largest coordinate along unit ``direction`` of a box (world centre, 3x3 rotation, half sizes)."""
    d = np.asarray(direction, float)
    return float(np.asarray(center, float) @ d + np.sum(np.abs(np.asarray(rot, float).T @ d) * np.asarray(half, float)))


def classify(prior_ok: bool, grasp: int, cross: int, touch: int) -> str:
    """The category of one attempt for one insertion (module docstring)."""
    if not prior_ok:
        return "prior_failure"
    if grasp < 0:
        return "grasp_failure"
    if touch >= 0 and (cross < 0 or touch < cross):
        return "early_collision"
    if cross < 0:
        return "not_reached"
    return "measured"


def first_crossing(axial_from_entrance, plane: float, start: int) -> int:
    """First index ``>= start`` at which the axial distance to the entrance is at or below ``plane``; -1 when none."""
    a = np.asarray(axial_from_entrance, float)
    idx = np.flatnonzero(a[start:] <= plane)
    return int(start + idx[0]) if idx.size else -1


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def median_ci(values, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Median with a percentile-bootstrap 95% interval."""
    v = np.asarray(values, float)
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    meds = np.median(rng.choice(v, size=(n_boot, v.size), replace=True), axis=1)
    return float(np.median(v)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def bin_label(x: float, edges) -> str:
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo <= x < hi:
            return f"{lo}-{hi}" if hi != math.inf else f">={lo}"
    return "nan"


# ------------------------------------------------------------------------------------------------------- definitions
@dataclass(frozen=True)
class Insertion:
    """One insertion of a task: the held and target objects (environment attributes), the grasp signal, the signal or
    check that completes it (``signal:<name>``, ``metric:<name>`` of ``_get_partial_task_metrics``, or ``task``), and
    the signals that must have fired before its subtask (``prior``)."""

    task: str
    held: str
    target: str
    grasp_signal: str
    completion: str
    prior: tuple[str, ...] = ()


INSERTIONS = {
    "threading": Insertion("threading", "needle", "tripod", "grasp", "task"),
    "coffee": Insertion("coffee", "coffee_pod", "coffee_machine", "grasp", "metric:insertion"),
    "tpa_insert1": Insertion("three_piece_assembly", "piece_1", "base", "grasp_1", "signal:insert_1"),
    "tpa_insert2": Insertion("three_piece_assembly", "piece_2", "piece_1", "grasp_2", "task", prior=("insert_1",)),
    "mug_place": Insertion("mug_cleanup", "cleanup_object", "drawer", "grasp", "task", prior=("open",)),
}


class Geometry:
    """Target frame, entrance and the held object's insertion point of one insertion, read from the simulator."""

    def __init__(self, env, ins: Insertion):
        self.env, self.ins = env, ins
        m = env.sim.model
        self.names = [m.geom_id2name(i) or "" for i in range(m.ngeom)]
        held_root = m.body_name2id(getattr(env, ins.held).root_body)
        target_root = m.body_name2id(getattr(env, ins.target).root_body)
        self.held_body, self.target_body = held_root, target_root
        self.held_boxes = self._boxes(held_root)
        self.target_boxes = self._boxes(target_root)
        if ins.task == "threading":
            self.ring = [i for i, n in enumerate(self.names) if n.startswith("tripod_obj_ring_")]
            self.needle = self.names.index("needle_obj_needle")
        if ins.task == "coffee":
            self.cup = [i for i, n in enumerate(self.names) if "pod_holder_cup_body_hc_" in n]
        if ins.task == "mug_cleanup":
            self._init_mug()

    def _init_mug(self) -> None:
        """The drawer's inner cavity in the drawer-link frame (from the link's wall boxes) and the mug's mesh vertices
        in the mug body frame (bottom footprint: vertices within 3 mm of the lowest one)."""
        env = self.env
        m, d = env.sim.model, env.sim.data
        raw = getattr(m, "_model", m)
        self.link = m.body_name2id("DrawerObject_drawer_link")
        lR, lp = d.body_xmat[self.link].reshape(3, 3), d.body_xpos[self.link]
        x_lo, x_hi, y_lo, y_hi, tops = -np.inf, np.inf, -np.inf, np.inf, []
        for g in range(m.ngeom):
            if int(m.geom_bodyid[g]) != self.link or int(m.geom_type[g]) != 6 or "bottom" in self.names[g]:
                continue
            c = lR.T @ (d.geom_xpos[g] - lp)
            h = np.abs(lR.T @ d.geom_xmat[g].reshape(3, 3)) @ np.asarray(m.geom_size[g])   # half extents in the link frame
            if h[0] < h[1]:            # a wall across x (thin in x): side wall
                if c[0] > 0:
                    x_hi = min(x_hi, c[0] - h[0])
                else:
                    x_lo = max(x_lo, c[0] + h[0])
            else:                      # thin in y: front or back wall
                if c[1] > 0:
                    y_hi = min(y_hi, c[1] - h[1])
                else:
                    y_lo = max(y_lo, c[1] + h[1])
            tops.append(c[2] + h[2])
        self.cavity = (x_lo, x_hi, y_lo, y_hi)
        self.rim = min(tops)          # the lowest inner-wall top: below it the mug is inside every wall's height
        mb = self.held_body
        bR, bp = d.body_xmat[mb].reshape(3, 3), d.body_xpos[mb]
        verts = []
        for g in range(m.ngeom):
            if int(m.geom_bodyid[g]) != mb or int(m.geom_type[g]) != 7 or int(m.geom_contype[g]) + int(m.geom_conaffinity[g]) == 0:
                continue
            k = int(raw.geom_dataid[g])
            v = np.asarray(raw.mesh_vert[raw.mesh_vertadr[k]: raw.mesh_vertadr[k] + raw.mesh_vertnum[k]], float)
            world = d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T
            verts.append((world - bp) @ bR)                                                # mug body frame
        self.mug_verts = np.concatenate(verts)
        zmin = self.mug_verts[:, 2].min()
        self.footprint = self.mug_verts[self.mug_verts[:, 2] < zmin + 0.003]
        lo, hi = self.footprint[:, :2].min(axis=0), self.footprint[:, :2].max(axis=0)
        self.bottom_centre = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, zmin])

    def _measure_mug(self) -> dict:
        d = self.env.sim.data
        lR, lp = d.body_xmat[self.link].reshape(3, 3), d.body_xpos[self.link]
        bR, bp = d.body_xmat[self.held_body].reshape(3, 3), d.body_xpos[self.held_body]
        x_lo, x_hi, y_lo, y_hi = self.cavity
        origin = lp + lR @ np.array([(x_lo + x_hi) / 2, (y_lo + y_hi) / 2, self.rim])
        axis = lR[:, 2]
        to_link = lambda pts: (bp + pts @ bR.T - lp) @ lR                                     # noqa: E731
        lowest = float(to_link(self.mug_verts)[:, 2].min()) - self.rim
        fp = to_link(self.footprint)
        clearance = float(np.min(np.minimum.reduce([fp[:, 0] - x_lo, x_hi - fp[:, 0], fp[:, 1] - y_lo, y_hi - fp[:, 1]])))
        return {"origin": origin, "axis": axis, "entrance": 0.0, "point": bp + bR @ self.bottom_centre, "lead": lowest,
                "held_axis": bR[:, 2], "frame": lR, "clearance": clearance}

    def _subtree(self, root: int) -> set[int]:
        parent = np.asarray(self.env.sim.model.body_parentid)
        ids = {root}
        while True:
            new = {int(b) for b in np.flatnonzero(np.isin(parent, list(ids)))} - ids
            if not new:
                return ids
            ids |= new

    def _boxes(self, root: int) -> list[int]:
        m = self.env.sim.model
        bodies = self._subtree(root)
        return [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in bodies and int(m.geom_type[g]) == 6
                and int(m.geom_contype[g]) + int(m.geom_conaffinity[g]) > 0]

    def measure(self) -> dict:
        """Current target frame and held object: ``origin`` (axis point), ``axis`` (unit, pointing from the target
        towards the approach side), ``entrance`` (axial coordinate of the entrance from ``origin``), ``point`` (the held
        insertion point for the lateral distance), ``lead`` (axial coordinate of the held object's leading point),
        ``held_axis``, ``frame`` (target rotation)."""
        d, m, ins = self.env.sim.data, self.env.sim.model, self.ins
        if ins.task == "mug_cleanup":
            return self._measure_mug()
        tR = d.body_xmat[self.target_body].reshape(3, 3)
        hR = d.body_xmat[self.held_body].reshape(3, 3)
        if ins.task == "threading":
            origin = np.mean([d.geom_xpos[g] for g in self.ring], axis=0)
            axis = tR[:, 0]
            entrance = 0.005                                       # ring half thickness along x
            nR = d.geom_xmat[self.needle].reshape(3, 3)
            tip = d.geom_xpos[self.needle] - float(m.geom_size[self.needle][1]) * nR[:, 1]
            return {"origin": origin, "axis": axis, "entrance": entrance, "point": tip,
                    "lead": float((tip - origin) @ axis), "held_axis": nR[:, 1], "frame": tR}
        if ins.task == "coffee":
            pts = np.array([d.geom_xpos[g] for g in self.cup])
            origin = pts.mean(axis=0)
            axis = tR[:, 2]
            entrance = max(box_extent(d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g], axis) for g in self.cup) - float(origin @ axis)
            bottom = d.body_xpos[self.held_body] - float(self.env.pod_size[2]) * hR[:, 2]
            return {"origin": origin, "axis": axis, "entrance": entrance, "point": bottom,
                    "lead": float((bottom - origin) @ axis), "held_axis": hR[:, 2], "frame": tR}
        origin = np.array(d.body_xpos[self.target_body])
        axis = tR[:, 2]
        entrance = max(box_extent(d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g], axis) for g in self.target_boxes) - float(origin @ axis)
        lowest = -max(box_extent(d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g], -axis) for g in self.held_boxes) - float(origin @ axis)
        if ins.held == "piece_1":       # square plate into the base's square hole: symmetric under quarter turns
            yaw = yaw_deg(hR[:, 0], tR[:, 0], tR[:, 2], 90.0)
            across = None
        else:                           # piece 2's slot (along its y) over piece 1's ridge (along its y): half turns
            yaw = yaw_deg(hR[:, 1], tR[:, 1], tR[:, 2], 180.0)
            across = tR[:, 0]
        return {"origin": origin, "axis": axis, "entrance": entrance, "point": np.array(d.body_xpos[self.held_body]),
                "lead": lowest, "held_axis": hR[:, 2], "frame": tR, "yaw": yaw, "across": across}


# ------------------------------------------------------------------------------------------------------ simulator part
_W: dict = {}


def _init(args: dict) -> None:
    from tmg.analysis.perturb_replay import Replayer

    _W["args"] = args
    try:
        _W["rp"] = Replayer(Path(args["env_file"]), args["task"], args["scene"], "mimicgen", [])
    except Exception:  # noqa: BLE001  reported by every task of the worker (a raising initializer respawns workers)
        _W["init_error"] = traceback.format_exc(limit=4).replace("\n", " | ")


def _carried(env, held: str, geometry: Geometry) -> set[int]:
    robot = env.robots[0]
    return geometry._subtree(env.sim.model.body_name2id(robot.robot_model.root_body)) | geometry._subtree(geometry.held_body)


def _touch(env, carried: set[int]) -> str:
    sim = env.sim
    body = sim.model.geom_bodyid
    for i in range(sim.data.ncon):
        c = sim.data.contact[i]
        b1, b2 = int(body[c.geom1]), int(body[c.geom2])
        if (b1 in carried) != (b2 in carried):
            other = b2 if b1 in carried else b1
            return sim.model.body_id2name(other) or str(other)
    return ""


def scan_attempt(item: tuple[str, str, str, bool]) -> dict:
    """One attempt: ``(chunk, file, demo key, final success)``."""
    a = _W["args"]
    chunk, path, key, success = item
    ins: Insertion = INSERTIONS[a["insertion"]]
    row = {"label": a["label"], "task": ins.task, "insertion": a["insertion"], "chunk": chunk, "file": Path(path).name,
           "demo": key, "final_success": int(success), "error": ""}
    if "init_error" in _W:
        row["error"] = "worker init: " + _W["init_error"]
        return row
    try:
        import h5py

        from tmg.evaluation.rollout import sync_controllers

        rp = _W["rp"]
        with h5py.File(path, "r") as f:
            g = f["data"][key]
            states = g["states"][()]
            model = g.attrs.get("model_file")
        model = model.decode() if isinstance(model, bytes) else model
        rp.env.reset_to({"states": states[0], "model": model or rp.default_model})
        sync_controllers(rp.env)
        env = rp.env.env
        geo = Geometry(env, ins)
        carried = _carried(env, ins.held, geo)
        interface = rp.interface
        poses0 = interface.get_object_poses()
        row["scene_key"] = "|".join(f"{k}:" + ",".join(f"{v:.4f}" for v in np.asarray(p)[:3, 3]) for k, p in sorted(poses0.items()))
        plane = a["plane_mm"] / 1000.0
        T = len(states)
        prior_seen = {s: False for s in ins.prior}
        grasp = cross = touch = ins_step = -1
        free = armed = False
        touch_with = ""
        at_cross = None
        profile = {float(pm): [False, None] for pm in a.get("profile_mm") or []}   # plane (mm) -> [armed, lateral mm at crossing]
        lat_done = ""
        for t in range(T):
            env.sim.set_state_from_flattened(states[t])
            env.sim.forward()
            sig = interface.get_subtask_term_signals()
            for s in prior_seen:
                prior_seen[s] = prior_seen[s] or bool(sig.get(s))
            if grasp < 0 and all(prior_seen.values()) and sig.get(ins.grasp_signal):
                grasp = t
            if grasp < 0:
                continue
            if ins_step < 0:
                kind, _, name = ins.completion.partition(":")
                done = (kind == "signal" and bool(sig.get(name))) or (kind == "metric" and bool(env._get_partial_task_metrics().get(name)))
                if done:
                    ins_step = t
            other = _touch(env, carried)
            if not free:
                free = not other
            elif touch < 0 and other and (cross < 0):
                touch, touch_with = t, other
            if profile or (ins_step == t):
                gp = geo.measure()
                ahead_p = 1000 * (gp["lead"] - gp["entrance"])
                lat_p = 1000 * lateral_and_axial(gp["point"], gp["origin"], gp["axis"])[0]
                for pm, st in profile.items():
                    if st[1] is None:
                        if not st[0]:
                            st[0] = ahead_p > pm
                        elif ahead_p <= pm:
                            st[1] = lat_p
                if ins_step == t:
                    lat_done = round(lat_p, 3)
            if cross < 0:
                g_ = geo.measure()
                ahead = g_["lead"] - g_["entrance"]
                if not armed:
                    armed = ahead > plane              # the held object must first be beyond the plane on the approach side
                elif ahead <= plane:
                    cross = t
                    at_cross = (g_, other)
        prior_ok = all(prior_seen.values()) or not ins.prior
        if ins.prior and not all(prior_seen.values()):
            prior_ok = False
        row.update(steps=T, grasp_step=grasp, cross_step=cross, touch_step=touch, touch_with=touch_with)
        row["category"] = classify(prior_ok, grasp, cross, touch)
        if ins.completion == "task":
            row["insertion_success"] = int(success)
        else:
            row["insertion_success"] = int(ins_step >= 0 or bool(success))
        row["insertion_step"] = ins_step
        row["lateral_mm_at_insertion_done"] = lat_done
        for pm, st in profile.items():
            row[f"lat_at_{pm:g}mm"] = "" if st[1] is None else round(st[1], 3)
        if at_cross is not None:
            g_, other = at_cross
            lat, _, perp = lateral_and_axial(g_["point"], g_["origin"], g_["axis"])
            local = np.asarray(g_["frame"]).T @ perp
            axis_local = np.asarray(g_["frame"]).T @ g_["axis"]
            u_idx = [i for i in range(3) if abs(axis_local[i]) < 0.5][:2]
            row.update(lateral_mm=round(1000 * lat, 3), lat_u_mm=round(1000 * float(local[u_idx[0]]), 3),
                       lat_v_mm=round(1000 * float(local[u_idx[1]]), 3),
                       angle_deg=round(axis_angle_deg(g_["held_axis"], g_["axis"]), 3),
                       axial_mm_at_cross=round(1000 * (g_["lead"] - g_["entrance"]), 3), contact_at_cross=int(bool(other)))
            if g_.get("across") is not None:
                row["lat_across_mm"] = round(1000 * abs(float(perp @ g_["across"])), 3)
            if g_.get("yaw") is not None:
                row["yaw_deg"] = round(g_["yaw"], 3)
            if g_.get("clearance") is not None:
                row["clearance_mm"] = round(1000 * g_["clearance"], 3)
        gf = geo.measure()                                  # the last stored state (the attempt's end)
        latf, _, perpf = lateral_and_axial(gf["point"], gf["origin"], gf["axis"])
        row["final_lateral_mm"] = round(1000 * latf, 3)
        if gf.get("across") is not None:
            row["final_across_mm"] = round(1000 * abs(float(perpf @ gf["across"])), 3)
        if gf.get("yaw") is not None:
            row["final_yaw_deg"] = round(gf["yaw"], 3)
        if gf.get("clearance") is not None:
            row["final_clearance_mm"] = round(1000 * gf["clearance"], 3)
    except Exception:  # noqa: BLE001
        row["error"] = traceback.format_exc(limit=3).replace("\n", " | ")
    return row


def pool_attempts(pool: Path) -> list[tuple[str, str, str, bool]]:
    """Every attempt of a MimicGen pool: ``(chunk, file, demo key, success)`` from each chunk's ``demo.hdf5`` and
    ``demo_failed.hdf5``."""
    import h5py

    out = []
    for path in sorted(glob.glob(str(Path(pool) / "chunks" / "*" / "*" / "demo*.hdf5"))):
        name = Path(path).name
        if name not in ("demo.hdf5", "demo_failed.hdf5"):
            continue
        chunk = Path(path).parent.parent.name
        with h5py.File(path, "r") as f:
            keys = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[-1])) if "data" in f else []
        out += [(chunk, path, k, name == "demo.hdf5") for k in keys]
    return out


def scan(ns: argparse.Namespace) -> None:
    import multiprocessing

    items = pool_attempts(Path(ns.pool))
    if ns.max_attempts:
        items = items[: ns.max_attempts]
    ins = INSERTIONS[ns.insertion]
    args = {"label": ns.label, "insertion": ns.insertion, "task": ins.task, "scene": ns.scene,
            "plane_mm": float(ns.plane_mm), "env_file": items[0][1], "profile_mm": [float(x) for x in ns.profile_mm or []]}
    fields = FIELDS + [f"lat_at_{x:g}mm" for x in args["profile_mm"]]
    out = Path(ns.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"[align] {ns.label} {ns.insertion}: {len(items)} attempts, plane {ns.plane_mm} mm, {ns.workers} workers -> {out}", flush=True)
    with multiprocessing.get_context("spawn").Pool(int(ns.workers), initializer=_init, initargs=(args,)) as pool, \
            open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for i, row in enumerate(pool.imap_unordered(scan_attempt, items, chunksize=4), 1):
            if str(row.get("error", "")).startswith("worker init"):
                pool.terminate()
                raise SystemExit(f"[align] stopped: {row['error']}")
            w.writerow(row)
            if i % 200 == 0:
                fh.flush()
                print(f"[align] {ns.label} {ns.insertion}: {i}/{len(items)}", flush=True)


# ------------------------------------------------------------------------------------------------------------ summary
def _read(paths) -> list[dict]:
    rows = []
    for p in paths:
        with open(p, newline="") as fh:
            rows += list(csv.DictReader(fh))
    return rows


def summarize_rows(rows: list[dict]) -> dict:
    """Per (insertion, label): counts, distributions, success by bin, final success; paired scenes across labels."""
    out: dict = {"arms": {}, "paired": {}}
    groups: dict = {}
    for r in rows:
        groups.setdefault((r["insertion"], r["label"]), []).append(r)
    for (ins, label), rs in sorted(groups.items()):
        ok = [r for r in rs if not r.get("error")]
        cats: dict = {}
        for r in ok:
            cats[r["category"]] = cats.get(r["category"], 0) + 1
        meas = [r for r in ok if r["category"] == "measured"]
        lat = np.array([float(r["lateral_mm"]) for r in meas]) if meas else np.array([])
        ang = np.array([float(r["angle_deg"]) for r in meas]) if meas else np.array([])
        reached = [r for r in ok if r["category"] in ("measured", "early_collision", "not_reached")]
        arm = {"attempts": len(rs), "errors": len(rs) - len(ok), "categories": cats,
               "final_success": wilson(sum(int(r["final_success"]) for r in ok), len(ok)),
               "insertion_success_given_grasped": wilson(sum(int(r["insertion_success"]) for r in reached), len(reached)),
               "insertion_success_given_measured": wilson(sum(int(r["insertion_success"]) for r in meas), len(meas)),
               "contact_at_cross": int(sum(int(r["contact_at_cross"] or 0) for r in meas))}
        for name, v in (("lateral_mm", lat), ("angle_deg", ang)):
            if v.size:
                arm[name] = {"n": int(v.size), "median": median_ci(v), "q25": float(np.percentile(v, 25)),
                             "q75": float(np.percentile(v, 75)), "p90": float(np.percentile(v, 90)),
                             "hist": np.histogram(v, bins=np.linspace(0, 20 if name == "lateral_mm" else 30, 41))[0].tolist()}
        for name, edges in (("lateral_mm", LATERAL_BINS), ("angle_deg", ANGLE_BINS)):
            bins = {}
            for r in meas:
                b = bin_label(float(r[name]), edges)
                k, n = bins.get(b, (0, 0))
                bins[b] = (k + int(r["insertion_success"]), n + 1)
            arm[f"success_by_{name}"] = {b: {"n": n, "success": wilson(k, n)} for b, (k, n) in bins.items()}
        out["arms"][f"{ins}|{label}"] = arm
    by_ins: dict = {}
    for (ins, label), rs in groups.items():
        by_ins.setdefault(ins, {})[label] = {r["scene_key"]: r for r in rs if not r.get("error") and r.get("scene_key")}
    for ins, labs in by_ins.items():
        names = sorted(labs)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                common = set(labs[a]) & set(labs[b])
                both = [k for k in common if labs[a][k]["category"] == "measured" and labs[b][k]["category"] == "measured"]
                rec = {"shared_scenes": len(common), "both_measured": len(both)}
                if both:
                    da = np.array([float(labs[a][k]["lateral_mm"]) for k in both])
                    db = np.array([float(labs[b][k]["lateral_mm"]) for k in both])
                    rec.update(median_lateral=(float(np.median(da)), float(np.median(db))),
                               median_paired_diff=median_ci(da - db),
                               insertion_success=(wilson(sum(int(labs[a][k]["insertion_success"]) for k in both), len(both)),
                                                  wilson(sum(int(labs[b][k]["insertion_success"]) for k in both), len(both))))
                out["paired"][f"{ins}|{a}|{b}"] = rec
    return out


def link_perturbation(rows: list[dict], dataset_sidecar: Path, rollouts: Path, references: Path, label: str,
                      magnitudes=(3.0, 5.0)) -> dict:
    """Per-demo success under added offsets (a ``perturb_replay`` run on a dataset made from this pool) by tercile of
    the demo's measured initial lateral misalignment. The dataset's sidecar maps its demos to (chunk, pool demo key)."""
    side = json.loads(Path(dataset_sidecar).read_text())
    chosen = side["chosen"]
    meas = {(r["chunk"], r["demo"]): r for r in rows if r["label"] == label and r["file"] == "demo.hdf5" and r["category"] == "measured"}
    with open(references, newline="") as fh:
        refs = {r["demo"]: r for r in csv.DictReader(fh)}
    excluded = {d for d, r in refs.items() if r.get("error") or r.get("ref_success_any") != "1" or r.get("zero_success_any") != "1"}
    per_demo: dict = {}
    with open(rollouts, newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get("error") or r["demo"] in excluded or float(r["magnitude_mm"]) not in magnitudes:
                continue
            per_demo.setdefault((r["demo"], float(r["magnitude_mm"])), []).append(int(r["success_any"]))
    linked = []
    for (demo, mm), s in per_demo.items():
        j = int(demo.split("_")[1])
        c = chosen[j]
        m = meas.get((c["chunk"], c["demo_key"]))
        if m is not None:
            linked.append((float(m["lateral_mm"]), float(m["angle_deg"]), mm, float(np.mean(s))))
    out = {"excluded_zero_replay": sorted(excluded), "linked_demos": len({d for d, _ in per_demo}), "by_tercile": {}}
    if linked:
        lat = np.array([x[0] for x in linked])
        cuts = np.percentile(lat, [100 / 3, 200 / 3])
        for mm in magnitudes:
            sel = [x for x in linked if x[2] == mm]
            for name, lo, hi in (("low", -1, cuts[0]), ("mid", cuts[0], cuts[1]), ("high", cuts[1], math.inf)):
                v = [x[3] for x in sel if lo < x[0] <= hi]
                out["by_tercile"][f"{mm}mm|{name}"] = {"lateral_range_mm": [float(max(lo, 0)), float(hi)], "demos": len(v),
                                                        "mean_success": float(np.mean(v)) if v else float("nan")}
        out["n_linked"] = len({(x[0], x[1]) for x in linked})
    return out


def summarize(ns: argparse.Namespace) -> None:
    rows = _read(ns.csv)
    out = summarize_rows(rows)
    for spec in ns.link or []:
        label, side, roll = spec.split(",")
        out.setdefault("perturbation_link", {})[label] = link_perturbation(rows, Path(side), Path(roll), Path(roll).with_name("references.csv"), label)
    text = json.dumps(out, indent=1, default=float)
    if ns.out:
        Path(ns.out).write_text(text + "\n")
    print(text)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python -m tmg.analysis.approach_alignment", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan", help="one CSV row per attempt of a pool")
    s.add_argument("--pool", required=True)
    s.add_argument("--insertion", required=True, choices=sorted(INSERTIONS))
    s.add_argument("--label", required=True)
    s.add_argument("--scene", default="ours")
    s.add_argument("--plane-mm", type=float, default=10.0)
    s.add_argument("--max-attempts", type=int, default=0)
    s.add_argument("--profile-mm", type=float, nargs="*", default=None,
                   help="also record the lateral distance when each of these planes (mm before the entrance) is first crossed")
    s.add_argument("--workers", type=int, default=8)
    s.add_argument("--out", required=True)
    s.set_defaults(func=scan)
    m = sub.add_parser("summarize", help="distributions and success by misalignment from scan CSVs")
    m.add_argument("--csv", nargs="+", required=True)
    m.add_argument("--link", action="append", help="label,DATASET.json sidecar,perturb_replay rollouts.csv")
    m.add_argument("--out", default=None)
    m.set_defaults(func=summarize)
    ns = p.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ns.func(ns)


if __name__ == "__main__":
    main()
