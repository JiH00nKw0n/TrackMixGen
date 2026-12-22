"""Execution-error robustness replay (``tmg.analysis.perturb_replay``): the simulator-free parts, and the target-shift
logic on a fake environment whose end effector reaches the controller goal every step."""
import math

import numpy as np
import pytest

from tmg.analysis import perturb_replay as pr


def test_plane_directions_are_even_and_perpendicular():
    for axis in ([1, 0, 0], [0, 0, 1], [0.3, -0.2, 0.9]):
        dirs, deg = pr.plane_directions(axis, 16)
        a = np.asarray(axis, float) / np.linalg.norm(axis)
        assert dirs.shape == (16, 3)
        np.testing.assert_allclose(np.linalg.norm(dirs, axis=1), 1.0)
        np.testing.assert_allclose(dirs @ a, 0.0, atol=1e-12)
        np.testing.assert_allclose(dirs.sum(axis=0), 0.0, atol=1e-12)          # evenly spaced around the circle
        np.testing.assert_allclose(np.diff(deg), 22.5)
        np.testing.assert_allclose(dirs[0] @ dirs[1], np.cos(np.pi / 8))


def test_demo_selection_ignores_key_order():
    keys = [f"demo_{i}" for i in range(50)]
    assert pr.select_demos(keys, 10, 3) == pr.select_demos(list(reversed(keys)), 10, 3)
    assert len(set(pr.select_demos(keys, 10, 3))) == 10
    assert pr.select_demos(keys[:5], 10, 3) == keys[:5]


def test_stored_and_signal_segments():
    sub = np.array([0, 0, 0, 1, 1, 2, 2, 2])
    assert pr.stored_segment(sub, 1) == (3, 5)
    assert pr.stored_segment(sub, 2) == (5, 8)
    assert pr.stored_segment(sub, 3) is None
    with pytest.raises(ValueError):
        pr.stored_segment(np.array([0, 1, 0, 1]), 1)
    signals = ["grasp_1", "insert_1", "grasp_2", None]
    first_on = {"grasp_1": 4, "insert_1": 9, "grasp_2": 15}
    assert pr.signal_segment(first_on, signals, 1, 30) == (5, 10)
    assert pr.signal_segment(first_on, signals, 3, 30) == (16, 30)
    assert pr.signal_segment({"grasp_1": -1}, signals, 1, 30) is None


def test_position_scale_round_trip_and_clip():
    class Ctrl:
        input_min, input_max = -1.0, 1.0
        output_min = [-0.05, -0.05, -0.05, -0.5, -0.5, -0.5]
        output_max = [0.05, 0.05, 0.05, 0.5, 0.5, 0.5]

    s = pr.PositionScale.of_controller(Ctrl)
    a, clipped = s.to_action([0.001, -0.002, 0.003])
    np.testing.assert_allclose(a, [0.02, -0.04, 0.06])
    assert not clipped
    np.testing.assert_allclose(s.to_delta(a), [0.001, -0.002, 0.003])
    a, clipped = s.to_action([0.08, 0, 0])
    assert clipped and a[0] == 1.0


def test_shift_only_inside_segments():
    e1, e2 = np.array([0.001, 0, 0]), np.array([0, 0.002, 0])
    segs = [(3, 6), (9, 12)]
    assert pr.shift_at(2, segs, [e1, e2]) == (None, -1)
    s, i = pr.shift_at(3, segs, [e1, e2])
    assert i == 0 and np.array_equal(s, e1)
    s, i = pr.shift_at(7, segs, [e1, e2])
    assert i == -1 and np.array_equal(s, np.zeros(3))
    s, i = pr.shift_at(11, segs, [e1, e2])
    assert i == 1 and np.array_equal(s, e2)
    assert pr.shift_at(9, [(9, 12)], [e2])[1] == 0 and pr.shift_at(8, [(9, 12)], [e2])[0] is None


def test_summary_is_mean_of_per_demo_fractions():
    rows = [{"label": "a", "task": "t", "plan": "1", "magnitude_mm": 2, "demo": d, "success_any": s, "error": "",
             "pre_disp_mm": "2.0", "pre_err_mm": "0.1"}
            for d, ss in (("x", [1, 1, 0, 0]), ("y", [1, 1, 1, 1])) for s in ss]
    rows.append({"label": "a", "task": "t", "plan": "1", "magnitude_mm": 2, "demo": "z", "success_any": "", "error": "boom"})
    (r,) = pr.summarize_rows(rows)
    assert r["success"] == pytest.approx(0.75) and r["demos"] == 2 and r["rollouts"] == 8 and r["errors"] == 1
    assert 0 <= r["ci_low"] <= r["success"] <= r["ci_high"] <= 1
    assert r["pre_err_mm_max"] == pytest.approx(0.1)
    b = dict(r, label="b", success=0.5, ci_low=0.4, ci_high=0.6)
    (d,) = pr.paired_difference([r, b], "a", "b")
    assert d["diff"] == pytest.approx(0.25) and d["ci_low"] < 0.25 < d["ci_high"]


# --------------------------------------------------------------------------- fake environment: perfect goal tracking
class _Contact:
    geom1, geom2 = 0, 1


class _Data:
    def __init__(self):
        self.site_xpos = np.zeros((1, 3))
        self.ncon, self.contact = 0, [_Contact()]


class _Model:
    geom_bodyid = np.array([1, 2])        # geom 0 on the held body, geom 1 on the target body
    body_parentid = np.array([0, 0, 0, 0])      # world, held, target, robot

    @staticmethod
    def get_xml():
        return "<mujoco/>"

    @staticmethod
    def site_name2id(name):
        return 0

    @staticmethod
    def body_name2id(name):
        return {"held": 1, "target": 2, "robot": 3}[name]


class _Sim:
    def __init__(self):
        self.data, self.model = _Data(), _Model()

    def forward(self):
        pass


class _RobotModel:
    root_body = "robot"


class _Controller:
    eef_name = "grip_site"
    input_min, input_max = -1.0, 1.0
    output_min, output_max = -0.05, 0.05

    def __init__(self):
        self.goal_pos = np.zeros(3)


class _Env:
    """End effector jumps to ``ee + 0.05 * clip(a)`` each step; held and target touch once x > ``touch_x``; success
    when x ends within 1.5 mm of ``goal_x`` and y, z within 1.5 mm of 0."""

    def __init__(self, goal_x, touch_x):
        self.sim, self.robots, self.goal_x, self.touch_x = _Sim(), [type("R", (), {"controller": _Controller(), "robot_model": _RobotModel()})()], goal_x, touch_x
        self.env = self
        self.held, self.target = type("O", (), {"root_body": "held"})(), type("O", (), {"root_body": "target"})()

    def reset_to(self, state):
        assert state["model"]                   # a scene XML is always restored
        self.robots = [type("R", (), {"controller": _Controller(), "robot_model": _RobotModel()})()]     # robosuite rebuilds robots with the XML
        self.sim.data.site_xpos[0] = np.asarray(state["states"])[:3]
        self.sim.data.ncon = 0

    def step(self, a):
        c = self.robots[0].controller
        c.goal_pos = self.sim.data.site_xpos[0] + 0.05 * np.clip(np.asarray(a)[:3], -1, 1)
        self.sim.data.site_xpos[0] = c.goal_pos
        self.sim.data.ncon = int(c.goal_pos[0] > self.touch_x)

    def is_success(self):
        p = self.sim.data.site_xpos[0]
        return {"task": abs(p[0] - self.goal_x) < 0.0015 and abs(p[1]) < 0.0015 and abs(p[2]) < 0.0015}


class _Interface:
    def get_subtask_term_signals(self):
        return {}

    def get_object_poses(self):
        return {"target": np.eye(4)}


def _replayer(env):
    rp = object.__new__(pr.Replayer)
    rp.env, rp.default_model = env, "<mujoco/>"
    rp.scale = pr.PositionScale.of_controller(rp.robot.controller)
    rp.signals, rp.interface = [], _Interface()
    rp.specs = [pr.SegmentSpec(1, "held", "target", (1.0, 0.0, 0.0))]
    return rp


def test_target_shift_is_a_constant_offset_of_the_absolute_goal(monkeypatch):
    monkeypatch.setattr("tmg.evaluation.rollout.sync_controllers", lambda env: None)
    actions = np.zeros((20, 7))
    actions[:, 0] = 0.02                       # 1 mm per step along x (the insertion axis): ends at x = 20 mm
    states = np.zeros((20, 3))
    rp = _replayer(_Env(goal_x=0.020, touch_x=0.0155))
    ref = rp.reference(states, actions, None)
    assert ref["success_final"]
    np.testing.assert_allclose(ref["goal"][-1], [0.020, 0, 0])
    seg = (4, 20)
    c = pr.reference_contact_step(ref, 0, seg, 19)
    assert c == 15 and ref["ee"][c][0] == pytest.approx(0.015)    # last position before the objects touch
    lasting = dict(ref, contact=ref["contact"].copy())
    lasting["contact"][4:7, 0] = True                              # touching from the segment start (object on the table)
    assert pr.reference_contact_step(lasting, 0, seg, 19) == 15
    assert pr.reference_contact_step(dict(ref, contact=np.ones_like(ref["contact"])), 0, seg, 19) == 19

    zero = rp.perturbed(states, actions, None, ref, [seg], [np.zeros(3)], [c])
    assert zero["success_final"] and zero["max_ee_dev_mm"] < 1e-9 and zero["goal_err_mm"] < 1e-9

    dirs, _ = pr.plane_directions((1.0, 0.0, 0.0), 16)
    for d in dirs[:4]:
        small = rp.perturbed(states, actions, None, ref, [seg], [d * 0.001], [c])
        assert small["success_final"] and small["goal_err_mm"] < 1e-9 and small["clip_frac"] == 0
        assert small["pre_disp_mm"][0] == pytest.approx(1.0) and small["pre_err_mm"][0] == pytest.approx(0.0, abs=1e-9)
        big = rp.perturbed(states, actions, None, ref, [seg], [d * 0.003], [c])
        assert not big["success_any"] and big["pre_err_mm"][0] == pytest.approx(0.0, abs=1e-9)

    # the error ends with its segment: the reference goal is tracked again and the demonstration succeeds
    back = rp.perturbed(states, actions, None, ref, [(4, 12)], [dirs[0] * 0.003], [c])
    assert back["success_final"]


def test_failed_replays_are_left_out():
    refs = [{"label": "a", "task": "t", "plan": "1", "demo": "x", "ref_success_any": "1", "zero_success_any": "1", "error": ""},
            {"label": "a", "task": "t", "plan": "1", "demo": "y", "ref_success_any": "1", "zero_success_any": "0", "error": ""},
            {"label": "a", "task": "t", "plan": "1", "demo": "z", "ref_success_any": "0", "zero_success_any": "0", "error": ""}]
    assert pr.excluded_demos(refs) == {("a", "t", "1"): {"y", "z"}}


def test_held_object_none_for_grasp_segments():
    assert pr.held_object("none") is None and pr.held_object("") is None and pr.held_object(None) is None
    assert pr.held_object("piece_1") == "piece_1"


def test_ramp_factor():
    assert pr.ramp_factor(10, 10, 5) == 1.0
    assert pr.ramp_factor(11, 10, 5) == pytest.approx(0.8)
    assert pr.ramp_factor(15, 10, 5) == 0.0 and pr.ramp_factor(30, 10, 5) == 0.0
    assert pr.ramp_factor(11, 10, 0) == 0.0


def test_ramp_in_and_direction_error():
    assert pr.ramp_in_factor(10, 10, 10) == pytest.approx(0.1)
    assert pr.ramp_in_factor(19, 10, 10) == 1.0 and pr.ramp_in_factor(40, 10, 10) == 1.0
    assert pr.ramp_in_factor(10, 10, 0) == 1.0
    assert pr.direction_error_deg([1, 0, 0], [2, 0, 0]) == pytest.approx(0.0)
    assert pr.direction_error_deg([0, 1, 0], [1, 0, 0]) == pytest.approx(90.0)
    assert math.isnan(pr.direction_error_deg([0, 0, 0], [1, 0, 0]))


def test_ramp_in_reaches_the_constant_offset(monkeypatch):
    monkeypatch.setattr("tmg.evaluation.rollout.sync_controllers", lambda env: None)
    actions = np.zeros((20, 7)); actions[:, 0] = 0.02
    states = np.zeros((20, 3))
    rp = _replayer(_Env(goal_x=0.020, touch_x=0.0155))
    ref = rp.reference(states, actions, None)
    e = np.array([0, 0.001, 0])                                       # across the insertion axis
    res = rp.perturbed(states, actions, None, ref, [(2, 20)], [e], [15], ramp_in_steps=10)
    assert res["pre_err_mm"][0] == pytest.approx(0.0, abs=1e-9) and res["pre_dir_err_deg"][0] == pytest.approx(0.0, abs=1e-6)
    early = rp.perturbed(states, actions, None, ref, [(2, 20)], [e], [6], ramp_in_steps=10)
    assert early["pre_disp_mm"][0] == pytest.approx(0.4)              # 4 of 10 ramp steps applied before step 6
