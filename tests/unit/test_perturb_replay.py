"""Execution-error robustness replay (``tmg.analysis.perturb_replay``): the simulator-free parts, and the target-shift
logic on a fake environment whose end effector reaches the controller goal every step."""
import numpy as np
import pytest

from tmg.analysis import perturb_replay as pr


def test_directions_are_unit_and_fixed_by_seed():
    a, b = pr.unit_directions(20, 0), pr.unit_directions(20, 0)
    assert a.shape == (20, 3)
    np.testing.assert_allclose(np.linalg.norm(a, axis=1), 1.0)
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, pr.unit_directions(20, 1))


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


def test_offset_only_inside_segment():
    e = np.array([0.001, 0, 0])
    assert pr.offset_at(2, (3, 6), e) is None
    np.testing.assert_array_equal(pr.offset_at(3, (3, 6), e), e)
    np.testing.assert_array_equal(pr.offset_at(6, (3, 6), e), np.zeros(3))


def test_summary_is_mean_of_per_demo_fractions():
    rows = [{"label": "a", "task": "t", "segment": 1, "magnitude_mm": 2, "demo": d, "success_any": s, "error": ""}
            for d, ss in (("x", [1, 1, 0, 0]), ("y", [1, 1, 1, 1])) for s in ss]
    rows.append({"label": "a", "task": "t", "segment": 1, "magnitude_mm": 2, "demo": "z", "success_any": "", "error": "boom"})
    (r,) = pr.summarize_rows(rows)
    assert r["success"] == pytest.approx(0.75) and r["demos"] == 2 and r["rollouts"] == 8 and r["errors"] == 1
    assert 0 <= r["ci_low"] <= r["success"] <= r["ci_high"] <= 1


# --------------------------------------------------------------------------- fake environment: perfect goal tracking
class _Data:
    def __init__(self):
        self.site_xpos = np.zeros((1, 3))


class _Model:
    @staticmethod
    def site_name2id(name):
        return 0


class _Sim:
    def __init__(self):
        self.data, self.model = _Data(), _Model()

    def forward(self):
        pass


class _Controller:
    eef_name = "grip_site"
    input_min, input_max = -1.0, 1.0
    output_min, output_max = -0.05, 0.05

    def __init__(self):
        self.goal_pos = np.zeros(3)


class _Env:
    """End effector jumps to ``ee + 0.05 * clip(a)`` each step; success when x ends within 1.5 mm of ``goal_x``."""

    def __init__(self, goal_x):
        self.sim, self.robots, self.goal_x = _Sim(), [type("R", (), {"controller": _Controller()})()], goal_x
        self.env = self

    def reset_to(self, state):
        self.sim.data.site_xpos[0] = np.asarray(state["states"])[:3]

    def step(self, a):
        c = self.robots[0].controller
        c.goal_pos = self.sim.data.site_xpos[0] + 0.05 * np.clip(np.asarray(a)[:3], -1, 1)
        self.sim.data.site_xpos[0] = c.goal_pos

    def is_success(self):
        return {"task": abs(self.sim.data.site_xpos[0][0] - self.goal_x) < 0.0015}


def _replayer(env):
    rp = object.__new__(pr.Replayer)
    rp.env, rp.robot = env, env.robots[0]
    rp.scale = pr.PositionScale.of_controller(rp.robot.controller)
    rp.signals, rp.interface = [], None
    return rp


def test_target_shift_moves_goal_by_offset_and_zero_shift_reproduces(monkeypatch):
    monkeypatch.setattr("tmg.evaluation.rollout.sync_controllers", lambda env: None)
    actions = np.zeros((10, 7))
    actions[:, 0] = 0.02                       # 1 mm per step along x: ends at x = 10 mm
    states = np.zeros((10, 3))
    rp = _replayer(_Env(goal_x=0.010))
    ref = rp.reference(states, actions, None)
    assert ref["success_final"]
    np.testing.assert_allclose(ref["goal"][-1], [0.010, 0, 0])

    zero = rp.perturbed(states, actions, None, ref, (4, 10), np.zeros(3))
    assert zero["success_final"] and zero["max_ee_dev_mm"] < 1e-9 and zero["goal_err_mm"] < 1e-9

    small = rp.perturbed(states, actions, None, ref, (4, 10), np.array([0.001, 0, 0]), probe_steps=2)
    assert small["success_final"] and small["goal_err_mm"] < 1e-9
    assert small["ee_disp_mm"] == pytest.approx(1.0)            # the end effector really is 1 mm off, not drifting
    big = rp.perturbed(states, actions, None, ref, (4, 10), np.array([0.003, 0, 0]))
    assert not big["success_final"] and big["clip_frac"] == 0

    # a segment that ends before the last step: the error is removed and the reference goal is tracked again
    back = rp.perturbed(states, actions, None, ref, (4, 7), np.array([0.003, 0, 0]))
    assert back["success_final"]
