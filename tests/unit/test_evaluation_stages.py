"""The stage record of ``tmg eval`` (``tmg.evaluation.stages``): the first step at which each stage signal turned on, per
episode row and as reach rates in the summary. A fake MimicGen interface stands in for the simulator."""
import json
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
import yaml

from tmg.config import compose
from tmg.core.records import AttemptRecorder, SignalLog
from tmg.evaluation import rollout, session, stages
from tmg.generation.simulators.scenes import load_task_stages

from .test_evaluation import eval_setup  # noqa: F401  the fake environment, client and resets of the evaluation tests

GENERATORS = Path("configs/experiment/generator")


class FakeInterface:
    """A needle that is grasped after ``grasp_at`` steps and then rises 1.5 cm per step."""

    def __init__(self, env, grasp_at=2):
        self.env, self.grasp_at = env, grasp_at

    def get_subtask_term_signals(self):
        return {"grasp": self.env.steps >= self.grasp_at}

    def get_object_poses(self):
        pose = np.eye(4)
        pose[2, 3] = 0.8 + 0.015 * max(self.env.steps - self.grasp_at, 0)
        return {"needle": pose, "tripod": np.eye(4)}


class Steps:
    steps = 0


def test_signal_log_gives_the_first_step_each_signal_was_on():
    log = SignalLog()
    for signals in ({"grasp": False, "insert": False}, {"grasp": True, "insert": False}, None, {"grasp": False, "insert": False}):
        log.add(signals)
    assert log.first_on() == {"grasp": 1, "insert": -1} and log.series == {"grasp": [0, 1, 0], "insert": [0, 0, 0]}
    assert SignalLog().first_on() == {}
    assert isinstance(AttemptRecorder().term, SignalLog)          # generation records term_first with the same code


def test_stage_record_reads_term_signals_and_declared_checks(monkeypatch):
    env = Steps()
    monkeypatch.setattr(stages, "env_interface", lambda name, e: FakeInterface(e))
    task = {"name": "threading", "env_prefix": "Threading", "subtask_term_signals": ["grasp", None]}
    checks = [{"type": "object_lifted", "name": "needle_lifted", "object": "needle", "height": 0.04}]
    record = stages.build_stage_record(task, env, checks)
    for _episode in range(2):                                     # a second episode starts from a clean record
        env.steps = 0
        record.begin()
        for _ in range(9):
            env.steps += 1
            record.step()
        # grasped after the 2nd step (index 1); more than 4 cm above the start after the 5th (index 4: 4.5 cm)
        assert record.first_on() == {"grasp": 1, "needle_lifted": 4}
    env.steps = 0
    record.begin()
    env.steps = 1
    record.step()
    assert record.first_on() == {"grasp": -1, "needle_lifted": -1}
    # the sources follow the configuration: checks only (CP-Gen), term signals only (MimicGen), nothing
    assert [type(s) for s in stages.build_stage_record({"env_prefix": "Threading"}, env, checks).sources] == [stages.ObjectLifted]
    assert [type(s) for s in stages.build_stage_record(task, env).sources] == [stages.TermSignals]
    assert stages.build_stage_record({"env_prefix": "Threading", "subtask_term_signals": [None]}, env) is None
    with pytest.raises(ValueError, match="not an object of the task's interface"):
        stages.build_stage_record(task, env, [{"type": "object_lifted", "name": "x", "object": "pod", "height": 0.04}])
    with pytest.raises(ValueError, match="unknown type"):
        stages.build_stage_record(task, env, [{"type": "object_inserted", "name": "x"}])


class FakeSim:
    """A drawer joint (qpos 0, qvel 0) and five bodies: world 0, drawer 1 with geom 0 (bottom), mug 2 with geoms 1, 2,
    gripper 3 and its finger body 4 (geom 3)."""

    class Model:
        body_parentid = (0, 0, 0, 0, 3)
        geom_bodyid = (1, 2, 2, 4)
        names: ClassVar[dict] = {"body": {"world": 0, "drawer": 1, "mug_main": 2, "gripper": 3, "finger": 4},
                                 "geom": {"drawer_bottom": 0, "mug_g0": 1, "mug_g1": 2, "finger_pad": 3}, "joint": {"slide": 0}}

        def _id(self, kind, name):
            if name not in self.names[kind]:
                raise KeyError(name)
            return self.names[kind][name]

        def body_name2id(self, name):
            return self._id("body", name)

        def geom_name2id(self, name):
            return self._id("geom", name)

        def joint_name2id(self, name):
            return self._id("joint", name)

        def get_joint_qpos_addr(self, name):
            return self._id("joint", name)

        def get_joint_qvel_addr(self, name):
            return self._id("joint", name)

    class Data:
        def __init__(self):
            self.qpos, self.qvel, self.contacts = np.zeros(1), np.zeros(1), []

        @property
        def ncon(self):
            return len(self.contacts)

        @property
        def contact(self):
            return [type("C", (), {"geom1": a, "geom2": b})() for a, b in self.contacts]

    def __init__(self):
        self.model, self.data = self.Model(), self.Data()


class SimInterface:
    def __init__(self, env):
        self.env = env

    def get_object_poses(self):
        return {"object": np.eye(4)}


def test_joint_position_contact_and_after_checks(monkeypatch):
    env = type("Env", (), {})()
    env.sim = FakeSim()
    monkeypatch.setattr(stages, "env_interface", lambda name, e: SimInterface(e))
    checks = [{"type": "joint_position", "name": "drawer_open", "joint": "slide", "at_most": -0.13},
              {"type": "contact", "name": "touch", "a": {"body": "gripper"}, "b": {"body": "mug_main"}},
              {"type": "contact", "name": "in_drawer", "a": {"body": "mug_main"}, "b": {"geom": "drawer_bottom"}},
              {"type": "joint_position", "name": "drawer_closed", "joint": "slide", "at_least": -0.005, "max_speed": 0.01,
               "after": "drawer_open"}]
    record = stages.build_stage_record({"env_prefix": "MugCleanup"}, env, checks)
    data = env.sim.data
    # (drawer position, drawer speed, contacts) per step: closed at the start, opened, the finger (geom 3, below the
    # gripper body) touches the mug, the mug lands on the bottom, the drawer moves in and then rests closed
    steps = [(0.0, 0.0, []), (-0.14, -0.2, []), (-0.15, 0.0, [(3, 1)]), (-0.15, 0.0, [(2, 0)]), (0.0, 0.3, [(0, 2)]),
             (0.0, 0.0, [])]
    record.begin()
    for q, v, contacts in steps:
        data.qpos[0], data.qvel[0], data.contacts = q, v, contacts
        record.step()
    # closed at step 0 does not count (before drawer_open); moving at step 4 does not count; at rest at step 5
    assert record.first_on() == {"drawer_open": 1, "touch": 2, "in_drawer": 3, "drawer_closed": 5}
    env.sim = FakeSim()                                           # a scene restored with its model: a new simulation
    data = env.sim.data
    record.begin()                                                # a new episode forgets that the drawer was opened
    data.qpos[0], data.qvel[0], data.contacts = 0.0, 0.0, [(3, 0)]   # the finger touches the drawer, not the mug
    record.step()
    assert record.first_on() == {"drawer_open": -1, "touch": -1, "in_drawer": -1, "drawer_closed": -1}
    strict = stages.build_stage_record({"env_prefix": "MugCleanup"}, env, [
        {"type": "joint_position", "name": "lt", "joint": "slide", "below": -0.10},
        {"type": "joint_position", "name": "le", "joint": "slide", "at_most": -0.10},
        {"type": "joint_position", "name": "gt", "joint": "slide", "above": -0.01}])
    strict.begin()
    for q in (-0.10, -0.01, -0.11):
        data.qpos[0] = q
        strict.step()
    assert strict.first_on() == {"lt": 2, "le": 0, "gt": -1}      # -0.10 is at most -0.10 but not below; -0.01 is not above
    bad = [({"type": "joint_position", "name": "x", "joint": "slide"}, "exactly one of"),
           ({"type": "joint_position", "name": "x", "joint": "slide", "below": 0, "above": 0}, "exactly one of"),
           ({"type": "joint_position", "name": "x", "joint": "hinge", "at_most": 0}, "not a joint"),
           ({"type": "contact", "name": "x", "a": {"geom": "lid"}, "b": {"body": "mug_main"}}, "not a geom"),
           ({"type": "contact", "name": "x", "a": {"body": "lid"}, "b": {"body": "mug_main"}}, "not a body"),
           ({"type": "contact", "name": "x", "a": {"site": "s"}, "b": {"body": "mug_main"}}, "a contact side is")]
    for spec, message in bad:
        with pytest.raises(ValueError, match=message):
            stages.build_stage_record({"env_prefix": "MugCleanup"}, env, [spec])
    late = stages.build_stage_record({"env_prefix": "MugCleanup"}, env, [{**checks[3], "after": "lid_open"}])
    late.begin()
    with pytest.raises(ValueError, match="not a signal of the record"):
        late.step()


def test_evaluate_writes_the_stage_record_and_the_reach_rates(eval_setup, monkeypatch):  # noqa: F811
    tmp_path, env, overrides = eval_setup
    # the grasp signal turns on after two steps on every scene; the fake environment succeeds after three on even scenes
    record = stages.StageRecord([stages.TermSignals(FakeInterface(env))])
    monkeypatch.setattr(rollout, "stage_record_of", lambda generator, task, e: record)
    summary = rollout.evaluate(compose("eval", [*overrides, "split=val", "task.horizon=5"]))
    out = tmp_path / "runs/r/eval/val_h5/0000500"
    rows = [json.loads(line) for line in (out / "episodes.jsonl").read_text().splitlines()]
    assert [r["term_first"] for r in rows] == [{"grasp": 1}] * 3 and [r["steps"] for r in rows] == [3, 5, 3]
    assert set(rows[0]) == {"reset_index", "split", "success", "steps", "error", "term_first", "policy_seed", "checkpoint", "seconds"}
    assert summary["all"]["stages"] == {"grasp": {"n": 3, "n_reached": 3, "reach_rate": 1.0}}
    assert summary["by_split"]["val"]["stages"] == summary["all"]["stages"] and summary["all"]["n_success"] == 2


def test_reach_rates_count_only_the_rows_with_a_stage_record():
    rows = [{"split": "test", "success": True, "steps": 9, "term_first": {"grasp": 3, "needle_lifted": 5}},
            {"split": "test", "success": False, "steps": 9, "term_first": {"grasp": 4, "needle_lifted": -1}},
            {"split": "test", "success": False, "steps": 9, "term_first": {"grasp": -1, "needle_lifted": -1}},
            {"split": "test", "success": True, "steps": 9}]                # a row written before the stage record existed
    block = session.summarize(rows)["all"]
    assert block["n"] == 4 and block["n_success"] == 2
    assert block["stages"] == {"grasp": {"n": 3, "n_reached": 2, "reach_rate": 2 / 3},
                               "needle_lifted": {"n": 3, "n_reached": 1, "reach_rate": 1 / 3}}
    old = session.summarize([{"split": "test", "success": True, "steps": 9}])
    assert "stages" not in old["all"] and "stages" not in old["by_split"]["test"]     # old files summarize as before


def test_run_episode_without_a_stage_record_returns_the_old_row():
    class Env:
        steps = 0

        def reset_to(self, scene):
            return {}

        def get_observation(self):
            return {"robot0_eef_pos": np.zeros(3)}

        def step(self, action):
            self.steps += 1
            return self.get_observation(), 0.0, False, {}

        def is_success(self):
            return {"task": self.steps >= 2}

    class Policy:
        def reset(self, seed, task):
            pass

        def act(self, obs):
            return np.zeros(7)

    scene, observation = {"states": np.zeros(1), "model": ""}, {"robot_state": ["robot0_eef_pos"]}
    row = rollout.run_episode(Env(), Policy(), scene, {}, observation, horizon=5, seed=1)
    assert row == {"success": True, "steps": 2, "error": None}
    env = Env()
    record = stages.StageRecord([stages.TermSignals(FakeInterface(env, grasp_at=1))])
    row = rollout.run_episode(env, Policy(), scene, {}, observation, horizon=5, seed=1, stages=record)
    assert row == {"success": True, "steps": 2, "error": None, "term_first": {"grasp": 0}}


def test_committed_stages_files_match_the_tasks_and_rule_files():
    for path in sorted(GENERATORS.glob("*/stages/*.yaml")):
        generator, task_name = path.parts[-3], path.stem
        declared = load_task_stages(generator, task_name)
        task = yaml.safe_load((GENERATORS / generator / "task" / f"{task_name}.yaml").read_text())
        rule = yaml.safe_load((GENERATORS / generator / "coefficients" / f"{task_name}.yaml").read_text())   # the softmax file
        assert set(declared) <= {"subtask_kinds", "stage_checks"}
        if "subtask_kinds" in declared:                            # one kind per subtask of the rule file
            assert len(declared["subtask_kinds"]) == len(rule["subtasks"]) and "grasp" in declared["subtask_kinds"]
        names = [check["name"] for check in declared.get("stage_checks", [])]
        assert len(names) == len(set(names))
        for i, check in enumerate(declared.get("stage_checks", [])):
            assert check["type"] in stages.CHECKS
            if check["type"] == "object_lifted":
                assert check["object"] in task["reference_objects"] and check["height"] > 0
            if "after" in check:                                   # a signal declared before it
                assert check["after"] in names[:i]
        # a generator whose tasks have termination signals needs no checks; one without them declares its own
        assert bool(declared.get("stage_checks")) != bool(task.get("subtask_term_signals"))
    assert load_task_stages("mimicgen", "no_such_task") == {}
    cpgen = {p.stem for p in (GENERATORS / "cpgen/task").glob("*.yaml")}
    assert cpgen == {p.stem for p in (GENERATORS / "cpgen/stages").glob("*.yaml")}      # every CP-Gen task has a stage record
    # the task configs themselves are untouched: they are part of every finished chunk's identity
    assert all("stage_checks" not in yaml.safe_load(p.read_text()) for p in GENERATORS.glob("*/task/*.yaml"))
