"""``tmg.data.scene_model`` and its use by ``tmg rerender``: the scene XML of a demonstration without ``model_file``
rebuilt from its stored states, checked with a fake simulator whose body positions follow the XML and the state."""
import json
import xml.etree.ElementTree as ET

import h5py
import numpy as np
import pytest

from tmg.config import compose, resolved
from tmg.data import rerender as rr
from tmg.data import scene_model as sm

SCENE = """<mujoco model="scene"><worldbody>
  <body name="table" pos="0 0 0.8"><body name="peg1" pos="0.1 0.2 0.05" quat="1 0 0 0"><geom size="0.01"/></body></body>
  <body name="frame" pos="1 2 0" euler="0 0 1.5707963267948966"><body name="peg2" pos="0 0 0.05"/></body>
  <body name="nut" pos="0 0 0"><freejoint name="nut_joint"/></body>
</worldbody></mujoco>"""
SPEC = {"place_bodies": [{"body": "peg1", "at_body": "nut", "step": -1, "axes": ["x", "y"]}]}


def rotation(element: ET.Element) -> np.ndarray:
    """Rotation of a body's ``euler`` (z only, radians) as the fake simulator knows it."""
    z = float((element.get("euler") or "0 0 0").split()[2])
    return np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])


class FakeSim:
    """Body world poses of an XML: the nut sits at state[0:3], every other body where its ``pos`` chain puts it."""

    def __init__(self, model: str, state: np.ndarray):
        self.poses = {}

        def walk(element, pos, rot):
            for child in element:
                if child.tag != "body":
                    continue
                p = pos + rot @ np.array([float(v) for v in (child.get("pos") or "0 0 0").split()])
                r = rot @ rotation(child)
                self.poses[child.get("name")] = (np.array(state[0:3], float) if child.get("name") == "nut" else p, r)
                walk(child, p, r)

        walk(ET.fromstring(model).find("worldbody"), np.zeros(3), np.eye(3))

    def __call__(self, bodies):
        return {b: self.poses[b] for b in bodies}


def probe(model, state, bodies):
    return FakeSim(model, state)(bodies)


def body_pos(model: str, name: str) -> np.ndarray:
    return np.array([float(v) for v in ET.fromstring(model).find(f".//body[@name='{name}']").get("pos").split()])


def test_a_fixture_is_put_under_the_anchor_of_the_chosen_step_in_its_parents_frame():
    states = np.array([[9.0, 9.0, 9.0], [0.3, -0.1, 0.9], [0.25, -0.15, 0.83]])
    rebuilt = sm.rebuild_model(SCENE, states, sm.SceneModelSpec.from_mapping(SPEC), probe)
    # world x, y of the nut in the last state; z unchanged (0.85 in the world, 0.05 below the table)
    assert np.allclose(body_pos(rebuilt, "peg1"), [0.25, -0.15, 0.05])
    assert np.allclose(FakeSim(rebuilt, states[-1])(["peg1"])["peg1"][0], [0.25, -0.15, 0.85])
    # nothing else of the XML changes
    a, b = ET.fromstring(SCENE), ET.fromstring(rebuilt)
    assert [(e.tag, {k: v for k, v in e.attrib.items() if not (e.get("name") == "peg1" and k == "pos")}) for e in a.iter()] == \
           [(e.tag, {k: v for k, v in e.attrib.items() if not (e.get("name") == "peg1" and k == "pos")}) for e in b.iter()]
    # another step, all three axes, a rotated parent: the world position is reached exactly
    spec = sm.SceneModelSpec.from_mapping({"place_bodies": [{"body": "peg2", "at_body": "nut", "step": 1, "axes": ["x", "y", "z"]}]})
    rebuilt = sm.rebuild_model(SCENE, states, spec, probe)
    assert np.allclose(FakeSim(rebuilt, states[1])(["peg2"])["peg2"][0], states[1])
    assert np.allclose(body_pos(rebuilt, "peg2"), [-2.1, 0.7, 0.9])    # (0.3 - 1, -0.1 - 2) turned by -90 deg


def test_placements_apply_in_order_and_an_empty_spec_rebuilds_nothing():
    spec = sm.SceneModelSpec.from_mapping({"place_bodies": [
        {"body": "peg1", "at_body": "nut"}, {"body": "peg2", "at_body": "peg1", "axes": ["x"]}]})
    rebuilt = sm.rebuild_model(SCENE, np.array([[0.4, 0.5, 0.0]]), spec, probe)
    assert np.isclose(FakeSim(rebuilt, [0.4, 0.5, 0.0])(["peg2"])["peg2"][0][0], 0.4)   # peg2 follows the moved peg1
    assert not sm.SceneModelSpec.from_mapping(None) and not sm.SceneModelSpec.from_mapping({"place_bodies": []})
    assert sm.SceneModelSpec.from_mapping(SPEC).as_dict() == {"place_bodies": [{"body": "peg1", "at_body": "nut", "step": -1, "axes": ["x", "y"]}]}


def test_malformed_specs_and_scenes_are_refused():
    with pytest.raises(sm.SceneModelError, match="axes"):
        sm.SceneModelSpec.from_mapping({"place_bodies": [{"body": "peg1", "at_body": "nut", "axes": ["w"]}]})
    with pytest.raises(sm.SceneModelError, match="unknown keys"):
        sm.SceneModelSpec.from_mapping({"bodies": []})
    with pytest.raises(sm.SceneModelError, match=r"unknown keys \['axis'\]"):
        sm.SceneModelSpec.from_mapping({"place_bodies": [{"body": "peg1", "at_body": "nut", "axis": ["x"]}]})
    with pytest.raises(sm.SceneModelError, match=r"missing keys \['at_body'\]"):
        sm.SceneModelSpec.from_mapping({"place_bodies": [{"body": "peg1"}]})
    with pytest.raises(sm.SceneModelError, match="must be a list"):
        sm.SceneModelSpec.from_mapping({"place_bodies": [{"body": "peg1", "at_body": "nut", "axes": "xy"}]})
    with pytest.raises(sm.SceneModelError, match="0 bodies named 'peg9'"):
        sm.rebuild_model(SCENE, np.zeros((2, 3)), sm.SceneModelSpec.from_mapping({"place_bodies": [{"body": "peg9", "at_body": "nut"}]}), probe)
    with pytest.raises(sm.SceneModelError, match="step 5 outside the 2 stored states"):
        sm.rebuild_model(SCENE, np.zeros((2, 3)), sm.SceneModelSpec.from_mapping({"place_bodies": [{"body": "peg1", "at_body": "nut", "step": 5}]}), probe)


def test_square_rebuilds_peg1_from_the_final_nut_and_other_tasks_rebuild_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    square = sm.SceneModelSpec.from_mapping(resolved(compose("rerender", ["task=square"]))["task"].get("scene_model"))
    assert square.place_bodies == (sm.BodyPlacement(body="peg1", at_body="SquareNut_main", step=-1, axes=("x", "y")),)
    assert not sm.SceneModelSpec.from_mapping(resolved(compose("rerender", ["task=stack_three"]))["task"].get("scene_model"))


class FakeMujocoEnv:
    """robomimic ``EnvRobosuite`` stand-in with a simulator: ``env.sim`` holds the loaded XML's body poses for the restored
    state; frames show peg1's world x (so a picture is right only with peg1 in the right place)."""

    def __init__(self, size):
        self.size, self.calls, self.model = size, [], SCENE
        outer = self

        class Sim:
            class model:
                @staticmethod
                def get_xml():
                    return outer.model

                @staticmethod
                def body_name2id(name):
                    return list(outer.sim_poses).index(name)

            class data:
                pass

        self.env = type("Robosuite", (), {"sim": Sim})()
        self.sim_poses = {}
        self._restore(SCENE, np.zeros(3))

    def _restore(self, model, state):
        self.sim_poses = FakeSim(model, state).poses
        self.env.sim.data.body_xpos = np.array([p for p, _ in self.sim_poses.values()])
        self.env.sim.data.body_xmat = np.array([r.reshape(9) for _, r in self.sim_poses.values()])

    def reset(self):
        self.calls.append("reset")
        self.model = SCENE

    def reset_to(self, payload):
        self.calls.append(("reset_to", sorted(payload)))
        if "model" in payload:
            self.model = payload["model"]
        self._restore(self.model, payload["states"])
        frame = np.zeros((*self.size, 3), np.uint8)
        frame[0, 0, 0] = int(round(100 * (1 + self.sim_poses["peg1"][0][0])))
        return {"agentview_image": frame, "robot0_eye_in_hand_image": frame}


def test_env_renderer_rebuilds_the_scene_of_a_demo_without_model_file(tmp_path, monkeypatch):
    from tmg.evaluation import rollout

    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    plain = resolved(compose("rerender", ["task=square"]))
    plain["task"]["scene_model"] = {"place_bodies": [{"body": "peg1", "at_body": "nut", "step": -1, "axes": ["x", "y"]}]}
    monkeypatch.setattr(rollout, "scene_env", lambda plain_, task, scene, observation: FakeMujocoEnv(tuple(observation["image_size"])))
    renderer = rr.EnvRendererFactory({**plain, "dataset": None})((8, 8))
    states = np.array([[0.0, 0.0, 0.9], [0.32, -0.1, 0.83]])
    renderer.start_demo(None, states)
    frames = [renderer.render(s) for s in states]
    # every step is drawn with peg1 at the final nut x (0.32), not at the XML's default (0.1)
    assert [f["agentview"][0, 0, 0] for f in frames] == [132, 132]
    assert np.allclose(body_pos(renderer.env.model, "peg1"), [0.32, -0.1, 0.05])
    # a demo with its own XML keeps it
    renderer.start_demo(SCENE, states)
    assert renderer.render(states[0])["agentview"][0, 0, 0] == 110


def test_rerender_plans_and_records_the_scene_reconstruction(tmp_path):
    from tests.unit.test_rerender import FakeFactory, make_source

    source = make_source(tmp_path / "src.hdf5", demos=2, without_model=(1,))
    spec = sm.SceneModelSpec.from_mapping(SPEC).as_dict()
    rr.rerender_file(source, tmp_path / "out.hdf5", image_size=(24, 24), renderer="egl", factory=FakeFactory(), in_process=True,
                     scene_model=spec, keep_chunks=True)
    assert json.loads((tmp_path / "out.rerender" / rr.PLAN).read_text())["scene_model"] == spec
    with h5py.File(tmp_path / "out.hdf5", "r") as f:
        assert json.loads(f["data"].attrs["rerender"])["scene_model"] == spec
    # a plan without reconstruction has no such key (work folders started before it stay valid), and changing it is another plan
    rr.rerender_file(source, tmp_path / "plain.hdf5", image_size=(24, 24), renderer="egl", factory=FakeFactory(), in_process=True,
                     keep_chunks=True)
    assert "scene_model" not in json.loads((tmp_path / "plain.rerender" / rr.PLAN).read_text())
    (tmp_path / "out.hdf5").unlink()
    with pytest.raises(rr.RerenderError, match="another plan"):
        rr.rerender_file(source, tmp_path / "out.hdf5", image_size=(24, 24), renderer="egl", factory=FakeFactory(), in_process=True)


def test_demos_without_model_file_are_judged_as_a_group_of_their_own():
    # 6 rebuilt scenes off by 6 each (under the per-demo limit) among 40 stored ones: the overall mean passes, their group not
    rows = [{"demo": f"demo_{j}", "has_model": j >= 6, "mean_abs_diff": {"agentview": 0.5 if j >= 6 else 6.0}} for j in range(46)]
    verdict = rr.judge_verification(rows, ["agentview"], rr.VerifyLimits())
    assert verdict["by_camera"]["agentview"]["mean"] < 3.0 and not verdict["passed"]
    assert verdict["by_group"] == {"with_model_file": {"agentview": 0.5}, "without_model_file": {"agentview": 6.0}}
    assert "without model file: agentview mean 6.00" in rr.describe_verification(verdict)
    # one group only: no group block, the overall numbers decide
    assert "by_group" not in rr.judge_verification(rows[6:], ["agentview"], rr.VerifyLimits())
