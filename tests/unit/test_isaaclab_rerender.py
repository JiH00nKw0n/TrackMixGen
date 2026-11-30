"""``tmg rerender`` for the Isaac Lab generators, without a simulator: the recorder's nested states (``StateLayout``,
frame t drawn from the state step t started from), the camera sizing of the environment config, the Isaac Lab renderer
against a fake environment, and the command's composition for SoftMimicGen and DexMimicGen."""
import json
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pytest

from tmg.config import compose, resolved
from tmg.core.provenance import file_md5
from tmg.data import rerender as rr
from tmg.generation.simulators.isaaclab import apply_camera_size, camera_rendering, camera_sensors

CAMERAS = ["agentview_image", "robot0_eye_in_hand_image"]
LAYOUT = rr.StateLayout(steps="states", initial="initial_state", frame_state="before_step", scene_attr=None)
ENV_ARGS = {"env_name": "Isaac-Rope-Franka-IK-Rel-Mimic-v0", "type": 2, "sim_args": {"dt": 0.01, "decimation": 5}}


def picture(value: float, camera: int, size) -> np.ndarray:
    h, w = size
    v, u = (np.arange(h)[:, None] + 0.5) / h, (np.arange(w)[None, :] + 0.5) / w
    return np.repeat(np.clip(value + 50 * camera + 40 * u + 20 * v, 0, 255).astype(np.uint8)[:, :, None], 3, axis=2)


class NestedRenderer:
    """Draws a nested frame state: grey level 20 * (first robot joint) + (first rope node's x), the same picture at every size."""

    def __init__(self, image_size):
        self.size = tuple(int(v) for v in image_size)
        self.seen = []

    def describe(self):
        return {"cameras": {cam: {"sensor": cam, "rendered": list(self.size), "resized": False} for cam in CAMERAS}}

    def start_demo(self, model, states):
        assert model is None

    def render(self, state):
        joint = state["articulation"]["robot"]["joint_position"]
        nodes = state["deformable_object"]["object"]["nodal_position"]
        assert joint.shape == (1, 9) and nodes.shape == (1, 4, 3)          # one entry on the leading axis, as at reset
        self.seen.append(float(joint[0, 0]))
        return {cam: picture(20 * float(joint[0, 0]) + float(nodes[0, 0, 0]), i, self.size) for i, cam in enumerate(CAMERAS)}


@dataclass(frozen=True)
class NestedFactory:
    def __call__(self, image_size):
        return NestedRenderer(image_size)


def joint_of(j: int, k: int) -> float:
    """First robot joint of demo ``j`` in its k-th state (k = 0: at reset; k >= 1: after action k - 1)."""
    return 0.5 * j + 0.25 * k


def make_isaac_source(path: Path, *, demos=4, steps=5, size=(16, 16), frame_state="before_step", drop_initial=()):
    """A dataset as ``tmg dataset`` writes it for an Isaac Lab generator: nested ``initial_state`` and ``states`` groups,
    frames drawn from the state BEFORE each step (``frame_state="of_step"`` draws them from the state after it instead,
    which a ``before_step`` re-render cannot reproduce)."""
    rng = np.random.default_rng(0)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        data = f.create_group("data")
        data.attrs["env_args"], data.attrs["cameras"], data.attrs["total"] = json.dumps(ENV_ARGS), json.dumps(CAMERAS), demos * steps
        for j in range(demos):
            g = data.create_group(f"demo_{j}")
            joints = np.zeros((steps + 1, 9), np.float32)
            joints[:, 0] = [joint_of(j, k) for k in range(steps + 1)]
            nodes = np.full((steps + 1, 4, 3), float(j), np.float32)
            if j not in drop_initial:
                init = g.create_group("initial_state")
                init.create_dataset("articulation/robot/joint_position", data=joints[:1], compression="gzip")
                init.create_dataset("deformable_object/object/nodal_position", data=nodes[:1], compression="gzip")
            st = g.create_group("states")
            st.create_dataset("articulation/robot/joint_position", data=joints[1:], compression="gzip")
            st.create_dataset("deformable_object/object/nodal_position", data=nodes[1:], compression="gzip")
            shown = joints[:-1, 0] if frame_state == "before_step" else joints[1:, 0]
            obs = g.create_group("obs")
            for i, cam in enumerate(CAMERAS):
                arr = np.stack([picture(20 * float(v) + j, i, size) for v in shown])
                arr = np.clip(arr.astype(np.int16) + rng.integers(-1, 2, arr.shape), 0, 255).astype(np.uint8)
                obs.create_dataset(cam, data=arr, compression="gzip", chunks=(1, *arr.shape[1:]))
            obs.create_dataset("robot_state", data=rng.normal(size=(steps, 9)).astype(np.float32))
            g.create_dataset("actions", data=rng.normal(size=(steps, 7)).astype(np.float32))
            g.attrs["num_samples"] = steps
        f.create_group("mask").create_dataset("train", data=np.array([f"demo_{j}".encode() for j in range(demos)]))
    return path


def run(source, output, **kw):
    kw.setdefault("layout", LAYOUT)
    kw.setdefault("env_args_of", None)
    return rr.rerender_file(source, output, image_size=(32, 32), renderer="rtx", factory=NestedFactory(), in_process=True,
                            chunk=kw.pop("chunk", 2), **kw)


# ---- the state layout ----------------------------------------------------------------------------------------------------
def test_before_step_layout_draws_frame_t_from_the_state_step_t_started_from(tmp_path):
    source = make_isaac_source(tmp_path / "n4_seed0.hdf5")
    with h5py.File(source, "r") as f:
        demo = f["data"]["demo_2"]
        assert LAYOUT.frames(demo) == 5 and LAYOUT.scene(demo) is None
        states = LAYOUT.states(demo)
        assert len(states) == 5
        # frame 0: the state at reset; frame t: the state after action t - 1; the state after the last action has no frame
        assert [float(states[t]["articulation"]["robot"]["joint_position"][0, 0]) for t in range(5)] == [joint_of(2, k) for k in range(5)]
        assert states[4]["deformable_object"]["object"]["nodal_position"].shape == (1, 4, 3)
        with pytest.raises(IndexError):
            states[5]
        # of_step over the same groups: frame t is the entry t
        after = rr.StateLayout(steps="states", scene_attr=None).states(demo)
        assert float(after[0]["articulation"]["robot"]["joint_position"][0, 0]) == joint_of(2, 1)


def test_flat_states_of_the_robosuite_layout_stay_the_array_itself(tmp_path):
    with h5py.File(tmp_path / "flat.hdf5", "w") as f:
        g = f.create_group("demo_0")
        g.create_dataset("states", data=np.arange(12.0).reshape(4, 3))
        g.attrs["model_file"] = "<mujoco/>"
        states = rr.StateLayout().states(g)
        assert isinstance(states, np.ndarray) and states.shape == (4, 3)
        assert rr.StateLayout().scene(g) == "<mujoco/>" and rr.StateLayout().frames(g) == 4


def test_layout_refuses_inconsistent_settings_and_states(tmp_path):
    with pytest.raises(ValueError, match="before_step needs `initial`"):
        rr.StateLayout(frame_state="before_step")
    with pytest.raises(ValueError, match="must be one of"):
        rr.StateLayout(frame_state="after")
    with pytest.raises(ValueError, match="unknown keys"):
        rr.StateLayout.from_mapping({"step": "states"})
    assert rr.StateLayout.from_mapping(None) == rr.StateLayout()
    source = make_isaac_source(tmp_path / "a.hdf5", drop_initial=(1,))
    with pytest.raises(rr.RerenderError, match="demo_1 stores no state at reset"):
        rr.read_source(source, LAYOUT)
    with h5py.File(source, "a") as f:
        del f["data/demo_0/initial_state/deformable_object"]
    with pytest.raises(rr.RerenderError, match="do not hold the same state fields.*nodal_position"):
        rr.read_source(source, LAYOUT)
    other = make_isaac_source(tmp_path / "b.hdf5")
    with h5py.File(other, "a") as f:
        del f["data/demo_3/states"]
    with pytest.raises(rr.RerenderError, match="demo_3 stores no simulator states"):
        rr.read_source(other, LAYOUT)
    # a dataset without any stored state (only observations and actions) is refused: nothing is replayed from actions
    with h5py.File(other, "a") as f:
        for key in f["data"]:
            f["data"][key].pop("states", None)
    with pytest.raises(rr.RerenderError, match="stores no simulator states"):
        rr.read_source(other, LAYOUT)


# ---- verify, render, merge -----------------------------------------------------------------------------------------------
def test_nested_states_are_rendered_again_and_everything_else_is_copied(tmp_path):
    source = make_isaac_source(tmp_path / "image" / "n4_seed0.hdf5")
    md5 = file_md5(source)
    output = tmp_path / "image_highres" / "n4_seed0.hdf5"
    summary = run(source, output)
    assert file_md5(source) == md5 and summary["demos"] == 4 and summary["steps"] == 20 and summary["image_shape"] == [32, 32, 3]
    with h5py.File(source, "r") as src, h5py.File(output, "r") as out:
        names = []
        src.visit(names.append)
        for name in names:
            a, b = src[name], out[name]
            if isinstance(a, h5py.Dataset) and name.split("/")[-1] not in CAMERAS:
                assert a.dtype == b.dtype and np.array_equal(a[()], b[()]) and a.compression == b.compression
        assert out["data"].attrs["env_args"] == src["data"].attrs["env_args"]          # no camera size in an Isaac Lab env_args
        for j in range(4):
            for i, cam in enumerate(CAMERAS):
                frames = out["data"][f"demo_{j}"]["obs"][cam]
                assert frames.shape == (5, 32, 32, 3) and frames.chunks == (1, 32, 32, 3) and frames.compression == "gzip"
                for t in range(5):
                    assert np.array_equal(frames[t], picture(20 * joint_of(j, t) + j, i, (32, 32)))
        record = json.loads(out["data"].attrs["rerender"])
    assert record["states"] == {"steps": "states", "initial": "initial_state", "frame_state": "before_step", "scene_attr": None}
    assert record["renderer"] == "rtx" and record["render"]["cameras"]["agentview_image"]["rendered"] == [32, 32]
    for cam in CAMERAS:      # one grey level of noise in the stored frames: small difference, about a third of the values equal
        check = record["verification"]["by_camera"][cam]
        assert 0.5 < check["mean"] < 0.8 and 0.25 < check["identical_fraction"] < 0.45


def test_frames_of_another_state_than_the_layout_says_fail_the_verification(tmp_path):
    source = make_isaac_source(tmp_path / "image" / "n4_seed0.hdf5", frame_state="of_step")      # stored frames show the state AFTER the step
    output = tmp_path / "image_highres" / "n4_seed0.hdf5"
    with pytest.raises(rr.RerenderError, match="does not reproduce the stored images"):
        run(source, output, limits=rr.VerifyLimits(frames=None))
    assert not output.exists()
    # read as of_step (frame t = entry t) the same file passes: the layout decides which state a frame is compared with
    run(source, output, layout=rr.StateLayout(steps="states", scene_attr=None), overwrite=True)
    assert output.exists()


def test_verification_of_every_frame_reports_both_measures_and_the_worst_frame(tmp_path):
    source = rr.read_source(make_isaac_source(tmp_path / "n4_seed0.hdf5"), LAYOUT)
    verdict = rr.verify_source(source, rr.VerifyLimits(frames=None), factory=NestedFactory(), workers=1, chunk=2, in_process=True)
    assert verdict["passed"] and verdict["demos"] == 4 and verdict["frames_per_demo"] is None
    row = verdict["demo_rows"][0]
    assert row["frames"] == 5 and set(row["identical_fraction"]) == set(CAMERAS) and row["seconds"] >= 0
    step, value = row["worst_frame"]["agentview_image"]
    assert 0 <= step < 5 and value >= row["mean_abs_diff"]["agentview_image"]
    assert rr.identical_fraction(np.zeros((2, 2, 3), np.uint8), np.array([[[0, 0, 0], [0, 0, 1]], [[0, 0, 0], [0, 0, 0]]], np.uint8)) == pytest.approx(11 / 12)
    with pytest.raises(rr.RerenderError, match="rendered frame"):
        rr.identical_fraction(np.zeros((2, 2, 3), np.uint8), np.zeros((3, 2, 3), np.uint8))
    assert rr.VerifyLimits.from_mapping({"frames": None}).frames is None and rr.VerifyLimits.from_mapping({}).frames == 4
    assert rr.VerifyLimits.from_mapping({"frames": 2}).frames == 2


def test_max_chunks_renders_a_part_writes_no_dataset_and_a_later_run_finishes(tmp_path, capsys):
    source = make_isaac_source(tmp_path / "image" / "n4_seed0.hdf5")
    output = tmp_path / "image_highres" / "n4_seed0.hdf5"
    first = run(source, output, max_chunks=1)
    work = tmp_path / "image_highres" / "n4_seed0.rerender"
    assert first["path"] is None and first["partial"]["chunks"] == ["chunk_0000.hdf5"] and first["partial"]["demos"] == 2
    assert first["partial"]["steps"] == 10 and first["partial"]["chunks_left"] == 1 and first["partial"]["seconds"] >= 0
    assert not output.exists() and (work / "chunks" / "chunk_0000.hdf5").exists() and (work / "verification.json").exists()
    capsys.readouterr()
    done = run(source, output)
    printed = capsys.readouterr().out
    assert "verification already passed" in printed and "rendering 1 of 2 chunks" in printed
    assert done["demos"] == 4 and output.exists() and not work.exists()
    assert json.loads(h5py.File(output, "r")["data"].attrs["rerender"])["render"]["cameras"]["agentview_image"]["resized"] is False


# ---- the cameras of the environment config -------------------------------------------------------------------------------
def entity(name):
    return types.SimpleNamespace(name=name)


def env_cfg(**sensor_sizes):
    """An environment config with a policy group (agentview from sensor table_cam) and a camera_obs group (pov from head_cam)."""
    scene = types.SimpleNamespace(robot=types.SimpleNamespace(), **{n: types.SimpleNamespace(height=h, width=w) for n, (h, w) in sensor_sizes.items()})
    policy = types.SimpleNamespace(agentview=types.SimpleNamespace(params={"sensor_cfg": entity("table_cam"), "normalize": False}),
                                   joint_pos=types.SimpleNamespace(params={"asset_cfg": entity("robot")}), unused=None)
    camera_obs = types.SimpleNamespace(pov=types.SimpleNamespace(params={"sensor_cfg": entity("head_cam")}))
    return types.SimpleNamespace(scene=scene, observations=types.SimpleNamespace(policy=policy, camera_obs=camera_obs, critic=None))


def test_a_camera_stored_as_rendered_renders_the_new_size_and_a_resized_one_keeps_its_sensor():
    cfg = env_cfg(table_cam=(128, 128), head_cam=(512, 512))
    assert camera_sensors(cfg, ["agentview", "pov"]) == {"agentview": "table_cam", "pov": "head_cam"}
    sized = apply_camera_size(cfg, ["agentview", "pov"], stored_size=[128, 128], image_size=[224, 224])
    assert (cfg.scene.table_cam.height, cfg.scene.table_cam.width) == (224, 224)       # rendered directly at the new size
    assert (cfg.scene.head_cam.height, cfg.scene.head_cam.width) == (512, 512)         # rendered as before, frames resized
    assert sized == {"agentview": {"sensor": "table_cam", "rendered": [224, 224], "resized": False},
                     "pov": {"sensor": "head_cam", "rendered": [512, 512], "resized": True}}
    assert camera_rendering(cfg, ["pov"], [512, 512])["pov"]["resized"] is False


def test_the_stored_image_size_changes_nothing_and_needs_no_sensor():
    cfg = env_cfg(table_cam=(128, 128), head_cam=(512, 512))
    assert apply_camera_size(cfg, ["agentview", "not_a_term"], [128, 128], [128, 128]) == {}
    assert (cfg.scene.table_cam.height, cfg.scene.head_cam.height) == (128, 512)


def test_cameras_without_a_sensor_and_changed_aspect_ratios_are_refused():
    cfg = env_cfg(table_cam=(128, 128), head_cam=(512, 512))
    with pytest.raises(KeyError, match="observation term of no group"):
        apply_camera_size(cfg, ["side"], [128, 128], [224, 224])
    with pytest.raises(KeyError, match="names no scene sensor"):
        camera_sensors(cfg, ["joint_pos"])
    with pytest.raises(ValueError, match="another aspect ratio"):
        apply_camera_size(cfg, ["agentview"], [128, 128], [224, 448])
    assert cfg.scene.table_cam.height == 128


# ---- the Isaac Lab renderer against a fake environment -------------------------------------------------------------------
class FakeTensor:
    def __init__(self, array, device):
        self.array, self.device = np.asarray(array), device


class FakeIsaacEnv:
    device = "cuda:0"
    physics_dt = 0.01

    def __init__(self, plain):
        self.plain, self.calls = plain, []
        self.cfg = types.SimpleNamespace(rerender_on_reset=False, **vars(env_cfg(table_cam=tuple(plain["observation"]["image_size"]), head_cam=(512, 512))))
        self.sim = types.SimpleNamespace(render=lambda: self.calls.append("render"), forward=lambda: self.calls.append("forward"),
                                         render_context=types.SimpleNamespace(_last_scene_state_step=7))
        self.scene = types.SimpleNamespace(update=lambda dt: self.calls.append(("update", dt)))
        self.observation_manager = types.SimpleNamespace(compute=lambda: self._obs("settled"))
        self.obs_buf = None

    def _obs(self, tag):
        self.calls.append(("obs", tag))
        size = self.plain["observation"]["image_size"]
        level = int(self.state["articulation"]["robot"]["joint_position"].array[0, 0])
        return {"policy": {"agentview": np.full((1, *size, 3), level, np.uint8)},
                "camera_obs": {"pov": np.full((1, 512, 512, 3), level + 1, np.uint8)}}

    def reset(self):
        self.calls.append("reset")

    def reset_to(self, state, env_ids, is_relative=False):
        assert self.cfg.rerender_on_reset and is_relative and env_ids.array.tolist() == [0]
        self.state = state
        self.calls.append("reset_to")
        self.obs_buf = self._obs("reset_to")


def isaac_renderer(monkeypatch, settle_renders, image_size=(224, 224), cameras=("agentview", "pov"), sync=None):
    from tmg.evaluation import isaaclab_replay, isaaclab_rollout

    started = []
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(tensor=FakeTensor, as_tensor=FakeTensor))
    monkeypatch.setattr(isaaclab_rollout, "launch_app", lambda generator, device: started.append(("app", device)))
    monkeypatch.setattr(isaaclab_rollout, "register_arena_environment", lambda task, device, seed=None: started.append(("arena", task["env_name"])))
    monkeypatch.setattr(isaaclab_rollout, "import_task_modules", lambda generator, task: started.append("modules"))
    monkeypatch.setattr(isaaclab_rollout, "build_env", lambda plain, device: (FakeIsaacEnv(plain), None, "Fake-v0"))
    plain = {"task": {"name": "fake", "env_name": "fake_env", "external_callback": "pkg.callback", "image_size": [128, 128]},
             "generator": {"name": "dexmimicgen", "simulator": "isaaclab", "replay": {"renderer": "rtx", "settle_renders": settle_renders, "sync_physics_seconds": sync}},
             "observation": {"cameras": list(cameras), "image_size": [128, 128]}, "cluster": {"device": "cuda:0"}}
    return isaaclab_replay.IsaacLabRendererFactory(plain)(image_size), started


def test_isaaclab_renderer_writes_the_state_with_reset_to_and_reads_the_cameras_of_the_observation(monkeypatch):
    pytest.importorskip("PIL")          # the 512x512 camera is resized with the dataset's resize
    renderer, started = isaac_renderer(monkeypatch, settle_renders=0)
    assert started == [("app", "cuda:0"), ("arena", "fake_env"), "modules"]
    assert renderer.env.plain["observation"]["image_size"] == [224, 224]               # the environment is built for the new size
    assert renderer.describe() == {"cameras": {"agentview": {"sensor": "table_cam", "rendered": [224, 224], "resized": False},
                                               "pov": {"sensor": "head_cam", "rendered": [512, 512], "resized": True}}, "settle_renders": 0,
                                   "sync_physics_seconds": None}
    renderer.start_demo(None, [])
    state = {"articulation": {"robot": {"joint_position": np.full((1, 9), 7.0, np.float32)}}}
    frames = renderer.render(state)
    assert renderer.env.calls == ["reset", "reset_to", ("obs", "reset_to")]              # no step, no action, no extra render
    written = renderer.env.state["articulation"]["robot"]["joint_position"]
    assert isinstance(written, FakeTensor) and written.device == "cuda:0" and written.array.shape == (1, 9)
    assert frames["agentview"].shape == (224, 224, 3) and int(frames["agentview"][0, 0, 0]) == 7
    assert frames["pov"].shape == (224, 224, 3) and int(frames["pov"][0, 0, 0]) == 8     # 512x512 resized to the observation size


def test_settle_renders_render_again_before_the_cameras_are_read(monkeypatch):
    renderer, _ = isaac_renderer(monkeypatch, settle_renders=2, image_size=(128, 128), cameras=("agentview",))
    renderer.render({"articulation": {"robot": {"joint_position": np.zeros((1, 9), np.float32)}}})
    again = ["forward", "render", ("update", 0.01), ("obs", "settled")]
    assert renderer.env.calls == ["reset", "reset_to", ("obs", "reset_to"), *again, *again]
    assert renderer.env.sim.render_context._last_scene_state_step is None      # the render context is told its scene state is stale


def test_sync_physics_seconds_makes_one_physics_call_of_that_duration_after_the_state_write(monkeypatch):
    physx_calls = []
    physx = types.SimpleNamespace(simulate=lambda dt, t: physx_calls.append(("simulate", dt, t)), fetch_results=lambda: physx_calls.append("fetch"))
    omni = types.ModuleType("omni")
    omni.physx = types.SimpleNamespace(get_physx_simulation_interface=lambda: physx)
    monkeypatch.setitem(sys.modules, "omni", omni)
    monkeypatch.setitem(sys.modules, "omni.physx", omni.physx)
    renderer, _ = isaac_renderer(monkeypatch, settle_renders=1, image_size=(128, 128), cameras=("agentview",), sync=1e-6)
    frames = renderer.render({"articulation": {"robot": {"joint_position": np.full((1, 9), 5.0, np.float32)}}})
    assert physx_calls == [("simulate", 1e-6, 0.0), "fetch"]                 # one call, no environment step, no action
    again = ["forward", "render", ("update", 0.01), ("obs", "settled")]
    assert renderer.env.calls == ["reset", "reset_to", ("obs", "reset_to"), *again, *again]      # once after the call, once to settle
    assert int(frames["agentview"][0, 0, 0]) == 5 and renderer.describe()["sync_physics_seconds"] == 1e-6


def test_stale_stored_frames_are_left_out_of_the_verification_and_noted_in_the_output(tmp_path, monkeypatch):
    source = make_isaac_source(tmp_path / "image" / "n4_seed0.hdf5")
    with h5py.File(source, "a") as f:                       # frame 0 of every demo shows something else (the previous attempt)
        for key in f["data"]:
            for cam in CAMERAS:
                f["data"][key]["obs"][cam][0] = 255 - f["data"][key]["obs"][cam][0]
    output = tmp_path / "image_highres" / "n4_seed0.hdf5"
    with pytest.raises(rr.RerenderError, match="does not reproduce the stored images"):
        run(source, output, limits=rr.VerifyLimits(frames=None))
    note = {"stale_source_frames": {"frames": [0], "reason": "previous attempt's picture"}}
    run(source, output, limits=rr.VerifyLimits(frames=None, skip_frames=(0,)), notes=note, overwrite=True)
    with h5py.File(output, "r") as out:
        record = json.loads(out["data"].attrs["rerender"])
        assert np.array_equal(out["data"]["demo_1"]["obs"][CAMERAS[0]][0], picture(20 * joint_of(1, 0) + 1, 0, (32, 32)))   # drawn from initial_state
    assert record["notes"] == note and record["verification"]["skip_frames"] == [0]
    assert rr.VerifyLimits().as_plan().get("skip_frames") is None and rr.VerifyLimits(skip_frames=(0,)).as_plan()["skip_frames"] == [0]
    with pytest.raises(rr.RerenderError, match="no frame left to verify"):
        rr.verify_source(rr.read_source(source, LAYOUT), rr.VerifyLimits(skip_frames=tuple(range(5))), factory=NestedFactory(), workers=1, chunk=2, in_process=True)
    # the command takes the frames and the reason from the task (task.replay.stale_frames); tasks without the block skip nothing
    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    seen = {}
    monkeypatch.setattr(rr, "rerender_file", lambda src, out, **kw: seen.update(kw) or {"path": None})
    for task, frames in (("microwave", (0,)), ("bottle_door", (0,)), ("pick_place", ())):
        cfg = compose("rerender", ["generator=dexmimicgen", f"task={task}", "selection=ours", "method=skillmix", "generation=pool_isaac_highres"])
        make_isaac_source(Path(resolved(cfg)["source"]), demos=1)
        with h5py.File(resolved(cfg)["source"], "a") as f:
            f["data"].attrs["cameras"] = json.dumps(resolved(cfg)["observation"]["cameras"])
        rr.rerender(cfg)
        assert seen["limits"].skip_frames == frames
        assert (seen["notes"]["stale_source_frames"]["frames"] == [0] and "previous attempt" in seen["notes"]["stale_source_frames"]["reason"]) if frames else seen["notes"] is None
    dex = resolved(compose("rerender", ["generator=dexmimicgen", "task=microwave", "selection=ours", "method=skillmix", "generation=pool_isaac_highres"]))
    assert dex["generator"]["replay"]["sync_physics_seconds"] == 1e-6 and dex["generator"]["replay"]["settle_renders"] == 1
    soft = resolved(compose("rerender", ["generator=softmimicgen", "task=rope", "selection=ours", "method=skillmix", "generation=pool_isaac_highres"]))
    assert soft["generator"]["replay"]["sync_physics_seconds"] is None


def test_task_replay_block_is_not_part_of_the_chunk_identity():
    from tmg.generation.base import NON_IDENTITY_TASK_KEYS, ChunkSpec

    assert "replay" in NON_IDENTITY_TASK_KEYS
    def spec(task):
        return ChunkSpec(generator="dexmimicgen", chunk={"index": 0}, folder="/f", records_dir="/r", task=task, scene={}, method={}, protocol={}, generator_config="")
    assert spec({"name": "microwave"}).identity() == spec({"name": "microwave", "replay": {"stale_frames": {"frames": [0]}}}).identity()


# ---- the command ---------------------------------------------------------------------------------------------------------
def test_rerender_command_of_the_isaaclab_generators(tmp_path, monkeypatch):
    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    plain = resolved(compose("rerender", ["generator=softmimicgen", "task=rope", "selection=ours", "method=skillmix", "generation=pool_isaac_highres"]))
    cond = "softmimicgen/rope/ours/ours/skillmix"
    assert plain["source"] == f"{tmp_path}/datasets/{cond}/pool_isaac/image/n1000_seed0.hdf5"
    assert plain["output"] == f"{tmp_path}/datasets/{cond}/pool_isaac_highres/image_highres/n1000_seed0.hdf5"
    assert plain["renderer"] == "rtx" and plain["observation"]["image_size"] == [224, 224] and plain["task"]["image_size"] == [128, 128]
    assert plain["observation"]["cameras"] == CAMERAS and plain["max_chunks"] is None
    backend = rr.replay_backend(plain)
    assert backend.layout == LAYOUT and backend.renderer == "rtx" and backend.env_args_of is None
    assert type(backend.factory).__name__ == "IsaacLabRendererFactory"
    for generator, task, cameras in (("dexmimicgen", "microwave", ["robot_pov_cam_rgb"]), ("dexmimicgen", "bottle_door", ["robot_pov_cam_rgb"]),
                                     ("dexmimicgen", "pick_place", ["front_image", "side_image"]), ("softmimicgen", "towel", CAMERAS)):
        other = resolved(compose("rerender", [f"generator={generator}", f"task={task}", "selection=ours", "method=skillmix", "generation=pool_isaac_highres"]))
        assert other["observation"]["cameras"] == cameras and rr.replay_backend(other).layout.frame_state == "before_step"
    # the robosuite generators keep their backend, renderer and flat states
    mimicgen = resolved(compose("rerender", ["task=stack_three"]))
    assert mimicgen["renderer"] == "egl" and rr.replay_layout(mimicgen) == rr.StateLayout()
    assert type(rr.replay_backend(mimicgen).factory).__name__ == "EnvRendererFactory"
    with pytest.raises(rr.RerenderError, match="backends for"):
        rr.replay_backend({"generator": {"name": "x", "simulator": "unity"}})
    # the output is the dataset the same choices train on
    train = resolved(compose("train", ["generator=softmimicgen", "task=rope", "scene=ours", "selection=ours", "method=skillmix",
                                       "generation=pool_isaac_highres", "observation=image_highres", "policy=pi05", "seed=202601"]))
    assert train["dataset"]["path"] == plain["output"]


def test_rerender_command_caps_the_isaac_sim_processes_and_refuses_a_missing_source(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    cfg = compose("rerender", ["generator=softmimicgen", "task=rope", "selection=ours", "method=skillmix", "generation=pool_isaac_highres",
                               "cluster=isaac", "max_chunks=1"])
    with pytest.raises(FileNotFoundError, match="pool_isaac/image/n1000_seed0.hdf5"):
        rr.rerender(cfg)
    source = make_isaac_source(Path(resolved(cfg)["source"]))
    calls = {}

    def fake_rerender_file(src, out, **kw):
        calls.update(kw, source=src)
        return {"path": None, "partial": {}}

    monkeypatch.setattr(rr, "rerender_file", fake_rerender_file)
    assert rr.rerender(cfg) == {"path": None, "partial": {}}
    assert "capped at 3 isaaclab processes" in capsys.readouterr().out
    assert calls["workers"] == 3 and calls["layout"] == LAYOUT and calls["env_args_of"] is None and calls["max_chunks"] == 1
    assert calls["renderer"] == "rtx" and calls["source"] == source
    assert not (tmp_path / "datasets/softmimicgen/rope/ours/ours/skillmix/pool_isaac_highres").exists()   # a check run describes no dataset
