"""The first observation after a reset (``generator.reset_render``) and the cameras recorded at two image sizes in one
generation (``generation.protocol.extra_image_sizes``), without Isaac Sim: the config edits, the calls made on a fake
environment, the chunk spec, the frames the runtimes write and the frames ``tmg dataset`` reads."""
import sys
import types
from dataclasses import replace

import h5py
import numpy as np
import pytest

from tests.unit.test_isaaclab_rerender import entity
from tests.unit.test_pool_check import CAMERAS, IN_FILE, IN_RECORDS, make_pool
from tmg.config import compose, resolved
from tmg.core.chunks import plan_chunks
from tmg.core.records import IMAGES_FORMAT, NPZ_FORMAT, record_file, sized_images_format
from tmg.data.dataset import (
    DatasetError,
    _camera_frames,
    candidates,
    recorded_frames_file,
    stored_camera_frames,
)
from tmg.generation.base import ChunkSpec
from tmg.generation.generators import make_generator
from tmg.generation.generators.isaaclab.frames import FrameCapture, FrameStream
from tmg.generation.generators.isaaclab.runtime import frame_capture_of, reset_render_of, sized_images_of
from tmg.generation.simulators.isaaclab import SIZED_CAMERA_GROUP, add_sized_cameras, sized_camera_term
from tmg.generation.simulators.isaaclab_render import ResetRender


# ---- ResetRender: the settings -------------------------------------------------------------------------------------------
def test_reset_render_reads_the_generator_block_and_the_task_overrides_keys():
    assert ResetRender.from_mapping(None) == ResetRender() == ResetRender.from_config({}, {})
    assert not ResetRender().refreshes() and ResetRender().as_dict() == {"num_rerenders": 0, "sync_physics_seconds": None, "settle_renders": 0}
    generator = {"reset_render": {"num_rerenders": 1, "sync_physics_seconds": 1e-6}}
    assert ResetRender.from_config(generator, {}) == ResetRender(1, 1e-6, 0)
    assert ResetRender.from_config(generator, {"reset_render": {"sync_physics_seconds": None, "settle_renders": 2}}) == ResetRender(1, None, 2)
    assert ResetRender(1).refreshes() is False and ResetRender(0, 1e-6).refreshes() and ResetRender(0, None, 1).refreshes()
    with pytest.raises(KeyError, match="unknown keys"):
        ResetRender.from_mapping({"rerenders": 1})
    with pytest.raises(ValueError):
        ResetRender(num_rerenders=-1)
    with pytest.raises(ValueError, match="positive or null"):
        ResetRender(sync_physics_seconds=0.0)


def test_the_committed_generators_say_which_resets_render():
    def generator(name, task):
        return resolved(compose("generate", [f"generator={name}", f"task={task}", "scene=ours", "generation=pool_isaac"]))

    for task in ("microwave", "bottle_door", "pick_place"):       # one setting for the stack, no task named in the code
        cfg = generator("dexmimicgen", task)
        assert ResetRender.from_config(cfg["generator"], cfg["task"]) == ResetRender(num_rerenders=1)
    for task in ("rope", "towel"):                                # SoftMimicGen's environments render at their own reset
        cfg = generator("softmimicgen", task)
        assert ResetRender.from_config(cfg["generator"], cfg["task"]) == ResetRender()        # nothing asked for


# ---- ResetRender.configure: the environment's own reset ------------------------------------------------------------------
def test_configure_raises_the_render_count_of_the_reset_and_never_lowers_it():
    arena = types.SimpleNamespace(num_rerenders_on_reset=0, rerender_on_reset=False)        # Isaac Lab 3.0, Arena's default
    assert ResetRender(1).configure(arena) == {"num_rerenders_on_reset": 1} and arena.num_rerenders_on_reset == 1
    assert ResetRender(1).configure(arena) == {}                                             # already there
    more = types.SimpleNamespace(num_rerenders_on_reset=3, rerender_on_reset=False)
    assert ResetRender(1).configure(more) == {} and more.num_rerenders_on_reset == 3
    # our Pick Place camera environment asks with the deprecated flag, which Isaac Lab 3.0 turns into one render: unchanged
    pick_place = types.SimpleNamespace(num_rerenders_on_reset=0, rerender_on_reset=True)
    assert ResetRender(1).configure(pick_place) == {} and pick_place.num_rerenders_on_reset == 0
    assert ResetRender(2).configure(pick_place) == {"num_rerenders_on_reset": 2}


def test_configure_sets_the_flag_of_isaac_lab_2_and_does_nothing_unasked():
    old = types.SimpleNamespace(rerender_on_reset=False)
    assert ResetRender(1).configure(old) == {"rerender_on_reset": True} and old.rerender_on_reset is True
    assert ResetRender(1).configure(old) == {}
    untouched = types.SimpleNamespace(num_rerenders_on_reset=0)
    assert ResetRender().configure(untouched) == {} and untouched.num_rerenders_on_reset == 0
    assert ResetRender().configure(object()) == {}                 # nothing asked: the config is not even looked at
    with pytest.raises(AttributeError, match="neither"):
        ResetRender(1).configure(types.SimpleNamespace())


# ---- ResetRender.refresh: after the reset ---------------------------------------------------------------------------------
class RenderedEnv:
    """An environment whose observation is the number of renders made so far."""

    physics_dt = 0.005

    def __init__(self, calls):
        self.calls, self.renders = calls, 0
        self.obs_buf = {"camera_obs": {"cam": "picture of the episode before"}}
        self.sim = types.SimpleNamespace(render_context=types.SimpleNamespace(_last_scene_state_step=7),
                                         forward=lambda: calls.append("forward"), render=self._render)
        self.scene = types.SimpleNamespace(update=lambda dt: calls.append(("update", dt)))
        self.observation_manager = types.SimpleNamespace(compute=lambda: calls.append("compute") or {"camera_obs": {"cam": self.renders}})

    def _render(self):
        self.renders += 1
        self.calls.append("render")


@pytest.fixture
def physx(monkeypatch):
    calls = []
    interface = types.SimpleNamespace(simulate=lambda dt, t: calls.append(("simulate", dt, t)), fetch_results=lambda: calls.append("fetch"))
    omni = types.ModuleType("omni")
    omni.physx = types.SimpleNamespace(get_physx_simulation_interface=lambda: interface)
    monkeypatch.setitem(sys.modules, "omni", omni)
    monkeypatch.setitem(sys.modules, "omni.physx", omni.physx)
    return calls


def test_refresh_does_nothing_when_the_environments_reset_is_trusted(physx):
    env = RenderedEnv(physx)
    assert ResetRender(num_rerenders=1).refresh(env) is None and physx == []
    assert env.obs_buf == {"camera_obs": {"cam": "picture of the episode before"}}


def test_refresh_makes_one_physics_call_then_renders_and_replaces_the_observation(physx):
    env = RenderedEnv(physx)
    obs = ResetRender(sync_physics_seconds=1e-6, settle_renders=1).refresh(env)
    one_pass = ["forward", "render", ("update", 0.005), "compute"]
    assert physx == [("simulate", 1e-6, 0.0), "fetch", *one_pass, *one_pass]     # no environment step, no action
    assert obs == {"camera_obs": {"cam": 2}} and env.obs_buf is obs               # the recorder and the frame capture read it
    assert env.sim.render_context._last_scene_state_step is None                  # the render context was told to refresh


def test_the_evaluation_hands_the_policy_the_refreshed_first_observation(physx, monkeypatch):
    from tmg.evaluation import isaaclab_rollout as rollout

    env = RenderedEnv(physx)
    env.reset = lambda: (env.obs_buf, {})
    env.action_manager = types.SimpleNamespace(total_action_dim=2)
    seen = []
    monkeypatch.setattr(rollout, "seed_all", lambda seed, env: None)
    monkeypatch.setattr(rollout, "initial_placement", lambda env: {})
    monkeypatch.setattr(rollout, "observation_input", lambda obs, observation: seen.append(obs) or obs)
    policy = types.SimpleNamespace(reset=lambda seed, instruction: None, act=lambda obs: np.zeros(3))   # wrong width: ends the episode
    term = types.SimpleNamespace(func=lambda env: [False], params={})
    args = (env, term, policy, {"seed": 5}, {}, {})
    rollout.run_episode(*args, horizon=3, seed=1, reset_render=ResetRender(sync_physics_seconds=1e-6))
    assert seen == [{"camera_obs": {"cam": 1}}]
    rollout.run_episode(*args, horizon=3, seed=1)                                 # default: the reset's own observation
    assert seen[1] is env.obs_buf


# ---- the cameras at a further image size ----------------------------------------------------------------------------------
def sensor(height, width, prim_path, spawn="pinhole"):
    return types.SimpleNamespace(height=height, width=width, prim_path=prim_path, spawn=spawn)


def camera_cfg():
    """A policy group with a directly rendered camera (agentview, 128x128) and a camera_obs group with a camera stored
    resized (pov, 512x512)."""
    scene = types.SimpleNamespace(robot=types.SimpleNamespace(), table_cam=sensor(128, 128, "{ENV_REGEX_NS}/table_cam"),
                                  head_cam=sensor(512, 512, "{ENV_REGEX_NS}/Robot/head/cam"))
    policy = types.SimpleNamespace(agentview=types.SimpleNamespace(func="image", params={"sensor_cfg": entity("table_cam"), "normalize": False}))
    camera_obs = types.SimpleNamespace(pov=types.SimpleNamespace(func="image", params={"sensor_cfg": entity("head_cam")}))
    return types.SimpleNamespace(scene=scene, observations=types.SimpleNamespace(policy=policy, camera_obs=camera_obs))


def test_a_directly_rendered_camera_gets_a_twin_and_a_resized_one_reuses_its_render():
    cfg = camera_cfg()
    added = add_sized_cameras(cfg, ["agentview", "pov"], [128, 128], [[224, 224]], make_group=types.SimpleNamespace)
    assert added == {"224x224": {"agentview": {"term": "agentview_224x224", "sensor": "table_cam_224x224", "rendered": [224, 224], "resized": False},
                                 "pov": {"term": "pov", "sensor": "head_cam", "rendered": [512, 512], "resized": True}}}
    twin = cfg.scene.table_cam_224x224
    assert (twin.height, twin.width, twin.prim_path, twin.spawn) == (224, 224, "{ENV_REGEX_NS}/table_cam_224x224", "pinhole")
    assert (cfg.scene.table_cam.height, cfg.scene.table_cam.prim_path) == (128, "{ENV_REGEX_NS}/table_cam")   # the stored size as before
    group = getattr(cfg.observations, SIZED_CAMERA_GROUP)
    term = group.agentview_224x224
    assert term.params["sensor_cfg"].name == "table_cam_224x224" and term.params["normalize"] is False and term.func == "image"
    assert cfg.observations.policy.agentview.params["sensor_cfg"].name == "table_cam"          # the policy group is untouched
    assert vars(cfg.observations.policy) == {"agentview": cfg.observations.policy.agentview} and vars(group) == {"agentview_224x224": term}
    assert not hasattr(cfg.scene, "head_cam_224x224") and sized_camera_term("pov", [224, 224]) == "pov_224x224"


def test_the_stored_size_adds_nothing_and_what_cannot_be_copied_is_refused():
    cfg = camera_cfg()
    assert add_sized_cameras(cfg, ["agentview"], [128, 128], [[128, 128]]) == {} == add_sized_cameras(cfg, [], [128, 128], [[224, 224]])
    assert not hasattr(cfg.observations, SIZED_CAMERA_GROUP)
    with pytest.raises(ValueError, match="another aspect ratio"):
        add_sized_cameras(cfg, ["agentview"], [128, 128], [[224, 448]], make_group=types.SimpleNamespace)
    cfg.scene.table_cam.spawn = None                                     # a camera that lives in the scene file
    with pytest.raises(ValueError, match="spawns no prim of its own"):
        add_sized_cameras(cfg, ["agentview"], [128, 128], [[224, 224]], make_group=types.SimpleNamespace)
    cfg = camera_cfg()
    add_sized_cameras(cfg, ["agentview"], [128, 128], [[224, 224]], make_group=types.SimpleNamespace)
    with pytest.raises(KeyError, match="already has an entry"):
        add_sized_cameras(cfg, ["agentview"], [128, 128], [[224, 224]], make_group=types.SimpleNamespace)


# ---- frames captured by the runtime ---------------------------------------------------------------------------------------
def frame(size, value):
    return np.full((1, size, size, 3), value, np.uint8)


def test_a_sized_stream_reads_the_twin_term_and_resizes_a_camera_that_has_none(tmp_path):
    env = types.SimpleNamespace(obs_buf={"policy": {"agentview": frame(128, 10)}, "camera_obs": {"pov": frame(512, 20)},
                                         SIZED_CAMERA_GROUP: {"agentview_224x224": frame(224, 30)}})
    capture = FrameCapture(["agentview", "pov"], [FrameStream.stored([128, 128]), FrameStream.sized([224, 224])])
    assert capture and capture.steps() == 0 and capture.save(tmp_path, 3) == []       # nothing captured: nothing written
    capture.capture(env, 0)
    capture.capture(env, 0)
    written = capture.save(tmp_path, 3)
    assert [p.name for p in written] == ["images_000003.npz", "images_224x224_000003.npz"]
    stored, sized = (np.load(p) for p in written)
    assert stored["agentview"].shape == (2, 128, 128, 3) and stored["pov"].shape == (2, 128, 128, 3)
    assert (int(stored["agentview"][0, 0, 0, 0]), int(stored["pov"][0, 0, 0, 0])) == (10, 20)
    assert sized["agentview"].shape == (2, 224, 224, 3) and int(sized["agentview"][0, 0, 0, 0]) == 30      # the twin's render
    assert sized["pov"].shape == (2, 224, 224, 3) and int(sized["pov"][0, 0, 0, 0]) == 20                  # the 512 render, resized
    capture.begin()
    assert capture.steps() == 0
    assert not FrameCapture((), [FrameStream.sized([224, 224])]) and not FrameCapture(["cam"], ())
    with pytest.raises(KeyError, match="no observation group"):
        FrameCapture(["missing"], [FrameStream.stored(None)]).capture(env, 0)


def test_the_chunk_spec_says_which_frames_each_runtime_stores():
    sized = {"cameras": ["a", "b"], "stored_size": [128, 128], "sizes": [[224, 224]]}
    soft = frame_capture_of({"extra": {"sized_images": sized}}, stored=False)             # the recorder keeps the stored size
    assert soft.cameras == ["a", "b"] and [(s.file_format, s.size, s.sized_terms) for s in soft.streams] == [("images_224x224_%06d.npz", (224, 224), True)]
    dex = frame_capture_of({"extra": {"sized_images": sized}}, stored=True, cameras=["a", "b"], image_size=[128, 128])
    assert [(s.file_format, s.size) for s in dex.streams] == [(IMAGES_FORMAT, (128, 128)), ("images_224x224_%06d.npz", (224, 224))]
    assert not frame_capture_of({"extra": {}}, stored=False) and sized_images_of({"extra": {}}) == {}
    assert not frame_capture_of({"extra": {"sized_images": sized}}, stored=True, cameras=[], image_size=[128, 128])    # a pool without cameras
    assert reset_render_of({"extra": {}}) == ResetRender()
    assert reset_render_of({"extra": {"reset_render": {"num_rerenders": 1, "sync_physics_seconds": 1e-6, "settle_renders": 0}}}) == ResetRender(1, 1e-6)


def test_the_soft_runtime_refreshes_after_the_reset_and_writes_the_further_size_of_a_success(torch, tmp_path, physx):
    from tests.unit.test_isaaclab_runtime import FakeEnv, Method0, soft_layout
    from tmg.generation.generators.isaaclab.runtime import SoftMimicGenRuntime

    env = FakeEnv(torch)
    rendered = RenderedEnv(physx)
    env.sim, env.scene, env.observation_manager, env.physics_dt = rendered.sim, rendered.scene, rendered.observation_manager, rendered.physics_dt
    env.obs_buf = {"policy": {"cam": frame(128, 1)}}
    generator = types.SimpleNamespace(env=env)
    runtime = SoftMimicGenRuntime(Method0(None), soft_layout(), tmp_path, frames=FrameCapture(["cam"], [FrameStream.sized([224, 224])]),
                                  reset_render=ResetRender(sync_physics_seconds=1e-6))
    runtime.begin_attempt(generator, 0)
    assert physx[:2] == [("simulate", 1e-6, 0.0), "fetch"] and env.obs_buf == {"camera_obs": {"cam": 1}}   # the reset scene, rendered
    env.obs_buf = {"policy": {"cam": frame(128, 7)}}
    runtime.frames.capture(env, 0)
    runtime.end_attempt(generator, 0, {"success": True})
    assert np.load(record_file(tmp_path, sized_images_format([224, 224]), 0))["cam"].shape == (1, 224, 224, 3)
    runtime.begin_attempt(generator, 0)
    env.obs_buf = {"policy": {"cam": frame(128, 8)}}
    runtime.frames.capture(env, 0)
    runtime.end_attempt(generator, 0, {"success": False})                          # a failed attempt stores no frames
    assert not record_file(tmp_path, sized_images_format([224, 224]), 1).exists()
    plain = SoftMimicGenRuntime(Method0(None), soft_layout(), None)                # the default: no frames, no refresh
    assert not plain.frames and plain.reset_render == ResetRender()


@pytest.fixture
def torch():
    from tests.unit.test_isaaclab_runtime import fake_torch

    return fake_torch()


# ---- the chunk spec and its identity ---------------------------------------------------------------------------------------
def soft_spec(tmp_path, monkeypatch, generation):
    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    cfg = resolved(compose("generate", ["generator=softmimicgen", "task=rope", "scene=ours", "method=none", f"generation={generation}"]))
    gen = make_generator(cfg)
    return gen, gen.prepare_chunk(plan_chunks(1000, 250, 30000)[0], tmp_path / generation)


def test_a_soft_pool_keeps_its_chunk_extra_unless_it_records_a_further_size(tmp_path, monkeypatch):
    gen, spec = soft_spec(tmp_path, monkeypatch, "pool_isaac")
    assert "sized_images" not in spec.extra and "reset_render" not in spec.extra and gen.extra_image_sizes() == []
    two, spec2 = soft_spec(tmp_path, monkeypatch, "pool_isaac_twosize")
    assert spec2.extra["sized_images"] == {"cameras": ["agentview_image", "robot0_eye_in_hand_image"], "stored_size": [128, 128], "sizes": [[224, 224]]}
    assert "reset_render" not in spec2.extra and two.extra_image_sizes() == [[224, 224]]
    assert {k: v for k, v in spec2.extra.items() if k != "sized_images"}.keys() == spec.extra.keys()
    assert spec2.protocol["extra_image_sizes"] == [[224, 224]] and spec2.identity() != spec.identity()      # another pool


def dex_spec(tmp_path, monkeypatch, generation, *overrides):
    import yaml

    from tests.unit.test_autodata import OFFICIAL

    src = tmp_path / "AutoData"
    (src / "autodata_examples" / "tasks").mkdir(parents=True, exist_ok=True)
    (src / "autodata_examples" / "tasks" / "gr1_open_microwave.yaml").write_text(yaml.safe_dump(OFFICIAL))
    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("TMG_AUTODATA_SRC", str(src))
    cfg = resolved(compose("generate", ["generator=dexmimicgen", "task=microwave", "scene=ours", "method=none", f"generation={generation}", *overrides]))
    return make_generator(cfg).prepare_chunk(plan_chunks(1000, 250, 30000)[0], tmp_path / "chunk")


def test_a_dex_chunk_with_cameras_carries_the_reset_render_and_one_without_cameras_keeps_its_identity(tmp_path, monkeypatch):
    images = dex_spec(tmp_path, monkeypatch, "pool_isaac_twosize")
    assert images.extra["reset_render"] == {"num_rerenders": 1, "sync_physics_seconds": None, "settle_renders": 0}
    assert images.extra["sized_images"] == {"cameras": ["robot_pov_cam_rgb"], "stored_size": [128, 128], "sizes": [[224, 224]]}
    # the state-only calibration pools (no camera): the same chunk as before the reset render existed, so the finished
    # unmix and randmix pools stay reusable
    states = dex_spec(tmp_path, monkeypatch, "pool_unmix")
    assert states.extra["cameras"] == [] and "reset_render" not in states.extra and "sized_images" not in states.extra
    # an image chunk made before the fix has no reset_render in its spec: it is another chunk, never continued by this code
    before = ChunkSpec(**{**vars(images), "extra": {k: v for k, v in images.extra.items() if k != "reset_render"}})
    assert before.identity() != images.identity()
    synced = dex_spec(tmp_path, monkeypatch, "pool_isaac", "generator.reset_render.sync_physics_seconds=1.0e-6")
    assert synced.extra["reset_render"]["sync_physics_seconds"] == 1e-6


# ---- tmg dataset reads the size the observation asks for --------------------------------------------------------------------
@pytest.mark.parametrize("layout", [IN_FILE, IN_RECORDS])
def test_the_dataset_reads_the_recorded_frames_of_the_observations_size(tmp_path, layout):
    from tmg.data.dataset import candidate_records_dir

    pool = make_pool(tmp_path / "pool", layout)
    two_sizes = replace(layout, sized_images=[[16, 16]])
    assert two_sizes.sized_images == ((16, 16),)
    cands = candidates(pool, layout)
    for c in cands:
        records = candidate_records_dir(pool, c)
        np.savez(record_file(records, sized_images_format([16, 16]), c["attempt"]),
                 **{cam: np.full((c["n_steps"], 16, 16, 3), 9, np.uint8) for cam in CAMERAS})
    c = cands[0]
    records = candidate_records_dir(pool, c)
    demo = h5py.File(c["demo_file"], "r")["data"][c["demo_key"]]
    stored = {cam: arr for cam, _, arr in stored_camera_frames(c, demo, CAMERAS, two_sizes, records, [8, 8])}
    assert stored["front"].shape[1:3] == (8, 8)                                         # the stored size: where it always was
    assert recorded_frames_file(c, two_sizes, records, [16, 16]).name == sized_images_format([16, 16]) % c["attempt"]
    large = dict(_camera_frames(c, demo, CAMERAS, {"image_size": [16, 16]}, two_sizes, records))
    assert all(arr.shape == (c["n_steps"], 16, 16, 3) and int(arr[0, 0, 0, 0]) == 9 for arr in large.values())   # recorded, not resized
    resized = dict(_camera_frames(c, demo, CAMERAS, {"image_size": [16, 16]}, layout, records))                  # a pool without them
    assert all(arr.shape[1:3] == (16, 16) and int(arr[0, 0, 0, 0]) != 9 for arr in resized.values())
    record_file(records, sized_images_format([16, 16]), c["attempt"]).unlink()
    with pytest.raises(DatasetError, match="no recorded images"):                        # declared but missing: an error, no resize
        list(_camera_frames(c, demo, CAMERAS, {"image_size": [16, 16]}, two_sizes, records))


def test_the_twosize_generation_is_pool_isaac_plus_the_second_size(tmp_path, monkeypatch):
    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    one = resolved(compose("dataset", ["generator=softmimicgen", "task=towel", "selection=official", "generation=pool_isaac"]))
    two = resolved(compose("dataset", ["generator=softmimicgen", "task=towel", "selection=official", "generation=pool_isaac_twosize",
                                       "observation=image_highres"]))
    assert two["generation"]["protocol"] == {**one["generation"]["protocol"], "extra_image_sizes": [[224, 224]]}
    assert {k: v for k, v in two["generation"].items() if k not in ("name", "protocol")} == {k: v for k, v in one["generation"].items() if k not in ("name", "protocol")}
    assert two["pool"].endswith("softmimicgen/towel/ours/official/none/pool_isaac_twosize")
    assert two["output"].endswith("pool_isaac_twosize/image_highres/n1000_seed0.hdf5") and two["observation"]["image_size"] == [224, 224]
    assert make_generator(two).extra_image_sizes() == [[224, 224]]
    assert NPZ_FORMAT == "attempt_%06d.npz" and sized_images_format((224, 224)) == "images_224x224_%06d.npz"


# ---- a guaranteed chunk has finished when it has its successes ---------------------------------------------------------------
def test_a_guaranteed_chunk_that_died_short_of_its_successes_has_not_finished(tmp_path, monkeypatch):
    import json

    gen, spec = soft_spec(tmp_path, monkeypatch, "pool_isaac_twosize")           # 250 per chunk, protocol.guarantee true
    monkeypatch.setattr(gen, "records_check", lambda records, folder: {})
    records = tmp_path / "pool_isaac_twosize" / "records"
    records.mkdir(parents=True)

    def write(successes, failures):
        lines = [{"attempt": i, "success": i < successes, "n_steps": 1, "npz": NPZ_FORMAT % i} for i in range(successes + failures)]
        (records / "attempts.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))

    assert spec.protocol["guarantee"] is True and spec.chunk["attempts"] == 250
    write(233, 94)                       # 327 attempt records, the process died at 233 successes (Pick Place, 2026-12-01)
    assert gen.chunk_result(spec) is None
    write(250, 93)
    assert gen.chunk_result(spec) == {"attempts": 343, "successes": 250, "exported_episodes": 0, "generated_hdf5": None}
    counted = ChunkSpec(**{**vars(spec), "protocol": {**spec.protocol, "guarantee": False}})       # attempts count attempts
    write(100, 149)
    assert gen.chunk_result(counted) is None
    write(100, 150)
    assert gen.chunk_result(counted)["successes"] == 100


# ---- the first reset of a process -----------------------------------------------------------------------------------------
def test_first_reset_renders_run_after_the_first_reset_only_and_stay_out_of_older_chunk_specs(physx):
    plain = ResetRender(num_rerenders=1)
    assert "first_reset_renders" not in plain.as_dict()                 # a chunk made before the key existed: same identity
    warm = ResetRender.from_mapping({"num_rerenders": 1, "first_reset_renders": 2})
    assert warm.as_dict()["first_reset_renders"] == 2 and ResetRender.from_mapping(warm.as_dict()) == warm
    assert warm.refreshes(first=True) and not warm.refreshes() and not plain.refreshes(first=True)
    env = RenderedEnv(physx)
    assert warm.refresh(env) is None and env.renders == 0               # a later reset: the environment's own render
    assert warm.refresh(env, first=True) == {"camera_obs": {"cam": 2}} and env.renders == 2 and env.obs_buf == {"camera_obs": {"cam": 2}}
    assert not any(isinstance(c, tuple) and c[0] == "simulate" for c in physx)        # no physics call
    with pytest.raises(ValueError):
        ResetRender(first_reset_renders=-1)


def test_the_runtime_marks_only_its_first_attempt_as_the_first_reset(torch, tmp_path, physx):
    from tests.unit.test_isaaclab_runtime import FakeEnv, Method0, soft_layout
    from tmg.generation.generators.isaaclab.runtime import SoftMimicGenRuntime

    env = FakeEnv(torch)
    rendered = RenderedEnv(physx)
    env.sim, env.scene, env.observation_manager, env.physics_dt = rendered.sim, rendered.scene, rendered.observation_manager, rendered.physics_dt
    generator = types.SimpleNamespace(env=env)
    runtime = SoftMimicGenRuntime(Method0(None), soft_layout(), tmp_path, reset_render=ResetRender(first_reset_renders=3))
    runtime.begin_attempt(generator, 0)
    assert rendered.renders == 3
    runtime.end_attempt(generator, 0, {"success": False})
    runtime.begin_attempt(generator, 0)
    assert rendered.renders == 3                                         # the second attempt renders nothing more


# ---- tmg dataset: demonstrations whose first frame jumps are replaced ---------------------------------------------------------
def test_the_first_frame_jump_rule_needs_both_the_threshold_and_the_ratio():
    from tmg.data.dataset import FirstFrameJump

    rule = FirstFrameJump.from_mapping({"threshold": 15, "ratio": 3})
    assert FirstFrameJump.from_mapping(None) is None and rule == FirstFrameJump(15.0, 3.0)
    assert FirstFrameJump.from_mapping({"threshold": None, "ratio": None}) is None          # the command's default: no rule
    with pytest.raises(ValueError, match="ratio must be too"):
        FirstFrameJump.from_mapping({"threshold": 15, "ratio": None})
    frames = np.zeros((4, 2, 2, 3), np.uint8)
    frames[0] = 40
    frames[2] = 5
    assert FirstFrameJump.differences(frames) == (40.0, 5.0) and FirstFrameJump.differences(frames[:2]) is None
    assert rule.jumps({"a": (40.0, 5.0)}) and rule.jumps({"a": (1.0, 1.0), "b": (16.0, 5.0)})      # any camera
    assert not rule.jumps({"a": (40.0, 14.0)})          # a fast scene: frame 1 against 2 moves as much
    assert not rule.jumps({"a": (14.0, 1.0)})           # below the threshold
    assert not rule.jumps({"a": None})                  # fewer than three frames


def test_jumping_demonstrations_are_replaced_in_place_by_refill_successes_that_do_not_jump():
    from tmg.data.dataset import FirstFrameJump, replace_first_frame_jumps

    def cand(name, d01, pool=None):
        return {"chunk": "seed1", "demo_key": name, "attempt": int(name[1:]), "n_steps": 5, "d": {"cam": (d01, 2.0)}, **({"pool": pool} if pool else {})}

    chosen = [cand("d0", 40.0), cand("d1", 3.0), cand("d2", 2.0), cand("d3", 30.0)]
    refill = [cand("r0", 50.0, "/top"), cand("r1", 2.5, "/top"), cand("r2", 2.0, "/top"), cand("r3", 2.0, "/top")]
    measured = []
    out, manifest = replace_first_frame_jumps(chosen, refill, FirstFrameJump(15.0, 3.0), lambda c: measured.append(c["demo_key"]) or c["d"])
    assert [c["demo_key"] for c in out] == ["r1", "d1", "d2", "r2"]                 # the others keep their index
    assert measured == ["d0", "r0", "r1", "d1", "d2", "d3", "r2"]                   # each candidate measured once, r3 never read
    assert [(r["index"], r["excluded"]["demo_key"], r["replacement"]["demo_key"], r["replacement"]["pool"]) for r in manifest["replaced"]] == \
        [(0, "d0", "r1", "/top"), (3, "d3", "r2", "/top")]
    assert [p["demo_key"] for p in manifest["refill_passed_over"]] == ["r0"] and manifest["checked"] == 4
    assert manifest["rule"] == {"threshold": 15.0, "ratio": 3.0} and manifest["replaced"][0]["excluded"]["differences"] == {"cam": (40.0, 2.0)}
    same, nothing = replace_first_frame_jumps(chosen[1:3], [], FirstFrameJump(15.0, 3.0), lambda c: c["d"])
    assert same == chosen[1:3] and nothing["replaced"] == []
    with pytest.raises(DatasetError, match="generate more refill successes"):
        replace_first_frame_jumps(chosen, refill[:1], FirstFrameJump(15.0, 3.0), lambda c: c["d"])


@pytest.mark.parametrize("layout", [IN_FILE, IN_RECORDS])
def test_a_dataset_with_the_rule_holds_the_same_demonstrations_at_every_image_size(tmp_path, layout):
    from tmg.data.dataset import (
        FirstFrameJump,
        candidate_records_dir,
        first_frame_differences,
        refill_candidates,
        replace_first_frame_jumps,
    )

    def frames_of(jump_attempts):
        state = {"attempt": -2}

        def make(cam, n):
            if cam == CAMERAS[0]:
                state["attempt"] += 2                     # make_pool writes the even attempts, camera by camera
            frames = np.full((n, 8, 8, 3), 100, np.uint8)
            frames[0] = 20 if state["attempt"] in jump_attempts else 99
            return frames
        return make

    pool = make_pool(tmp_path / "main" / "pool", layout, attempts=6, frames_of=frames_of({0}))        # successes 0, 2, 4; attempt 0 jumps
    top = make_pool(tmp_path / "main" / "topup", layout, attempts=4, frames_of=frames_of({0}))       # successes 0, 2; attempt 0 jumps too
    cands, refill = candidates(pool, layout), refill_candidates([top], layout)
    assert [c["attempt"] for c in cands] == [0, 2, 4] and all(c["pool"] == str(top) for c in refill)
    assert candidate_records_dir(pool, refill[0]) == top / "chunks" / "seed1" / "records"
    assert first_frame_differences(pool, cands[0], CAMERAS, layout) == {"front": [80.0, 0.0], "wrist": [80.0, 0.0]}
    chosen, manifest = replace_first_frame_jumps(cands, refill, FirstFrameJump(15.0, 3.0), lambda c: first_frame_differences(pool, c, CAMERAS, layout))
    assert [(c.get("pool"), c["attempt"]) for c in chosen] == [(str(top), 2), (None, 2), (None, 4)]
    assert len(manifest["replaced"]) == 1 and len(manifest["refill_passed_over"]) == 1
    firsts = []                                           # the frames the writer reads for the chosen demonstrations
    for c in chosen:
        with h5py.File(c["demo_file"], "r") as f:
            frames = dict(_camera_frames(c, f["data"][c["demo_key"]], CAMERAS, {"image_size": [8, 8]}, layout, candidate_records_dir(pool, c)))
            firsts.append(sorted({int(arr[0, 0, 0, 0]) for arr in frames.values()}))
    assert firsts == [[99], [99], [99]]                   # no demonstration of the dataset starts with the jumping frame
    with pytest.raises(DatasetError, match="not finished"):
        refill_candidates([tmp_path / "nowhere"], layout)


def test_the_topup_generation_is_the_twosize_pool_with_other_seeds(tmp_path, monkeypatch):
    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    args = ["generator=softmimicgen", "task=rope", "scene=ours", "selection=official"]
    full = resolved(compose("generate", [*args, "generation=pool_isaac_twosize"]))
    top = resolved(compose("generate", [*args, "generation=pool_isaac_twosize_topup"]))
    assert top["generation"]["protocol"] == full["generation"]["protocol"]
    assert (top["generation"]["attempts"], top["generation"]["chunk"], top["generation"]["seed_offset"]) == (12, 12, 31000)
    ds = resolved(compose("dataset", [*args, "generation=pool_isaac_twosize", "exclude_first_frame_jump.threshold=15", "exclude_first_frame_jump.ratio=3",
                                      "refill_from=[pool_isaac_twosize_topup]"]))
    assert ds["exclude_first_frame_jump"] == {"threshold": 15, "ratio": 3} and ds["refill_from"] == ["pool_isaac_twosize_topup"]
    plain = resolved(compose("dataset", [*args, "generation=pool_isaac_twosize"]))
    assert plain["exclude_first_frame_jump"] == {"threshold": None, "ratio": None} and plain["refill_from"] == []


def test_a_topup_chunk_sets_the_first_reset_renders_for_both_generators(tmp_path, monkeypatch):
    more = "generator.reset_render.first_reset_renders=3"
    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    cfg = resolved(compose("generate", ["generator=softmimicgen", "task=rope", "scene=ours", "method=none", "generation=pool_isaac_twosize_topup", more]))
    soft = make_generator(cfg).prepare_chunk(plan_chunks(12, 12, 31000)[0], tmp_path / "soft")
    assert soft.extra["reset_render"] == {"num_rerenders": 0, "sync_physics_seconds": None, "settle_renders": 0, "first_reset_renders": 3}
    assert soft.chunk == {"index": 0, "seed": 31001, "attempts": 12}
    dex = dex_spec(tmp_path, monkeypatch, "pool_isaac_twosize_topup", more)
    assert dex.extra["reset_render"] == {"num_rerenders": 1, "sync_physics_seconds": None, "settle_renders": 0, "first_reset_renders": 3}
