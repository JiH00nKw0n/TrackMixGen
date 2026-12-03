"""DexMimicGen (AutoData stack) adapter units that run without Isaac Sim: chunk spec and descriptor for an Arena task and for
Pick Place, graft anchors on AutoData-shaped code, image resize, camera lookup across observation groups, mixing graft."""
import ast
import json

import numpy as np
import pytest
import yaml

from tmg.config import compose, resolved
from tmg.core.chunks import plan_chunks
from tmg.data.images import resize_frames
from tmg.generation.generators import make_generator
from tmg.generation.generators.autodata.adapter import DESCRIPTOR, RUNTIME_MODULE, chunk_descriptor
from tmg.generation.graft import Graft

OFFICIAL = {"name": "gr1_open_microwave", "algo": "dexmimicgen",
            "generation_policy": {"name": "gr1_open_microwave", "num_trials": 50, "guarantee_success": False, "select_src_per_subtask": True},
            "subtasks": {"right": [{"object_ref": "microwave", "subtask_term_signal": "move_to_door", "action_noise": 0.005}],
                         "left": [{"object_ref": "microwave", "subtask_term_signal": None}]}}


def test_chunk_descriptor_changes_only_seed_trials_and_guarantee():
    out = chunk_descriptor(OFFICIAL, seed=30001, num_trials=250)
    assert out["generation_policy"] == {"name": "gr1_open_microwave", "num_trials": 250, "guarantee_success": True,
                                        "select_src_per_subtask": True, "seed": 30001}
    assert out["subtasks"] == OFFICIAL["subtasks"] and OFFICIAL["generation_policy"]["num_trials"] == 50
    fixed = chunk_descriptor(OFFICIAL, seed=20001, num_trials=250, guarantee=False)     # ranking pools: trials are attempts
    assert fixed["generation_policy"]["guarantee_success"] is False and fixed["generation_policy"]["num_trials"] == 250


def test_autodata_chunk_spec(tmp_path, monkeypatch):
    src = tmp_path / "AutoData"
    (src / "autodata_examples" / "tasks").mkdir(parents=True)
    (src / "autodata_examples" / "tasks" / "gr1_open_microwave.yaml").write_text(yaml.safe_dump(OFFICIAL))
    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("TMG_AUTODATA_SRC", str(src))
    cfg = resolved(compose("generate", ["generator=dexmimicgen", "task=microwave", "scene=ours", "method=none", "generation=pool_isaac", "cluster=ada"]))
    assert cfg["task"]["horizon"] == 600 and cfg["task"]["source_revision"] == "arena_v0.2_lab_v3.0"
    gen = make_generator(cfg)
    chunk = plan_chunks(1000, 250, 30000)[1]
    spec = gen.prepare_chunk(chunk, tmp_path / "c")
    args = spec.extra["script_args"]
    assert args[args.index("--env_name") + 1] == "gr1_open_microwave" and args[args.index("--alg") + 1] == "dexmimicgen"
    assert args[args.index("--external_callback") + 1].startswith("isaaclab_arena.") and spec.extra["register_modules"] == []
    assert args[args.index("--generation_num_trials") + 1] == "250" and "--enable_cameras" in args and "--seed" not in args[:args.index("--")]
    assert "--headless" not in args and args[args.index("--viz") + 1] == "none"
    assert args[args.index("--") + 1:] == ["--seed", "30002"]
    assert spec.extra["runtime_module"] == RUNTIME_MODULE and spec.extra["package"] == "autodata_core"
    written = yaml.safe_load((tmp_path / "c" / DESCRIPTOR).read_text())
    assert written["generation_policy"]["seed"] == 30002 and written["generation_policy"]["guarantee_success"] is True
    assert spec.extra["layout"]["arm_action_dims"] == {"left": [0, 7], "right": [7, 14]} and spec.extra["layout"]["hand_prefixes"] is None
    assert gen.demo_layout()["image_key"] == "{cam}" and gen.demo_layout()["images_from_records"] is True
    assert spec.extra["cameras"] == ["robot_pov_cam_rgb"] and spec.extra["image_size"] == [128, 128]
    # the whole chunk spec of an Arena-task chunk, as the committed adapter wrote it
    hashes = spec.extra["graft_hashes"]
    assert set(hashes) == {"generate", "trajectory", "execute"} and all(len(h) == 64 for h in hashes.values())
    assert spec.extra == {
        "package": "autodata_core", "soft": False, "runtime_module": RUNTIME_MODULE,
        "script": str(src / "scripts/generate_dataset.py"),
        "script_args": ["--external_callback", "isaaclab_arena.environments.isaaclab_interop.environment_registration_callback",
                        "--env_name", "gr1_open_microwave", "--alg", "dexmimicgen", "--task_descriptor", str(tmp_path / "c" / DESCRIPTOR),
                        "--embodiment", str(src / "autodata_examples/embodiments/gr1_ik_abs.yaml"),
                        "--input_file", str(tmp_path / "sources/dexmimicgen/microwave/source.hdf5"),
                        "--output_file", str(tmp_path / "c/generated.hdf5"), "--result_file", str(tmp_path / "c/result.json"),
                        "--generation_num_trials", "250", "--num_envs", "1", "--device", "cuda:0", "--viz", "none", "--enable_cameras",
                        "--", "--seed", "30002"],
        "layout": {"eefs": ["left", "right"], "arm_action_dims": {"left": [0, 7], "right": [7, 14]}, "hand_prefixes": None, "hand_term": None,
                   "measure_links": {"left": "left_hand_pitch_link", "right": "right_hand_pitch_link"}, "noise_draw_shapes": [3, 4, 3, 4]},
        "graft_hashes": hashes, "camera_module": None, "register_modules": [], "env_name": "gr1_open_microwave",
        "cameras": ["robot_pov_cam_rgb"], "image_size": [128, 128],
        # the Arena environment's reset renders once, so frame 0 shows the attempt's own scene (generator.reset_render)
        "reset_render": {"num_rerenders": 1, "sync_physics_seconds": None, "settle_renders": 0}}
    assert spec.generator_config == yaml.safe_dump(written, sort_keys=False) and spec.chunk == {"index": 1, "seed": 30002, "attempts": 250}
    assert spec.records_dir == str(tmp_path / "c/records") and spec.expected_outputs == [str(tmp_path / "c/records/attempts.jsonl")]
    assert json.loads((tmp_path / "c" / "chunk_args.json").read_text()) == spec.extra["script_args"]


def test_graft_anchors_on_autodata_shaped_functions(tmp_path, monkeypatch):
    """The AutoData anchors (tuple assignment, two returns, a valued final return) on functions shaped like AutoData's."""
    import importlib
    import sys

    (tmp_path / "ad_shaped.py").write_text('''
async def generate(self, env_id):
    env_id_tensor, initial_state = await self.reset(env_id)
    buffers = Buf()
    while True:
        result = plan()
        if result is None:
            return Result(initial_state=initial_state, success=False)
        if done():
            break
    return Result(initial_state=initial_state, success=buffers.success)


async def execute(self, datastream, success_term, env_id=0):
    env = datastream.get_env()
    play_action = datastream.target_eef_pose_to_action(a=1)
    env.step(play_action)
    return bool(success_term.func(env, **success_term.params)[env_id])
''')
    monkeypatch.syspath_prepend(str(tmp_path))
    mod = importlib.import_module("ad_shaped")
    sys.modules.pop("ad_shaped", None)
    g = Graft(mod.generate, expected_hash=None, label="generate")
    g.insert_after_assign("initial_state", "_tmg.begin(self, env_id, initial_state, success_term)")
    g.insert_before_return("_tmg.end(False)", occurrence=0, expected_returns=2)
    g.insert_before_return("_tmg.end(buffers.success)", occurrence=1, expected_returns=2)
    code = ast.unparse(g.node)
    assert code.index("_tmg.begin(") < code.index("_tmg.end(False)") < code.index("_tmg.end(buffers.success)")
    assert code.count("return Result") == 2
    e = Graft(mod.execute, expected_hash=None, label="execute")
    e.insert_after_assign("play_action", "_tmg.cmd(self, datastream, env_id, play_action)", occurrence=0)
    e.name_final_return("success")
    e.insert_before_final_return("_tmg.step(self, env, env_id, None, success)")
    code = ast.unparse(e.node)
    assert "success = bool(success_term.func" in code and code.rstrip().endswith("return success")
    assert code.index("_tmg.cmd(") < code.index("success = bool") < code.index("_tmg.step(")
    compiled = e.compile({"_tmg": None})
    assert compiled.__name__ == "execute"
    (tmp_path / "ad_builder.py").write_text('''
def build(self, eef_name, subtask_object_name, selected_boundary, src_ep):
    src_subtask_eef_poses = src_ep.eef_pose[eef_name][selected_boundary[0]:selected_boundary[1]]
    src_subtask_target_poses = src_ep.target_eef_pose[eef_name][selected_boundary[0]:selected_boundary[1]]
    src_subtask_passthrough_actions = {k: v[selected_boundary[0]:selected_boundary[1]] for k, v in src_ep.passthrough_action.items()}
    src_subtask_object_pose = (
        src_ep.object_poses[subtask_object_name][selected_boundary[0]] if subtask_object_name is not None else None
    )
    seq = make_seq(src_subtask_eef_poses, src_subtask_target_poses, src_subtask_passthrough_actions)
    return seq
''')
    mod2 = importlib.import_module("ad_builder")
    sys.modules.pop("ad_builder", None)
    b = Graft(mod2.build, expected_hash=None, label="build")
    b.insert_after_assign("src_subtask_object_pose", "src_subtask_eef_poses, src_subtask_target_poses, src_subtask_passthrough_actions = _tmg.mix_segment(self, locals())")
    b.insert_after_assign("seq", "_tmg.record_subtask(locals())")
    code = ast.unparse(b.node)
    assert code.index("src_subtask_object_pose = ") < code.index("_tmg.mix_segment(") < code.index("seq = make_seq") < code.index("_tmg.record_subtask(")


def test_resize_frames_matches_dataset_and_evaluator():
    frames = (np.random.default_rng(0).random((3, 512, 512, 3)) * 255).astype(np.uint8)
    small = resize_frames(frames, (128, 128))
    assert small.shape == (3, 128, 128, 3) and small.dtype == np.uint8
    assert np.array_equal(resize_frames(frames[0], (128, 128)), small[0])     # one frame resizes exactly like the batch
    assert resize_frames(small, (128, 128)) is small                            # already the right size: untouched


def test_observation_input_finds_cameras_in_other_groups_and_resizes():
    from tmg.evaluation.isaaclab_rollout import observation_input

    class T:
        def __init__(self, a):
            self.a = np.asarray(a)

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.a

    big = (np.random.default_rng(2).random((1, 512, 512, 3)) * 255).astype(np.uint8)
    obs = {"policy": {"left_eef_pos": T([[0.0, 1.0, 2.0]]), "hand_joint_state": T(np.zeros((1, 22)))},
           "camera_obs": {"robot_pov_cam_rgb": T(big)}}
    observation = {"cameras": ["robot_pov_cam_rgb"], "image_size": [128, 128], "robot_state": ["left_eef_pos", "hand_joint_state"], "object_state": []}
    out = observation_input(obs, observation)
    assert out["observation.images.robot_pov_cam_rgb"].shape == (3, 128, 128) and out["observation.state"].shape == (25,)
    with pytest.raises(KeyError):
        observation_input({"policy": {"left_eef_pos": T([[0.0]])}}, {"cameras": ["missing"], "robot_state": [], "object_state": []})


def test_autodata_task_configs_and_driver_jobs():
    for task in ("microwave", "bottle_door"):
        cfg = resolved(compose("resets", ["generator=dexmimicgen", f"task={task}", "scene=ours"]))
        assert cfg["task"]["cameras"] == ["robot_pov_cam_rgb"] and cfg["task"]["image_size"] == [128, 128]
        assert cfg["task"]["policy_overrides"]["diffusion_policy"] == {"crop_shape": None}
        assert cfg["task"]["external_callback"].endswith("environment_registration_callback")
    assert json.dumps(OFFICIAL)   # sanity: fixture serializable


def test_pick_place_runs_on_the_autodata_stack(tmp_path, monkeypatch):
    """Pick Place: Isaac Lab Mimic's environment registered by isaaclab_mimic, our camera environment, no Arena callback."""
    src = tmp_path / "AutoData"
    (src / "autodata_examples" / "tasks").mkdir(parents=True)
    official = {"name": "gr1t2_pick_place", "algo": "dexmimicgen",
                "generation_policy": {"name": "gr1t2_pick_place", "seed": 1, "num_trials": 1000, "guarantee_success": True,
                                      "select_src_per_subtask": False, "select_src_per_arm": False},
                "subtasks": {"right": [{"object_ref": "object", "subtask_term_signal": "idle_right"}, {"object_ref": "object"}],
                             "left": [{"object_ref": "object"}]}}
    (src / "autodata_examples" / "tasks" / "gr1_pick_place.yaml").write_text(yaml.safe_dump(official))
    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("TMG_AUTODATA_SRC", str(src))
    cfg = resolved(compose("generate", ["generator=dexmimicgen", "task=pick_place", "scene=ours", "method=skillmix", "generation=test/pilot20_images"]))
    assert cfg["generator"]["image"] == "tmg/isaaclab-dex" and cfg["generator"]["package"] == "autodata_core"
    assert cfg["generation"]["protocol"]["camera_names"] == ["front_image", "side_image"]
    gen = make_generator(cfg)
    spec = gen.prepare_chunk(plan_chunks(20, 20, 9000)[0], tmp_path / "c")
    args = spec.extra["script_args"]
    assert "--external_callback" not in args and "--" not in args
    assert args[args.index("--env_name") + 1] == "TMG-PickPlace-GR1T2-Images-Mimic-v0" and args[args.index("--generation_num_trials") + 1] == "20"
    assert spec.extra["register_modules"] == ["isaaclab_mimic.envs"] and spec.extra["camera_module"].endswith("gr1_pickplace_cameras")
    assert spec.extra["cameras"] == ["front_image", "side_image"] and spec.extra["layout"]["noise_draw_shapes"] == [3, 4, 3, 4]
    assert spec.extra["layout"]["measure_links"] == {"left": "left_hand_pitch_link", "right": "right_hand_pitch_link"}
    assert spec.method["mixing"]["gripper_events"]["columns"] == [0, 1, 2, 3] and "tracking" not in spec.method
    # the SkillMix fit pools (pool_unmix) want no images: the official environment is used (no per-step rendering), nothing is captured
    rank = resolved(compose("generate", ["generator=dexmimicgen", "task=pick_place", "scene=ours", "method=none", "generation=pool_unmix"]))
    assert rank["generation"]["protocol"]["camera_names"] == []
    spec = make_generator(rank).prepare_chunk(plan_chunks(3000, 250, 20000)[0], tmp_path / "r")
    args = spec.extra["script_args"]
    assert args[args.index("--env_name") + 1] == "Isaac-PickPlace-GR1T2-Abs-Mimic-v0" and spec.extra["env_name"] == "Isaac-PickPlace-GR1T2-Abs-Mimic-v0"
    assert spec.extra["cameras"] == [] and spec.extra["camera_module"] is None and spec.extra["register_modules"] == ["isaaclab_mimic.envs"]
    bad = resolved(compose("generate", ["generator=dexmimicgen", "task=pick_place", "scene=ours", "method=none", "generation=test/pilot20",
                                        "generation.protocol.camera_names=[nope]"]))
    with pytest.raises(ValueError):
        make_generator(bad).prepare_chunk(plan_chunks(20, 20, 9000)[0], tmp_path / "b")
    written = yaml.safe_load((tmp_path / "c" / DESCRIPTOR).read_text())
    assert written["generation_policy"]["guarantee_success"] is False and written["generation_policy"]["select_src_per_subtask"] is False
    assert gen.demo_layout()["images_from_records"] is True


def test_success_term_helpers_handle_classes_and_functions():
    from tmg.generation.generators.autodata.runtime import initialize_success_term, reset_success_term

    class Term:
        def __init__(self, cfg, env):
            self.cfg, self.env, self.resets = cfg, env, []

        def __call__(self, env, **params):
            return [True]

        def reset(self, env_ids=None):
            self.resets.append(list(env_ids))

    class Cfg:
        func = Term
        params = {}  # noqa: RUF012  test stub

    cfg = Cfg()
    initialize_success_term(cfg, env="E")
    assert isinstance(cfg.func, Term) and cfg.func.env == "E"
    reset_success_term(cfg, [0])
    assert cfg.func.resets == [[0]]

    class FnCfg:
        func = staticmethod(lambda env, **p: [False])
        params = {}  # noqa: RUF012  test stub

    reset_success_term(FnCfg(), [0])      # plain function: nothing to reset, no error


def test_runtime_captures_and_resizes_frames_from_any_observation_group(tmp_path):
    from tmg.generation.generators.autodata.runtime import AutoDataRuntime
    from tmg.generation.generators.isaaclab.frames import FrameCapture, FrameStream
    from tmg.generation.generators.isaaclab.runtime import IsaacLabLayout

    class Method:
        name = "none"
        mixer = None
        labels = "executed"
        follower_factory = None

    layout = IsaacLabLayout(eefs=["left", "right"], arm_action_dims={"left": (0, 7), "right": (7, 14)}, hand_prefixes=None,
                            hand_term=None, measure_links=None)
    def runtime(cameras, image_size):
        return AutoDataRuntime(Method(), layout, records_dir=None, frames=FrameCapture(cameras, [FrameStream.stored(image_size)]))

    rt = runtime(["robot_pov_cam_rgb"], [128, 128])

    class Env:
        obs_buf = {"policy": {"left_eef_pos": np.zeros((1, 3))},  # noqa: RUF012  test stub
                   "camera_obs": {"robot_pov_cam_rgb": (np.random.default_rng(3).random((1, 512, 512, 3)) * 255).astype(np.uint8)}}

    rt.frames.capture(Env(), 0)
    rt.frames.capture(Env(), 0)
    captured = rt.frames._frames[0]["robot_pov_cam_rgb"]
    assert rt.frames.steps() == 2 and captured[0].shape == (128, 128, 3)
    with pytest.raises(KeyError):
        runtime(["missing"], None).frames.capture(Env(), 0)
