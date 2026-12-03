"""Policy-side units: wire encoding, evaluation summaries, checkpoint selection, and (with torch) the
normalizer, the EMA schedule and the BC-RNN network shapes."""
import json

import numpy as np
import pytest

from tmg.core.wire import pack, unpack
from tmg.evaluation.rollout import episode_seed, summarize, wilson


def test_wire_roundtrip_keeps_arrays_and_scalars():
    msg = {"type": "act", "obs": {"observation.images.cam": np.zeros((3, 8, 8), np.uint8), "observation.state": np.arange(5, dtype=np.float32)},
           "seed": 7, "flag": True, "none": None, "list": [1, 2.5, "x"]}
    back = unpack(pack(msg))
    assert back["seed"] == 7 and back["flag"] is True and back["none"] is None and back["list"] == [1, 2.5, "x"]
    assert back["obs"]["observation.images.cam"].dtype == np.uint8 and back["obs"]["observation.images.cam"].shape == (3, 8, 8)
    assert np.array_equal(back["obs"]["observation.state"], np.arange(5, dtype=np.float32))


def test_wilson_and_summary():
    lo, hi = wilson(5, 10)
    assert (lo, hi) == pytest.approx((0.23658, 0.76342), abs=1e-4)      # z = 1.96: centre 0.5, half width 0.26342
    rows = [{"split": "val", "success": i % 2 == 0, "steps": 10 + i, "error": None} for i in range(10)]
    rows += [{"split": "test", "success": False, "steps": 400, "error": "boom"}]
    s = summarize(rows)
    assert s["by_split"]["val"]["n_success"] == 5 and s["by_split"]["test"]["errors"] == 1 and s["all"]["n"] == 11
    # the committed rule SeedSequence([evaluation.seed, training_seed, reset_index]), spelt out
    assert episode_seed(7, 1, 3) == int(np.random.SeedSequence([7, 1, 3]).generate_state(1)[0]) != episode_seed(7, 1, 4)
    assert episode_seed(202600, 5, 0) == 3655276531 and episode_seed(202600, 5, 2) == 2855745476


def test_select_checkpoint_rules(tmp_path):
    torch = pytest.importorskip("torch")  # noqa: F841  trainer imports torch
    from tmg.policy.trainer import CHECKPOINT_JSON, CHECKPOINTS_DIR, VALIDATION_JSONL, select_checkpoint

    for u in (10000, 20000, 30000):
        d = tmp_path / CHECKPOINTS_DIR / f"{u:07d}"
        d.mkdir(parents=True)
        (d / CHECKPOINT_JSON).write_text(json.dumps({"update": u}))
    assert select_checkpoint(tmp_path, "last")["checkpoint"].endswith("0030000")
    with pytest.raises(FileNotFoundError):
        select_checkpoint(tmp_path, "best_validation")
    rows = [{"checkpoint": str(tmp_path / CHECKPOINTS_DIR / f"{u:07d}"), "success_rate": r} for u, r in ((10000, 0.4), (20000, 0.6), (30000, 0.6))]
    (tmp_path / VALIDATION_JSONL).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    chosen = select_checkpoint(tmp_path, "best_validation")
    assert chosen["checkpoint"].endswith("0020000") and chosen["success_rate"] == 0.6   # earliest on ties


def test_normalizer_modes_and_roundtrip(tmp_path):
    torch = pytest.importorskip("torch")
    from tmg.policy.normalize import Normalizer

    stats = {"observation.state": {"min": np.array([0.0, -1.0]), "max": np.array([2.0, 1.0]), "mean": np.array([1.0, 0.0]), "std": np.array([0.5, 0.5])},
             "action": {"min": np.array([-1.0]), "max": np.array([1.0]), "mean": np.array([0.0]), "std": np.array([1.0])},
             "observation.images.cam": {"min": np.zeros((3, 1, 1)), "max": np.ones((3, 1, 1)), "mean": np.full((3, 1, 1), 0.5), "std": np.full((3, 1, 1), 0.25)}}
    n = Normalizer(stats, {"STATE": "min_max", "ACTION": "mean_std", "VISUAL": "identity"})
    batch = {"observation.state": torch.tensor([[2.0, -1.0]]), "action": torch.tensor([[0.5]]), "observation.images.cam": torch.ones(1, 3, 2, 2),
             "action_is_pad": torch.tensor([[False]])}
    out = n(batch)
    assert torch.allclose(out["observation.state"], torch.tensor([[1.0, -1.0]]))
    assert torch.allclose(out["action"], torch.tensor([[0.5]]), atol=1e-6) and torch.equal(out["observation.images.cam"], batch["observation.images.cam"])
    assert torch.allclose(n.unnormalize_action(out["action"]), batch["action"], atol=1e-6)
    n.save(tmp_path / "stats.json")
    again = Normalizer.load(tmp_path / "stats.json")
    assert again.modes == n.modes and torch.allclose(again(batch)["observation.state"], out["observation.state"])
    with pytest.raises(ValueError):
        Normalizer(stats, {"STATE": "quantile"})


def test_global_min_max_scales_absolute_actions_into_tanh_range():
    torch = pytest.importorskip("torch")
    from tmg.policy.normalize import Normalizer, exceeds_unit_range, global_min_max

    # Bottle Door-like absolute actions: x near 4 m, a height near 1.1 m, a hand joint near -1.6 rad
    actions = np.array([[3.6, 1.08, -1.6], [4.5, 1.18, 0.0]], dtype=np.float32)
    stats = {"action": {"min": actions.min(0), "max": actions.max(0), "mean": actions.mean(0), "std": actions.std(0)}}
    assert exceeds_unit_range(stats, "action")
    assert not exceeds_unit_range({"action": {"min": np.array([-1.0]), "max": np.array([1.0])}}, "action")
    global_min_max(stats, "action")
    assert np.allclose(stats["action"]["min"], -1.6) and np.allclose(stats["action"]["max"], 4.5)
    n = Normalizer(stats, {"ACTION": "min_max"})
    out = n({"action": torch.tensor(actions)})["action"]
    assert out.min() >= -1.0 - 1e-6 and out.max() <= 1.0 + 1e-6
    assert torch.allclose(n.unnormalize_action(out), torch.tensor(actions), atol=1e-5)


def test_ema_decay_schedule_and_update():
    torch = pytest.importorskip("torch")
    from tmg.policy.ema import EMA

    model = torch.nn.Linear(2, 1)
    ema = EMA(model)
    assert ema.decay() == 0.0
    assert ema.update(model) == 0.0                        # official schedule: the first two updates copy the weights
    with torch.no_grad():
        model.weight.fill_(2.0)
    assert ema.update(model) == 0.0 and torch.all(ema.model.weight == 2.0)
    with torch.no_grad():
        model.weight.fill_(3.0)
    for _ in range(3):
        d = ema.update(model)
    assert 0.0 < d < 0.9999 and torch.all(ema.model.weight > 2.0) and torch.all(ema.model.weight < 3.0)
    assert abs(ema.decay() - min(0.9999, 1 - (1 + ema.step - 1) ** -0.75)) < 1e-9


def test_bc_rnn_net_shapes_and_rollout_state():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from tmg.policy.nets import BCRNNNet, BCRNNNetConfig

    cfg = BCRNNNetConfig(cameras=("a", "b"), image_shape=(3, 32, 32), state_dim=4, action_dim=7, crop_shape=(28, 28),
                         rnn_hidden_dim=16, visual_feature_dim=8)
    net = BCRNNNet(cfg)
    images = {"a": torch.rand(2, 5, 3, 32, 32), "b": torch.rand(2, 5, 3, 32, 32)}
    state, actions = torch.rand(2, 5, 4), torch.rand(2, 5, 7) * 2 - 1
    loss = net.loss(images, state, actions)
    assert loss.ndim == 0 and torch.isfinite(loss)
    net.eval()
    rnn_state = net.init_state(2, "cpu")
    a, rnn_state = net.forward_step({k: v[:, 0] for k, v in images.items()}, state[:, 0], rnn_state)
    assert a.shape == (2, 7) and a.abs().max() <= 1.0 + 1e-3 and rnn_state[0].shape == (2, 2, 16)


def test_bc_rnn_net_without_crop_sees_the_whole_image():
    # crop_shape None (the Isaac Lab tasks' rule): no crop in training or evaluation, and the spatial softmax is sized for
    # the whole image. ResNet18's trunk divides the side by 32: 96 -> 3 without a crop, 64 -> 2 with a 64x64 crop.
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from tmg.policy.nets import BCRNNNet, BCRNNNetConfig, CropRandomizer

    whole = BCRNNNet(BCRNNNetConfig(cameras=("a",), image_shape=(3, 96, 96), state_dim=4, action_dim=7, crop_shape=None,
                                    rnn_hidden_dim=16, visual_feature_dim=8))
    cropped = BCRNNNet(BCRNNNetConfig(cameras=("a",), image_shape=(3, 96, 96), state_dim=4, action_dim=7, crop_shape=(64, 64),
                                      rnn_hidden_dim=16, visual_feature_dim=8))
    enc = whole.encoders["a"]
    assert isinstance(enc.crop, torch.nn.Identity) and (enc.pool.h, enc.pool.w) == (3, 3)
    assert isinstance(cropped.encoders["a"].crop, CropRandomizer) and cropped.encoders["a"].pool.h == 2
    x = torch.rand(2, 3, 96, 96)
    whole.train()
    assert torch.equal(enc.crop(x), x)
    assert set(whole.state_dict()) == set(cropped.state_dict())          # the crop module adds no tensors
    images, state, actions = {"a": torch.rand(2, 5, 3, 96, 96)}, torch.rand(2, 5, 4), torch.rand(2, 5, 7) * 2 - 1
    loss = whole.loss(images, state, actions)
    loss.backward()
    assert torch.isfinite(loss) and enc.out.weight.grad is not None
    whole.eval()
    a, _ = whole.forward_step({"a": images["a"][:, 0]}, state[:, 0], whole.init_state(2, "cpu"))
    assert a.shape == (2, 7)


def test_bc_rnn_policy_with_the_config_crop_list_saves_and_reloads(tmp_path):
    # the policy YAML gives crop_shape as a list ([76, 76]); the config keeps it as a tuple so that save_pretrained can
    # write it (a list failed with "Couldn't encode 76") and the checkpoint loads back with the same crop
    torch = pytest.importorskip("torch")
    pytest.importorskip("lerobot")
    from tmg.policy.lerobot_policies import build_policy, policy_class
    from tmg.policy.nets import CropRandomizer

    cfg = {"name": "bc_rnn", "params": {"crop_shape": [76, 76], "rnn_hidden_dim": 16, "seq_length": 3},
           "by_observation": {"image": {}}}
    features = {"cameras": ["agentview"], "image_shape": (3, 84, 84), "state_dim": 5, "env_state_dim": 0, "action_dim": 7}
    policy = build_policy(cfg, features, "cpu", "image")
    assert policy.config.crop_shape == (76, 76)
    policy.save_pretrained(tmp_path / "ckpt")
    loaded = policy_class("bc_rnn").from_pretrained(tmp_path / "ckpt")
    assert tuple(loaded.config.crop_shape) == (76, 76) and isinstance(loaded.net.encoders["agentview"].crop, CropRandomizer)
    for k, v in policy.state_dict().items():
        assert torch.equal(v, loaded.state_dict()[k]), k


def test_bc_rnn_policy_without_crop_builds_trains_and_reloads(tmp_path):
    # the task override crop_shape: null reaches BCRNNConfig as None; the policy trains one step and a saved checkpoint
    # loads back with the same config and tensors (LeRobot's from_pretrained)
    torch = pytest.importorskip("torch")
    pytest.importorskip("lerobot")
    from tmg.core.features import ACTION, STATE, image_feature
    from tmg.policy.lerobot_policies import build_policy, policy_class

    cfg = {"name": "bc_rnn", "params": {"crop_shape": [76, 76], "rnn_hidden_dim": 16, "seq_length": 3},
           "by_observation": {"image": {}}}
    features = {"cameras": ["agentview"], "image_shape": (3, 64, 64), "state_dim": 5, "env_state_dim": 0, "action_dim": 7}
    policy = build_policy(cfg, features, "cpu", "image", overrides={"crop_shape": None})
    assert policy.config.crop_shape is None and isinstance(policy.net.encoders["agentview"].crop, torch.nn.Identity)
    batch = {image_feature("agentview"): torch.rand(2, 3, 3, 64, 64), STATE: torch.rand(2, 3, 5), ACTION: torch.rand(2, 3, 7) * 2 - 1}
    loss, _ = policy(batch)
    loss.backward()
    assert torch.isfinite(loss)
    policy.save_pretrained(tmp_path / "ckpt")
    loaded = policy_class("bc_rnn").from_pretrained(tmp_path / "ckpt")
    assert loaded.config.crop_shape is None and isinstance(loaded.net.encoders["agentview"].crop, torch.nn.Identity)
    for k, v in policy.state_dict().items():
        assert torch.equal(v, loaded.state_dict()[k]), k


def test_bc_rnn_low_dim_net_has_no_encoders():
    torch = pytest.importorskip("torch")
    from tmg.policy.nets import BCRNNNet, BCRNNNetConfig

    net = BCRNNNet(BCRNNNetConfig(cameras=(), image_shape=None, state_dim=19, action_dim=7, rnn_hidden_dim=16))
    assert len(net.encoders) == 0 and net.rnn.input_size == 19
    state, actions = torch.rand(2, 5, 19), torch.rand(2, 5, 7) * 2 - 1
    assert torch.isfinite(net.loss({}, state, actions))
    net.eval()
    a, _ = net.forward_step({}, state[:, 0], net.init_state(2, "cpu"))
    assert a.shape == (2, 7)


def test_image_resize_says_whether_the_policy_resizes_the_dataset_frames():
    pytest.importorskip("lerobot")
    from types import SimpleNamespace

    from tmg.policy.lerobot_policies import image_resize

    pi05 = SimpleNamespace(image_resolution=(224, 224))
    assert image_resize(pi05, {"image_shape": (3, 84, 84)}) == {"dataset": [84, 84], "policy": [224, 224], "resized": True}
    assert image_resize(pi05, {"image_shape": (3, 224, 224)}) == {"dataset": [224, 224], "policy": [224, 224], "resized": False}
    assert image_resize(pi05, {"image_shape": None}) is None and image_resize(SimpleNamespace(), {"image_shape": (3, 84, 84)}) is None


def test_policy_params_by_observation():
    pytest.importorskip("lerobot")
    from tmg.policy.lerobot_policies import policy_features, policy_params

    cfg = {"name": "bc_rnn", "params": {"rnn_hidden_dim": 1000, "seq_length": 10},
           "by_observation": {"image": {}, "low_dim": {"rnn_hidden_dim": 400}, "none": None}}
    assert policy_params(cfg, "image")["rnn_hidden_dim"] == 1000
    assert policy_params(cfg, "low_dim") == {"rnn_hidden_dim": 400, "seq_length": 10}
    with pytest.raises(ValueError):
        policy_params(cfg, "none")
    with pytest.raises(ValueError):
        policy_params(cfg, "other")
    inputs, _ = policy_features({"cameras": [], "image_shape": None, "state_dim": 5, "env_state_dim": 14, "action_dim": 7})
    assert set(inputs) == {"observation.state", "observation.environment_state"} and inputs["observation.environment_state"].shape == (14,)
    inputs, _ = policy_features({"cameras": ["a"], "image_shape": (3, 84, 84), "state_dim": 5, "env_state_dim": 0, "action_dim": 7})
    assert set(inputs) == {"observation.images.a", "observation.state"}


def test_dataset_features_and_budget_check_the_observation():
    pytest.importorskip("torch")
    from tmg.data.loader import TrajectoryStore
    from tmg.policy.trainer import dataset_features, policy_budget

    lengths = np.array([3])
    image_store = TrajectoryStore(frames={"a": np.zeros((3, 8, 8, 3), np.uint8)}, state=[np.zeros((3, 5), np.float32)],
                                  actions=[np.zeros((3, 7), np.float32)], lengths=lengths, cameras=["a"])
    low_store = TrajectoryStore(frames={}, state=[np.zeros((3, 5), np.float32)], actions=[np.zeros((3, 7), np.float32)],
                                lengths=lengths, cameras=[], env_state=[np.zeros((3, 14), np.float32)])
    assert dataset_features(image_store, "image")["image_shape"] == (3, 8, 8)
    assert dataset_features(low_store, "low_dim") == {"cameras": [], "image_shape": None, "state_dim": 5, "env_state_dim": 14, "action_dim": 7}
    with pytest.raises(ValueError):
        dataset_features(image_store, "low_dim")
    with pytest.raises(ValueError):
        dataset_features(low_store, "image")
    training = {"by_policy": {"bc_rnn": {"image": {"batch_size": 16, "updates": 100}, "low_dim": {"batch_size": 100, "updates": 200}}}}
    assert policy_budget(training, "bc_rnn", "low_dim", None) == (100, 200) and policy_budget(training, "bc_rnn", "image", 7) == (16, 7)
    with pytest.raises(KeyError):
        policy_budget(training, "pi0", "image", None)


def test_select_scenes_limit_and_shards():
    from tmg.evaluation.rollout import select_scenes

    scenes = [{"index": i} for i in range(10)]
    assert [s["index"] for s in select_scenes(scenes, limit=4)] == [0, 1, 2, 3]
    shards = [select_scenes(scenes, shard=[k, 3]) for k in range(3)]
    assert sorted(s["index"] for sh in shards for s in sh) == list(range(10))
    assert [s["index"] for s in shards[1]] == [1, 4, 7]
    with pytest.raises(ValueError):
        select_scenes(scenes, shard=[3, 3])


def test_sync_controllers_reanchors_every_robot():
    from types import SimpleNamespace

    import numpy as np

    from tmg.evaluation.rollout import sync_controllers

    calls = []

    class Controller:
        def update_initial_joints(self, q):
            calls.append(("init", np.asarray(q).tolist()))

        def update(self, force=False):
            calls.append(("update", force))

        def reset_goal(self):
            calls.append(("goal",))

    qpos = np.arange(10.0)
    robot = SimpleNamespace(controller=Controller(), sim=SimpleNamespace(data=SimpleNamespace(qpos=qpos)), _ref_joint_pos_indexes=[2, 3, 4])
    env = SimpleNamespace(env=SimpleNamespace(robots=[robot]))
    sync_controllers(env)
    assert calls == [("init", [2.0, 3.0, 4.0]), ("update", True), ("goal",)]
    sync_controllers(SimpleNamespace(env=SimpleNamespace(robots=[])))     # no robots: nothing happens


def test_check_server_rejects_another_checkpoint():
    from tmg.evaluation.rollout import check_server

    check_server({"checkpoint": "/data/runs/x/checkpoints/0060000"}, "/data/runs/x/checkpoints/0060000/")
    with pytest.raises(RuntimeError):
        check_server({"checkpoint": "/data/runs/x/checkpoints/0010000"}, "/data/runs/x/checkpoints/0060000")


def test_eval_output_carries_split_and_horizon():
    from pathlib import Path

    from tmg.evaluation.rollout import eval_output

    ckpt = Path("/data/runs/r/checkpoints/0040000")
    assert eval_output(ckpt, "test", 600) == Path("/data/runs/r/eval/test_h600/0040000")
    assert eval_output(ckpt, "val") == Path("/data/runs/r/eval/val/0040000")


def test_adjusted_env_meta_keeps_controller_and_sets_scene_and_cameras():
    from tmg.evaluation.envs import adjusted_env_meta

    meta = {"env_name": "Coffee_D0", "env_version": "1.5.1", "type": 1,
            "env_kwargs": {"env_name": "Coffee_D0", "controller_configs": {"type": "IK_POSE", "control_delta": False}, "control_freq": 20,
                           "use_camera_obs": False, "has_offscreen_renderer": False, "robots": "Panda"}}
    out = adjusted_env_meta(meta, "Coffee_OURS", ["agentview", "robot0_eye_in_hand"], [84, 84])
    assert out["env_name"] == "Coffee_OURS" and "env_name" not in out["env_kwargs"]
    assert out["env_kwargs"]["controller_configs"] == meta["env_kwargs"]["controller_configs"]      # untouched
    assert out["env_kwargs"]["camera_names"] == ["agentview", "robot0_eye_in_hand"] and out["env_kwargs"]["camera_heights"] == 84
    assert out["env_kwargs"]["use_camera_obs"] is True and out["env_kwargs"]["has_offscreen_renderer"] is True
    low = adjusted_env_meta(meta, "Coffee_OURS", [], None)
    assert low["env_kwargs"]["use_camera_obs"] is False and "camera_names" not in low["env_kwargs"]
    assert meta["env_kwargs"]["use_camera_obs"] is False                                            # input not modified


def test_policy_input_accepts_both_image_layouts():
    import numpy as np

    from tmg.evaluation.rollout import policy_input

    observation = {"cameras": ["agentview"], "robot_state": ["robot0_eef_pos"]}
    hwc = (np.random.default_rng(0).random((84, 84, 3)) * 255).astype(np.uint8)
    raw = policy_input({"agentview_image": hwc, "robot0_eef_pos": np.zeros(3)}, observation)
    processed = policy_input({"agentview_image": hwc.transpose(2, 0, 1).astype(np.float32) / 255.0, "robot0_eef_pos": np.zeros(3)}, observation)
    assert raw["observation.images.agentview"].shape == (3, 84, 84)
    assert np.array_equal(raw["observation.images.agentview"], hwc.transpose(2, 0, 1))
    assert np.abs(processed["observation.images.agentview"].astype(int) - raw["observation.images.agentview"].astype(int)).max() <= 1


def test_crop_shape_auto_follows_the_image_side():
    pytest.importorskip("lerobot")
    from tmg.policy.lerobot_policies import resolve_crop

    assert resolve_crop({"crop_shape": "auto"}, {"image_shape": (3, 84, 84)})["crop_shape"] == [76, 76]
    assert resolve_crop({"crop_shape": "auto"}, {"image_shape": (3, 128, 128)})["crop_shape"] == [116, 116]
    assert resolve_crop({"crop_shape": "auto"}, {"image_shape": None})["crop_shape"] is None
    assert resolve_crop({"crop_shape": [70, 70]}, {"image_shape": (3, 84, 84)})["crop_shape"] == [70, 70]


def test_policy_specs_keep_the_old_names_types_and_pipeline_rule():
    """Read from the source text (the module imports lerobot): the table's names in the order of the old ``POLICIES``
    tuple (π0.5 appended), the ``config.json`` types the old ``build_config`` branches wrote, and the pipeline flag only on
    π0 and π0.5."""
    import ast
    import importlib.util
    from pathlib import Path

    tree = ast.parse(Path(importlib.util.find_spec("tmg.policy.lerobot_policies").origin).read_text())
    def target(node):
        return getattr(node, "target", None) or (node.targets[0] if isinstance(node, ast.Assign) else None)

    table = next(node.value for node in tree.body if isinstance(node, (ast.Assign, ast.AnnAssign))
                 and getattr(target(node), "id", None) == "POLICY_SPECS")
    names = [k.value for k in table.keys]
    assert names == ["bc_rnn", "diffusion_policy", "pi0", "pi05"]
    specs = {}
    for key, call in zip(names, table.values):
        args = [a.value for a in call.args]
        kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
        specs[key] = (args, kwargs)
    assert specs["bc_rnn"] == (["bc_rnn", "tmg_bc_rnn", "tmg.policy.bc_rnn:BCRNNConfig", "tmg.policy.bc_rnn:BCRNNPolicy"], {})
    assert specs["diffusion_policy"] == (["diffusion_policy", "diffusion", "lerobot.policies.diffusion.configuration_diffusion:DiffusionConfig",
                                          "lerobot.policies.diffusion.modeling_diffusion:DiffusionPolicy"],
                                         {"tuple_params": ("crop_shape", "down_dims"), "optimizer": "adamw", "per_sample_crop": True})
    assert specs["pi0"] == (["pi0", "pi0", "lerobot.policies.pi0.configuration_pi0:PI0Config", "lerobot.policies.pi0.modeling_pi0:PI0Policy"],
                            {"uses_pipeline": True})
    assert specs["pi05"] == (["pi05", "pi05", "lerobot.policies.pi05.configuration_pi05:PI05Config",
                              "lerobot.policies.pi05.modeling_pi05:PI05Policy"],
                             {"tuple_params": ("optimizer_betas",), "uses_pipeline": True})


def test_uses_pipeline_only_for_pi0_and_pi05():
    pytest.importorskip("lerobot")
    from tmg.policy.io import NormalizerIO, PipelineIO, io_class, uses_pipeline
    from tmg.policy.lerobot_policies import POLICIES, POLICY_SPECS, policy_spec

    assert POLICIES == ("bc_rnn", "diffusion_policy", "pi0", "pi05") == tuple(POLICY_SPECS)
    assert [uses_pipeline(n) for n in POLICIES] == [False, False, True, True] and uses_pipeline("unknown") is False
    assert io_class("pi0") is PipelineIO and io_class("bc_rnn") is NormalizerIO
    assert [policy_spec(n).config_type for n in POLICIES] == ["tmg_bc_rnn", "diffusion", "pi0", "pi05"]
    with pytest.raises(ValueError):
        policy_spec("unknown")


def test_warmup_then_cosine_is_the_openpi_schedule():
    """Linear warmup to the peak, then half a cosine over the REMAINING updates (optax.warmup_cosine_decay_schedule):
    no step at the end of the warmup, the midpoint of the decay halfway between peak and end."""
    from tmg.policy.schedules import SCHEDULES, WarmupThenCosine, warmup_then_cosine

    def rate(update):
        return warmup_then_cosine(update, warmup=3000, decay=30000, peak=5.0e-5, end=1.0e-6)

    assert rate(0) == pytest.approx(5.0e-5 / 3001)
    assert rate(2999) == pytest.approx(5.0e-5 / 3001 + (5.0e-5 - 5.0e-5 / 3001) * 2999 / 3000) and rate(2999) < 5.0e-5
    assert rate(3000) == pytest.approx(5.0e-5, rel=1e-12)
    assert rate(3001) == pytest.approx(5.0e-5, rel=1e-7) and rate(3001) < rate(3000)       # no step after the warmup
    assert rate(16500) == pytest.approx(2.55e-5, rel=1e-9)                                  # half of the 27,000 decay updates
    assert rate(30000) == pytest.approx(1.0e-6, rel=1e-9) and rate(40000) == pytest.approx(1.0e-6, rel=1e-9)
    assert all(rate(u) < rate(u + 1) for u in range(0, 3000, 100)) and all(rate(u) > rate(u + 1) for u in range(3000, 30000, 100))
    assert SCHEDULES == {"warmup_then_cosine": WarmupThenCosine}
    for bad in ({"num_warmup_steps": 30000, "num_decay_steps": 30000}, {"num_warmup_steps": -1, "num_decay_steps": 10}):
        with pytest.raises(ValueError, match="warmup"):
            WarmupThenCosine(peak_lr=1e-4, decay_lr=1e-6, **bad)
    with pytest.raises(ValueError, match="peak_lr"):
        WarmupThenCosine(num_warmup_steps=1, num_decay_steps=2, peak_lr=0.0, decay_lr=0.0)


def test_pi05_recipe_starts_from_the_base_weights_and_its_schedule_ends_with_the_budget(tmp_path, monkeypatch):
    """The π0.5 recipe of 2026-12-01 as the train command resolves it: pi05_base, 10 predicted actions with 5 executed,
    3,000 warmup updates to 5e-5 and then the cosine to 1e-6 at the last of the 30,000 updates, as the training loop
    builds it (``build_scheduler``) and steps it."""
    from tmg.config import compose, resolved

    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    train = resolved(compose("train", ["task=stack_three", "scene=ours", "generation=hub_baseline_highres",
                                       "observation=image_highres", "policy=pi05", "seed=202601"]))
    policy, params = train["policy"], train["policy"]["params"]
    budget = train["training"]["by_policy"]["pi05"]["image"]
    assert policy["pretrained_path"] == "lerobot/pi05_base" and policy["ema"] is False and policy["freeze"] == []
    assert policy["schedule"] == "warmup_then_cosine"
    assert (params["chunk_size"], params["n_action_steps"], params["empty_cameras"]) == (10, 5, 1)
    assert (params["optimizer_lr"], params["scheduler_decay_lr"]) == (5.0e-5, 1.0e-6)
    assert params["scheduler_decay_steps"] == budget["updates"] == 30000 and budget["batch_size"] == 16
    assert params["scheduler_warmup_steps"] * 10 == budget["updates"]
    assert params["gradient_checkpointing"] is False

    pytest.importorskip("lerobot")
    import torch
    from lerobot.policies.pi05.configuration_pi05 import PI05Config

    from tmg.policy.lerobot_policies import build_scheduler

    config = PI05Config(**{k: tuple(v) if k == "optimizer_betas" else v for k, v in params.items()})

    def rates(policy_cfg, updates=budget["updates"]):
        """The rate the loop logs after every update: optimizer.param_groups[0]["lr"] once the scheduler has stepped."""
        optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=config.optimizer_lr)
        scheduler = build_scheduler(policy_cfg, config, optimizer, updates)
        out = {0: optimizer.param_groups[0]["lr"]}
        for update in range(1, updates + 1):
            optimizer.step()
            scheduler.step()
            out[update] = optimizer.param_groups[0]["lr"]
        return out

    ours = rates(policy)
    assert ours[0] == pytest.approx(5.0e-5 / 3001) and ours[2999] == pytest.approx(4.99833e-5, rel=1e-5)
    assert ours[3000] == pytest.approx(5.0e-5, rel=1e-9) == max(ours.values())
    assert ours[3001] == pytest.approx(5.0e-5, rel=1e-7) and ours[3001] < ours[3000]
    assert ours[16500] == pytest.approx(2.55e-5, rel=1e-9) and ours[30000] == pytest.approx(1.0e-6, rel=1e-9)
    # a shorter training walks the same schedule and stops part-way (LeRobot's preset would rescale it)
    assert rates(policy, updates=300)[300] == pytest.approx(ours[300], rel=1e-12)
    # `schedule: preset` is LeRobot's scheduler, whose cosine counts from update 0: a step at the end of the warmup
    preset = rates({**policy, "schedule": "preset"})
    assert preset[2999] == pytest.approx(5.0e-5, rel=1e-3) and preset[3000] == pytest.approx(4.88e-5, rel=1e-3)
    with pytest.raises(ValueError, match="unknown schedule"):
        build_scheduler({**policy, "schedule": "linear"}, config, torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))]), 10)


def test_policy_setting_prefers_the_policy_block():
    """``training.by_policy.<policy>.<key>`` overrides ``training.<key>`` (π0.5: clip 1.0, final checkpoint, no
    validation); other policies keep the shared values."""
    pytest.importorskip("lerobot")
    from tmg.policy.trainer import policy_setting

    training = {"grad_clip_norm": 1000.0, "selection": "best_validation", "validation": {"command": "make validate"},
                "by_policy": {"pi05": {"image": {"batch_size": 16, "updates": 30000}, "grad_clip_norm": 1.0,
                                       "selection": "last", "validation": {"enabled": False, "command": None}},
                              "bc_rnn": {"image": {"batch_size": 16, "updates": 100000}}}}
    assert policy_setting(training, "pi05", "grad_clip_norm") == 1.0
    assert policy_setting(training, "pi05", "selection") == "last"
    assert policy_setting(training, "pi05", "validation")["command"] is None
    assert policy_setting(training, "bc_rnn", "grad_clip_norm") == 1000.0
    assert policy_setting(training, "bc_rnn", "selection") == "best_validation"
    assert policy_setting(training, "unknown", "missing", "x") == "x"


def test_freeze_parameters_freezes_by_prefix_and_rejects_unknown_prefixes():
    torch = pytest.importorskip("torch")
    pytest.importorskip("lerobot")
    from tmg.policy.lerobot_policies import freeze_parameters

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.action_in_proj = torch.nn.Linear(4, 3)     # 15 parameters
            self.model.expert = torch.nn.Linear(3, 3)             # 12 parameters

    net = Net()
    counts = freeze_parameters(net, ["model.action_in_proj."])
    assert counts == {"frozen": 15, "trainable": 12}
    assert not net.model.action_in_proj.weight.requires_grad and net.model.expert.weight.requires_grad
    with pytest.raises(ValueError):
        freeze_parameters(Net(), ["model.lm_head."])


def test_widen_pi05_copies_the_pretrained_32_values_and_leaves_short_vectors_alone():
    """DexMimicGen GR1 (state 36, action 36): the action projections grow to 36 with the pretrained 32 columns/rows
    copied; MimicGen-sized vectors (9, 7) change nothing."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("lerobot")
    from types import SimpleNamespace

    from tmg.policy.lerobot_policies import widen_pi05

    def fake():
        config = SimpleNamespace(max_state_dim=32, max_action_dim=32)
        model = torch.nn.Module()
        model.config = config
        model.action_in_proj, model.action_out_proj = torch.nn.Linear(32, 8), torch.nn.Linear(8, 32)
        return SimpleNamespace(config=config, model=model)

    small = fake()
    assert widen_pi05(small, 9, 7) is False and small.model.action_in_proj.in_features == 32
    dex = fake()
    w_in, w_out, b_out = (dex.model.action_in_proj.weight.clone(), dex.model.action_out_proj.weight.clone(),
                          dex.model.action_out_proj.bias.clone())
    assert widen_pi05(dex, 36, 36) is True
    assert dex.config.max_action_dim == 36 and dex.config.max_state_dim == 36
    assert dex.model.action_in_proj.in_features == 36 and dex.model.action_out_proj.out_features == 36
    assert torch.equal(dex.model.action_in_proj.weight[:, :32], w_in)
    assert torch.equal(dex.model.action_out_proj.weight[:32], w_out) and torch.equal(dex.model.action_out_proj.bias[:32], b_out)


@pytest.mark.parametrize("generator,task,generation,selection,method,cameras", [
    ("softmimicgen", "towel", "hub_twosize", "ours", "skillmix", ["agentview_image", "robot0_eye_in_hand_image"]),
    ("dexmimicgen", "microwave", "hub_twosize_baseline", "official", "none", ["robot_pov_cam_rgb"])])
def test_pi05_trains_on_the_published_isaaclab_datasets_with_the_mimicgen_recipe(
        tmp_path, monkeypatch, generator, task, generation, selection, method, cameras):
    """π0.5 on the 224x224 Soft/Dex datasets: the same recipe as MimicGen (pi05_base, 30,000 updates of batch 16, last
    checkpoint), the task's cameras at 224x224 and instruction, and the published file's dataset path (the GR1 state and
    action of 36 values are widened at build time, test_widen_pi05_copies_the_pretrained_32_values_...)."""
    from tmg.config import compose, resolved

    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    train = resolved(compose("train", [f"generator={generator}", f"task={task}", "scene=ours", f"selection={selection}",
                                       f"method={method}", f"generation={generation}", "observation=image_highres",
                                       "policy=pi05", "seed=202601"]))
    mimicgen = resolved(compose("train", ["task=stack_three", "scene=ours", "generation=hub_baseline_highres",
                                          "observation=image_highres", "policy=pi05", "seed=202601"]))
    assert train["policy"] == mimicgen["policy"] and train["training"] == mimicgen["training"]
    assert train["observation"]["cameras"] == cameras and train["observation"]["image_size"] == [224, 224]
    assert train["task"]["instruction"]
    assert train["dataset"]["path"].endswith(
        f"/datasets/{generator}/{task}/ours/{selection}/{method}/{generation}/image_highres/n1000_seed0.hdf5")


def test_pi05_round_trips_cpgen_absolute_pose_actions_through_its_normalization(tmp_path, monkeypatch):
    """CP-Gen's absolute pose actions under π0.5: the generator's action_rotation (rotation_6d) turns the 7 numbers into
    10 before the statistics (trainer), 10 fit in the 32 action values of pi05_base (widen_pi05 does nothing), π0.5's
    action normalization is the q01/q99 QUANTILES of those 10 (compute_stats), and LeRobot's normalizer followed by its
    unnormalizer and our decode gives back the environment's 7 numbers, axis-angle rotations near pi included."""
    pytest.importorskip("lerobot")
    import torch
    from lerobot.configs.types import FeatureType, NormalizationMode
    from lerobot.processor.normalize_processor import NormalizerProcessorStep, UnnormalizerProcessorStep
    from lerobot.utils.constants import ACTION

    from tmg.config import compose, resolved
    from tmg.policy import rotation
    from tmg.policy.lerobot_policies import build_config

    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    train = resolved(compose("train", ["generator=cpgen", "task=coffee", "scene=ours", "selection=ours", "method=skillmix",
                                       "generation=hub_rerender", "observation=image_highres", "policy=pi05"]))
    assert train["generator"]["action_rotation"] == rotation.ROTATION_6D
    rng = np.random.default_rng(0)
    axis = rng.normal(size=(500, 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    raw = np.concatenate([rng.uniform([-0.2, -0.3, 0.83], [0.2, 0.3, 1.17], (500, 3)),
                          axis * rng.uniform(2.4, np.pi, (500, 1)), rng.choice([-1.0, 1.0], (500, 1))], axis=1)
    encoded = rotation.encode(raw)
    assert encoded.shape[1] == 10
    features = {"cameras": list(train["observation"]["cameras"]), "image_shape": (3, 224, 224), "state_dim": 9,
                "env_state_dim": 0, "action_dim": 10}
    config = build_config(train["policy"], features, "cpu")
    assert config.normalization_mapping["ACTION"] == NormalizationMode.QUANTILES and config.max_action_dim >= 10
    q01, q99 = np.percentile(encoded, [1.0, 99.0], axis=0)                       # as tmg.data.loader.compute_stats
    stats = {ACTION: {"q01": torch.as_tensor(q01, dtype=torch.float32), "q99": torch.as_tensor(q99, dtype=torch.float32)}}
    action_features = {k: v for k, v in config.output_features.items() if v.type == FeatureType.ACTION}
    norm = NormalizerProcessorStep(features=action_features, norm_map=config.normalization_mapping, stats=stats)
    unnorm = UnnormalizerProcessorStep(features=action_features, norm_map=config.normalization_mapping, stats=stats)
    scaled = norm._normalize_action(torch.as_tensor(encoded), inverse=False)
    assert float(scaled.abs().quantile(0.98)) <= 1.0 + 1e-5                       # q01..q99 to [-1, 1]
    back = unnorm._normalize_action(scaled, inverse=True).numpy()
    decoded = rotation.decode(back)
    assert decoded.shape == raw.shape
    np.testing.assert_allclose(decoded[:, :3], raw[:, :3], atol=1e-5)
    np.testing.assert_allclose(decoded[:, 6], raw[:, 6], atol=1e-5)
    from scipy.spatial.transform import Rotation
    err = (Rotation.from_rotvec(decoded[:, 3:6]).inv() * Rotation.from_rotvec(raw[:, 3:6])).magnitude()
    assert err.max() < 1e-4
