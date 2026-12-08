"""Dataset curation: the keep rules, the dataset step with a curator, DemInf, Demo-SCORE, the rollout records and the
paths of curated datasets and runs."""
from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

from tests.unit.test_data import make_pool
from tmg.config import compose, resolved
from tmg.core.layout import Condition, dataset_path, run_dir
from tmg.core.rollouts import (
    check_rollouts,
    episode_file,
    missing_rollouts,
    read_rollouts,
    state_row,
    task_state_keys,
    write_rollout,
)
from tmg.data import curation as curation_pkg
from tmg.data.curation import (
    CURATORS,
    CurationError,
    DemoTable,
    Scores,
    build_curator,
    check_same_settings,
    keep,
    settings,
)
from tmg.data.dataset import (
    MIMICGEN_LAYOUT,
    DatasetError,
    base_dataset_path,
    build_dataset,
    candidates,
    check_reuse,
    choose,
    demo_table,
    select,
)

TASK = {"name": "square", "robot_state": ["robot0_eef_pos", "robot0_gripper_qpos"], "object_state": ["object"]}

BASE = ["task=square", "scene=ours", "generation=pool_robosuite_image"]      # command-line choices of the composed configs


# keep rules -----------------------------------------------------------------------------------------------------------
def test_keep_top_takes_the_highest_scores_and_the_earlier_candidate_on_ties():
    scores = Scores(values=np.array([0.1, 0.9, 0.5, 0.9, 0.2]))
    kept, info = keep(scores, 2, 0, "top")
    assert kept.tolist() == [1, 3] and info == {"filled": False}              # no threshold: nothing to count against
    assert keep(scores, 3, 0, "top")[0].tolist() == [1, 2, 3]
    assert keep(Scores(values=np.array([1.0, 1.0, 1.0])), 2, 0, "top")[0].tolist() == [0, 1]
    kept, info = keep(Scores(values=scores.values, threshold=0.6), 3, 0, "top")
    assert kept.tolist() == [1, 2, 3] and info == {"filled": False, "above_threshold": 2, "below_threshold_kept": 1}


def test_keep_threshold_draws_among_the_candidates_above_the_curators_threshold():
    scores = Scores(values=np.array([0.1, 0.9, 0.5, 0.8, 0.2, 0.7]), threshold=0.4)
    kept, info = keep(scores, 3, 7, "threshold")
    assert set(kept.tolist()) <= {1, 2, 3, 5} and len(kept) == 3 and kept.tolist() == sorted(kept.tolist())
    assert info == {"filled": False, "above_threshold": 4, "below_threshold_kept": 0}
    assert kept.tolist() == keep(scores, 3, 7, "threshold")[0].tolist()         # the dataset seed fixes the draw
    with pytest.raises(CurationError, match="needs a curator that gives a threshold"):
        keep(Scores(values=scores.values), 3, 7, "threshold")


def test_keep_threshold_fills_a_dataset_the_threshold_leaves_short_by_score():
    scores = Scores(values=np.array([0.1, 0.9, 0.5, 0.8, 0.2, 0.7]), threshold=0.4)
    kept, info = keep(scores, 5, 7, "threshold")                               # 4 above the threshold, 5 needed
    assert kept.tolist() == [1, 2, 3, 4, 5]                                    # all four above, plus the best below (0.2)
    assert info == {"filled": True, "above_threshold": 4, "below_threshold_kept": 1}


def test_keep_refuses_bad_rules_scores_and_sizes():
    with pytest.raises(CurationError, match="keep.rule must be one of"):
        keep(Scores(values=np.ones(3)), 2, 0, "best")
    with pytest.raises(CurationError, match="1 of 3 candidates have no finite score"):
        keep(Scores(values=np.array([1.0, np.nan, 2.0])), 2, 0, "top")
    with pytest.raises(CurationError, match="3 candidates, dataset needs 4"):
        keep(Scores(values=np.ones(3)), 4, 0, "top")


def test_build_curator_is_off_without_enabled_and_names_unknown_types():
    assert build_curator(None, seed=0) is None and build_curator({"name": "none", "enabled": False}, seed=0) is None
    assert sorted(CURATORS) == ["deminf", "demo_score"]
    with pytest.raises(CurationError, match="curation.type 'cupid' unknown"):
        build_curator({"enabled": True, "type": "cupid", "candidates": 5}, seed=0)
    with pytest.raises(CurationError, match="needs curation.candidates"):
        build_curator({"name": "deminf", "enabled": True, "type": "deminf", "candidates": None}, seed=0)


def test_curation_settings_ignore_how_a_curator_runs_and_name_what_changed():
    block = {"name": "deminf", "enabled": True, "candidates": 1400, "keep": {"rule": "top"}, "device": "cpu", "threads": 8}
    assert settings(block) == {"name": "deminf", "enabled": True, "candidates": 1400, "keep": {"rule": "top"}}
    check_same_settings(block, {**block, "device": "cuda", "threads": 2}, "dataset x")
    with pytest.raises(CurationError, match="dataset x was made with other curation settings \\(keep: .*threshold.*not reused"):
        check_same_settings(block, {**block, "keep": {"rule": "threshold"}}, "dataset x")
    with pytest.raises(CurationError, match="name: 'none' -> 'deminf'"):
        check_same_settings(None, block, "dataset x")


def test_every_form_of_no_curation_is_the_same_setting(tmp_path):
    """A dataset or run made before curation existed (no sidecar, or a sidecar without the block) and one fetched from
    the Hub must be reusable under the committed ``curation/none.yaml``."""
    from tmg.config import dump_yaml
    from tmg.core.layout import RESOLVED_CONFIG, sidecar
    from tmg.policy.trainer import dataset_curation

    none = resolved(compose("dataset", BASE))["curation"]                     # the committed none.yaml
    assert none == {"name": "none", "enabled": False, "tag": ""}
    assert settings(None) == settings({}) == settings({"name": "none"}) == settings(none) == {"name": "none"}
    check_same_settings(None, none, "dataset x")
    check_same_settings({"name": "none"}, none, "run x")                      # what an earlier run folder recorded
    output = tmp_path / "n3_seed0.hdf5"
    output.write_bytes(b"")
    check_reuse(output, {"curation": none})                                   # no sidecar at all
    dump_yaml({"size": 3}, sidecar(output, RESOLVED_CONFIG))                  # a sidecar written before curation existed
    check_reuse(output, {"curation": none})
    assert dataset_curation(output) == {"name": "none"}
    dump_yaml({"curation": none}, sidecar(output, RESOLVED_CONFIG))
    check_reuse(output, {"curation": none})
    assert dataset_curation(output) == {"name": "none"}


# the dataset step -------------------------------------------------------------------------------------------------------
class LongestFirst:
    """A curator for the tests: the score is the demonstration's step count."""

    @classmethod
    def from_config(cls, cfg, *, seed, context=None):
        self = cls()
        self.context = dict(context or {})
        return self

    def describe(self):
        return {"type": "longest"}

    def scores(self, table):
        assert table.state_keys == ["robot0_eef_pos", "robot0_gripper_qpos", "object"]
        assert all(s.shape[1] == 3 + 2 + 14 and a.shape == (len(s), 7) for s, a in zip(table.states, table.actions))
        assert self.context == {"base_dataset": "/data/n6_seed5.hdf5"}
        return Scores(values=np.array([len(s) for s in table.states], dtype=float), about={"note": "steps"})


def test_choose_without_curation_is_the_uniform_draw(tmp_path):
    cands = candidates(make_pool(tmp_path, chunks=3, attempts=6))
    plain = {"size": 4, "seed": 5, "task": TASK, "curation": {"name": "none", "enabled": False, "tag": ""}}
    chosen, record = choose(cands, plain, MIMICGEN_LAYOUT)
    assert chosen == select(cands, 4, 5) and record is None
    assert choose(cands, {"size": 4, "seed": 5, "task": TASK}, MIMICGEN_LAYOUT)[0] == chosen      # no curation block at all


def test_choose_scores_a_uniform_candidate_set_and_keeps_by_score(tmp_path, monkeypatch):
    monkeypatch.setitem(curation_pkg.base.CURATORS, "longest", f"{__name__}:LongestFirst")
    cands = candidates(make_pool(tmp_path, chunks=3, attempts=6))                # 9 successes
    curation = {"name": "longest", "enabled": True, "type": "longest", "candidates": 6, "keep": {"rule": "top"},
                "state_groups": ["robot_state", "object_state"]}
    plain = {"size": 3, "seed": 5, "task": TASK, "curation": curation, "output": "/data/n3_seed5_longest_c6.hdf5"}
    assert base_dataset_path(plain) == "/data/n6_seed5.hdf5"
    assert base_dataset_path({**plain, "curation": {**curation, "base_dataset": "/other/base.hdf5"}}) == "/other/base.hdf5"
    chosen, record = choose(cands, plain, MIMICGEN_LAYOUT)
    considered = select(cands, 6, 5)                                            # the uniform dataset of size 6, same seed
    longest = sorted(considered, key=lambda c: -c["n_steps"])[:3]
    assert sorted(c["n_steps"] for c in chosen) == sorted(c["n_steps"] for c in longest)
    assert all(c in considered for c in chosen)
    assert record["candidates"] == 6 and record["keep"] == "top" and record["note"] == "steps" and record["type"] == "longest"
    assert record["filled"] is False and "above_threshold" not in record
    assert [(s["chunk"], s["attempt"], s["score"]) for s in record["scores"]] == [(c["chunk"], c["attempt"], float(c["n_steps"])) for c in considered]
    with pytest.raises(DatasetError, match="needs curation.candidates"):
        choose(cands, {**plain, "curation": {**curation, "candidates": None}}, MIMICGEN_LAYOUT)
    with pytest.raises(DatasetError, match="candidates=6 must be larger than the dataset size 6"):
        choose(cands, {**plain, "size": 6}, MIMICGEN_LAYOUT)
    with pytest.raises(DatasetError, match="at most the 9 successes of the pool"):
        choose(cands, {**plain, "curation": {**curation, "candidates": 10}}, MIMICGEN_LAYOUT)


class HalfAbove:
    """A curator for the tests: the score is the step count, the threshold leaves two candidates above it."""

    @classmethod
    def from_config(cls, cfg, *, seed, context=None):
        return cls()

    def describe(self):
        return {"type": "half"}

    def scores(self, table):
        values = np.array([len(s) for s in table.states], dtype=float)
        return Scores(values=values, threshold=float(np.sort(values)[-3]))


def test_choose_warns_when_the_dataset_is_filled_from_below_the_threshold(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(curation_pkg.base.CURATORS, "half", f"{__name__}:HalfAbove")
    cands = candidates(make_pool(tmp_path, chunks=3, attempts=6))
    curation = {"name": "half", "enabled": True, "type": "half", "candidates": 6, "keep": {"rule": "threshold"},
                "state_groups": ["robot_state", "object_state"]}
    chosen, record = choose(cands, {"size": 4, "seed": 5, "task": TASK, "curation": curation, "output": "/data/x.hdf5"}, MIMICGEN_LAYOUT)
    assert len(chosen) == 4 and record["filled"] is True and record["below_threshold_kept"] == 4 - record["above_threshold"] > 0
    assert "WARNING curation 'half'" in capsys.readouterr().out


def test_an_existing_dataset_made_with_other_curation_settings_is_not_reused(tmp_path):
    from tmg.config import dump_yaml
    from tmg.core.layout import RESOLVED_CONFIG, sidecar

    output = tmp_path / "n3_seed0_deminf_c6.hdf5"
    output.write_bytes(b"")
    block = {"name": "deminf", "enabled": True, "candidates": 6, "keep": {"rule": "top"}, "threads": 8}
    check_reuse(output, {"curation": None})                                   # no sidecar: an uncurated file
    dump_yaml({"curation": block}, sidecar(output, RESOLVED_CONFIG))
    check_reuse(output, {"curation": {**block, "threads": 2}})
    with pytest.raises(DatasetError, match="was made with other curation settings \\(candidates: 6 -> 8\\)"):
        check_reuse(output, {"curation": {**block, "candidates": 8}})
    with pytest.raises(DatasetError, match="was made with other curation settings"):
        build_dataset(OmegaConf.create({"pool": str(tmp_path), "output": str(output), "overwrite": False,
                                        "curation": {**block, "candidates": 8}}))


def test_a_published_dataset_cannot_be_curated(tmp_path):
    plain = {"pool": str(tmp_path), "output": str(tmp_path / "n3_seed0_deminf_c6.hdf5"), "seed": 0,
             "generation": {"name": "hub_files", "hub": {"repo_id": "x/y", "filename": "f.hdf5"}},
             "curation": {"name": "deminf", "enabled": True, "type": "deminf", "candidates": 6}}
    with pytest.raises(DatasetError, match="downloads a published dataset file; a curation \\('deminf'\\) needs a pool"):
        build_dataset(OmegaConf.create(plain))


def test_demo_table_names_a_state_key_the_pool_lacks(tmp_path):
    cands = candidates(make_pool(tmp_path))
    table = demo_table(cands, MIMICGEN_LAYOUT, ["robot0_eef_pos"])
    assert len(table) == len(cands) and table.states[0].shape == (cands[0]["n_steps"], 3)
    with pytest.raises(DatasetError, match="curation state keys \\['robot0_joint_pos'\\] not in the pool"):
        demo_table(cands, MIMICGEN_LAYOUT, ["robot0_eef_pos", "robot0_joint_pos"])


# rollout records --------------------------------------------------------------------------------------------------------
def test_state_keys_and_rows_follow_the_tasks_groups():
    assert task_state_keys(TASK, ["robot_state", "object_state"]) == ["robot0_eef_pos", "robot0_gripper_qpos", "object"]
    with pytest.raises(KeyError, match="has no 'joint_state' keys"):
        task_state_keys(TASK, ["joint_state"])
    with pytest.raises(KeyError, match="hold no observation key"):
        task_state_keys(TASK, [])
    obs = {"robot0_eef_pos": np.arange(3.0), "robot0_gripper_qpos": np.array([[7.0, 8.0]]), "object": np.zeros(2)}
    assert state_row(obs, ["robot0_gripper_qpos", "robot0_eef_pos"]).tolist() == [7.0, 8.0, 0.0, 1.0, 2.0]
    with pytest.raises(KeyError, match="observation has no key \\['object_pose'\\]"):
        state_row(obs, ["object_pose"])


def test_rollouts_round_trip_and_an_unrecorded_folder_says_how_to_record(tmp_path):
    keys = ["robot0_eef_pos", "object"]
    write_rollout(tmp_path, reset_index=4, states=[np.ones(5), 2 * np.ones(5)], success=True, keys=keys, checkpoint="ckpt")
    write_rollout(tmp_path, reset_index=1, states=[np.zeros(5)], success=False, keys=keys, checkpoint="ckpt")
    write_rollout(tmp_path, reset_index=9, states=[], success=False, keys=keys, checkpoint="ckpt")     # no step: skipped
    assert episode_file(tmp_path, 4).name == "episode_000004.npz" and not list((tmp_path / "rollouts").glob("*.part"))
    back = read_rollouts(tmp_path)
    assert [(r.reset_index, r.success, r.states.shape, r.keys) for r in back] == [(1, False, (1, 5), keys), (4, True, (2, 5), keys)]
    with pytest.raises(FileNotFoundError, match="rollouts.record=true"):
        read_rollouts(tmp_path / "other")
    assert missing_rollouts(tmp_path, [1, 4, 9]) == [] and missing_rollouts(tmp_path, [1, 2, 3, 4]) == [2, 3]


def test_a_curator_may_not_read_test_scenes_or_rollouts_of_a_policy_trained_on_other_data(tmp_path):
    def record(name, split, dataset="/data/n6_seed0.hdf5"):
        write_rollout(tmp_path / name, reset_index=0, states=[np.ones(3)], success=True, keys=["s"], checkpoint="c",
                      split=split, resets="/resets/r.hdf5", dataset=dataset)
        return read_rollouts(tmp_path / name)

    val = record("val", "val")
    assert val[0].meta == {"split": "val", "resets": "/resets/r.hdf5", "dataset": "/data/n6_seed0.hdf5", "checkpoint": "c"}
    check_rollouts(tmp_path / "val", val, dataset="/data/n6_seed0.hdf5")
    check_rollouts(tmp_path / "val", val)
    with pytest.raises(ValueError, match="rollouts of the test split \\(1 of 1 episodes\\)"):
        check_rollouts(tmp_path / "test", record("test", "test"))
    with pytest.raises(ValueError, match="carry no split"):
        check_rollouts(tmp_path / "old", record("old", ""))
    with pytest.raises(ValueError, match="was trained on \\['/data/n6_seed0.hdf5'\\], the candidate set is /data/n9_seed0.hdf5"):
        check_rollouts(tmp_path / "val", val, dataset="/data/n9_seed0.hdf5")


def test_eval_names_the_training_dataset_and_refuses_a_log_without_its_rollouts(tmp_path):
    from tmg.config import dump_yaml
    from tmg.evaluation.rollout import check_rollout_files, training_dataset

    run = tmp_path / "run"
    (run / "checkpoints" / "0001000").mkdir(parents=True)
    assert training_dataset(run / "checkpoints" / "0001000") == ""              # no run config
    dump_yaml({"dataset": {"path": "/data/n6_seed0.hdf5"}}, run / "resolved_config.yaml")
    assert training_dataset(run / "checkpoints" / "0001000") == "/data/n6_seed0.hdf5"
    out = tmp_path / "eval"
    write_rollout(out, reset_index=0, states=[np.ones(3)], success=True, keys=["s"], checkpoint="c", split="val")
    check_rollout_files(out, {0: {}})
    with pytest.raises(RuntimeError, match="2 of 3 finished episodes have no recorded rollout \\(scenes \\[1, 2\\]\\)"):
        check_rollout_files(out, {0: {}, 1: {}, 2: {}})


def test_run_episode_logs_the_state_the_policy_acted_on():
    from tmg.evaluation.rollout import run_episode

    class Env:
        def __init__(self):
            self.t = 0

        def reset_to(self, state):
            return self.get_observation()

        def get_observation(self):
            return {"robot0_eef_pos": np.full(3, float(self.t)), "robot0_gripper_qpos": np.zeros(2), "object": np.full(2, 10.0 + self.t)}

        def step(self, action):
            self.t += 1
            return self.get_observation(), 0.0, False, {}

        def is_success(self):
            return {"task": self.t == 3}

    class Policy:
        def reset(self, seed, instruction):
            pass

        def act(self, obs):
            return np.zeros(7)

    observation = {"cameras": [], "robot_state": ["robot0_eef_pos", "robot0_gripper_qpos"], "object_state": ["object"]}
    log = []
    result = run_episode(Env(), Policy(), {"states": None, "model": None}, {"name": "t"}, observation, horizon=10, seed=0,
                         state_log=log, state_keys=["robot0_eef_pos", "object"])
    assert result == {"success": True, "steps": 3, "error": None}
    assert np.array(log).tolist() == [[0, 0, 0, 10, 10], [1, 1, 1, 11, 11], [2, 2, 2, 12, 12]]
    assert run_episode(Env(), Policy(), {"states": None, "model": None}, {"name": "t"}, observation, horizon=10, seed=0)["steps"] == 3


# curators (torch) -------------------------------------------------------------------------------------------------------
def _table(states, actions):
    return DemoTable(states=states, actions=actions, state_keys=["s"])


def test_ksg_scores_are_higher_when_the_action_follows_the_state():
    torch = pytest.importorskip("torch")
    from tmg.data.curation.deminf import ksg_scores

    g = torch.Generator().manual_seed(0)
    s = torch.randn(512, 2, generator=g)
    dependent = ksg_scores(s, s @ torch.tensor([[1.0, 0.5], [-0.5, 1.0]]), [5, 6, 7])
    independent = ksg_scores(s, torch.randn(512, 2, generator=g), [5, 6, 7])
    assert dependent.shape == (512,) and float(dependent.mean()) > float(independent.mean()) + 1.0


def test_deminf_ranks_demonstrations_whose_actions_follow_their_states_first():
    pytest.importorskip("torch")
    from tmg.data.curation.deminf import DemInf, normalize

    rng = np.random.default_rng(0)
    states, actions = [], []
    for i in range(12):
        s = rng.normal(size=(60, 3)).astype(np.float32)
        a = (s[:, :2] if i < 6 else rng.normal(size=(60, 2))).astype(np.float32)   # first six: action = part of the state
        states.append(s)
        actions.append(a)
    cfg = {"vae": {"hidden": [32, 32], "state_z_dim": 3, "action_z_dim": 2, "beta": 0.01, "lr": 1e-3, "steps": 600, "batch_size": 128},
           "ksg": {"ks": [3, 4, 5], "batch_size": 256, "passes": 4, "discard_fraction": 0.0, "drop_remainder": True,
                   "clip_percentiles": [1, 99]}, "device": "cpu", "threads": 2}
    curator = DemInf.from_config(cfg, seed=3)
    scores = curator.scores(_table(states, actions))
    assert scores.threshold is None and scores.about["steps"] == 720 and scores.about["state_dim"] == 3
    assert sorted(np.argsort(-scores.values)[:6].tolist()) == [0, 1, 2, 3, 4, 5]
    assert np.allclose(DemInf.from_config(cfg, seed=3).scores(_table(states, actions)).values, scores.values)   # seeded
    assert np.allclose(normalize(np.array([[1.0, 5.0], [3.0, 5.0]])), [[-1.0, 0.0], [1.0, 0.0]])
    with pytest.raises(CurationError, match="must exceed the largest k"):
        DemInf.from_config({**cfg, "ksg": {**cfg["ksg"], "batch_size": 6}}, seed=0)


def _record_rollouts(folder, rng, n=40, shift=2.0, split="val", dataset="/data/base.hdf5"):
    """Rollouts whose successes sit at ``+shift`` in the first state coordinate and failures at ``-shift``."""
    for i in range(n):
        success = i % 2 == 0
        states = rng.normal(size=(20, 3)).astype(np.float32) + np.array([shift if success else -shift, 0.0, 0.0], np.float32)
        write_rollout(folder, reset_index=i, states=list(states), success=success, keys=["s"], checkpoint="c", split=split,
                      dataset=dataset, resets="/resets/other_seed.hdf5")


CLASSIFIER = {"hidden_sizes": [8, 8], "dropout": 0.0, "lr": 1e-2, "weight_decay": 0.1, "batch_size": 128, "epochs": 40,
              "weight_ratio": 4}


def test_deminf_normalizes_every_column_by_its_mode_as_the_official_structure():
    from tmg.data.curation.deminf import column_modes, normalize

    deminf = resolved(compose("dataset", [*BASE, "curation=deminf", "curation.candidates=1500"]))["curation"]
    # the committed file: gripper opening of the state as it is, gripper command of the action by its bounds
    keys, widths = ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object"], [3, 4, 2, 14]
    state = column_modes(deminf["normalization"]["state"], 23, keys, widths)
    assert state == ["gaussian"] * 7 + ["none"] * 2 + ["gaussian"] * 14
    assert column_modes(deminf["normalization"]["action"], 7) == ["gaussian"] * 6 + ["bounds"]
    assert column_modes(None, 2) == ["gaussian", "gaussian"]
    x = np.array([[1.0, 5.0, 0.02, -1.0], [3.0, 5.0, 0.04, 1.0], [5.0, 5.0, 0.03, 1.0]])
    out = normalize(x, ["gaussian", "gaussian", "none", "bounds"])
    assert np.allclose(out[:, 0], (x[:, 0] - 3.0) / x[:, 0].std()) and np.allclose(out[:, 1], 0.0)   # constant column: zero
    assert np.allclose(out[:, 2], x[:, 2]) and np.allclose(out[:, 3], [-1.0, 1.0, 1.0])
    assert np.allclose(normalize(np.array([[2.0], [2.0]]), ["bounds"]), -1.0)   # official: 2 * divide_no_nan(0, 0) - 1
    with pytest.raises(CurationError, match="names the keys \\['gripper'\\]"):
        column_modes({"keys": {"gripper": "none"}}, 23, keys, widths)
    with pytest.raises(CurationError, match="needs the table's key widths"):
        column_modes({"keys": {"object": "none"}}, 23)
    with pytest.raises(CurationError, match="column 7 is outside the 7 columns"):
        column_modes({"columns": [{"index": 7, "mode": "bounds"}]}, 7)
    with pytest.raises(CurationError, match="modes \\['minmax'\\] unknown"):
        column_modes({"default": "minmax"}, 3)


def test_demo_score_trains_one_classifier_per_checkpoint_and_keeps_the_one_the_last_checkpoint_prefers(tmp_path):
    pytest.importorskip("torch")
    from tmg.data.curation.demo_score import DemoScore

    rng = np.random.default_rng(1)
    _record_rollouts(tmp_path / "ckpt_a", rng, shift=0.0)                     # outcome unrelated to the state: a useless classifier
    _record_rollouts(tmp_path / "ckpt_b", rng)
    for i in range(6):                                                        # a checkpoint that never failed: no classifier
        write_rollout(tmp_path / "ckpt_c", reset_index=i, states=[np.zeros(3)] * 4, success=True, keys=["s"], checkpoint="c",
                      split="val", dataset="/data/base.hdf5")
    _record_rollouts(tmp_path / "last", rng)
    cfg = {"rollouts": {"train": [str(tmp_path / n) for n in ("ckpt_a", "ckpt_b", "ckpt_c")], "cross_val": [str(tmp_path / "last")]},
           "device": "cpu", "threads": 2, "classifier": CLASSIFIER}
    demos = [rng.normal(size=(15, 3)).astype(np.float32) + np.array([2.0 if i < 5 else -2.0, 0.0, 0.0], np.float32) for i in range(10)]
    table = _table(demos, [np.zeros((15, 2), np.float32)] * 10)
    scores = DemoScore.from_config(cfg, seed=0, context={"base_dataset": "/data/base.hdf5"}).scores(table)
    about = scores.about
    assert about["chosen"] == 1 and about["chosen_folder"] == str(tmp_path / "ckpt_b")
    a, b, c = about["classifiers"]
    assert (a["successes"], a["episodes"]) == (20, 40) and b["cross_val_loss"] < a["cross_val_loss"] and 0 <= b["epoch"] < 40
    assert c == {"folder": str(tmp_path / "ckpt_c"), "successes": 6, "episodes": 6, "skipped": "its rollouts hold one outcome only"}
    assert about["cross_val"] == {"successes": 20, "episodes": 40} and about["scene_files"] == ["/resets/other_seed.hdf5"]
    assert scores.threshold == pytest.approx(b["threshold"], abs=1e-6) and 0.0 < scores.threshold < 1.0
    assert np.flatnonzero(scores.values > scores.threshold).tolist() == [0, 1, 2, 3, 4]
    kept, info = keep(scores, 4, 0, "threshold")
    assert set(kept.tolist()) <= {0, 1, 2, 3, 4} and info["filled"] is False


def test_demo_score_refuses_rollouts_it_cannot_learn_from(tmp_path):
    pytest.importorskip("torch")
    from tmg.data.curation.demo_score import DemoScore

    classifier = {**CLASSIFIER, "hidden_sizes": [8], "batch_size": 64, "epochs": 2}
    table = _table([np.zeros((5, 3), np.float32)] * 3, [np.zeros((5, 2), np.float32)] * 3)
    rng = np.random.default_rng(2)

    def curator(train, cross_val, base="/data/base.hdf5", **changes):
        return DemoScore.from_config({"rollouts": {"train": train, "cross_val": cross_val}, "device": "cpu",
                                      "classifier": {**classifier, **changes}}, seed=0, context={"base_dataset": base})

    with pytest.raises(CurationError, match="must each list at least one folder"):
        curator([], []).scores(table)
    for i in range(4):
        write_rollout(tmp_path / "all_fail", reset_index=i, states=[np.zeros(3)] * 4, success=False, keys=["s"], checkpoint="c",
                      split="val", dataset="/data/base.hdf5")
    _record_rollouts(tmp_path / "ok", rng, n=8)
    _record_rollouts(tmp_path / "test", rng, n=8, split="test")
    _record_rollouts(tmp_path / "other", rng, n=8, dataset="/data/elsewhere.hdf5")
    ok, fail = [str(tmp_path / "ok")], [str(tmp_path / "all_fail")]
    with pytest.raises(CurationError, match="no classifier could be trained: every folder .* holds one outcome only"):
        curator(fail, ok).scores(table)
    with pytest.raises(CurationError, match="rollouts of the test split"):
        curator(ok, [str(tmp_path / "test")]).scores(table)
    with pytest.raises(CurationError, match="rollouts of the test split"):
        curator([str(tmp_path / "test")], ok).scores(table)
    with pytest.raises(CurationError, match="was trained on \\['/data/elsewhere.hdf5'\\], the candidate set is /data/base.hdf5"):
        curator([str(tmp_path / "other")], ok).scores(table)
    other = DemoTable(states=table.states, actions=table.actions, state_keys=["robot0_eef_pos"])
    with pytest.raises(CurationError, match="recorded with the state keys \\['s'\\]"):
        curator(ok, ok).scores(other)
    with pytest.raises(CurationError, match="weight_ratio must be above 1"):
        curator(ok, ok, weight_ratio=1)


# configs and paths ------------------------------------------------------------------------------------------------------
def test_no_curation_keeps_the_dataset_and_run_paths():
    data = resolved(compose("dataset", BASE))
    run = resolved(compose("train", [*BASE, "policy=diffusion_policy", "seed=202601"]))
    assert data["curation"] == {"name": "none", "enabled": False, "tag": ""}
    assert data["output"].endswith("/pool_robosuite_image/image/n1000_seed0.hdf5")
    assert run["dataset"]["path"] == data["output"] and run["output"].endswith("/image/diffusion_policy/seed202601")


@pytest.mark.parametrize("name", ["deminf", "demo_score"])
def test_a_curated_dataset_and_its_runs_get_their_own_paths(name):
    extra = [f"curation={name}", "curation.candidates=1500"]
    data = resolved(compose("dataset", [*BASE, *extra]))
    run = resolved(compose("train", [*BASE, *extra, "policy=bc_rnn", "seed=202601"]))
    picked = resolved(compose("select_checkpoint", [*BASE, *extra, "policy=bc_rnn", "seed=202601"]))
    tag = f"_{name}_c1500"
    assert data["curation"]["tag"] == tag and data["curation"]["type"] == name
    assert data["output"].endswith(f"/image/n1000_seed0{tag}.hdf5")
    assert run["dataset"]["path"] == picked["dataset"]["path"] == data["output"]
    assert run["output"] == picked["output"] and run["output"].endswith(f"/image/bc_rnn{tag}/seed202601")
    condition = Condition.from_plain(data)
    root = Path(data["paths"]["root"])
    assert Path(data["output"]) == dataset_path(root / "datasets", condition, "image", 1000, 0, tag)
    assert Path(run["output"]) == run_dir(root / "runs", condition, "image", "bc_rnn", 202601, tag)
    assert build_curator(data["curation"], seed=0).describe()["type"] == name


def test_a_curation_needs_its_candidate_count():
    with pytest.raises(Exception, match="candidates"):
        resolved(compose("dataset", [*BASE, "curation=deminf"]))


def test_eval_records_rollouts_only_on_request():
    cfg = resolved(compose("eval", ["task=square", "checkpoint=/x/checkpoints/0001000"]))
    assert cfg["rollouts"] == {"record": False, "state_groups": ["robot_state", "object_state"], "sim_states": False}
    assert resolved(compose("eval", ["task=square", "checkpoint=/x", "rollouts.record=true"]))["rollouts"]["record"] is True
