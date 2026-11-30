"""Dataset curation: the keep rules, the dataset step with a curator, DemInf, Demo-SCORE, the rollout records and the
paths of curated datasets and runs."""
from pathlib import Path

import numpy as np
import pytest

from tests.unit.test_data import make_pool
from tmg.config import compose, resolved
from tmg.core.layout import Condition, dataset_path, run_dir
from tmg.core.rollouts import episode_file, read_rollouts, state_row, task_state_keys, write_rollout
from tmg.data import curation as curation_pkg
from tmg.data.curation import CURATORS, CurationError, DemoTable, Scores, build_curator, keep
from tmg.data.dataset import MIMICGEN_LAYOUT, DatasetError, candidates, choose, demo_table, select

TASK = {"name": "square", "robot_state": ["robot0_eef_pos", "robot0_gripper_qpos"], "object_state": ["object"]}


# keep rules -----------------------------------------------------------------------------------------------------------
def test_keep_top_takes_the_highest_scores_and_the_earlier_candidate_on_ties():
    scores = Scores(values=np.array([0.1, 0.9, 0.5, 0.9, 0.2]))
    assert keep(scores, 2, 0, "top").tolist() == [1, 3]
    assert keep(scores, 3, 0, "top").tolist() == [1, 2, 3]
    assert keep(Scores(values=np.array([1.0, 1.0, 1.0])), 2, 0, "top").tolist() == [0, 1]


def test_keep_threshold_draws_among_the_candidates_above_the_curators_threshold():
    scores = Scores(values=np.array([0.1, 0.9, 0.5, 0.8, 0.2, 0.7]), threshold=0.4)
    kept = keep(scores, 3, 7, "threshold")
    assert set(kept.tolist()) <= {1, 2, 3, 5} and len(kept) == 3 and kept.tolist() == sorted(kept.tolist())
    assert kept.tolist() == keep(scores, 3, 7, "threshold").tolist()            # the dataset seed fixes the draw
    with pytest.raises(CurationError, match="4 of 6 candidates score above the threshold"):
        keep(scores, 5, 7, "threshold")
    with pytest.raises(CurationError, match="needs a curator that gives a threshold"):
        keep(Scores(values=scores.values), 3, 7, "threshold")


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
        build_curator({"enabled": True, "type": "cupid"}, seed=0)


# the dataset step -------------------------------------------------------------------------------------------------------
class LongestFirst:
    """A curator for the tests: the score is the demonstration's step count."""

    @classmethod
    def from_config(cls, cfg, *, seed):
        return cls()

    def describe(self):
        return {"type": "longest"}

    def scores(self, table):
        assert table.state_keys == ["robot0_eef_pos", "robot0_gripper_qpos", "object"]
        assert all(s.shape[1] == 3 + 2 + 14 and a.shape == (len(s), 7) for s, a in zip(table.states, table.actions))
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
    chosen, record = choose(cands, {"size": 3, "seed": 5, "task": TASK, "curation": curation}, MIMICGEN_LAYOUT)
    considered = select(cands, 6, 5)                                            # the uniform dataset of size 6, same seed
    longest = sorted(considered, key=lambda c: -c["n_steps"])[:3]
    assert sorted(c["n_steps"] for c in chosen) == sorted(c["n_steps"] for c in longest)
    assert all(c in considered for c in chosen)
    assert record["candidates"] == 6 and record["keep"] == "top" and record["note"] == "steps" and record["type"] == "longest"
    assert [(s["chunk"], s["attempt"], s["score"]) for s in record["scores"]] == [(c["chunk"], c["attempt"], float(c["n_steps"])) for c in considered]
    every, _ = choose(cands, {"size": 3, "seed": 5, "task": TASK, "curation": {**curation, "candidates": None}}, MIMICGEN_LAYOUT)
    assert sorted(c["n_steps"] for c in every) == sorted(c["n_steps"] for c in cands)[-3:]
    with pytest.raises(DatasetError, match="candidate set must be larger than the dataset"):
        choose(cands, {"size": 6, "seed": 5, "task": TASK, "curation": curation}, MIMICGEN_LAYOUT)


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
           "ksg": {"ks": [3, 4, 5], "batch_size": 256, "passes": 4, "discard_fraction": 0.5}, "device": "cpu"}
    curator = DemInf.from_config(cfg, seed=3)
    scores = curator.scores(_table(states, actions))
    assert scores.threshold is None and scores.about["steps"] == 720 and scores.about["state_dim"] == 3
    assert sorted(np.argsort(-scores.values)[:6].tolist()) == [0, 1, 2, 3, 4, 5]
    assert np.allclose(DemInf.from_config(cfg, seed=3).scores(_table(states, actions)).values, scores.values)   # seeded
    assert np.allclose(normalize(np.array([[1.0, 5.0], [3.0, 5.0]])), [[-1.0, 0.0], [1.0, 0.0]])
    with pytest.raises(CurationError, match="must exceed the largest k"):
        DemInf.from_config({**cfg, "ksg": {**cfg["ksg"], "batch_size": 6}}, seed=0)


def _record_rollouts(folder, rng, n=40):
    """Rollouts whose successes sit at positive first state coordinate and failures at negative."""
    for i in range(n):
        success = i % 2 == 0
        states = rng.normal(size=(20, 3)).astype(np.float32) + np.array([2.0 if success else -2.0, 0.0, 0.0], np.float32)
        write_rollout(folder, reset_index=i, states=list(states), success=success, keys=["s"], checkpoint="c")


def test_demo_score_keeps_the_demonstrations_that_look_like_successful_rollouts(tmp_path):
    pytest.importorskip("torch")
    from tmg.data.curation.demo_score import DemoScore

    rng = np.random.default_rng(1)
    _record_rollouts(tmp_path / "early", rng)
    _record_rollouts(tmp_path / "late", rng)
    cfg = {"rollouts": {"train": [str(tmp_path / "early")], "cross_val": [str(tmp_path / "late")]}, "device": "cpu",
           "classifier": {"hidden_sizes": [8, 8], "dropout": 0.0, "lr": 1e-2, "weight_decay": 0.1, "batch_size": 128,
                          "epochs": 40, "weight_ratio": 4}}
    demos = [rng.normal(size=(15, 3)).astype(np.float32) + np.array([2.0 if i < 5 else -2.0, 0.0, 0.0], np.float32) for i in range(10)]
    table = _table(demos, [np.zeros((15, 2), np.float32)] * 10)
    scores = DemoScore.from_config(cfg, seed=0).scores(table)
    assert scores.about["rollout_successes"] == {"train": [20, 40], "cross_val": [20, 40]} and 0 <= scores.about["epoch"] < 40
    assert 0.0 < scores.threshold < 1.0
    assert np.flatnonzero(scores.values > scores.threshold).tolist() == [0, 1, 2, 3, 4]
    assert keep(scores, 4, 0, "threshold").tolist() == sorted(keep(scores, 4, 0, "threshold").tolist())
    assert set(keep(scores, 4, 0, "threshold").tolist()) <= {0, 1, 2, 3, 4}


def test_demo_score_refuses_rollouts_it_cannot_learn_from(tmp_path):
    pytest.importorskip("torch")
    from tmg.data.curation.demo_score import DemoScore

    classifier = {"hidden_sizes": [8], "dropout": 0.0, "lr": 1e-2, "weight_decay": 0.1, "batch_size": 64, "epochs": 2, "weight_ratio": 4}
    table = _table([np.zeros((5, 3), np.float32)] * 3, [np.zeros((5, 2), np.float32)] * 3)
    with pytest.raises(CurationError, match="must each list at least one evaluation output folder"):
        DemoScore.from_config({"rollouts": {"train": [], "cross_val": []}, "classifier": classifier}, seed=0).scores(table)
    for i in range(4):
        write_rollout(tmp_path / "all_fail", reset_index=i, states=[np.zeros(3)] * 4, success=False, keys=["s"], checkpoint="c")
    folders = {"train": [str(tmp_path / "all_fail")], "cross_val": [str(tmp_path / "all_fail")]}
    with pytest.raises(CurationError, match="0 successes of 4 episodes; the classifier needs both outcomes"):
        DemoScore.from_config({"rollouts": folders, "classifier": classifier}, seed=0).scores(table)
    other = DemoTable(states=table.states, actions=table.actions, state_keys=["robot0_eef_pos"])
    with pytest.raises(CurationError, match="recorded with the state keys \\['s'\\]"):
        DemoScore.from_config({"rollouts": folders, "classifier": classifier}, seed=0).scores(other)
    with pytest.raises(CurationError, match="weight_ratio must be above 1"):
        DemoScore.from_config({"rollouts": folders, "classifier": {**classifier, "weight_ratio": 1}}, seed=0)


# configs and paths ------------------------------------------------------------------------------------------------------
BASE = ["task=square", "scene=ours", "generation=pool_robosuite_image"]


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
    assert cfg["rollouts"] == {"record": False, "state_groups": ["robot_state", "object_state"]}
    assert resolved(compose("eval", ["task=square", "checkpoint=/x", "rollouts.record=true"]))["rollouts"]["record"] is True
