"""``generation.union``: the union of existing dataset files as the candidate set of a curation, and its curated subsets."""
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from tmg.config import compose, dump_yaml, resolved
from tmg.core.layout import RESOLVED_CONFIG, sidecar
from tmg.data import curation as curation_pkg
from tmg.data import dataset as ds
from tmg.data.curation import Scores
from tmg.data.loader import TrajectoryStore
from tmg.data.union import (
    STATE_KEYS_ATTR,
    STATE_WIDTHS_ATTR,
    STATES,
    UNION_ATTR,
    UnionError,
    check_parts,
    parts_of,
    setting_differences,
)

CHOICES = ["task=square", "scene=ours", "selection=official", "method=none", "generation=union_topup"]
SIZES = {"existing": 4, "topup": 3}
SHRINK = [f"generation.union.parts.{name}.size={n}" for name, n in SIZES.items()]     # small parts for the tests
STATE_KEYS = ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object"]   # Square: robot_state + object_state


def command(*extra) -> dict:
    return resolved(compose("dataset", [*CHOICES, *SHRINK, *extra]))


def object_of(state: np.ndarray) -> np.ndarray:
    """The object observation the stand-in simulator derives from a state (the datasets do not store it)."""
    return np.asarray(state, dtype=np.float64)[9:] * 2.0


class Observer:
    """Stand-in for ``EnvStateRestorer``: the robot keys are columns of the state, the object key is computed from it."""

    def __init__(self, shift: float = 0.0):
        self.shift, self.started = shift, []

    def start_demo(self, model, states):
        self.started.append(model)

    def observe(self, state):
        s = np.asarray(state, dtype=np.float64)
        return {"robot0_eef_pos": s[0:3] + self.shift, "robot0_eef_quat": s[3:7], "robot0_gripper_qpos": s[7:9],
                "object": object_of(s), "agentview_image": np.zeros((3, 4, 4))}


def write_part(part, plain: dict, *, seed: int, model_file: bool = True, attrs: dict | None = None,
               config: dict | None = None) -> Path:
    """A dataset file in the common layout with ``part.size`` demos whose stored robot keys equal what ``Observer`` restores
    from the states, and its ``resolved_config.yaml`` sidecar (``config`` on top of the command's)."""
    rng = np.random.default_rng(seed)
    part.path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(part.path, "w") as f:
        data = f.create_group("data")
        meta = {"task": "square", "generator": "mimicgen", "scene": "ours", "method": "none", "observation": "image",
                "generation": part.generation, "label": "executed", "cameras": json.dumps(["agentview"]),
                "robot_state_keys": json.dumps(STATE_KEYS[:3]), **(attrs or {})}
        for k, v in meta.items():
            data.attrs[k] = v
        data.attrs["env_args"] = json.dumps({"env_name": "Square_OURS", "env_kwargs": {"camera_heights": 4, "camera_widths": 4}})
        for j in range(part.size):
            n = 5 + j + seed
            states = rng.normal(size=(n, 12))
            g = data.create_group(f"demo_{j}")
            obs = g.create_group("obs")
            obs.create_dataset("agentview_image", data=rng.integers(0, 255, size=(n, 4, 4, 3), dtype=np.uint8))
            obs.create_dataset("robot0_eef_pos", data=states[:, 0:3].astype(np.float32))
            obs.create_dataset("robot0_eef_quat", data=states[:, 3:7].astype(np.float32))
            obs.create_dataset("robot0_gripper_qpos", data=states[:, 7:9].astype(np.float32))
            obs.create_dataset("robot_state", data=states[:, 0:9].astype(np.float32))
            g.create_dataset("actions", data=rng.normal(size=(n, 7)).astype(np.float32))
            g.create_dataset("states", data=states)
            g.attrs["chunk"], g.attrs["attempt"], g.attrs["num_samples"] = f"seed{seed}", 2 * j, n
            if model_file:
                g.attrs["model_file"] = f"<mujoco model='{part.name}_{j}'/>"
        f.create_group("mask").create_dataset("train", data=np.array([f"demo_{j}".encode() for j in range(part.size)]))
    made_with = {k: plain[k] for k in ("scene", "selection", "method", "task", "generator")}
    made_with["generation"] = {"name": part.generation, "protocol": plain["generation"]["protocol"]}
    for key, value in (config or {}).items():
        node = made_with
        *parents, last = key.split(".")
        for name in parents:
            node[name] = dict(node[name])
            node = node[name]
        node[last] = value
    dump_yaml(made_with, sidecar(part.path, RESOLVED_CONFIG))
    return part.path


def build_parts(plain: dict, **kwargs) -> list:
    parts = parts_of(plain)
    write_part(parts[0], plain, seed=1, model_file=False, **kwargs.get("existing", {}))   # a published file without scene XML
    write_part(parts[1], plain, seed=2, **kwargs.get("topup", {}))
    return parts


class MostSteps:
    """A curator for the tests: the score is the demonstration's step count; it checks the table it is given."""

    @classmethod
    def from_config(cls, cfg, *, seed, context=None):
        self = cls()
        self.context = dict(context or {})
        return self

    def describe(self):
        return {"type": "most_steps"}

    def scores(self, table):
        assert table.state_keys == STATE_KEYS and table.state_widths == [3, 4, 2, 3]
        assert all(s.shape == (len(a), 12) and a.shape[1] == 7 for s, a in zip(table.states, table.actions))
        assert Path(self.context["base_dataset"]).name == "n7_seed0.hdf5"
        return Scores(values=np.array([len(s) for s in table.states], dtype=float), about={"note": "steps"})


CURATED = ["curation=deminf", "curation.candidates=7", "curation.type=most_steps", "size=3"]


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    monkeypatch.setitem(curation_pkg.base.CURATORS, "most_steps", f"{__name__}:MostSteps")
    return tmp_path


def build(plain: dict, observer: Observer | None = None) -> dict:
    observer = observer or Observer()
    return ds.build_union_dataset(plain, Path(plain["output"]), observer_of=lambda _plain, _part: observer)


# configs and paths ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(("generator", "existing", "env_from_dataset"),
                         [("mimicgen", "hub_baseline", False), ("cpgen", "hub_cpgen_official", True)])
def test_the_union_names_the_generators_official_dataset_and_a_topup_pool(generator, existing, env_from_dataset, data_root):
    choices = [f"generator={generator}", "task=coffee", "scene=ours", "selection=official", "method=none"]
    plain = resolved(compose("dataset", [*choices, "generation=union_topup", "curation=deminf", "curation.candidates=1500"]))
    folder = f"/datasets/{generator}/coffee/ours/official/none"
    assert plain["output"].endswith(f"{folder}/union_topup/image/n1000_seed0_deminf_c1500.hdf5")
    parts = parts_of(plain)
    assert [(p.name, p.generation, p.size, p.seed) for p in parts] == [("existing", existing, 1000, 0), ("topup", "pool_topup", 500, 0)]
    assert str(parts[0].path).endswith(f"{folder}/{existing}/image/n1000_seed0.hdf5")
    assert str(parts[1].path).endswith(f"{folder}/pool_topup/image/n500_seed0.hdf5")
    assert plain["generation"]["union"]["states"]["env_from_dataset"] is env_from_dataset
    # each part is an ordinary dataset command; the top-up pool has chunk seeds of its own and the existing pools' protocol
    topup = resolved(compose("generate", [*choices, "generation=pool_topup"]))
    pool = resolved(compose("generate", [*choices, "generation=pool_robosuite_image"]))
    assert topup["generation"]["seed_offset"] == 40000 != pool["generation"]["seed_offset"]
    assert topup["generation"]["protocol"] == pool["generation"]["protocol"]
    assert resolved(compose("dataset", [*choices, f"generation={existing}"]))["output"] == str(parts[0].path)
    run = resolved(compose("train", [*choices, "generation=union_topup", "curation=deminf", "curation.candidates=1500",
                                     "policy=diffusion_policy", "seed=202601"]))
    assert run["dataset"]["path"] == plain["output"]
    assert run["output"].endswith(f"/runs/{generator}/coffee/ours/official/none/union_topup/image/diffusion_policy_deminf_c1500/seed202601")


def test_the_cpgen_official_dataset_is_fetched_from_its_repository(data_root):
    plain = resolved(compose("dataset", ["generator=cpgen", "task=threading", "scene=ours", "selection=official", "method=none",
                                         "generation=hub_cpgen_official"]))
    hub = plain["generation"]["hub"]
    assert (hub["repo_id"], hub["filename"]) == ("Mayfull/CPGen-official", "threading/n1000_seed0.hdf5")
    assert dict(hub["made_with"]) == {"generator": "cpgen", "scene": "ours", "selection": "official", "method": "none",
                                      "observation": "image"}


def test_a_union_has_no_pool_to_generate(data_root):
    from tmg.generation import runner

    with pytest.raises(runner.PoolError, match="union of existing datasets \\(\\['existing', 'topup'\\]\\)"):
        runner.run_pool(compose("generate", CHOICES))


# the union file ---------------------------------------------------------------------------------------------------------
def test_the_union_holds_every_demo_of_every_part_with_its_origin_and_restored_states(data_root):
    plain = command("size=7")
    parts = build_parts(plain)
    observer = Observer()
    summary = build(plain, observer)
    out = Path(plain["output"])
    assert out.name == "n7_seed0.hdf5" and out.parent.parent.name == "union_topup"
    assert summary["demos"] == 7 and summary["candidates"] == 7 and summary["image_shape"] == [4, 4, 3]
    assert [(p["name"], p["generation"], p["demos"]) for p in summary["union"]] == [("existing", "hub_baseline", 4), ("topup", "pool_topup", 3)]
    assert [(c["demo"], c["part"], c["part_demo"]) for c in summary["chosen"]][3:5] == [("demo_3", "existing", "demo_3"), ("demo_4", "topup", "demo_0")]
    assert summary["chosen"][4]["chunk"] == "seed2" and summary["chosen"][5]["attempt"] == 2
    # a demonstration without a scene XML is started without one, the others with theirs
    assert observer.started[:4] == [None] * 4 and observer.started[4] == "<mujoco model='topup_0'/>"
    with h5py.File(out, "r") as f, h5py.File(parts[1].path, "r") as topup:
        data = f["data"]
        assert data.attrs["generation"] == "union_topup" and data.attrs["curation"] == "none" and data.attrs["task"] == "square"
        assert json.loads(data.attrs[STATE_KEYS_ATTR]) == STATE_KEYS and json.loads(data.attrs[STATE_WIDTHS_ATTR]) == [3, 4, 2, 3]
        record = json.loads(data.attrs[UNION_ATTR])
        assert [p["path"] for p in record["parts"]] == [str(p.path) for p in parts] and len(record["parts"][0]["md5"]) == 32
        assert len(f["mask"]["train"]) == 7 and data.attrs["total"] == sum(len(data[f"demo_{j}"]["actions"]) for j in range(7))
        demo, source = data["demo_5"], topup["data"]["demo_1"]
        assert demo.attrs["part"] == "topup" and demo.attrs["part_demo"] == "demo_1" and demo.attrs["model_file"] == source.attrs["model_file"]
        for key in ("actions", "states", "obs/agentview_image", "obs/robot_state"):
            assert np.array_equal(demo[key][()], source[key][()])                     # copied as stored
        states = source["states"][()]
        assert demo[STATES].shape == (len(states), 12) and demo[STATES].dtype == np.float32
        assert np.allclose(demo[STATES][:, :9], states[:, :9], atol=1e-6)             # the robot keys
        assert np.allclose(demo[STATES][:, 9:], object_of(states.T).T, atol=1e-6)     # the object key, which no part stores
    assert sidecar(out, RESOLVED_CONFIG).exists()
    store = TrajectoryStore.load(out)                                                # the training loader reads it as any dataset
    assert store.num_demos == 7 and store.state_dim == 9


def test_the_union_refuses_sizes_and_parts_that_do_not_fit(data_root):
    plain = command("size=7")
    with pytest.raises(ds.DatasetError, match="7 demonstrations, the dataset path asks for size=5; pass size=7"):
        build(command("size=5"))
    with pytest.raises(ds.DatasetError, match="union part 'existing': .*hub_baseline/image/n4_seed0.hdf5 does not exist; build it "
                                              "first \\(tmg dataset generation=hub_baseline size=4 seed=0"):
        build(plain)
    parts = build_parts(plain)
    with pytest.raises(UnionError, match="holds 4 demonstrations, the part says 6"):
        check_parts(parts_of(command("size=7", "generation.union.parts.existing.size=6",
                                     f"generation.union.parts.existing.path={parts[0].path}")), plain)
    write_part(parts[1], plain, seed=2, attrs={"scene": "official_d1"})
    with pytest.raises(ds.DatasetError, match="union part 'topup': .* was made with \\{'scene': 'official_d1'\\}, the command asks "
                                              "for \\{'scene': 'ours'\\}"):
        build(plain)
    write_part(parts[1], plain, seed=2, attrs={"cameras": json.dumps(["agentview", "robot0_eye_in_hand"])})
    with pytest.raises(ds.DatasetError, match="union parts differ in cameras"):
        build(plain)
    assert not Path(plain["output"]).exists()


def test_the_union_refuses_parts_made_with_other_settings(data_root):
    plain = command("size=7")
    build_parts(plain, topup={"config": {"generation.protocol.action_noise": 0.1, "scene.table_clip_m": 0.5}})
    with pytest.raises(ds.DatasetError) as error:
        build(plain)
    message = str(error.value)
    assert "union parts were made with other settings" in message
    assert "generation.protocol.action_noise: existing=0.05, topup=0.1" in message and "scene: existing=" in message
    assert "selection:" not in message
    parts = build_parts(plain)
    sidecar(parts[0].path, RESOLVED_CONFIG).unlink()
    with pytest.raises(ds.DatasetError, match="union parts \\['existing'\\] have no resolved_config.yaml sidecar"):
        build(plain)
    # without settings to compare, a part without its sidecar is accepted
    build({**plain, "generation": {**plain["generation"], "union": {**plain["generation"]["union"], "same_settings": []}}})
    assert setting_differences({"a": {"x": {"y": 1}}, "b": {"x": {"y": 1}}}, ["x.y", "x.z", "w"]) == []
    assert setting_differences({"a": {"x": {"y": 1}}, "b": {"x": {}}}, ["x.y"]) == ["x.y: a=1, b=None"]


def test_the_union_refuses_a_repeated_attempt_and_states_the_environment_does_not_reproduce(data_root):
    plain = command("size=7")
    parts = build_parts(plain)
    write_part(parts[1], plain, seed=1)              # the top-up made with the existing pool's seed: the same attempts
    with pytest.raises(ds.DatasetError, match="union part 'topup': demo_0 starts from the same simulator state as existing/demo_0; "
                                              "the parts repeat an attempt .*generation.seed_offset"):
        build(plain)
    build_parts(plain)
    with pytest.raises(ds.DatasetError, match="union part 'existing' demo_0: the restored robot0_eef_pos differs from the stored "
                                              "one by 0.01 at step [0-5] .*0 of 6 steps were also compared.*does not reproduce the dataset"):
        build(plain, Observer(shift=0.01))
    assert not Path(plain["output"]).exists()        # nothing is left under the dataset's name
    build(plain, Observer(shift=1e-5))               # within union.states.max_diff


class SteppedObserver(Observer):
    """A simulator whose pose sensors, right after a step, hold the pose of the substep before: the quaternion of the state
    taken back by ``LAG`` along the velocity column (state[11]). ``observe`` reads the pose at the state."""

    LAG = 0.002

    def __init__(self, after_step: bool = True):
        super().__init__()
        self.after_step_calls = 0
        if after_step:
            self.observe_after_step = self._after_step

    def _after_step(self, state):
        self.after_step_calls += 1
        return recorded_after_step(state)


def recorded_after_step(state) -> dict:
    s = np.asarray(state, dtype=np.float64)
    return {**Observer().observe(s), "robot0_eef_quat": s[3:7] - SteppedObserver.LAG * s[11]}


def record_after_steps(path: Path, speed: float) -> int:
    """Rewrite a part as a generator records it: the first row of every demo read at its state (after the reset), every
    later row right after a simulator step, with the velocity column set to ``speed``. Returns the rows read after a step."""
    stepped = 0
    with h5py.File(path, "r+") as f:
        for key in f["data"]:
            g = f["data"][key]
            states = g["states"][()]
            states[:, 11] = speed
            g["states"][...] = states
            quat = np.stack([recorded_after_step(s)["robot0_eef_quat"] for s in states])
            quat[0] = states[0, 3:7]
            g["obs"]["robot0_eef_quat"][...] = quat.astype(np.float32)
            g["obs"]["robot_state"][:, 3:7] = quat.astype(np.float32)
            stepped += len(states) - 1
    return stepped


def test_a_row_recorded_right_after_a_simulator_step_is_reproduced_by_the_reading_after_a_step(data_root):
    """Coffee and Threading on the A100 (2026-12-03): the stored end-effector quaternion is the pose of the substep before
    the stored state; at 1.4 rad/s it is 1.4e-3 from the pose at the state, above union.states.max_diff."""
    plain = command("size=7")
    parts = build_parts(plain)
    stepped = sum(record_after_steps(p.path, speed=0.7) for p in parts)              # 0.002 * 0.7 = 1.4e-3 per component
    with pytest.raises(ds.DatasetError, match="union part 'existing' demo_0: the restored robot0_eef_quat differs from the stored "
                                              "one by 0.0014 at step [1-5] .*0.0014 from the observation at the state; 0 of 6 steps"):
        build(plain, SteppedObserver(after_step=False))          # an observer that reads at the state only
    observer = SteppedObserver()
    summary = build(plain, observer)
    assert summary["demos"] == 7 and observer.after_step_calls == stepped            # only the rows outside the limit are read twice
    with h5py.File(plain["output"], "r") as f:                   # the curation states stay the observation at the state
        demo = f["data"]["demo_0"]
        assert np.allclose(demo["curation_states"][:, 3:7], demo["states"][:, 3:7], atol=1e-6)
    slow = command("size=7", "seed=1")
    for p in build_parts(slow):
        record_after_steps(p.path, speed=0.2)                    # 4e-4: within the limit at the state already
    observer = SteppedObserver()
    build(slow, observer)
    assert observer.after_step_calls == 0


def test_a_row_that_matches_neither_reading_is_still_refused(data_root):
    plain = command("size=7")
    parts = build_parts(plain)
    record_after_steps(parts[0].path, speed=0.7)
    with h5py.File(parts[0].path, "r+") as f:
        f["data"]["demo_1"]["obs"]["robot0_eef_quat"][3, 0] += 0.01       # 0.01 from the reading after a step, 0.0086 from the other
    with pytest.raises(ds.DatasetError, match="union part 'existing' demo_1: the restored robot0_eef_quat differs from the stored "
                                              "one by 0.0086 at step 3 .*does not reproduce the dataset"):
        build(plain, SteppedObserver())
    assert not Path(plain["output"]).exists()


# curated subsets ----------------------------------------------------------------------------------------------------------
def test_a_curated_union_dataset_keeps_demos_of_the_union_file_and_records_their_parts(data_root):
    union = command("size=7")
    parts = build_parts(union)
    plain = command(*CURATED)
    out = Path(plain["output"])
    assert out.name == "n3_seed0_deminf_c7.hdf5"
    with pytest.raises(ds.DatasetError, match="the union dataset .*n7_seed0.hdf5 does not exist; build it first \\(tmg dataset "
                                              "generation=union_topup size=7 seed=0 curation=none\\)"):
        build(plain)
    build(union)
    summary = build(plain)
    record = summary["curation_record"]
    # step counts: existing 6, 7, 8, 9 (seed 1), topup 7, 8, 9 (seed 2). The three longest are the two of 9 steps and, of
    # the two of 8 steps, the earlier candidate (existing demo_2)
    assert [(c["part"], c["part_demo"]) for c in summary["chosen"]] == [("existing", "demo_2"), ("existing", "demo_3"), ("topup", "demo_2")]
    assert record["parts"] == {"existing": {"candidates": 4, "kept": 2}, "topup": {"candidates": 3, "kept": 1}}
    assert record["candidates"] == 7 and record["type"] == "most_steps" and record["keep"] == "top" and record["note"] == "steps"
    assert record["union_dataset"].endswith("/union_topup/image/n7_seed0.hdf5")
    assert [(s["demo"], s["part"], s["part_demo"], s["score"]) for s in record["scores"]][3:5] == [
        ("demo_3", "existing", "demo_3", 9.0), ("demo_4", "topup", "demo_0", 7.0)]
    assert record["scores"][4]["chunk"] == "seed2" and record["scores"][4]["attempt"] == 0
    with h5py.File(out, "r") as f, h5py.File(parts[1].path, "r") as topup:
        data = f["data"]
        assert data.attrs["curation"] == "deminf" and data.attrs["generation"] == "union_topup" and len(f["mask"]["train"]) == 3
        assert [data[f"demo_{j}"].attrs["union_demo"] for j in range(3)] == ["demo_2", "demo_3", "demo_6"]
        assert [data[f"demo_{j}"].attrs["part"] for j in range(3)] == ["existing", "existing", "topup"]
        assert np.array_equal(data["demo_2"]["obs"]["agentview_image"][()], topup["data"]["demo_2"]["obs"]["agentview_image"][()])
        assert data.attrs["total"] == sum(len(data[f"demo_{j}"]["actions"]) for j in range(3)) == 8 + 9 + 9
    assert TrajectoryStore.load(out).num_demos == 3


def test_a_curated_union_dataset_needs_the_whole_union_as_its_candidate_set(data_root):
    union = command("size=7")
    build_parts(union)
    build(union)
    with pytest.raises(ds.DatasetError, match="curation.candidates must be 7 \\(got 6\\)"):
        build(command(*CURATED, "curation.candidates=6"))
    with pytest.raises(ds.DatasetError, match="and size smaller \\(got 7\\)"):
        build(command(*CURATED, "size=7"))
    # the union file must be the union of the parts the command names, with the state groups the curation reads
    other = command(*CURATED, "generation.union.parts.topup.seed=5")
    with pytest.raises(ds.DatasetError, match="n7_seed0.hdf5 is the union of .*the command names"):
        build(other)
    with pytest.raises(ds.DatasetError, match="stores the state keys .*the curation asks for \\['object'\\]"):
        build(command(*CURATED, "curation.state_groups=[object_state]"))


def test_an_existing_union_dataset_made_from_other_parts_is_not_reused(data_root):
    union = command("size=7")
    build_parts(union)
    build(union)
    out = Path(union["output"])
    ds.check_reuse(out, union)
    with pytest.raises(ds.DatasetError, match="was made with another generation.union block"):
        ds.check_reuse(out, command("size=7", "generation.union.states.max_diff=0.5"))
    assert ds.build_dataset(compose("dataset", [*CHOICES, *SHRINK, "size=7"]))["demos"] == 7        # kept, not rebuilt


@pytest.mark.parametrize(("generation", "generator", "method", "repo", "filename"), [
    ("hub_mininter", "mimicgen", "mininter", "Mayfull/Mimicgen-mininter", "coffee.hdf5"),
    ("hub_deminf", "mimicgen", "none", "Mayfull/Mimicgen-deminf", "coffee.hdf5"),
    ("hub_demo_score", "mimicgen", "none", "Mayfull/Mimicgen-demoscore", "coffee.hdf5"),
    ("hub_cpgen_deminf", "cpgen", "none", "Mayfull/CPGen-deminf", "coffee/n1000_seed0.hdf5"),
    ("hub_cpgen_demo_score", "cpgen", "none", "Mayfull/CPGen-demoscore", "coffee/n1000_seed0.hdf5"),
])
def test_the_baseline_datasets_have_their_repositories_in_the_configs(generation, generator, method, repo, filename, data_root):
    plain = resolved(compose("dataset", [f"generator={generator}", "task=coffee", "scene=ours", "selection=official",
                                         f"method={method}", f"generation={generation}"]))
    hub = plain["generation"]["hub"]
    assert (hub["repo_id"], hub["filename"]) == (repo, filename)
    assert dict(hub["made_with"]) == {"generator": generator, "scene": "ours", "selection": "official", "method": method,
                                      "observation": "image"}
    assert plain["output"].endswith(f"/datasets/{generator}/coffee/ours/official/{method}/{generation}/image/n1000_seed0.hdf5")
