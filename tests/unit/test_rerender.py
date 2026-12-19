"""``tmg rerender`` without a simulator: a fake renderer draws a pattern that depends on the state, the camera, the
loaded scene XML and the image size, so the verification, the chunked resumable rendering, the merge and the worker
processes can be checked exactly. The environment-backed renderer is checked against a fake environment."""
import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pytest

from tmg.config import compose, resolved
from tmg.core.provenance import file_md5
from tmg.data import rerender as rr

CAMERAS = ["agentview", "robot0_eye_in_hand"]
XML = "<mujoco model='scene with a drawer'/>"
FAIL_STATE = 777.0          # a state the failing renderer refuses to draw


class FakeRenderer:
    """Frame value = 9 * state[0] + 50 * camera index + 80 when the scene XML is loaded + a gradient over the image, so a
    frame is the same picture at every size and a demo restored without its XML is off by 80."""

    def __init__(self, image_size, fail_on=None):
        self.size = tuple(int(v) for v in image_size)
        self.model = None
        self.fail_on = fail_on

    def start_demo(self, model, states):
        self.model = model

    def render(self, state):
        if self.fail_on is not None and float(state[1]) == self.fail_on:
            raise RuntimeError("renderer crashed")
        h, w = self.size
        v, u = (np.arange(h)[:, None] + 0.5) / h, (np.arange(w)[None, :] + 0.5) / w
        base = 9 * float(state[0]) + (80 if self.model is not None else 0) + 40 * u + 20 * v
        return {cam: np.repeat(np.clip(base + 50 * i, 0, 255).astype(np.uint8)[:, :, None], 3, axis=2) for i, cam in enumerate(CAMERAS)}


@dataclass(frozen=True)
class FakeFactory:
    """Picklable ``factory(image_size)`` (the spawned workers build their renderer from it)."""

    fail_on: float | None = None

    def __call__(self, image_size):
        return FakeRenderer(image_size, self.fail_on)


def make_source(path: Path, *, demos=5, steps=6, size=(16, 16), without_model=(), stored_with_model=None, fail_demo=None):
    """A dataset file as ``tmg dataset`` writes it, its images drawn by ``FakeRenderer`` at ``size`` plus one grey level
    of noise. ``without_model``: demo indices that store no ``model_file``; ``stored_with_model``: of those, the ones
    whose stored images nevertheless show the XML's fixture (they cannot be reproduced without it)."""
    rng = np.random.default_rng(0)
    renderer = FakeRenderer(size)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs["made_by"] = "test"
        data = f.create_group("data")
        data.attrs["env_args"] = json.dumps({"env_name": "StackThree_OURS", "type": 1, "env_kwargs": {
            "camera_names": CAMERAS, "camera_heights": size[0], "camera_widths": size[1], "control_freq": 20}}, indent=4)
        data.attrs["cameras"], data.attrs["total"], data.attrs["observation"] = json.dumps(CAMERAS), demos * steps, "image"
        for j in range(demos):
            g = data.create_group(f"demo_{j}")
            states = np.stack([np.array([j + 0.1 * t, FAIL_STATE if j == fail_demo else t, 3.0]) for t in range(steps)])
            has_model = j not in without_model
            renderer.start_demo(XML if has_model or j in (stored_with_model or ()) else None, states)
            frames = [renderer.render(s) for s in states]
            obs = g.create_group("obs")
            for cam in CAMERAS:
                arr = np.stack([fr[cam] for fr in frames])
                arr = np.clip(arr.astype(np.int16) + rng.integers(-1, 2, arr.shape), 0, 255).astype(np.uint8)
                ds = obs.create_dataset(f"{cam}_image", data=arr, compression="gzip", compression_opts=1, chunks=(1, *arr.shape[1:]))
                ds.attrs["camera"] = cam
            obs.create_dataset("robot_state", data=rng.normal(size=(steps, 9)).astype(np.float32))
            g.create_dataset("actions", data=rng.normal(size=(steps, 7)).astype(np.float32))
            g.create_dataset("states", data=states)
            g.create_dataset("subtask_of_step", data=np.zeros(steps, np.int16))
            g.create_dataset("src_demo_inds", data=np.array([j, j + 1], np.int64))
            g.attrs["num_samples"], g.attrs["chunk"] = steps, "seed30001"
            if has_model:
                g.attrs["model_file"] = XML
        f.create_group("mask").create_dataset("train", data=np.array([f"demo_{j}".encode() for j in range(demos)]))
    return path


def run(source, output, **kw):
    kw.setdefault("factory", FakeFactory())
    kw.setdefault("in_process", True)
    kw.setdefault("chunk", 2)
    return rr.rerender_file(source, output, image_size=kw.pop("image_size", (32, 32)), renderer="egl", **kw)


def objects(f: h5py.File) -> dict:
    out = {}
    f.visititems(lambda name, obj: out.__setitem__("/" + name, obj))
    return out


def test_rerender_changes_only_the_camera_images_env_args_and_adds_provenance(tmp_path):
    source = make_source(tmp_path / "image" / "n5_seed0.hdf5", without_model=(3,))
    (tmp_path / "image" / "n5_seed0.DATASET.json").write_text(json.dumps({"hub": {"repo_id": "Mayfull/Mimicgen-official", "filename": "stack_three.hdf5"}}))
    md5 = file_md5(source)
    output = tmp_path / "image_highres" / "n5_seed0.hdf5"
    summary = run(source, output)
    assert file_md5(source) == md5                                       # the source is only read
    assert summary["demos"] == 5 and summary["steps"] == 30 and summary["image_shape"] == [32, 32, 3]
    assert not (tmp_path / "image_highres" / "n5_seed0.rerender").exists()   # the work folder is removed after the merge
    assert json.loads((tmp_path / "image_highres" / "n5_seed0.DATASET.json").read_text())["rerender"]["source"]["path"] == str(source)
    big = FakeRenderer((32, 32))
    with h5py.File(source, "r") as src, h5py.File(output, "r") as out:
        a, b = objects(src), objects(out)
        assert set(a) == set(b)
        assert dict(out.attrs) == dict(src.attrs)
        for name, obj in a.items():
            if name.endswith("_image"):
                continue
            changed = {"env_args", "rerender"} if name == "/data" else set()
            assert {k: v for k, v in b[name].attrs.items() if k not in changed} == {k: v for k, v in obj.attrs.items() if k not in changed}
            if isinstance(obj, h5py.Dataset):
                assert obj.dtype == b[name].dtype and np.array_equal(obj[()], b[name][()])
        for j in range(5):
            g = out["data"][f"demo_{j}"]
            big.start_demo(None if j == 3 else XML, g["states"])
            for t, state in enumerate(g["states"][()]):
                expected = big.render(state)
                for cam in CAMERAS:
                    assert np.array_equal(g["obs"][f"{cam}_image"][t], expected[cam])
            ds = g["obs"]["agentview_image"]
            assert (ds.compression, ds.compression_opts, ds.chunks, ds.attrs["camera"]) == ("gzip", 1, (1, 32, 32, 3), "agentview")
        env_args, before = json.loads(out["data"].attrs["env_args"]), json.loads(src["data"].attrs["env_args"])
        assert (env_args["env_kwargs"]["camera_heights"], env_args["env_kwargs"]["camera_widths"]) == (32, 32)
        before["env_kwargs"].update(camera_heights=32, camera_widths=32)
        assert env_args == before                                         # nothing else of env_args changes
        record = json.loads(out["data"].attrs["rerender"])
    assert record["source"] == {"file": "n5_seed0.hdf5", "md5": md5, "bytes": source.stat().st_size, "image_size": [16, 16],
                                "hub": {"repo_id": "Mayfull/Mimicgen-official", "filename": "stack_three.hdf5"}}
    assert (record["image_size"], record["renderer"], record["cameras"]) == ([32, 32], "egl", CAMERAS)
    v = record["verification"]
    assert v["demos"] == 5 and v["demos_without_model_file"] == 1 and v["frames_per_demo"] == 4
    assert all(0 < v["by_camera"][cam]["mean"] < 1.5 for cam in CAMERAS)   # the one grey level of noise, measured and recorded
    # an existing output is kept
    assert run(source, output, factory=FakeFactory(fail_on=0.0))["demos"] == 5


def test_verification_refuses_a_dataset_whose_stored_images_are_not_reproduced(tmp_path, capsys):
    # demo 4 was rendered with the scene XML's fixture but stores no model_file: restoring its states alone draws another picture
    source = make_source(tmp_path / "src.hdf5", demos=6, without_model=(4,), stored_with_model=(4,))
    output = tmp_path / "out.hdf5"
    # one demo per group is enough to find it: the demos without model_file are a group of their own
    with pytest.raises(rr.RerenderError, match=r"(?s)does not reproduce the stored images.*\n.*agentview.*without model file: agentview mean 8\d.*demo_4/agentview 8\d\.\d") as err:
        run(source, output, limits=rr.VerifyLimits(demos=1))
    assert "nothing was written" in str(err.value)
    assert not output.exists() and not list((tmp_path / "out.rerender" / "chunks").iterdir())
    assert not (tmp_path / "out.rerender" / rr.VERIFICATION).exists()
    assert "verification: 2 demos (1 without model_file), 4 frames each" in capsys.readouterr().out
    # the per-camera mean alone would let one wrong demo among many pass (80 / 6 demos is over 3 here, but not with 40 demos):
    rows = [{"demo": f"demo_{j}", "has_model": True, "mean_abs_diff": {"agentview": 80.0 if j == 0 else 0.5}} for j in range(40)]
    verdict = rr.judge_verification(rows, ["agentview"], rr.VerifyLimits())
    assert verdict["by_camera"]["agentview"]["mean"] < 3.0 and not verdict["passed"]
    assert verdict["failed_demos"] == [{"demo": "demo_0", "camera": "agentview", "mean_abs_diff": 80.0}]
    # a renderer that is slightly off everywhere fails on the camera mean
    rows = [{"demo": f"demo_{j}", "has_model": True, "mean_abs_diff": {"agentview": 4.0}} for j in range(3)]
    assert not rr.judge_verification(rows, ["agentview"], rr.VerifyLimits())["passed"]


def test_verification_demos_are_spread_over_both_groups():
    source = rr.Source(path=Path("x"), md5="", bytes=0, demos=tuple(f"demo_{j}" for j in range(10)),
                       with_model=frozenset(f"demo_{j}" for j in range(7)), cameras=("agentview",), image_keys={}, image_size=(84, 84), env_args={})
    assert rr.verification_demos(source, None) == list(source.demos)
    assert rr.verification_demos(source, 2) == ["demo_0", "demo_6", "demo_7", "demo_9"]
    assert rr.evenly_spaced(list(range(100)), 4) == [0, 33, 66, 99] and rr.evenly_spaced([1, 2], 4) == [1, 2]


def test_a_failed_run_resumes_from_its_finished_chunks_and_refuses_another_plan(tmp_path, capsys):
    source = make_source(tmp_path / "src.hdf5", fail_demo=4)            # demo 4 (third chunk) crashes the failing renderer
    output, work = tmp_path / "out.hdf5", tmp_path / "out.rerender"
    limits = rr.VerifyLimits(demos=1)                                   # demo 0 is verified
    with pytest.raises(RuntimeError, match="renderer crashed"):
        run(source, output, factory=FakeFactory(fail_on=FAIL_STATE), limits=limits)
    chunks = sorted(p.name for p in (work / "chunks").iterdir())
    assert chunks == ["chunk_0000.hdf5", "chunk_0001.hdf5", "chunk_0002.hdf5.part"] and not output.exists()
    assert (work / rr.VERIFICATION).exists()
    stamp = (work / "chunks" / "chunk_0000.hdf5").stat().st_mtime_ns
    # another image size is another plan
    with pytest.raises(rr.RerenderError, match="another plan"):
        run(source, output, image_size=(24, 24), limits=limits)
    # the same plan again: the stored verification is used and only chunk 2 is rendered
    capsys.readouterr()
    summary = run(source, output, limits=limits, keep_chunks=True)
    printed = capsys.readouterr().out
    assert "verification already passed for this plan" in printed and "rendering 1 of 3 chunks" in printed
    assert summary["demos"] == 5 and (work / "chunks" / "chunk_0000.hdf5").stat().st_mtime_ns == stamp
    assert sorted(p.name for p in (work / "chunks").iterdir()) == ["chunk_0000.hdf5", "chunk_0001.hdf5", "chunk_0002.hdf5"]
    with h5py.File(output, "r") as out:
        assert out["data"]["demo_4"]["obs"]["agentview_image"].shape == (6, 32, 32, 3)
    # overwrite starts over at another size
    assert run(source, output, image_size=(24, 24), limits=limits, overwrite=True)["image_shape"] == [24, 24, 3]
    assert not work.exists()


def test_inconsistent_sources_are_refused(tmp_path):
    source = make_source(tmp_path / "src.hdf5", demos=2)
    with pytest.raises(rr.RerenderError, match="same file"):
        run(source, source)
    with h5py.File(source, "a") as f:
        del f["data"]["demo_1"]["states"]
    with pytest.raises(rr.RerenderError, match="demo_1 stores no simulator states"):
        run(source, tmp_path / "out.hdf5")


def test_spawned_worker_processes_write_the_same_file_as_one_process(tmp_path):
    source = make_source(tmp_path / "src.hdf5", demos=4, steps=3, without_model=(1,))
    run(source, tmp_path / "one.hdf5")
    run(source, tmp_path / "two.hdf5", in_process=False, workers=2)
    with h5py.File(tmp_path / "one.hdf5", "r") as a, h5py.File(tmp_path / "two.hdf5", "r") as b:
        for j in range(4):
            for cam in CAMERAS:
                key = f"data/demo_{j}/obs/{cam}_image"
                assert np.array_equal(a[key][()], b[key][()])
        assert json.loads(a["data"].attrs["rerender"])["verification"] == json.loads(b["data"].attrs["rerender"])["verification"]


class FakeEnv:
    """robomimic ``EnvRobosuite`` stand-in: records the calls and returns raw (H, W, 3) frames marked with the state."""

    def __init__(self, size):
        self.size, self.calls = size, []

    def reset(self):
        self.calls.append("reset")

    def reset_to(self, payload):
        self.calls.append(("reset_to", sorted(payload), payload.get("model")))
        frame = np.zeros((*self.size, 3), np.uint8)
        frame[0, 1, 2] = int(payload["states"][0])               # row 0, column 1, blue
        return {"agentview_image": frame, "robot0_eye_in_hand_image": frame + 1}


def test_env_renderer_restores_states_in_the_evaluation_environment(tmp_path, monkeypatch):
    from tmg.evaluation import rollout

    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    plain = resolved(compose("rerender", ["task=stack_three"]))
    built = []

    def scene_env(plain_, task, scene, observation):
        built.append((plain_.get("dataset"), task["name"], scene["name"], observation["cameras"], observation["image_size"],
                      observation["robot_state"]))
        return FakeEnv(tuple(observation["image_size"]))

    monkeypatch.setattr(rollout, "scene_env", scene_env)
    renderer = rr.EnvRendererFactory({**plain, "dataset": None})((84, 84))
    assert built == [(None, "stack_three", "ours", CAMERAS, [84, 84], plain["task"]["robot_state"])]
    renderer.start_demo(XML, np.zeros((2, 2)))
    first, second = renderer.render(np.array([5.0, 0.0])), renderer.render(np.array([6.0, 0.0]))
    renderer.start_demo(None, np.zeros((1, 2)))
    renderer.render(np.array([7.0, 0.0]))
    # the XML is loaded with the demo's first state only; a demo without one starts from a reset environment
    assert renderer.env.calls == [("reset_to", ["model", "states"], XML), ("reset_to", ["states"], None), "reset",
                                  ("reset_to", ["states"], None)]
    assert first["agentview"].shape == (84, 84, 3) and first["agentview"].dtype == np.uint8
    assert first["agentview"][0, 1, 2] == 5 and second["agentview"][0, 1, 2] == 6 and first["robot0_eye_in_hand"][0, 0, 0] == 1


class FakeSim:
    """robosuite ``MjSim`` stand-in over a flat state [time, qpos (2), qvel (2)]: the pose sensor reads ``xpos``, which only
    ``forward`` updates from the positions."""

    def __init__(self, wrapped: bool):
        self.raw_model = type("Model", (), {"opt": type("Opt", (), {"timestep": 0.002})()})()
        self.raw_data = type("Data", (), {"qpos": np.zeros(2), "qvel": np.zeros(2)})()
        self.model = type("ModelWrapper", (), {"_model": self.raw_model})() if wrapped else self.raw_model
        self.data = type("DataWrapper", (), {"_data": self.raw_data})() if wrapped else self.raw_data
        self.xpos = np.zeros(2)

    def set_state_from_flattened(self, state):
        self.raw_data.qpos[:], self.raw_data.qvel[:] = state[1:3], state[3:5]

    def forward(self):
        self.xpos = self.raw_data.qpos.copy()


@pytest.mark.parametrize("wrapped", [True, False])
def test_the_observation_after_a_step_is_the_pose_one_timestep_before_the_state(monkeypatch, wrapped):
    import sys
    import types

    def integrate(model, qpos, qvel, dt):
        assert model.opt.timestep == 0.002
        qpos += qvel * dt                                         # in place, as mujoco.mj_integratePos

    monkeypatch.setitem(sys.modules, "mujoco", types.SimpleNamespace(mj_integratePos=integrate))
    sim = FakeSim(wrapped)
    env = types.SimpleNamespace(env=types.SimpleNamespace(sim=sim), get_observation=lambda: {"pose": sim.xpos.copy()})
    restorer = object.__new__(rr.EnvStateRestorer)
    restorer.env = env
    obs = restorer.observe_after_step(np.array([0.0, 1.0, 2.0, 0.5, -1.0]))
    assert np.allclose(obs["pose"], [1.0 - 0.002 * 0.5, 2.0 + 0.002 * 1.0])
    assert np.allclose(sim.raw_data.qvel, [0.5, -1.0])            # the velocities are those of the state


def test_rerender_command_names_the_high_resolution_dataset_and_its_source(tmp_path, monkeypatch):
    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    plain = resolved(compose("rerender", ["task=stack_three"]))
    cond = "mimicgen/stack_three/ours/official/none"
    assert plain["source"] == f"{tmp_path}/datasets/{cond}/hub_baseline/image/n1000_seed0.hdf5"
    assert plain["output"] == f"{tmp_path}/datasets/{cond}/hub_baseline_highres/image_highres/n1000_seed0.hdf5"
    assert plain["observation"]["image_size"] == [224, 224] and plain["observation"]["cameras"] == CAMERAS
    assert (plain["renderer"], plain["verify"]["max_mean_abs_diff"], plain["verify"]["demos"]) == ("egl", 3.0, None)
    skillmix = resolved(compose("rerender", ["task=square", "selection=ours", "method=skillmix", "generation=hub_highres"]))
    assert skillmix["source"].endswith("/datasets/mimicgen/square/ours/ours/skillmix/hub/image/n1000_seed0.hdf5")
    assert skillmix["output"].endswith("/datasets/mimicgen/square/ours/ours/skillmix/hub_highres/image_highres/n1000_seed0.hdf5")
    # the output is the dataset the same choices train on and evaluate with, apart from every 84x84 path
    train = resolved(compose("train", ["task=stack_three", "scene=ours", "generation=hub_baseline_highres", "observation=image_highres",
                                       "policy=pi05", "seed=202601"]))
    assert train["dataset"]["path"] == plain["output"]
    assert train["output"] == f"{tmp_path}/runs/{cond}/hub_baseline_highres/image_highres/pi05/seed202601"
    assert train["observation"]["kind"] == "image" and train["training"]["by_policy"]["pi05"][train["observation"]["kind"]]["batch_size"] == 16
    evaluation = resolved(compose("eval", ["task=stack_three", "observation=image_highres", "checkpoint=/c"]))
    assert evaluation["observation"]["image_size"] == [224, 224] and evaluation["task"]["horizon"] == 600
    for name, kind in (("image", "image"), ("low_dim", "low_dim")):
        assert resolved(compose("train", ["task=square", f"observation={name}"]))["observation"]["kind"] == kind


def test_high_resolution_hub_datasets_are_fetched_from_their_own_repositories(tmp_path, monkeypatch):
    from tmg.data import dataset as ds

    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    for overrides, repo in ((["selection=official", "method=none", "generation=hub_baseline_highres"], "Mayfull/Mimicgen-official-highresolution"),
                            (["selection=ours", "method=skillmix", "generation=hub_highres"], "Mayfull/Mimicgen-skillmix-highresolution")):
        plain = resolved(compose("dataset", ["task=stack_three", "scene=ours", "observation=image_highres", *overrides]))
        hub = plain["generation"]["hub"]
        assert (hub["repo_id"], hub["filename"], hub["made_with"]["observation"]) == (repo, "stack_three.hdf5", "image_highres")
        assert f"/{plain['generation']['name']}/image_highres/n1000_seed0.hdf5" in plain["output"]
        # the 84x84 observation is refused before anything is downloaded
        low = resolved(compose("dataset", ["task=stack_three", "scene=ours", "observation=image", *overrides]))
        with pytest.raises(ds.DatasetError, match="'observation': 'image'"):
            ds.fetch_hub_dataset(low, tmp_path / "x.hdf5", download=lambda **kw: pytest.fail("downloaded"))


def test_rerender_command_refuses_a_process_without_the_configured_renderer(tmp_path, monkeypatch):
    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    monkeypatch.delenv("TMG_RENDER", raising=False)
    cfg = compose("rerender", ["task=stack_three"])
    with pytest.raises(rr.RerenderError, match="renders with None"):
        rr.rerender(cfg)
    monkeypatch.setenv("TMG_RENDER", "egl")
    with pytest.raises(FileNotFoundError, match="hub_baseline/image/n1000_seed0.hdf5"):
        rr.rerender(cfg)
    source = make_source(Path(resolved(cfg)["source"]), demos=1)
    with h5py.File(source, "a") as f:
        f["data"].attrs["cameras"] = json.dumps(["agentview"])
    with pytest.raises(rr.RerenderError, match="stores the cameras"):
        rr.rerender(cfg)


def _published(tmp_path, demos=1000):
    """A stand-in for a published <task>.hdf5 with ``demos`` demonstrations."""
    path = tmp_path / "published.hdf5"
    with h5py.File(path, "w") as f:
        for j in range(demos):
            f.create_group(f"data/demo_{j}")
    return path


@pytest.mark.parametrize("generation,observation,repo", [("hub", "image", "Mayfull/Mimicgen-skillmix"),
                                                         ("hub_highres", "image_highres", "Mayfull/Mimicgen-skillmix-highresolution")])
@pytest.mark.parametrize("task,selection,method", [("square", "ours", "skillmix"),
                                                   ("stack_three", "nearest", "skillmix_nearest")])
def test_the_skillmix_hub_files_are_fetched_under_the_names_of_their_task(tmp_path, monkeypatch, generation, observation,
                                                                           repo, task, selection, method):
    """hub and hub_highres: <task>.hdf5 of the SkillMix repositories, filed under the selection and method the task's file
    was made with (the task config's hub_skillmix; selection ours and method skillmix without one). Any other selection,
    method or observation is refused before anything is downloaded, since the download would be filed under those names."""
    from tmg.data import dataset as ds

    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    ours = ["scene=ours", f"selection={selection}", f"method={method}", f"generation={generation}"]
    plain = resolved(compose("dataset", [f"task={task}", f"observation={observation}", *ours]))
    hub = plain["generation"]["hub"]
    assert (hub["repo_id"], hub["filename"], hub["revision"]) == (repo, f"{task}.hdf5", None)
    assert (hub["made_with"]["selection"], hub["made_with"]["method"]) == (selection, method)
    assert plain["output"].endswith(
        f"/datasets/mimicgen/{task}/ours/{selection}/{method}/{generation}/{observation}/n1000_seed0.hdf5")
    published, calls = _published(tmp_path), []
    summary = ds.fetch_hub_dataset(plain, Path(plain["output"]), download=lambda **kw: calls.append(kw) or str(published))
    assert calls == [{"repo_id": repo, "filename": f"{task}.hdf5", "repo_type": "dataset", "revision": None}]
    assert summary["demos"] == 1000 and (summary["method"], summary["generation"]) == (method, generation)
    other_selection, other_method = ("nearest", "skillmix_nearest") if selection == "ours" else ("ours", "skillmix")
    for wrong, refused in (([f"selection={other_selection}", f"method={method}"], f"'selection': '{other_selection}'"),
                           ([f"selection={selection}", f"method={other_method}"], f"'method': '{other_method}'"),
                           (["selection=official", "method=none"], "'selection': 'official'")):
        other = resolved(compose("dataset", [f"task={task}", "scene=ours", f"observation={observation}",
                                             f"generation={generation}", *wrong]))
        with pytest.raises(ds.DatasetError, match=refused):
            ds.fetch_hub_dataset(other, tmp_path / "x.hdf5", download=lambda **kw: pytest.fail("downloaded"))
    low = resolved(compose("dataset", [f"task={task}", "observation=low_dim", *ours]))
    with pytest.raises(ds.DatasetError, match="'observation': 'low_dim'"):
        ds.fetch_hub_dataset(low, tmp_path / "x.hdf5", download=lambda **kw: pytest.fail("downloaded"))


def test_no_generation_names_the_separate_skillmix_nearest_repository():
    """2026-12-19: the Stack Three SkillMix-nearest file is the Stack Three file of hub and hub_highres; the repository
    Mayfull/Mimicgen-skillmix_nearest-highresolution is no longer named by any generation config."""
    generations = Path(__file__).resolve().parents[2] / "configs/experiment/generation"
    named = [p.name for p in generations.glob("*.yaml") if "skillmix_nearest-highresolution" in p.read_text()]
    assert generations.is_dir() and not named

# the commits of Mayfull/Mimicgen-official-highresolution per task (Hub file history, 2026-12-04): the first file of each
# task, and the regenerated file that replaced five of them in place
ORIGINAL = {"coffee": "cad864f63e8f4b44f1d7cda62a8ebb9e55041fb4", "stack_three": "8fe77b22377a7b305fe41021b9032bd9d837a5d1",
            "threading": "85bc8ab81e5f2ffb174ecbc9e543aebda4c0f528",
            "three_piece_assembly": "edd33bd923751da40504b6e1df9fbf56e421db70",
            "square": "1d89766b8b75efe15367a782ecef6eb7505967f9", "hammer_cleanup": "3e159420f51da0f278326bf1799e81b689d5560d",
            "mug_cleanup": "3bb653e6af9f5762d7a0ba039d04d11c2876eb1b"}
REGENERATED = {"square": "1d89766b8b75efe15367a782ecef6eb7505967f9", "stack_three": "5a06872607a9632f0b74e5960ecb09b937d22e51",
               "coffee": "16388191de943608ce6d69cbc2d1ec2b2ddcfa27", "threading": "b22a1f4f09182ad88bc00fdda4e262316eba6161",
               "three_piece_assembly": "80be4286b2f028a81cad39175e8098bd20340ced"}


@pytest.mark.parametrize("generation,pins", [("hub_baseline_highres", ORIGINAL), ("hub_baseline_highres_regen", REGENERATED)])
def test_the_official_highres_files_are_fetched_at_their_pinned_commits(tmp_path, monkeypatch, generation, pins):
    """hub_baseline_highres fetches the first file of every task (the runs before the regeneration stay reproducible),
    hub_baseline_highres_regen the regenerated file of each regenerated task, in a folder of its own; the same task
    resolves to different commits where its file was replaced."""
    from tmg.data import dataset as ds

    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    published = _published(tmp_path)
    for task, commit in pins.items():
        base = ["scene=ours", "selection=official", "method=none", "observation=image_highres", f"generation={generation}"]
        plain = resolved(compose("dataset", [f"task={task}", *base]))
        assert dict(plain["generation"]["hub"]["revisions"]) == pins
        assert plain["output"].endswith(f"/datasets/mimicgen/{task}/ours/official/none/{generation}/image_highres/n1000_seed0.hdf5")
        calls = []
        summary = ds.fetch_hub_dataset(plain, tmp_path / task / "out.hdf5", download=lambda **kw: calls.append(kw) or str(published))
        assert calls == [{"repo_id": "Mayfull/Mimicgen-official-highresolution", "filename": f"{task}.hdf5",
                          "repo_type": "dataset", "revision": commit}]
        assert summary["hub"]["revision"] == commit
    # a revision on the command line as well is ambiguous and refused
    both = resolved(compose("dataset", ["task=square", "scene=ours", "selection=official", "method=none",
                                        "observation=image_highres", f"generation={generation}", "generation.hub.revision=main"]))
    with pytest.raises(ds.DatasetError, match="both set"):
        ds.fetch_hub_dataset(both, tmp_path / "x.hdf5", download=lambda **kw: pytest.fail("downloaded"))


def test_the_replaced_tasks_differ_between_the_two_generations():
    assert {t for t in REGENERATED if REGENERATED[t] != ORIGINAL[t]} == {"stack_three", "coffee", "threading", "three_piece_assembly"}
    assert set(ORIGINAL) - set(REGENERATED) == {"hammer_cleanup", "mug_cleanup"}            # never regenerated


@pytest.mark.parametrize("generation,task", [("hub_baseline_highres_regen", "hammer_cleanup"),
                                             ("hub_baseline_highres_regen", "mug_cleanup"),
                                             ("hub_baseline_highres", "pick_place")])
def test_a_task_without_a_pinned_commit_is_refused(tmp_path, monkeypatch, generation, task):
    from tmg.data import dataset as ds

    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    plain = resolved(compose("dataset", ["task=square", "scene=ours", "selection=official", "method=none",
                                         "observation=image_highres", f"generation={generation}"]))
    plain["task"]["name"] = task                    # a task the generator may not have: the pin table alone decides
    with pytest.raises(ds.DatasetError, match=f"pins no commit for task '{task}'"):
        ds.fetch_hub_dataset(plain, tmp_path / "x.hdf5", download=lambda **kw: pytest.fail("downloaded"))
    assert ds.hub_revision({"repo_id": "r", "revision": "abc"}, task) == "abc"            # a repository without revisions
