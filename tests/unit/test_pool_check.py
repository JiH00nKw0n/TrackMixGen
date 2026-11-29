"""``tmg check_pool`` (``tmg.data.pool_check``) on small synthetic pools of both layouts: camera frames inside the
generator's demonstration file and camera frames in ``records/images_%06d.npz``."""
import json
from dataclasses import replace

import h5py
import numpy as np
import pytest
from omegaconf import OmegaConf

from tmg.cli import main
from tmg.config import compose, resolved
from tmg.core.chunks import CHUNK_DONE, CHUNKS_DIR, POOL_DONE, read_json, write_json
from tmg.core.records import ATTEMPTS_JSONL, IMAGES_FORMAT, NPZ_FORMAT, RECORD_ERROR, RECORDS_DIR, record_file
from tmg.data.dataset import DatasetError, DemoLayout
from tmg.data.pool_check import (
    CHECKS,
    LISTED_PROBLEMS,
    SANITY_VERDICT,
    check_pool,
    compare_reference,
    inspect_pool,
)
from tmg.generation.generators import make_generator

IN_FILE = DemoLayout(demo_glob="*/demo.hdf5", image_key="{cam}_image")
IN_RECORDS = DemoLayout(demo_glob="generated.hdf5", image_key="{cam}", states_key=None, labels_from_records=True,
                        images_from_records=True)
CAMERAS = ["front", "wrist"]
OBSERVATION = {"name": "image", "cameras": CAMERAS, "image_size": [8, 8]}


def make_pool(pool, layout, cameras=CAMERAS, *, attempts=4, size=(8, 8), seed=0, frames_of=None):
    """A finished one-chunk pool whose even attempts succeed, written the way ``layout`` says a generator keeps it: the
    demonstration file lists the successes in order, the records hold every attempt, and each success's camera frames
    (``frames_of(camera, steps)``, random uint8 of ``size`` by default) are in the demonstration file's ``obs`` group or in
    ``records/images_%06d.npz``."""
    rng = np.random.default_rng(seed)
    frames_of = frames_of or (lambda cam, n: rng.integers(0, 255, size=(n, *size, 3), dtype=np.uint8))
    chunk = pool / CHUNKS_DIR / "seed1"
    records = chunk / RECORDS_DIR
    records.mkdir(parents=True)
    demo_file = chunk / layout.demo_glob.replace("*", "experiment")
    demo_file.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    with h5py.File(demo_file, "w") as f:
        data = f.create_group("data")
        for a in range(attempts):
            n, success = 3 + a, a % 2 == 0
            np.savez(record_file(records, NPZ_FORMAT, a), w_pos=np.zeros((n, 1, 3), np.float32))
            lines.append({"attempt": a, "success": success, "n_steps": n, "npz": NPZ_FORMAT % a, "src_demo_inds": [0]})
            if not success:
                continue
            g = data.create_group(f"demo_{a // 2}")
            g.create_dataset(layout.actions_key, data=np.zeros((n, 7)))
            obs = g.create_group("obs")
            frames = {cam: frames_of(cam, n) for cam in cameras}
            if layout.images_from_records:
                np.savez(record_file(records, IMAGES_FORMAT, a), **frames)
            else:
                for cam, arr in frames.items():
                    obs.create_dataset(layout.image_key.format(cam=cam), data=arr)
    (records / ATTEMPTS_JSONL).write_text("".join(json.dumps(line) + "\n" for line in lines))
    write_json(chunk / CHUNK_DONE, {"ok": True, "attempts": attempts, "successes": (attempts + 1) // 2})
    write_json(pool / POOL_DONE, {"attempts": attempts})
    return pool


def failed(report):
    """Names of the checks of a report that did not pass."""
    return sorted(name for name, check in report["checks"].items() if not check["ok"])


@pytest.mark.parametrize("layout, frames_in", [(IN_FILE, "demonstration file"), (IN_RECORDS, "records")])
def test_both_layouts_pass_and_report_the_frames_the_dataset_step_would_read(tmp_path, layout, frames_in):
    pool = make_pool(tmp_path / "pool", layout)
    report = inspect_pool(pool, layout=layout, observation=OBSERVATION, sample=None)
    assert report["ok"] and failed(report) == [] and set(report["checks"]) == set(CHECKS)
    assert report["chunks"] == {"finished": 1, "unfinished": []} and report["pool_done"]
    assert (report["attempts"], report["successes"], report["chunk_errors"]) == (4, 2, [])
    assert report["record_versions"] == {"1": 4}                      # lines without record_version count as version 1
    assert report["cameras"] == CAMERAS and report["image_size"] == [8, 8] and report["frames_in"] == frames_in
    assert [(d["demo_key"], d["attempt"], d["n_steps"]) for d in report["sampled"]] == [("demo_0", 0, 3), ("demo_1", 2, 5)]
    for demo in report["sampled"]:
        assert list(demo["cameras"]) == CAMERAS
        for cam, stats in demo["cameras"].items():
            assert stats["key"] == layout.image_key.format(cam=cam) and stats["shape"] == [demo["n_steps"], 8, 8, 3]
            assert stats["dtype"] == "uint8" and stats["std"] > 0 and 0 < stats["mean"] < 255
            assert stats["resized_by_dataset"] is False
    json.dumps(report)                                                 # the report is plain JSON
    assert len(inspect_pool(pool, layout=layout, observation=OBSERVATION, sample=1)["sampled"]) == 1


@pytest.mark.parametrize("layout", [IN_FILE, IN_RECORDS])
def test_a_missing_camera_fails(tmp_path, layout):
    pool = make_pool(tmp_path / "pool", layout, cameras=["front"])
    report = inspect_pool(pool, layout=layout, observation=OBSERVATION, sample=None)
    assert not report["ok"] and failed(report) == ["cameras_present"]
    assert len(report["checks"]["cameras_present"]["problems"]) == 2 and "camera wrist not in" in report["checks"]["cameras_present"]["problems"][0]
    assert list(report["sampled"][0]["cameras"]) == ["front"]          # what was read before the missing camera


def test_a_success_without_its_recorded_frames_fails_even_when_it_is_not_sampled(tmp_path):
    pool = make_pool(tmp_path / "pool", IN_RECORDS, attempts=8)
    record_file(pool / CHUNKS_DIR / "seed1" / RECORDS_DIR, IMAGES_FORMAT, 6).unlink()
    report = inspect_pool(pool, layout=IN_RECORDS, observation=OBSERVATION, sample=None)
    assert failed(report) == ["cameras_present", "frames_for_every_success"]
    assert report["checks"]["frames_for_every_success"]["problems"] == ["seed1 attempt 6: no images_000006.npz"]
    assert report["checks"]["cameras_present"]["problems"] == ["seed1/demo_3: no recorded images images_000006.npz"]
    sampled = [inspect_pool(pool, layout=IN_RECORDS, observation=OBSERVATION, sample=1, seed=s) for s in range(8)]
    assert all(failed(r)[-1] == "frames_for_every_success" for r in sampled)
    assert any(failed(r) == ["frames_for_every_success"] for r in sampled)     # the draw missed attempt 6: still reported
    # the same pool read as a layout with the frames in the demonstration file has no such requirement (and no frames)
    report = inspect_pool(pool, layout=replace(IN_RECORDS, images_from_records=False), observation=OBSERVATION)
    assert failed(report) == ["cameras_present"] and "camera front not in the pool" in report["checks"]["cameras_present"]["problems"][0]


@pytest.mark.parametrize("layout", [IN_FILE, IN_RECORDS])
def test_frame_size_follows_the_dataset_step(tmp_path, layout):
    """Stored frames smaller than image_size fail; larger ones pass and are marked as resized by the dataset step."""
    small = inspect_pool(make_pool(tmp_path / "small", layout, size=(4, 8)), layout=layout, observation=OBSERVATION, sample=1)
    assert failed(small) == ["frame_size"]
    assert small["checks"]["frame_size"]["problems"][0].endswith("front: frames are 4x8, smaller than image_size 8x8")
    large = inspect_pool(make_pool(tmp_path / "large", layout, size=(16, 16)), layout=layout, observation=OBSERVATION, sample=1)
    assert large["ok"] and all(s["resized_by_dataset"] and s["shape"][1:3] == [16, 16] for s in large["sampled"][0]["cameras"].values())
    unsized = inspect_pool(tmp_path / "small", layout=layout, observation={"cameras": CAMERAS, "image_size": None}, sample=1)
    assert unsized["ok"] and unsized["image_size"] is None            # no configured size: nothing to compare with


def test_blank_and_non_uint8_frames_fail(tmp_path):
    blank = make_pool(tmp_path / "blank", IN_RECORDS, frames_of=lambda cam, n: np.full((n, 8, 8, 3), 7 if cam == "front" else 0, np.uint8))
    report = inspect_pool(blank, layout=IN_RECORDS, observation=OBSERVATION, sample=1)
    assert failed(report) == ["frames_not_blank"] and len(report["checks"]["frames_not_blank"]["problems"]) == 2
    assert report["sampled"][0]["cameras"]["front"]["mean"] == 7.0 and report["sampled"][0]["cameras"]["front"]["std"] == 0.0
    floats = make_pool(tmp_path / "floats", IN_FILE, frames_of=lambda cam, n: np.random.default_rng(0).random((n, 8, 8, 3)))
    report = inspect_pool(floats, layout=IN_FILE, observation=OBSERVATION, sample=1)
    assert failed(report) == ["frame_format"] and "float64" in report["checks"]["frame_format"]["problems"][0]


def test_pool_chunk_and_record_checks(tmp_path):
    pool = make_pool(tmp_path / "pool", IN_FILE)
    chunk = pool / CHUNKS_DIR / "seed1"
    records = chunk / RECORDS_DIR
    kw = {"layout": IN_FILE, "observation": OBSERVATION, "sample": 1}
    # record version: reported always, checked only when required
    assert failed(inspect_pool(pool, require_record_version=3, **kw)) == ["record_version"]
    lines = [json.loads(line) for line in (records / ATTEMPTS_JSONL).read_text().splitlines()]
    (records / ATTEMPTS_JSONL).write_text("".join(json.dumps({**line, "record_version": 3}) + "\n" for line in lines))
    report = inspect_pool(pool, require_record_version=3, **kw)
    assert report["ok"] and report["record_versions"] == {"3": 4}
    assert inspect_pool(pool, require_record_version=1, **kw)["checks"]["record_version"]["problems"] == [
        "4 attempt records have version 3, required 1"]
    # sanity errors an adapter put into the chunk result, and records that do not validate
    write_json(chunk / CHUNK_DONE, {**read_json(chunk / CHUNK_DONE), SANITY_VERDICT: {"errors": ["7 of 9 attempts unreached"], "warnings": ["w"]}})
    report = inspect_pool(pool, **kw)
    assert failed(report) == ["chunk_records"] and report["chunk_errors"] == ["seed1: 7 of 9 attempts unreached"]
    write_json(chunk / CHUNK_DONE, {"ok": True, "attempts": 4})
    record_file(records, NPZ_FORMAT, 1).unlink()
    assert "missing step arrays" in inspect_pool(pool, **kw)["chunk_errors"][0]
    np.savez(record_file(records, NPZ_FORMAT, 1), w_pos=np.zeros((4, 1, 3), np.float32))
    (records / RECORD_ERROR).write_text("{}")
    assert "record writing failed" in inspect_pool(pool, **kw)["chunk_errors"][0]
    (records / RECORD_ERROR).unlink()
    # an unfinished pool: no DONE.json, a chunk folder without its marker
    (pool / POOL_DONE).unlink()
    (pool / CHUNKS_DIR / "seed2").mkdir()
    report = inspect_pool(pool, **kw)
    assert failed(report) == ["pool_finished"] and not report["pool_done"] and report["chunks"] == {"finished": 1, "unfinished": ["seed2"]}
    assert report["checks"]["pool_finished"]["problems"] == [f"no {POOL_DONE}", "unfinished chunks: ['seed2']"]


def test_demos_that_disagree_with_the_records_and_pools_without_successes_fail(tmp_path):
    pool = make_pool(tmp_path / "pool", IN_FILE)
    with h5py.File(pool / CHUNKS_DIR / "seed1" / "experiment" / "demo.hdf5", "a") as f:
        del f["data"]["demo_1"]
    report = inspect_pool(pool, layout=IN_FILE, observation=OBSERVATION)
    assert failed(report) == ["demos_match_records"] and report["sampled"] == []
    assert "has 1 demos, records list 2 successes" in report["checks"]["demos_match_records"]["problems"][0]
    empty = make_pool(tmp_path / "empty", IN_RECORDS, attempts=0)
    report = inspect_pool(empty, layout=IN_RECORDS, observation=OBSERVATION)
    assert failed(report) == ["has_successes"] and (report["attempts"], report["successes"]) == (0, 0)


def test_problem_lists_are_capped(tmp_path):
    pool = make_pool(tmp_path / "pool", IN_RECORDS, attempts=2 * LISTED_PROBLEMS + 6)
    for path in (pool / CHUNKS_DIR / "seed1" / RECORDS_DIR).glob("images_*.npz"):
        path.unlink()
    check = inspect_pool(pool, layout=IN_RECORDS, observation=OBSERVATION, sample=0)["checks"]["frames_for_every_success"]
    assert not check["ok"] and len(check["problems"]) == LISTED_PROBLEMS + 1 and check["problems"][-1] == "... and 3 more"


def _command(tmp_path, monkeypatch, generator, task, *overrides):
    """The composed ``check_pool`` config of a real generator and task, and a synthetic pilot pool in that generator's
    layout (its adapter's ``demo_layout()``) with the task's cameras and image size."""
    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    args = [f"generator={generator}", f"task={task}", f"paths.root={tmp_path}", *overrides]
    plain = resolved(compose("check_pool", args))
    layout = DemoLayout.from_mapping(make_generator(plain).demo_layout())
    pool = make_pool(tmp_path / plain["pool"].split(f"{tmp_path}/")[1], layout, plain["task"]["cameras"],
                     size=tuple(plain["task"]["image_size"]))
    return args, plain, layout, pool


@pytest.mark.parametrize("generator, task, in_records", [("mimicgen", "square", False), ("softmimicgen", "rope", False),
                                                         ("dexmimicgen", "microwave", True)])
def test_command_reads_each_generator_through_its_own_layout(tmp_path, monkeypatch, capsys, generator, task, in_records):
    args, plain, layout, pool = _command(tmp_path, monkeypatch, generator, task)
    assert layout.images_from_records is in_records and plain["pool"].endswith(f"/{generator}/{task}/ours/official/none/pilot50")
    assert main(["check_pool", *args]) == 0
    printed = json.loads(capsys.readouterr().out)
    written = read_json(pool / "POOL_CHECK.json")
    assert printed == written and written["ok"] and written["reference"] is None
    assert (written["generator"], written["task"], written["observation"]) == (generator, task, "image")
    assert written["cameras"] == plain["task"]["cameras"] and written["image_size"] == plain["task"]["image_size"]
    assert written["frames_in"] == ("records" if in_records else "demonstration file")
    assert list(written["sampled"][0]["cameras"]) == plain["task"]["cameras"]
    # the same pool without one success's frames: exit code 1
    if in_records:
        record_file(pool / CHUNKS_DIR / "seed1" / RECORDS_DIR, IMAGES_FORMAT, 2).unlink()
    else:
        with h5py.File(next((pool / CHUNKS_DIR / "seed1").glob(layout.demo_glob)), "a") as f:
            del f["data"]["demo_1"]["obs"][layout.image_key.format(cam=plain["task"]["cameras"][0])]
    assert main(["check_pool", *args, "output=null"]) == 1
    assert "cameras_present" in failed(json.loads(capsys.readouterr().out)) and read_json(pool / "POOL_CHECK.json")["ok"]


def test_reference_config_must_have_the_same_camera_settings(tmp_path, monkeypatch, capsys):
    args, plain, _, _ = _command(tmp_path, monkeypatch, "dexmimicgen", "microwave")
    # the reference is a resolved config of another command (a full pool's): only the camera settings are compared
    same = resolved(compose("generate", ["generator=dexmimicgen", "task=microwave", "scene=ours", "generation=pool_isaac", f"paths.root={tmp_path}"]))
    (tmp_path / "same.yaml").write_text(OmegaConf.to_yaml(OmegaConf.create(same)))
    report = check_pool(compose("check_pool", [*args, f"reference_config={tmp_path / 'same.yaml'}"]))
    assert report["ok"] and report["checks"]["reference_cameras"] == {"ok": True, "problems": []}
    assert report["reference"]["differences"] == {} and report["reference"]["keys"] == plain["reference_keys"]
    same["task"]["image_size"] = [84, 84]
    same["generation"]["protocol"]["camera_names"] = ["other_cam"]
    (tmp_path / "other.yaml").write_text(OmegaConf.to_yaml(OmegaConf.create(same)))
    capsys.readouterr()
    assert main(["check_pool", *args, f"reference_config={tmp_path / 'other.yaml'}"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert failed(report) == ["reference_cameras"]
    assert report["reference"]["differences"] == {
        "task.image_size": {"pool": [128, 128], "reference": [84, 84]},
        "generation.protocol.camera_names": {"pool": ["robot_pov_cam_rgb"], "reference": ["other_cam"]}}
    assert compare_reference({"task": {}}, tmp_path / "same.yaml", ["task.absent", "nothing.at.all"])["differences"] == {}
    with pytest.raises(DatasetError, match="reference config .* does not exist"):
        check_pool(compose("check_pool", [*args, f"reference_config={tmp_path / 'missing.yaml'}"]))
    with pytest.raises(DatasetError, match="pool .* does not exist"):
        check_pool(compose("check_pool", [*args, f"pool={tmp_path / 'nowhere'}"]))
