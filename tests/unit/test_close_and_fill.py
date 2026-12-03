"""Closing the unfinished chunks of a stopped pool (``tmg close_chunks``), drawing a dataset from a pool and its fill pool
(``select_from``) and the duplicate check across source pools, on small synthetic chunks written the way an Isaac Lab
generator writes them (``generated.hdf5`` with per-step ``states``, records with labels and images per attempt)."""
from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path

import h5py
import numpy as np
import pytest
from omegaconf import OmegaConf

from tests.unit.test_runner import FakeGenerator
from tmg.core.chunks import (
    CHUNK_DONE,
    CHUNK_SPEC,
    CHUNKS_DIR,
    POOL_DONE,
    RESOLVED_CONFIG,
    Chunk,
    plan_of,
    read_json,
    write_json,
)
from tmg.core.records import (
    ATTEMPTS_JSONL,
    IMAGES_FORMAT,
    LABELS_FORMAT,
    NPZ_FORMAT,
    RECORDS_DIR,
    record_file,
    validate_records,
)
from tmg.data.dataset import (
    DatasetError,
    DemoLayout,
    candidates,
    pool_candidates,
    select,
    source_pools,
    source_settings_differences,
    write_dataset,
)
from tmg.data.duplicates import DuplicateCheck, first_state
from tmg.generation import close_chunks as close
from tmg.generation import runner

LAYOUT = DemoLayout(demo_glob="generated.hdf5", image_key="{cam}", states_key=None, labels_from_records=True,
                    images_from_records=True, replay_groups=("initial_state", "states"), per_step_groups=("states",))
CAM = "head"


def steps(attempt: int) -> int:
    return 4 + attempt % 3


def write_attempt(f: h5py.File | None, records: Path, attempt: int, k: int, success: bool, base: float, *,
                  truncated: bool = False) -> dict:
    """One attempt: its record files and, for a success, demo ``demo_<k>`` of the demonstration file (``truncated``: the
    demo as a killed process leaves it, actions short and no ``states``)."""
    n = steps(attempt)
    value = base + attempt
    np.savez(record_file(records, NPZ_FORMAT, attempt), w_pos=np.full((n, 1, 3), value, np.float32), eef_names=np.array(["a"]),
             seg_sub=np.array([0], np.int16), seg_of_step=np.zeros(n, np.int16))
    np.savez(record_file(records, LABELS_FORMAT, attempt), actions_executed=np.full((n, 7), value, np.float32),
             actions_pre_noise=np.full((n, 7), value, np.float32))
    np.savez(record_file(records, IMAGES_FORMAT, attempt), **{CAM: np.full((n, 4, 4, 3), attempt % 255, np.uint8)})
    if success and f is not None:
        g = f["data"].create_group(f"demo_{k}")
        g.attrs["num_samples"] = n
        g.create_dataset("actions", data=np.arange((n - 2 if truncated else n) * 7, dtype=np.float32).reshape(-1, 7) + value)
        g.create_dataset("initial_state/articulation/robot/joint_position", data=np.full((1, 3), value))
        if not truncated:
            g.create_dataset("states/articulation/robot/joint_position", data=np.arange(n * 3, dtype=np.float64).reshape(n, 3) + value)
            g.create_dataset("states/rigid_object/bottle/root_pose", data=np.full((n, 7), value))
    return {"attempt": attempt, "success": success, "n_steps": n, "npz": NPZ_FORMAT % attempt, "src_demo_inds": [0]}


def write_chunk(folder: Path, outcomes: str, *, base: float = 0.0, truncated_last: bool = False, unexported: int = 0,
                cut_line: bool = False, done: bool = False) -> list[dict]:
    """A chunk whose attempts succeed where ``outcomes`` has ``s`` (``"sfss"``). ``truncated_last``: the last success's demo
    is cut off mid-write; ``unexported``: that many last successes have a record but no demo; ``cut_line``: a half line
    follows the last attempt line; ``done``: the runner finished the chunk (``CHUNK_DONE.json``)."""
    records = folder / RECORDS_DIR
    records.mkdir(parents=True, exist_ok=True)
    successes = [i for i, o in enumerate(outcomes) if o == "s"]
    lines = []
    with h5py.File(folder / "generated.hdf5", "w") as f:
        f.create_group("data").attrs["total"] = 0
        for attempt, outcome in enumerate(outcomes):
            k = successes.index(attempt) if outcome == "s" else -1
            exported = outcome == "s" and k < len(successes) - unexported
            lines.append(write_attempt(f if exported else None, records, attempt, k, outcome == "s", base,
                                       truncated=truncated_last and attempt == successes[-1]))
        f["data"].attrs["total"] = sum(f["data"][k]["actions"].shape[0] for k in f["data"])
    text = "".join(json.dumps(line) + "\n" for line in lines) + ('{"attempt": 99, "succ' if cut_line else "")
    (records / ATTEMPTS_JSONL).write_text(text)
    if done:
        write_json(folder / CHUNK_DONE, {"ok": True, "chunk": folder.name, "attempts": len(lines), "successes": len(successes)})
    return lines


def close_one(folder: Path, **kwargs) -> dict:
    return close.close_chunk(folder, LAYOUT, reason="server outage", idle_seconds=0, **kwargs)


def spec_file(folder: Path, attempts: int = 4):
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / CHUNK_SPEC, {"chunk": {"index": 0, "seed": 1, "attempts": attempts}, "protocol": {"guarantee": True},
                                     "records_dir": str(folder / RECORDS_DIR)})


# ---- closing one chunk -----------------------------------------------------------------------------------------------------
def test_a_truncated_last_episode_is_dropped_with_its_record_and_the_originals_are_kept(tmp_path):
    folder = tmp_path / "seed1"
    spec_file(folder, attempts=6)
    lines = write_chunk(folder, "sfsfsfs", truncated_last=True, cut_line=True)          # successes at 0, 2, 4, 6
    result = close_one(folder)
    closed = result["closed_early"]
    assert (closed["target"], closed["target_counts"], closed["successes"], closed["reason"]) == (6, "successes", 3, "server outage")
    assert closed["first_not_intact"]["demo_key"] == "demo_3" and closed["first_not_intact"]["attempt"] == 6
    assert any("missing ['states']" in p for p in closed["first_not_intact"]["problems"])
    assert (closed["attempts_kept"], closed["attempts_dropped"], closed["successes_dropped"], closed["last_line_cut_off"]) == (6, 2, 1, True)
    assert closed["originals"] == ["generated.hdf5.before_close", "records/attempts.jsonl.before_close"]
    assert result["attempts"] == 6 and result["successes"] == 3 and read_json(folder / CHUNK_DONE) == result
    # the cleaned file: three intact demos copied unchanged, total recomputed; the original untouched
    with h5py.File(folder / "generated.hdf5", "r") as f, h5py.File(folder / "generated.hdf5.before_close", "r") as g:
        assert list(f["data"]) == ["demo_0", "demo_1", "demo_2"] and len(g["data"]) == 4
        assert f["data"].attrs["total"] == sum(steps(a) for a in (0, 2, 4))
        np.testing.assert_array_equal(f["data/demo_1/states/articulation/robot/joint_position"][()],
                                      g["data/demo_1/states/articulation/robot/joint_position"][()])
    # the records: the lines before the dropped success, so the dataset step's checks pass
    assert [r["attempt"] for r in close.read_attempt_lines(folder / RECORDS_DIR / ATTEMPTS_JSONL)[0]] == [0, 1, 2, 3, 4, 5]
    assert validate_records(folder / RECORDS_DIR, 6)["ok"]
    assert (folder / RECORDS_DIR / "attempts.jsonl.before_close").read_text().count("\n") == len(lines)


def test_successes_without_a_demo_and_demos_without_a_record_are_both_cut(tmp_path):
    folder = tmp_path / "seed1"
    spec_file(folder)
    write_chunk(folder, "ssfss", unexported=1)                       # the process died between the record and the export
    closed = close_one(folder)["closed_early"]
    assert closed["successes"] == 3 and closed["first_not_intact"] is None and closed["attempts_kept"] == 4
    more = tmp_path / "seed2"
    spec_file(more)
    write_chunk(more, "sss")
    lines = [json.loads(line) for line in (more / RECORDS_DIR / ATTEMPTS_JSONL).read_text().splitlines()]
    (more / RECORDS_DIR / ATTEMPTS_JSONL).write_text("".join(json.dumps(line) + "\n" for line in lines[:2]))   # export before the record
    assert close_one(more)["closed_early"]["successes"] == 2
    with h5py.File(more / "generated.hdf5", "r") as f:
        assert list(f["data"]) == ["demo_0", "demo_1"]


def test_a_demo_whose_record_files_are_missing_or_short_ends_the_intact_prefix(tmp_path):
    folder = tmp_path / "seed1"
    spec_file(folder)
    write_chunk(folder, "sss")
    record_file(folder / RECORDS_DIR, IMAGES_FORMAT, 1).unlink()
    closed = close_one(folder)["closed_early"]
    assert closed["successes"] == 1 and "images_000001.npz" in closed["first_not_intact"]["problems"][0]


def test_record_trimming_keeps_the_lines_before_the_first_dropped_success():
    lines = [{"attempt": i, "success": o == "s"} for i, o in enumerate("fsffsfs")]
    assert [r["attempt"] for r in close.kept_lines(lines, 0)] == [0]
    assert [r["attempt"] for r in close.kept_lines(lines, 2)] == [0, 1, 2, 3, 4, 5]
    assert close.kept_lines(lines, 3) == lines


def test_closing_is_idempotent_and_a_finished_chunk_is_left_alone(tmp_path):
    folder = tmp_path / "seed1"
    spec_file(folder)
    write_chunk(folder, "sfss", truncated_last=True)
    first = close_one(folder)
    files = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file() and p.name != CHUNK_DONE}
    assert close_one(folder) == {**first, "skipped": "finished already"}          # finished: nothing touched
    (folder / CHUNK_DONE).unlink()                                                 # a close that stopped before its marker
    again = close_one(folder)
    assert again["closed_early"]["successes"] == first["closed_early"]["successes"] == 2
    assert {p: p.read_bytes() for p in folder.rglob("*") if p.is_file() and p.name != CHUNK_DONE}.keys() == files.keys()
    assert (folder / RECORDS_DIR / ATTEMPTS_JSONL).read_bytes() == files[folder / RECORDS_DIR / ATTEMPTS_JSONL]
    (folder / "generated.hdf5").unlink()                                           # stopped between the two renames
    (folder / CHUNK_DONE).unlink()
    assert close_one(folder)["closed_early"]["successes"] == 2 and (folder / "generated.hdf5").exists()
    done = tmp_path / "seed2"
    spec_file(done)
    write_chunk(done, "ss", done=True)
    assert close_one(done)["skipped"] == "finished already" and not (done / "generated.hdf5.before_close").exists()


def test_a_chunk_that_may_still_be_written_is_refused(tmp_path):
    folder = tmp_path / "seed1"
    spec_file(folder)
    write_chunk(folder, "ss")
    with pytest.raises(close.CloseError, match="may still be written"):
        close.close_chunk(folder, LAYOUT, reason="x", idle_seconds=3600)
    assert not (folder / CHUNK_DONE).exists() and not (folder / "generated.hdf5.before_close").exists()
    proc, real = tmp_path / "proc", folder.resolve()
    for pid, cwd in (("4242", real / RECORDS_DIR), ("4243", real.parent)):
        (proc / pid / "fd").mkdir(parents=True)
        (proc / pid / "cmdline").write_bytes(b"python\0-m\0entrypoint\0")
        os.symlink(cwd, proc / pid / "cwd")
    assert close.live_processes(folder, proc) == ["4242 (python -m entrypoint)"]
    os.symlink(real / "generated.hdf5", proc / "4243" / "fd" / "3")
    assert len(close.live_processes(folder, proc)) == 2


# ---- the command: plan, identity check, DONE.json, and the runner keeps the closed chunks ------------------------------------
class LayoutGenerator(FakeGenerator):
    def demo_layout(self):
        return {k: v for k, v in asdict(LAYOUT).items() if k != "sized_images"}


def command_cfg(tmp_path, **extra):
    return OmegaConf.create({
        "pool": str(tmp_path / "pool"), "output": str(tmp_path / "pool"), "generator": {"name": "fake"},
        "task": {"name": "bottle_door"}, "scene": {"name": "ours"}, "method": {"name": "none"},
        "generation": {"name": "full", "attempts": 8, "chunk": 4, "seed_offset": 100, "on_config_change": "error"},
        "cluster": {"workers": 1, "max_workers": 1, "threads_per_worker": 1, "min_free_disk_gib": 0},
        "reason": "server outage", "chunks": None, "min_idle_minutes": 0, **extra})


def test_close_chunks_closes_the_unfinished_chunks_writes_done_and_the_runner_reruns_nothing(tmp_path, monkeypatch):
    from tmg.generation import generators

    monkeypatch.setattr(generators, "make_generator", lambda plain: LayoutGenerator(plain))
    monkeypatch.setattr(runner, "make_generator", lambda plain: LayoutGenerator(plain))
    cfg = command_cfg(tmp_path)
    pool, plain = tmp_path / "pool", OmegaConf.to_container(cfg)
    for index, seed in enumerate((101, 102)):
        folder = pool / CHUNKS_DIR / f"seed{seed}"
        spec = LayoutGenerator(plain).prepare_chunk(Chunk(index, seed, 4), folder)
        write_json(folder / CHUNK_SPEC, asdict(spec))
        write_chunk(folder, "sfsfs" if seed == 101 else "ssfs", base=seed, truncated_last=seed == 102, done=seed == 101)
    out = close.close_chunks(cfg)
    assert out["ok"] and [c["chunk"] for c in out["closed"]] == ["seed102"] and out["skipped"][0]["chunk"] == "seed101"
    done = read_json(pool / POOL_DONE)
    assert done["closed_early"] == ["seed102"] and done["successes"] == 3 + 2 and out["pool_done"]
    # the runner sees two finished chunks of its own plan: nothing deleted, nothing launched
    (pool / POOL_DONE).unlink()
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: pytest.fail("a closed chunk was run again"))
    monkeypatch.setattr(runner, "write_provenance", lambda *a, **k: None)
    assert runner.run_pool(cfg)["successes"] == 5 and (pool / CHUNKS_DIR / "seed102" / "generated.hdf5.before_close").exists()
    assert [c["chunk"] for c in candidates(pool, LAYOUT)] == ["seed101"] * 3 + ["seed102"] * 2
    assert close.close_chunks(cfg)["closed"] == []                     # finished pool: nothing to do


def test_close_chunks_refuses_a_chunk_made_under_another_configuration(tmp_path, monkeypatch):
    from tmg.generation import generators

    monkeypatch.setattr(generators, "make_generator", lambda plain: LayoutGenerator(plain))
    cfg = command_cfg(tmp_path)
    folder = tmp_path / "pool" / CHUNKS_DIR / "seed101"
    other = OmegaConf.to_container(cfg)
    other["method"] = {"name": "skillmix"}
    write_json(folder / CHUNK_SPEC, asdict(LayoutGenerator(other).prepare_chunk(Chunk(0, 101, 4), folder)))
    write_chunk(folder, "ss")
    out = close.close_chunks(cfg)
    assert not out["ok"] and "another configuration" in out["refused"][0]["error"] and not (folder / CHUNK_DONE).exists()
    with pytest.raises(close.CloseError, match="not in the plan"):
        close.close_chunks(command_cfg(tmp_path, chunks=["seed999"]))


# ---- a dataset from a pool and its fill pool ---------------------------------------------------------------------------------
def make_pool(pool: Path, chunks: dict[str, str], *, generation: str, base: float, seed_offset: int) -> Path:
    for i, (name, outcomes) in enumerate(chunks.items()):
        write_chunk(pool / CHUNKS_DIR / name, outcomes, base=base + 100 * i, done=True)
    write_json(pool / POOL_DONE, {"successes": sum(o.count("s") for o in chunks.values())})
    OmegaConf.save(OmegaConf.create({"generator": {"name": "fake"}, "task": {"name": "bottle_door"}, "scene": {"name": "ours"},
                                     "selection": {"name": "official"}, "method": {"name": "none"},
                                     "generation": {"name": generation, "attempts": 8, "chunk": 4, "seed_offset": seed_offset,
                                                    "protocol": {"guarantee": True}}}), pool / RESOLVED_CONFIG)
    return pool


def test_a_dataset_selects_from_the_pool_and_its_fill_pool_and_records_where_each_demo_came_from(tmp_path):
    root = tmp_path / "none"
    main = make_pool(root / "full", {"seed30001": "sfs", "seed30002": "ss"}, generation="full", base=0, seed_offset=30000)
    fill = make_pool(root / "full_fill", {"seed32001": "sss"}, generation="full_fill", base=1000, seed_offset=32000)
    assert source_pools(main, []) == [main] and source_pools(main, ["full", "full_fill"]) == [main, fill]
    with pytest.raises(DatasetError, match="leaves out full"):
        source_pools(main, ["full_fill"])
    with pytest.raises(DatasetError, match="twice"):
        source_pools(main, ["full", "full"])
    assert source_settings_differences([main, fill]) == []                    # only the chunk plan differs
    cands = pool_candidates([main, fill], LAYOUT, "source")
    assert [(Path(c["pool"]).name, c["chunk"]) for c in cands] == [("full", "seed30001")] * 2 + [("full", "seed30002")] * 2 + [("full_fill", "seed32001")] * 3
    chosen = select(cands, 7, 0)
    assert chosen == cands and select(cands, 5, 1) == select(cands, 5, 1)
    with pytest.raises(DatasetError, match="7 successes, dataset needs 8"):
        select(cands, 8, 0)
    out = tmp_path / "ds.hdf5"
    write_dataset(out, chosen, pool=main, observation={"cameras": [CAM], "robot_state": []}, meta={"label": "pre_noise"}, layout=LAYOUT)
    with h5py.File(out, "r") as f:
        assert [Path(f["data"][f"demo_{j}"].attrs["pool"]).name for j in range(7)] == ["full"] * 4 + ["full_fill"] * 3
        assert [f["data"][f"demo_{j}"].attrs["chunk"] for j in (0, 6)] == ["seed30001", "seed32001"]
        assert "states" in f["data/demo_6"] and f["data/demo_6/obs/head"].shape[0] == steps(2)
    other = make_pool(root / "other", {"seed40001": "s"}, generation="other", base=5000, seed_offset=40000)
    config = OmegaConf.load(other / RESOLVED_CONFIG)
    config.generation.protocol.guarantee = False
    config.scene.name = "official"
    OmegaConf.save(config, other / RESOLVED_CONFIG)
    assert source_settings_differences([main, other]) == ["other: generation.protocol.guarantee", "other: scene.name"]


def test_the_duplicate_check_fails_on_exact_duplicates_and_reports_near_ones(tmp_path):
    root = tmp_path / "none"
    main = make_pool(root / "full", {"seed30001": "ss"}, generation="full", base=0, seed_offset=30000)
    check = DuplicateCheck.from_mapping({"first_actions": 5, "near_decimals": 3})
    assert DuplicateCheck.from_mapping({"first_actions": None}) is None and check == DuplicateCheck(5, 3)
    fill = make_pool(root / "fill", {"seed32001": "ss"}, generation="fill", base=0.01, seed_offset=32000)
    report = check.run(main, pool_candidates([main, fill], LAYOUT, "source"), LAYOUT)
    assert report["checked"] == 4 and report["exact_groups"] == 0 and report["near_groups"] == 0   # 0.01 apart: other demonstrations
    near = make_pool(root / "near", {"seed33001": "ss"}, generation="near", base=0.0000001, seed_offset=33000)
    report = check.run(main, pool_candidates([main, near], LAYOUT, "source"), LAYOUT)
    assert report["near_groups"] == 2 and {Path(d["pool"]).name for d in report["near"][0]} == {"full", "near"}
    same = make_pool(root / "same", {"seed30001": "ss"}, generation="same", base=0, seed_offset=30000)   # the same seeds again
    with pytest.raises(DatasetError, match="2 groups of demonstrations start from the same state"):
        check.run(main, pool_candidates([main, same], LAYOUT, "source"), LAYOUT)
    with h5py.File(main / CHUNKS_DIR / "seed30001" / "generated.hdf5", "r") as f:
        state = first_state(f["data/demo_0"], LAYOUT)
        assert state.tolist() == [0.0, 1.0, 2.0] + [0.0] * 7              # entry 0 of every states leaf, in path order


def test_the_fill_generation_is_the_devapi_pool_with_seeds_of_its_own(tmp_path, monkeypatch):
    from tmg.config import compose, resolved

    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    args = ["generator=dexmimicgen", "task=bottle_door", "scene=ours", "selection=official"]
    full = resolved(compose("generate", [*args, "generation=pool_isaac_twosize_devapi"]))
    fill = resolved(compose("generate", [*args, "generation=pool_isaac_twosize_devapi_fill", "generation.attempts=240", "generation.chunk=60"]))
    plan = ("name", "attempts", "chunk", "seed_offset")
    assert {k: v for k, v in fill["generation"].items() if k not in plan} == {k: v for k, v in full["generation"].items() if k not in plan}
    assert (fill["generation"]["attempts"], fill["generation"]["chunk"], fill["generation"]["seed_offset"]) == (240, 60, 32000)
    assert fill["output"].endswith("bottle_door/ours/official/none/pool_isaac_twosize_devapi_fill")
    unset = resolved(compose("generate", [*args, "generation=pool_isaac_twosize_devapi_fill"]))
    with pytest.raises(ValueError, match=r"leaves \['attempts', 'chunk'\] to the command line"):
        plan_of(unset["generation"])                   # what run_pool and close_chunks plan with: never the full pool's 1000
    assert [(c.seed, c.attempts) for c in plan_of(fill["generation"])] == [(32001, 60), (32002, 60), (32003, 60), (32004, 60)]
