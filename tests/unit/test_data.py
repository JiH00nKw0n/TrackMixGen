"""Dataset writer and frame loader on a synthetic two-chunk pool (no simulator)."""
import json
import threading
import zlib

import h5py
import numpy as np
import pytest

from tmg.core.chunks import CHUNK_DONE, CHUNKS_DIR, POOL_DONE, write_json
from tmg.core.records import ATTEMPTS_JSONL, RECORDS_DIR
from tmg.data.dataset import DatasetError, candidates, select, write_dataset
from tmg.data.h5read import chunk_decoder, chunk_regions, read_datasets
from tmg.data.loader import FrameDataset, TrajectoryStore, channel_stats, compute_stats, padded_indices

IMAGE = {"name": "image", "cameras": ["agentview"], "robot_state": ["robot0_eef_pos", "robot0_gripper_qpos"], "object_state": []}
LOW_DIM = {"name": "low_dim", "cameras": [], "robot_state": ["robot0_eef_pos", "robot0_gripper_qpos"], "object_state": ["object"]}


def make_pool(root, *, chunks=2, attempts=4, h=8, w=8, seed=0):
    """A pool whose even attempts succeed; demo.hdf5 lists the successes in order, records list every attempt."""
    rng = np.random.default_rng(seed)
    pool = root / "pool"
    for c in range(chunks):
        chunk = pool / CHUNKS_DIR / f"seed{c + 1}"
        rec = chunk / RECORDS_DIR
        rec.mkdir(parents=True)
        exp = chunk / "Square_X_n4_seed1"
        exp.mkdir()
        lines = []
        with h5py.File(exp / "demo.hdf5", "w") as f:
            data = f.create_group("data")
            data.attrs["env_args"] = json.dumps({"env_name": "Square_X", "env_kwargs": {}})
            k = 0
            for a in range(attempts):
                n = 5 + a + 3 * c
                success = a % 2 == 0
                np.savez(rec / f"attempt_{a:06d}.npz", a_exec=rng.normal(size=(n, 7)).astype(np.float32),
                         a_label=rng.normal(size=(n, 7)).astype(np.float32), seg_of_step=np.repeat([0, 1], [n // 2, n - n // 2]),
                         seg_sub=np.array([0, 1]), seg_kind=np.array([0, 1]), seg_len=np.array([n // 2, n - n // 2]))
                lines.append(json.dumps({"attempt": a, "success": success, "n_steps": n, "src_demo_inds": [a % 3, (a + 1) % 3]}))
                if success:
                    g = data.create_group(f"demo_{k}")
                    k += 1
                    obs = g.create_group("obs")
                    obs.create_dataset("agentview_image", data=rng.integers(0, 255, size=(n, h, w, 3), dtype=np.uint8))
                    obs.create_dataset("robot0_eef_pos", data=rng.normal(size=(n, 3)))
                    obs.create_dataset("robot0_gripper_qpos", data=rng.normal(size=(n, 2)))
                    obs.create_dataset("object", data=rng.normal(size=(n, 14)))
                    g.create_dataset("actions", data=rng.normal(size=(n, 7)))
                    g.create_dataset("states", data=rng.normal(size=(n, 11)))
                    g.create_dataset("src_demo_inds", data=np.array([a % 3, (a + 1) % 3]))
                    g.attrs["model_file"] = f"<mujoco model='chunk{c}_attempt{a}'/>"
        (rec / ATTEMPTS_JSONL).write_text("\n".join(lines) + "\n")
        write_json(chunk / CHUNK_DONE, {"ok": True})
    write_json(pool / POOL_DONE, {"attempts": chunks * attempts})
    return pool


def test_candidates_select_and_write(tmp_path):
    pool = make_pool(tmp_path)
    cands = candidates(pool)
    assert len(cands) == 4 and [c["attempt"] for c in cands] == [0, 2, 0, 2]
    chosen = select(cands, 3, seed=1)
    assert len(chosen) == 3 and len({(c["chunk"], c["demo_key"]) for c in chosen}) == 3
    with pytest.raises(DatasetError):
        select(cands, 5, seed=1)
    out = tmp_path / "ds.hdf5"
    stats = write_dataset(out, chosen, pool=pool, observation=IMAGE, meta={"label": "pre_noise", "task": "square"})
    assert stats["demos"] == 3 and stats["image_shape"] == [8, 8, 3] and out.exists() and not out.with_suffix(".hdf5.part").exists()
    with h5py.File(out, "r") as f:
        d = f["data"]["demo_0"]
        n = d.attrs["num_samples"]
        assert d["obs"]["agentview_image"].shape == (n, 8, 8, 3) and d["obs"]["robot_state"].shape == (n, 5)
        assert d["actions"].shape == (n, 7) and d["actions_pre_noise"].shape == (n, 7) and d["actions_executed"].shape == (n, 7)
        assert set(np.unique(d["subtask_of_step"][()])) == {0, 1}
        assert "object_state" not in d["obs"] and json.loads(f["data"].attrs["object_state_keys"]) == []
        assert json.loads(f["data"].attrs["cameras"]) == ["agentview"] and f["data"].attrs["label"] == "pre_noise"
        assert len(f["mask"]["train"]) == 3
        # the complete layout of the file (keys, dtypes, attributes), as the committed writer produced it
        assert sorted(f) == ["data", "mask"] and sorted(f["mask"]) == ["train"]
        assert f["mask"]["train"][()].tolist() == [b"demo_0", b"demo_1", b"demo_2"]
        assert sorted(f["data"]) == ["demo_0", "demo_1", "demo_2"]
        assert sorted(f["data"].attrs) == ["cameras", "env_args", "label", "object_state_keys", "robot_state_keys", "task", "total"]
        assert json.loads(f["data"].attrs["env_args"]) == {"env_name": "Square_X", "env_kwargs": {}}
        assert json.loads(f["data"].attrs["robot_state_keys"]) == ["robot0_eef_pos", "robot0_gripper_qpos"]
        assert f["data"].attrs["total"] == sum(f["data"][k].attrs["num_samples"] for k in f["data"]) == sum(c["n_steps"] for c in chosen)
        assert sorted(d) == ["actions", "actions_executed", "actions_pre_noise", "obs", "src_demo_inds", "states", "subtask_of_step"]
        assert sorted(d["obs"]) == ["agentview_image", "robot0_eef_pos", "robot0_gripper_qpos", "robot_state"]
        assert sorted(d.attrs) == ["attempt", "chunk", "model_file", "num_samples", "pool"]
        assert d.attrs["chunk"] == chosen[0]["chunk"] and d.attrs["attempt"] == chosen[0]["attempt"] and d.attrs["pool"] == str(pool)
        # every written demo carries the scene XML of the very demo it was read from (not the first chunk's, not shifted)
        for j, c in enumerate(chosen):
            chunk_index = int(c["chunk"][len("seed"):]) - 1      # make_pool names chunk c "seed{c + 1}"
            expected = f"<mujoco model='chunk{chunk_index}_attempt{c['attempt']}'/>"
            assert f["data"][f"demo_{j}"].attrs["model_file"] == expected
        dtypes = {k: str(d[k].dtype) for k in ("actions", "actions_executed", "actions_pre_noise", "states", "subtask_of_step", "src_demo_inds")}
        assert dtypes == {"actions": "float32", "actions_executed": "float32", "actions_pre_noise": "float32", "states": "float64",
                          "subtask_of_step": "int16", "src_demo_inds": "int64"}
        assert str(d["obs"]["agentview_image"].dtype) == "uint8" and d["obs"]["agentview_image"].compression == "gzip"
        assert d["obs"]["agentview_image"].chunks == (1, 8, 8, 3) and str(d["obs"]["robot_state"].dtype) == "float32"
        # the three action arrays come from the right sources: the demo file's actions, the record's a_exec and a_label
        z = np.load(pool / CHUNKS_DIR / chosen[0]["chunk"] / RECORDS_DIR / f"attempt_{chosen[0]['attempt']:06d}.npz")
        with h5py.File(chosen[0]["demo_file"], "r") as src:
            assert np.array_equal(d["actions"][()], np.asarray(src["data"][chosen[0]["demo_key"]]["actions"], np.float32))
            assert np.array_equal(d["states"][()], src["data"][chosen[0]["demo_key"]]["states"][()])
        assert np.array_equal(d["actions_executed"][()], z["a_exec"]) and np.array_equal(d["actions_pre_noise"][()], z["a_label"])
        assert d["src_demo_inds"][()].tolist() == chosen[0]["src_demo_inds"]
        assert d["subtask_of_step"][()].tolist() == [0] * (n // 2) + [1] * (n - n // 2)


def test_candidates_follow_the_numeric_demo_order(tmp_path):
    """Twelve successes in one chunk: demo_10 and demo_11 come after demo_9 (an alphabetical sort would pair demo_10
    with the third success and fail the step-count check)."""
    pool = make_pool(tmp_path, chunks=1, attempts=24)
    cands = candidates(pool)
    assert [c["demo_key"] for c in cands] == [f"demo_{k}" for k in range(12)]
    assert [c["attempt"] for c in cands] == list(range(0, 24, 2)) and [c["n_steps"] for c in cands] == [5 + a for a in range(0, 24, 2)]


def test_step_count_mismatch_is_an_error(tmp_path):
    pool = make_pool(tmp_path)
    rec = pool / CHUNKS_DIR / "seed1" / RECORDS_DIR / ATTEMPTS_JSONL
    lines = rec.read_text().splitlines()
    first = json.loads(lines[0])
    first["n_steps"] += 1
    rec.write_text("\n".join([json.dumps(first), *lines[1:]]) + "\n")
    with pytest.raises(DatasetError):
        candidates(pool)


def test_loader_stacks_with_padding_and_computes_stats(tmp_path):
    pool = make_pool(tmp_path)
    out = tmp_path / "ds.hdf5"
    write_dataset(out, select(candidates(pool), 4, seed=0), pool=pool, observation=IMAGE, meta={})
    store = TrajectoryStore.load(out)
    assert store.num_demos == 4 and store.state_dim == 5 and store.action_dim == 7 and store.image_shape == (8, 8, 3)
    assert store.env_state is None and store.env_state_dim == 0
    ds = FrameDataset(store, obs_delta=(-1, 0), action_delta=range(-1, 3))
    assert len(ds) == store.num_frames
    first = ds[0]
    assert first["observation.images.agentview"].shape == (2, 3, 8, 8) and first["observation.images.agentview"].dtype == np.uint8
    assert first["observation.state"].shape == (2, 5) and first["action"].shape == (4, 7)
    assert first["action_is_pad"].tolist() == [True, False, False, False]      # offset -1 falls before the demo
    assert np.array_equal(first["observation.state"][0], first["observation.state"][1])  # edge padding repeats step 0
    last = ds[int(store.lengths[0]) - 1]
    assert last["action_is_pad"].tolist() == [False, False, True, True]
    idx, pad = padded_indices(3, 5, (-4, 0, 1, 2))
    assert idx.tolist() == [0, 3, 4, 4] and pad.tolist() == [True, False, False, True]
    stats = compute_stats(store)
    assert stats["action"]["mean"].shape == (7,) and stats["observation.images.agentview"]["mean"].shape == (3, 1, 1)
    assert 0.0 <= float(stats["observation.images.agentview"]["mean"].max()) <= 1.0
    actions = np.concatenate(store.actions)   # q01/q99 for π0.5's QUANTILES normalization
    assert np.allclose(stats["action"]["q01"], np.percentile(actions, 1, axis=0), atol=1e-6)
    assert np.allclose(stats["action"]["q99"], np.percentile(actions, 99, axis=0), atol=1e-6)
    assert (stats["action"]["min"] <= stats["action"]["q01"]).all() and (stats["action"]["q99"] <= stats["action"]["max"]).all()
    dropped = FrameDataset(store, drop_n_last_frames=2)
    assert len(dropped) == store.num_frames - 2 * store.num_demos
    batches = ds.batches(3, np.random.default_rng(0))
    b = next(batches)
    assert len(b) == 3 and len(set(b.tolist())) == 3


def test_store_keeps_one_array_per_camera_and_threads_read_the_same_bytes(tmp_path):
    """The frames of a camera are one uint8 array with the demos back to back; the threaded read (stored gzip chunks
    decoded outside HDF5) gives the bytes HDF5's own read gives, and the items are those of the stored demos."""
    pool = make_pool(tmp_path)
    out = tmp_path / "ds.hdf5"
    write_dataset(out, select(candidates(pool), 4, seed=0), pool=pool, observation=IMAGE, meta={})
    one, many = TrajectoryStore.load(out), TrajectoryStore.load(out, workers=4)
    frames = many.frames["agentview"]
    assert frames.dtype == np.uint8 and frames.flags.c_contiguous and frames.shape == (many.num_frames, 8, 8, 3)
    assert np.array_equal(frames, one.frames["agentview"]) and many.starts.tolist() == [0, *np.cumsum(many.lengths)[:-1]]
    assert many.nbytes == frames.nbytes + sum(a.nbytes for a in [*many.state, *many.actions])
    ds = FrameDataset(many, obs_delta=(-1, 0), action_delta=(0,))
    with h5py.File(out, "r") as f:
        assert chunk_decoder(f["data"]["demo_0"]["obs"]["agentview_image"]) is not None      # gzip, one frame per chunk
        for d in range(many.num_demos):
            stored = f["data"][f"demo_{d}"]["obs"]["agentview_image"][()]
            assert np.array_equal(many.demo_frames("agentview", d), stored)
            last = ds[int(many.starts[d]) + int(many.lengths[d]) - 1]                         # the demo's last step
            assert np.array_equal(last["observation.images.agentview"], stored[[-2, -1]].transpose(0, 3, 1, 2))
            assert last["episode_index"] == d and last["index"] == int(many.starts[d]) + len(stored) - 1
    subset = TrajectoryStore.load(out, demos=["demo_2", "demo_0"], workers=2)
    assert np.array_equal(subset.demo_frames("agentview", 0), many.demo_frames("agentview", 2))
    assert np.array_equal(subset.demo_frames("agentview", 1), many.demo_frames("agentview", 0))


def test_camera_with_another_frame_count_is_an_error(tmp_path):
    path = tmp_path / "d.hdf5"
    with h5py.File(path, "w") as f:
        data = f.create_group("data")
        data.attrs["cameras"] = json.dumps(["cam"])
        g = data.create_group("demo_0")
        g.create_dataset("obs/cam_image", data=np.zeros((3, 4, 4, 3), np.uint8))
        g.create_dataset("obs/robot_state", data=np.zeros((4, 3), np.float32))
        g.create_dataset("actions", data=np.zeros((4, 7), np.float32))
    with pytest.raises(ValueError, match="cam_image"):
        TrajectoryStore.load(path)


@pytest.mark.parametrize("storage", [
    {},                                                                       # contiguous: HDF5 reads it
    {"chunks": (4, 5, 3)},                                                    # chunked, no filter; edge chunks cover less
    {"chunks": (4, 5, 3), "compression": "gzip", "compression_opts": 1},
    {"chunks": (1, 6, 7), "compression": "gzip"},                             # one leading index per chunk (the image layout)
    {"chunks": (4, 5, 3), "compression": "gzip", "shuffle": True},            # another filter pipeline: HDF5 reads it
    {"chunks": (4, 5, 3), "compression": "lzf"},
])
@pytest.mark.parametrize("dtype", [np.uint8, ">i4", np.float32])
def test_read_datasets_matches_hdf5_for_every_storage(tmp_path, storage, dtype):
    rng = np.random.default_rng(0)
    arrays = [rng.integers(0, 200, size=(n, 6, 7)).astype(dtype) for n in (9, 5, 4)]
    with h5py.File(tmp_path / "d.hdf5", "w") as f:
        sets = [f.create_dataset(f"a{i}", data=a, **storage) for i, a in enumerate(arrays)]
        decodable = set(storage) <= {"chunks", "compression", "compression_opts"} and storage.get("compression") in (None, "gzip")
        assert (chunk_decoder(sets[0]) is not None) == (bool(storage) and decodable)
        for workers in (1, 3):
            outs = [np.zeros(a.shape, a.dtype) for a in arrays]
            read_datasets(list(zip(sets, outs)), workers)
            assert all(np.array_equal(o, a) for o, a in zip(outs, arrays))
        as_float = [np.zeros(a.shape, np.float64) for a in arrays]           # another dtype: HDF5 converts
        read_datasets(list(zip(sets, as_float)), 3)
        assert all(np.array_equal(o, a.astype(np.float64)) for o, a in zip(as_float, arrays))
        with pytest.raises(ValueError):
            read_datasets([(sets[0], np.zeros((2, 6, 7), dtype))], 3)


def test_read_datasets_leaves_unwritten_chunks_to_hdf5(tmp_path):
    """A chunk that was never written has no stored bytes and reads as the fill value."""
    with h5py.File(tmp_path / "d.hdf5", "w") as f:
        dset = f.create_dataset("a", shape=(6, 4), chunks=(2, 4), dtype=np.uint8, compression="gzip", fillvalue=7)
        dset[0:2] = 1
        assert chunk_decoder(dset) is None
        out = np.zeros((6, 4), np.uint8)
        read_datasets([(dset, out)], 3)
        assert np.array_equal(out, dset[()]) and out[2:].min() == 7
    assert [(o, tuple((r.start, r.stop) for r in region)) for o, region in chunk_regions((5, 4), (2, 4))] == [
        ((0, 0), ((0, 2), (0, 4))), ((2, 0), ((2, 4), (0, 4))), ((4, 0), ((4, 5), (0, 4)))]


class OnOneThread:
    """A dataset that notes which thread uses it (every attribute read and every index)."""

    def __init__(self, dset, users: set):
        self._dset, self._users = dset, users

    def __getattr__(self, name):
        self._users.add(threading.get_ident())
        return getattr(self._dset, name)

    def __getitem__(self, region):
        self._users.add(threading.get_ident())
        return self._dset[region]


def image_like_sets(f, count: int, frames: int = 6):
    rng = np.random.default_rng(0)
    arrays = [rng.integers(0, 200, size=(frames, 6, 7)).astype(np.uint8) for _ in range(count)]
    return arrays, [f.create_dataset(f"a{i}", data=a, chunks=(1, 6, 7), compression="gzip") for i, a in enumerate(arrays)]


def test_only_the_calling_thread_uses_the_file_and_the_pool_threads_only_decode(tmp_path, monkeypatch):
    """The pool threads share neither h5py's lock nor a file descriptor with the reader (A100, 2026-12-03: about 200
    chunks a second when eight threads made the HDF5 calls of 500,000 one-frame chunks)."""
    from tmg.data import h5read

    file_users, decoders = set(), set()

    def decode(data):
        decoders.add(threading.get_ident())
        return zlib.decompress(data)

    monkeypatch.setitem(h5read._DECODERS, (h5py.h5z.FILTER_DEFLATE,), decode)
    with h5py.File(tmp_path / "d.hdf5", "w") as f:
        arrays, sets = image_like_sets(f, 12)
        outs = [np.zeros(a.shape, a.dtype) for a in arrays]
        read_datasets([(OnOneThread(d, file_users), o) for d, o in zip(sets, outs)], 4)
    assert all(np.array_equal(o, a) for o, a in zip(outs, arrays))
    assert file_users == {threading.get_ident()} and decoders and threading.get_ident() not in decoders


def test_the_datasets_are_read_in_file_order_and_a_few_ahead_of_the_decoding(tmp_path, monkeypatch):
    from tmg.data import h5read

    workers, release, read, most_ahead = 2, threading.Event(), [], []

    def decode(data):
        release.wait(timeout=30)                              # the pool threads hold their first chunk until released
        return zlib.decompress(data)

    stored_chunks = h5read.stored_chunks

    def counting(dset, out):
        read.append(dset.name)
        if len(read) == h5read.PENDING_PER_WORKER * workers:  # as many as may be held: the next read waits for a decode
            threading.Timer(0.2, lambda: (most_ahead.append(len(read)), release.set())).start()
        return stored_chunks(dset, out)

    monkeypatch.setitem(h5read._DECODERS, (h5py.h5z.FILTER_DEFLATE,), decode)
    monkeypatch.setattr(h5read, "stored_chunks", counting)
    with h5py.File(tmp_path / "d.hdf5", "w") as f:
        arrays, sets = image_like_sets(f, 9)
        assert [h5read.file_position(d) for d in sets] == sorted(h5read.file_position(d) for d in sets)
        outs = [np.zeros(a.shape, a.dtype) for a in arrays]
        read_datasets(list(zip(sets, outs))[::-1], workers)   # given back to front
    assert read == [f"/a{i}" for i in range(9)]               # read front to back
    assert most_ahead == [h5read.PENDING_PER_WORKER * workers]   # nothing more was read while no decode had finished
    assert all(np.array_equal(o, a) for o, a in zip(outs, arrays))


def test_a_chunk_that_cannot_be_decoded_stops_the_read_with_its_error(tmp_path, monkeypatch):
    from tmg.data import h5read

    def decode(data):
        raise zlib.error("broken stream")

    monkeypatch.setitem(h5read._DECODERS, (h5py.h5z.FILTER_DEFLATE,), decode)
    with h5py.File(tmp_path / "d.hdf5", "w") as f:
        arrays, sets = image_like_sets(f, 30)
        with pytest.raises(zlib.error, match="broken stream"):
            read_datasets([(d, np.zeros(a.shape, a.dtype)) for d, a in zip(sets, arrays)], 2)


def test_channel_stats_equal_the_float_statistics(monkeypatch):
    """Value counts give the per-channel statistics of the frames as floats in [0, 1], for all frames and for a
    selection, whatever the block size."""
    from tmg.data import loader

    rng = np.random.default_rng(0)
    frames = rng.integers(3, 250, size=(37, 5, 6, 3), dtype=np.uint8)
    frames[..., 1] //= 2
    picked = np.sort(rng.choice(37, size=11, replace=False))
    for block_bytes in (loader.STATS_BLOCK_BYTES, 1, 4 * frames[0].nbytes):
        monkeypatch.setattr(loader, "STATS_BLOCK_BYTES", block_bytes)
        for indices, used in ((None, frames), (picked, frames[picked])):
            x = used.astype(np.float64) / 255.0
            stats = channel_stats(frames, indices)
            for name, want in (("min", x.min((0, 1, 2))), ("max", x.max((0, 1, 2))), ("mean", x.mean((0, 1, 2))), ("std", x.std((0, 1, 2)))):
                assert stats[name].shape == (3, 1, 1) and stats[name].dtype == np.float32
                assert np.allclose(stats[name].ravel(), want, rtol=0, atol=1e-7)
    with pytest.raises(TypeError):
        channel_stats(frames.astype(np.float32))


def test_image_stats_use_the_sampled_frames(tmp_path):
    """Over ``max_image_frames`` the image statistics are those of the frames drawn by the seed (one draw per camera,
    in camera order)."""
    rng = np.random.default_rng(1)
    lengths = np.array([5, 7, 4])
    frames = {cam: rng.integers(0, 256, size=(16, 4, 4, 3), dtype=np.uint8) for cam in ("a", "b")}
    store = TrajectoryStore(frames=frames, state=[np.zeros((n, 2), np.float32) for n in lengths],
                            actions=[np.ones((n, 3), np.float32) for n in lengths], lengths=lengths, cameras=["a", "b"])
    stats = compute_stats(store, max_image_frames=6, seed=3)
    draw = np.random.default_rng(3)
    for cam in ("a", "b"):
        x = frames[cam][np.sort(draw.choice(16, size=6, replace=False))].astype(np.float32) / 255.0
        assert np.allclose(stats[f"observation.images.{cam}"]["mean"].ravel(), x.mean(axis=(0, 1, 2)), atol=1e-6)
        assert np.allclose(stats[f"observation.images.{cam}"]["std"].ravel(), x.std(axis=(0, 1, 2)), atol=1e-6)
        assert np.array_equal(stats[f"observation.images.{cam}"]["max"].ravel(), x.max(axis=(0, 1, 2)))
    full = compute_stats(store)
    assert np.allclose(full["observation.images.a"]["mean"].ravel(), (frames["a"].astype(np.float64) / 255).mean(axis=(0, 1, 2)), atol=1e-7)


def test_loader_single_frame_items_and_task_strings(tmp_path):
    pool = make_pool(tmp_path)
    out = tmp_path / "ds.hdf5"
    write_dataset(out, select(candidates(pool), 2, seed=0), pool=pool, observation=IMAGE, meta={})
    store = TrajectoryStore.load(out)
    ds = FrameDataset(store, obs_delta=None, action_delta=range(50), task="insert the nut")
    item = ds[0]
    assert item["observation.images.agentview"].shape == (3, 8, 8) and item["observation.state"].shape == (5,)
    assert item["action"].shape == (50, 7) and item["action_is_pad"].sum() == 50 - int(store.lengths[0])
    assert item["task"] == "insert the nut"


def test_low_dim_dataset_has_object_state_and_no_images(tmp_path):
    pool = make_pool(tmp_path)
    out = tmp_path / "ds_lowdim.hdf5"
    stats = write_dataset(out, select(candidates(pool), 3, seed=0), pool=pool, observation=LOW_DIM, meta={})
    assert stats["image_shape"] is None
    with h5py.File(out, "r") as f:
        d = f["data"]["demo_0"]
        n = d.attrs["num_samples"]
        assert "agentview_image" not in d["obs"] and d["obs"]["object_state"].shape == (n, 14) and d["obs"]["robot_state"].shape == (n, 5)
        assert json.loads(f["data"].attrs["object_state_keys"]) == ["object"] and json.loads(f["data"].attrs["cameras"]) == []
    store = TrajectoryStore.load(out)
    assert store.cameras == [] and store.image_shape is None and store.env_state_dim == 14 and store.state_dim == 5
    item = FrameDataset(store, obs_delta=(-1, 0), action_delta=range(4))[0]
    assert item["observation.environment_state"].shape == (2, 14) and not any(k.startswith("observation.images.") for k in item)
    stats = compute_stats(store)
    assert stats["observation.environment_state"]["std"].shape == (14,) and "observation.images.agentview" not in stats
    # a dataset must carry something besides the robot state
    with pytest.raises(DatasetError):
        write_dataset(tmp_path / "bad.hdf5", select(candidates(pool), 1, seed=0), pool=pool,
                      observation={"name": "x", "cameras": [], "robot_state": ["robot0_eef_pos"], "object_state": []}, meta={})


def test_egl_device_appended_to_cuda_visible_devices():
    from tmg.core import egl

    env = {"MUJOCO_EGL_DEVICE_ID": "2", "CUDA_VISIBLE_DEVICES": "0"}     # A100 GPU rendering: GPU 0 is EGL device 2
    assert egl.apply(env)["CUDA_VISIBLE_DEVICES"] == "0,2"
    assert egl.apply({"MUJOCO_EGL_DEVICE_ID": "8", "CUDA_VISIBLE_DEVICES": "7"})["CUDA_VISIBLE_DEVICES"] == "7,8"   # A100 Mesa: device 8
    assert egl.apply({"MUJOCO_EGL_DEVICE_ID": "8", "CUDA_VISIBLE_DEVICES": "7,8"})["CUDA_VISIBLE_DEVICES"] == "7,8"
    assert "CUDA_VISIBLE_DEVICES" not in egl.apply({"MUJOCO_EGL_DEVICE_ID": "8"})
    assert egl.apply({"CUDA_VISIBLE_DEVICES": "7"})["CUDA_VISIBLE_DEVICES"] == "7"


def test_renderer_is_egl_or_mesa():
    """Mesa is kept as an option to evaluate policies trained on Mesa datasets (before 2026-11-22) as they were evaluated."""
    from tmg.core import egl

    assert egl.renderer({"TMG_RENDER": "egl"}) == "egl" and egl.renderer({"TMG_RENDER": "mesa"}) == "mesa"
    assert egl.renderer({}) is None
    with pytest.raises(ValueError, match="TMG_RENDER"):
        egl.renderer({"TMG_RENDER": "opengl"})


def test_demo_layout_warns_on_unknown_keys(capsys):
    from tmg.data.dataset import DemoLayout

    layout = DemoLayout.from_mapping({"demo_glob": "generated.hdf5", "image_key": "{cam}", "states_key": None,
                                      "labels_from_record": True})      # misspelt: the default stays and the user is told
    assert layout.labels_from_records is False and layout.states_key is None and layout.demo_glob == "generated.hdf5"
    assert "unknown keys ['labels_from_record']" in capsys.readouterr().out
    DemoLayout.from_mapping({"demo_glob": "*/demo.hdf5", "image_key": "{cam}_image"})
    assert capsys.readouterr().out == ""


def test_camera_obs_key_keeps_the_two_lookup_rules():
    from tmg.data.images import camera_obs_key, to_uint8_frame

    mimicgen = {"agentview_image": 1, "robot_state": 2}
    isaaclab = {"agentview_image": 1}
    arena = {"camera_obs/robot_pov_cam_rgb": 1}
    # a generator's file: the layout's pattern, else Arena's camera_obs group, else None
    assert camera_obs_key(mimicgen, "agentview", "{cam}_image") == "agentview_image"
    assert camera_obs_key(isaaclab, "agentview_image", "{cam}") == "agentview_image"
    assert camera_obs_key(arena, "robot_pov_cam_rgb", "{cam}") == "camera_obs/robot_pov_cam_rgb"
    assert camera_obs_key(mimicgen, "sideview", "{cam}_image") is None
    # the common hdf5: the camera's own name when present, else <cam>_image without checking
    assert camera_obs_key(isaaclab, "agentview_image") == "agentview_image"
    assert camera_obs_key(mimicgen, "agentview") == "agentview_image" and camera_obs_key({}, "x") == "x_image"
    u8 = np.array([[[0, 128, 255]]], np.uint8)
    assert to_uint8_frame(u8) is u8
    assert to_uint8_frame(u8.astype(np.float32) / 255.0).tolist() == [[[0, 128, 255]]]      # [0, 1] floats are scaled
    assert to_uint8_frame(u8.astype(np.float32)).tolist() == [[[0, 128, 255]]]              # already on the 0..255 scale


def test_write_dataset_reads_images_and_labels_from_the_records(tmp_path):
    """The Isaac Lab layouts: labels in labels_%06d.npz (pre-noise label when the pool says so), frames in images_%06d.npz."""
    from tmg.core.records import IMAGES_FORMAT, LABELS_FORMAT, record_file
    from tmg.data.dataset import DemoLayout

    pool = make_pool(tmp_path)
    layout = DemoLayout(demo_glob="*/demo.hdf5", image_key="{cam}", states_key=None, labels_from_records=True,
                        images_from_records=True)
    cands = candidates(pool, layout)
    chosen, without_records = cands[:2], cands[2:3]
    for c in chosen:
        records = pool / CHUNKS_DIR / c["chunk"] / RECORDS_DIR
        n = c["n_steps"]
        np.savez(record_file(records, LABELS_FORMAT, c["attempt"]), actions_executed=np.zeros((n, 7), np.float32),
                 actions_pre_noise=np.ones((n, 7), np.float32))
        np.savez(record_file(records, IMAGES_FORMAT, c["attempt"]), agentview=np.full((n, 8, 8, 3), 7, np.uint8))
    out = tmp_path / "ds_records.hdf5"
    write_dataset(out, chosen, pool=pool, observation=IMAGE, meta={"label": "pre_noise"}, layout=layout)
    with h5py.File(out, "r") as f:
        d = f["data"]["demo_0"]
        assert np.all(d["actions"][()] == 1.0) and np.all(d["actions_executed"][()] == 0.0) and "states" not in d
        assert d["obs"]["agentview"].shape[1:] == (8, 8, 3) and int(d["obs"]["agentview"][0, 0, 0, 0]) == 7
    with pytest.raises(DatasetError, match="no recorded images"):
        write_dataset(tmp_path / "bad.hdf5", without_records, pool=pool, observation=IMAGE, meta={}, layout=layout)
    # label "executed": ``actions`` stays the demonstration file's actions, the two record arrays are still stored
    write_dataset(tmp_path / "ds_exec.hdf5", chosen, pool=pool, observation=IMAGE, meta={"label": "executed"}, layout=layout)
    with h5py.File(tmp_path / "ds_exec.hdf5", "r") as f, h5py.File(chosen[0]["demo_file"], "r") as src:
        d = f["data"]["demo_0"]
        assert np.array_equal(d["actions"][()], np.asarray(src["data"][chosen[0]["demo_key"]]["actions"], np.float32))
        assert np.all(d["actions_executed"][()] == 0.0) and np.all(d["actions_pre_noise"][()] == 1.0)


def test_hub_generation_downloads_the_published_dataset_instead_of_reading_a_pool(tmp_path, monkeypatch):
    from tmg.config import compose, resolved
    from tmg.data import dataset as ds

    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    plain = resolved(compose("dataset", ["task=square", "scene=ours", "selection=ours", "method=skillmix", "generation=hub",
                                         "size=2"]))
    hub = plain["generation"]["hub"]
    assert {k: hub[k] for k in ("repo_id", "repo_type", "filename", "revision")} == {
        "repo_id": "Mayfull/Mimicgen-skillmix", "repo_type": "dataset", "filename": "square.hdf5", "revision": None}
    assert plain["output"].endswith("/datasets/mimicgen/square/ours/ours/skillmix/hub/image/n2_seed0.hdf5")
    published = tmp_path / "hub" / "square.hdf5"
    published.parent.mkdir()
    with h5py.File(published, "w") as f:
        for j in range(2):
            f.create_group(f"data/demo_{j}")
    calls = []

    def download(**kw):
        calls.append(kw)
        return str(published)

    from pathlib import Path

    out = Path(plain["output"])
    summary = ds.fetch_hub_dataset(plain, out, download=download)
    assert calls == [{"repo_id": "Mayfull/Mimicgen-skillmix", "filename": "square.hdf5", "repo_type": "dataset", "revision": None}]
    assert out.exists() and summary["demos"] == 2 and summary["hub"]["repo_id"] == "Mayfull/Mimicgen-skillmix"
    assert any(p.name.endswith("DATASET.json") for p in out.parent.iterdir())
    with pytest.raises(ds.DatasetError, match="size=2"):
        ds.fetch_hub_dataset({**plain, "size": 1000}, out, download=download)
    # the download is filed under the names of the command: only the ones the files were made with are accepted
    baseline = resolved(compose("dataset", ["task=square", "scene=ours", "selection=ours", "method=none", "generation=hub"]))
    with pytest.raises(ds.DatasetError, match="'method': 'none'"):
        ds.fetch_hub_dataset(baseline, tmp_path / "none.hdf5", download=download)
    assert len(calls) == 2 and not (tmp_path / "none.hdf5").exists()            # refused before downloading


def test_hub_baseline_names_the_mimicgen_baseline_copy(tmp_path, monkeypatch):
    from tmg.config import compose, resolved

    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    plain = resolved(compose("dataset", ["task=stack_three", "scene=ours", "selection=official", "method=none",
                                         "generation=hub_baseline"]))
    hub = plain["generation"]["hub"]
    assert (hub["repo_id"], hub["filename"]) == ("Mayfull/Mimicgen-official", "stack_three.hdf5")
    assert dict(hub["made_with"]) == {"generator": "mimicgen", "scene": "ours", "selection": "official", "method": "none",
                                      "observation": "image"}
    assert plain["output"].endswith("/datasets/mimicgen/stack_three/ours/official/none/hub_baseline/image/n1000_seed0.hdf5")


@pytest.mark.parametrize("generator,task,repo", [("softmimicgen", "rope", "Mayfull/SoftMimicGen"),
                                                  ("dexmimicgen", "pick_place", "Mayfull/DexMimicGen")])
def test_hub_twosize_names_the_generator_repository_and_the_size_folder(tmp_path, monkeypatch, generator, task, repo):
    """The Isaac Lab hub configs read the repository from the generator and the size folder from the observation, so one
    config serves both generators and both published image sizes."""
    from tmg.config import compose, resolved

    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    common = [f"generator={generator}", f"task={task}", "scene=ours"]
    ours = resolved(compose("dataset", common + ["selection=ours", "method=skillmix", "generation=hub_twosize",
                                                 "observation=image_highres"]))
    base = resolved(compose("dataset", common + ["selection=official", "method=none", "generation=hub_twosize_baseline",
                                                 "observation=image"]))
    assert (ours["generation"]["hub"]["repo_id"], ours["generation"]["hub"]["filename"]) == (
        f"{repo}-skillmix", f"{task}/224/n1000_seed0.hdf5")
    assert (base["generation"]["hub"]["repo_id"], base["generation"]["hub"]["filename"]) == (
        f"{repo}-official", f"{task}/128/n1000_seed0.hdf5")
    assert ours["generation"]["hub"]["record"] == base["generation"]["hub"]["record"] == "DATASET.json"
    assert dict(base["generation"]["hub"]["made_with"]) == {"generator": None, "scene": "ours", "selection": "official",
                                                            "method": "none", "observation": None}
    assert ours["generation"]["hub"]["made_with"]["method"] is None          # the record names the SkillMix variant
    assert ours["output"].endswith(f"/datasets/{generator}/{task}/ours/ours/skillmix/hub_twosize/image_highres/n1000_seed0.hdf5")


def test_hub_record_decides_the_skillmix_variant_of_a_published_file(tmp_path, monkeypatch):
    """``hub.record`` of hub_twosize: the method is not fixed by the repository; the published DATASET.json, read before
    the hdf5, must name the run's METHOD. DexMimicGen-skillmix's Pick Place was made with skillmix_nearest: METHOD=
    skillmix_nearest downloads it (and keeps the record in our sidecar), METHOD=skillmix and METHOD=none are refused,
    the latter already by the repository's fixed names (selection, the baseline repository's method)."""
    from pathlib import Path

    from tmg.config import compose, resolved
    from tmg.data import dataset as ds

    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))

    def command(method: str, generation: str = "hub_twosize", selection: str = "ours") -> dict:
        return resolved(compose("dataset", ["generator=dexmimicgen", "task=pick_place", "scene=ours",
                                            f"selection={selection}", f"method={method}", f"generation={generation}",
                                            "observation=image_highres", "size=2"]))

    published = tmp_path / "hub"
    (published / "pick_place" / "224").mkdir(parents=True)
    with h5py.File(published / "pick_place" / "224" / "n1000_seed0.hdf5", "w") as f:
        for j in range(2):
            f.create_group(f"data/demo_{j}")
    record = {"task": "pick_place", "generator": "dexmimicgen", "scene": "ours", "method": "skillmix_nearest",
              "observation": "image_highres", "generation": "pool_isaac_twosize"}
    (published / "pick_place" / "224" / "n1000_seed0.DATASET.json").write_text(json.dumps(record))
    calls = []

    def download(**kw):
        calls.append((kw["repo_id"], kw["filename"]))
        return str(published / kw["filename"])

    # refused: the record names another method; nothing but the record is read and nothing is written
    wrong = command("skillmix")
    with pytest.raises(ds.DatasetError, match="'published': 'skillmix_nearest', 'asked': 'skillmix'"):
        ds.fetch_hub_dataset(wrong, Path(wrong["output"]), download=download)
    assert calls == [("Mayfull/DexMimicGen-skillmix", "pick_place/224/n1000_seed0.DATASET.json")]
    assert not Path(wrong["output"]).exists()
    # refused by the baseline repository's fixed names, before any download
    baseline = command("skillmix_nearest", generation="hub_twosize_baseline", selection="official")
    with pytest.raises(ds.DatasetError, match="'method': 'skillmix_nearest'"):
        ds.fetch_hub_dataset(baseline, Path(baseline["output"]), download=download)
    assert len(calls) == 1
    # accepted: METHOD follows the record, and the run's dataset folder is named after it
    plain = command("skillmix_nearest")
    out = Path(plain["output"])
    assert out.parts[-5:-1] == ("ours", "skillmix_nearest", "hub_twosize", "image_highres")
    summary = ds.fetch_hub_dataset(plain, out, download=download)
    assert calls[1:] == [("Mayfull/DexMimicGen-skillmix", "pick_place/224/n1000_seed0.DATASET.json"),
                         ("Mayfull/DexMimicGen-skillmix", "pick_place/224/n1000_seed0.hdf5")]
    assert out.exists() and summary["hub"]["record"] == record and summary["method"] == "skillmix_nearest"


@pytest.mark.parametrize("variant,selection,method,repo", [
    ("hub_rerender", "ours", "skillmix", "Mayfull/CPGen-skillmix-highresolution"),
    ("hub_rerender_baseline", "official", "none", "Mayfull/CPGen-official-highresolution")])
def test_hub_rerender_checks_the_names_of_the_recorded_dataset_path(tmp_path, monkeypatch, variant, selection, method, repo):
    """A `tmg rerender` record (CP-Gen's 224x224 repositories) names no condition, only the dataset path the file was
    written at; its folders are the names checked: the matching command downloads, a command filed under another method
    is refused before the hdf5 is fetched."""
    from pathlib import Path

    from tmg.config import compose, resolved
    from tmg.data import dataset as ds

    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))

    def command(m: str) -> dict:
        return resolved(compose("dataset", ["generator=cpgen", "task=coffee", "scene=ours", f"selection={selection}",
                                            f"method={m}", f"generation={variant}", "observation=image_highres", "size=2"]))

    plain = command(method)
    hub = plain["generation"]["hub"]
    assert (hub["repo_id"], hub["filename"], hub["record"]) == (repo, "coffee/n1000_seed0.hdf5", "DATASET.json")
    published = tmp_path / "hub" / "coffee"
    published.mkdir(parents=True)
    with h5py.File(published / "n1000_seed0.hdf5", "w") as f:
        for j in range(2):
            f.create_group(f"data/demo_{j}")
    made_at = f"/somewhere/tmg_data/datasets/cpgen/coffee/ours/{selection}/{method}/pool_robosuite_image_xml/image_highres/n1000_seed0.hdf5"
    (published / "n1000_seed0.DATASET.json").write_text(json.dumps({"path": made_at, "demos": 2, "rerender": {}}))
    calls = []

    def download(**kw):
        calls.append(kw["filename"])
        return str(tmp_path / "hub" / kw["filename"])

    other = command("skillmix_nearest" if method == "skillmix" else "none")
    if method == "skillmix":                 # the SkillMix repository leaves the method to the record
        with pytest.raises(ds.DatasetError, match="'published': 'skillmix', 'asked': 'skillmix_nearest'"):
            ds.fetch_hub_dataset(other, Path(other["output"]), download=download)
        assert calls == ["coffee/n1000_seed0.DATASET.json"]
    summary = ds.fetch_hub_dataset(plain, Path(plain["output"]), download=download)
    assert calls[-1] == "coffee/n1000_seed0.hdf5" and Path(plain["output"]).exists()
    assert summary["hub"]["record"] == {"generator": "cpgen", "task": "coffee", "scene": "ours", "selection": selection,
                                        "method": method, "generation": "pool_robosuite_image_xml",
                                        "observation": "image_highres"}


def test_hub_record_without_names_is_refused(tmp_path, monkeypatch):
    """A record that names neither the condition nor a dataset path checks nothing, which is an error, not a pass."""
    from pathlib import Path

    from tmg.config import compose, resolved
    from tmg.data import dataset as ds

    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    plain = resolved(compose("dataset", ["generator=cpgen", "task=coffee", "scene=ours", "selection=ours", "method=skillmix",
                                         "generation=hub_rerender", "observation=image_highres"]))
    record = tmp_path / "record.json"
    record.write_text(json.dumps({"demos": 1000}))
    with pytest.raises(ds.DatasetError, match="nothing to check"):
        ds.fetch_hub_dataset(plain, Path(plain["output"]), download=lambda **kw: str(record))


def test_dataset_names_reads_the_folders_of_a_dataset_path(tmp_path):
    from tmg.core.layout import Condition, dataset_names, dataset_path

    condition = Condition("cpgen", "coffee", "ours", "official", "none", "pool_robosuite_image_xml")
    path = dataset_path(tmp_path / "datasets", condition, "image_highres", 1000, 0)
    assert dataset_names(path) == {"generator": "cpgen", "task": "coffee", "scene": "ours", "selection": "official",
                                   "method": "none", "generation": "pool_robosuite_image_xml", "observation": "image_highres"}
    with pytest.raises(ValueError, match="not a dataset path"):
        dataset_names("image_highres/n1000_seed0.hdf5")


def test_skillmix_nearest_trains_and_generates(tmp_path, monkeypatch):
    """The method config names the published skillmix_nearest datasets for training, and with the nearest-candidate mixer
    in this checkout a pool with it passes the method check (``check_method_config`` refuses only removed methods)."""
    from tmg.config import compose, resolved
    from tmg.generation.method import check_method_config

    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    train = resolved(compose("train", ["generator=dexmimicgen", "task=pick_place", "scene=ours", "selection=ours",
                                       "method=skillmix_nearest", "generation=hub_twosize", "observation=image_highres",
                                       "policy=pi05"]))
    assert train["dataset"]["path"].endswith(
        "/dexmimicgen/pick_place/ours/ours/skillmix_nearest/hub_twosize/image_highres/n1000_seed0.hdf5")
    generate = resolved(compose("generate", ["generator=dexmimicgen", "task=pick_place", "scene=ours", "selection=ours",
                                             "method=skillmix_nearest", "generation=pool_isaac"]))
    assert generate["method"]["mixing"]["candidates"]
    check_method_config(generate["method"])
    with pytest.raises(ValueError, match="no longer supported"):
        check_method_config({**generate["method"], "tracking": {"enabled": True}})


def test_hub_generation_has_no_pool_to_generate(tmp_path, monkeypatch):
    from tmg.config import compose
    from tmg.generation import runner

    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    with pytest.raises(runner.PoolError, match="no pool to generate"):
        runner.run_pool(compose("generate", ["task=square", "scene=ours", "selection=ours", "method=none", "generation=hub"]))


def _add_isaaclab_replay_groups(pool, rng, skip=None):
    """Nested initial_state/ and states/ groups as Isaac Lab's recorder writes them (rope: articulation + deformable
    object), gzip-compressed, in every demo of the pool except ``skip`` = (chunk, demo key)."""
    for demo_file in sorted(pool.glob(f"{CHUNKS_DIR}/*/*/demo.hdf5")):
        with h5py.File(demo_file, "a") as f:
            for key, g in f["data"].items():
                n = g["actions"].shape[0]
                del g["states"]                                   # Isaac Lab demos have no flat state vector
                for name, steps in (("initial_state", 1), ("states", n)):
                    if skip == (demo_file.parent.parent.name, key) and name == "states":
                        continue
                    robot = g.create_group(f"{name}/articulation/robot")
                    robot.create_dataset("joint_position", data=rng.normal(size=(steps, 9)).astype(np.float32), compression="gzip")
                    robot.create_dataset("root_pose", data=rng.normal(size=(steps, 7)).astype(np.float32), compression="gzip")
                    rope = g.create_group(f"{name}/deformable_object/object")
                    rope.create_dataset("nodal_position", data=rng.normal(size=(steps, 549, 3)).astype(np.float32),
                                        compression="gzip", compression_opts=4)
                    rope.attrs["note"] = "nodes"


def _same_tree(a, b, path=""):
    """Every key, shape, dtype, filter, attribute and value of group ``a`` equals ``b``'s."""
    assert sorted(a.keys()) == sorted(b.keys()), path
    assert dict(a.attrs) == dict(b.attrs), path
    for k in a:
        if isinstance(a[k], h5py.Group):
            _same_tree(a[k], b[k], f"{path}/{k}")
            continue
        assert a[k].shape == b[k].shape and a[k].dtype == b[k].dtype and a[k].compression == b[k].compression, f"{path}/{k}"
        assert np.array_equal(a[k][()], b[k][()]), f"{path}/{k}"


def test_isaaclab_datasets_copy_the_replay_groups_of_the_same_demo(tmp_path, capsys):
    """The Isaac Lab adapter's layout copies initial_state/ and states/ of each chosen demo unchanged; a demo without one
    is warned about once per dataset; MimicGen's layout writes no such groups."""
    from tmg.data.dataset import MIMICGEN_LAYOUT, DemoLayout
    from tmg.generation.generators.isaaclab.adapter import IsaacLabGenerator

    rng = np.random.default_rng(3)
    pool = make_pool(tmp_path)
    cands = candidates(pool)
    _add_isaaclab_replay_groups(pool, rng, skip=(cands[3]["chunk"], cands[3]["demo_key"]))
    mg_pool = make_pool(tmp_path / "mg")
    official = IsaacLabGenerator.demo_layout(None)
    assert official["replay_groups"] == ["initial_state", "states"] and official["states_key"] is None
    layout = DemoLayout.from_mapping({**official, "demo_glob": "*/demo.hdf5", "image_key": "{cam}_image",
                                      "labels_from_records": False})
    assert layout.replay_groups == ("initial_state", "states")
    out = tmp_path / "isaac.hdf5"
    write_dataset(out, cands, pool=pool, observation=IMAGE, meta={"label": "pre_noise"}, layout=layout)
    warned = capsys.readouterr().out
    assert warned.count("WARNING") == 1 and "1 of 4 demos have no replay group 'states'" in warned
    with h5py.File(out, "r") as f:
        for j, c in enumerate(cands):
            d = f["data"][f"demo_{j}"]
            with h5py.File(c["demo_file"], "r") as src:
                s = src["data"][c["demo_key"]]
                for name in ("initial_state", "states"):
                    if name in s:
                        _same_tree(s[name], d[name], name)
                    else:
                        assert name not in d
            assert d["initial_state/deformable_object/object/nodal_position"].shape == (1, 549, 3)
    with pytest.raises(ValueError, match="same name"):
        DemoLayout(demo_glob="x", image_key="{cam}", states_key="states", replay_groups=("states",))
    mg = tmp_path / "mimicgen.hdf5"
    write_dataset(mg, candidates(mg_pool)[:2], pool=mg_pool, observation=IMAGE, meta={"label": "pre_noise"}, layout=MIMICGEN_LAYOUT)
    with h5py.File(mg, "r") as f:
        assert "initial_state" not in f["data/demo_0"] and isinstance(f["data/demo_0/states"], h5py.Dataset)


def test_per_step_replay_groups_must_have_one_entry_per_step(tmp_path):
    """The layout declares which replay groups are per step (Isaac Lab: states); a leaf of another length is a
    DatasetError naming it, since a replay would index it by step. initial_state (one entry) is not per step."""
    from tmg.data.dataset import DemoLayout
    from tmg.generation.generators.isaaclab.adapter import IsaacLabGenerator

    official = IsaacLabGenerator.demo_layout(None)
    assert official["per_step_groups"] == ["states"]
    layout = DemoLayout.from_mapping({**official, "demo_glob": "*/demo.hdf5", "image_key": "{cam}_image", "labels_from_records": False})
    assert layout.per_step_groups == ("states",)
    pool = make_pool(tmp_path)
    _add_isaaclab_replay_groups(pool, np.random.default_rng(5))
    cands = candidates(pool)
    write_dataset(tmp_path / "ok.hdf5", cands, pool=pool, observation=IMAGE, meta={"label": "pre_noise"}, layout=layout)
    with h5py.File(cands[1]["demo_file"], "a") as f:                  # one leaf of one demo is a step short
        g = f["data"][cands[1]["demo_key"]]["states/articulation/robot"]
        short = g["root_pose"][:-1]
        del g["root_pose"]
        g.create_dataset("root_pose", data=short)
    with pytest.raises(DatasetError, match=rf"{cands[1]['demo_key']}: replay group 'states' has 1 per-step datasets.*"
                                           rf"states/articulation/robot/root_pose: {cands[1]['n_steps'] - 1}"):
        write_dataset(tmp_path / "short.hdf5", cands, pool=pool, observation=IMAGE, meta={"label": "pre_noise"}, layout=layout)
    assert not (tmp_path / "short.hdf5").exists()
    with pytest.raises(ValueError, match="per_step_groups"):
        DemoLayout(demo_glob="x", image_key="{cam}", states_key=None, replay_groups=("initial_state",), per_step_groups=("states",))


def test_replay_attributes_are_declared_by_the_layout_and_a_missing_one_is_warned_about_once(tmp_path, capsys):
    """model_file is copied because MimicGen's and CP-Gen's layouts declare it (``replay_attrs``), not by a special case of
    the writer; a layout that declares none copies none; a demo that lacks a declared one is reported once per dataset."""
    from tmg.data.dataset import MIMICGEN_LAYOUT, DemoLayout
    from tmg.generation.generators.cpgen.adapter import CPGenGenerator
    from tmg.generation.generators.isaaclab.adapter import IsaacLabGenerator
    from tmg.generation.generators.mimicgen.adapter import MimicGenGenerator

    assert MimicGenGenerator.demo_layout(None)["replay_attrs"] == ["model_file"] == CPGenGenerator.demo_layout(None)["replay_attrs"]
    assert MIMICGEN_LAYOUT.replay_attrs == ("model_file",) and "replay_attrs" not in IsaacLabGenerator.demo_layout(None)
    pool = make_pool(tmp_path)
    cands = candidates(pool)
    with h5py.File(cands[2]["demo_file"], "a") as f:
        del f["data"][cands[2]["demo_key"]].attrs["model_file"]
    write_dataset(tmp_path / "mg.hdf5", cands, pool=pool, observation=IMAGE, meta={"label": "pre_noise"})
    out = capsys.readouterr().out
    assert out.count("WARNING") == 1 and "1 of 4 demos have no replay attribute 'model_file'" in out
    with h5py.File(tmp_path / "mg.hdf5", "r") as f:
        assert ["model_file" in f["data"][f"demo_{j}"].attrs for j in range(4)] == [True, True, False, True]
    plain = DemoLayout(demo_glob="*/demo.hdf5", image_key="{cam}_image")           # declares no replay attribute
    write_dataset(tmp_path / "plain.hdf5", cands, pool=pool, observation=IMAGE, meta={"label": "pre_noise"}, layout=plain)
    with h5py.File(tmp_path / "plain.hdf5", "r") as f:
        assert all("model_file" not in f["data"][k].attrs for k in f["data"]) and "WARNING" not in capsys.readouterr().out
    other = DemoLayout(demo_glob="*/demo.hdf5", image_key="{cam}_image", replay_attrs=("model_file", "scene_usd"))
    write_dataset(tmp_path / "other.hdf5", cands, pool=pool, observation=IMAGE, meta={"label": "pre_noise"}, layout=other)
    assert "4 of 4 demos have no replay attribute 'scene_usd'" in capsys.readouterr().out


def test_invalid_successes_keep_their_place_in_the_demo_file_and_are_left_out_of_the_dataset(tmp_path, capsys):
    """An Isaac Lab attempt of a mixing method whose subtask scene could not be read is exported by the official recorder
    (it succeeded) but is not a demonstration of the method: the k-th demo stays the k-th success, the invalid one is not a
    candidate."""
    pool = make_pool(tmp_path, chunks=1, attempts=6)                   # successes: attempts 0, 2, 4 = demo_0, demo_1, demo_2
    before = candidates(pool)
    records = pool / CHUNKS_DIR / "seed1" / RECORDS_DIR / ATTEMPTS_JSONL
    lines = [json.loads(text) for text in records.read_text().splitlines()]
    lines[2]["invalid"] = "scene_error"
    records.write_text("".join(json.dumps(line) + "\n" for line in lines))
    after = candidates(pool)
    assert [(c["attempt"], c["demo_key"]) for c in before] == [(0, "demo_0"), (2, "demo_1"), (4, "demo_2")]
    assert [(c["attempt"], c["demo_key"]) for c in after] == [(0, "demo_0"), (4, "demo_2")]
    assert "1 successful attempts" in capsys.readouterr().out and "scene_error" not in str(after)


def test_channel_stats_stay_exact_over_many_pixels():
    """More pixels per channel than a float32 running sum can count (2**24 ones): the counts are integers, so the mean
    of constant frames is the constant and the spread is zero."""
    frames = np.full((70, 512, 512, 3), 204, dtype=np.uint8)
    assert frames[..., 0].size > 2**24
    stats = channel_stats(frames)
    assert np.allclose(stats["mean"].ravel(), 0.8, atol=1e-7) and np.allclose(stats["std"].ravel(), 0.0, atol=1e-7)
    assert np.array_equal(stats["min"], stats["max"]) and np.allclose(stats["max"].ravel(), 0.8, atol=1e-7)
