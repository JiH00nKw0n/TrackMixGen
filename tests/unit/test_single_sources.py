import h5py
import numpy as np

from tmg.generation.generators._sources import single_source_path, write_single_sources


def test_write_single_sources_one_demo_per_file(tmp_path):
    source = tmp_path / "source.hdf5"
    with h5py.File(source, "w") as f:
        f.attrs["a"] = 1
        data = f.create_group("data")
        data.attrs.update({"env_args": "{}", "total": 9})
        for k in (0, 10, 2):
            g = data.create_group(f"demo_{k}")
            g.attrs["num_samples"] = k + 1
            g.create_dataset("actions", data=np.zeros((k + 1, 2)))
        f.create_group("mask")
    files = write_single_sources(source)
    assert files == [single_source_path(source, i) for i in range(3)]
    assert files[2] == tmp_path / "single" / "source_demo2.hdf5"
    with h5py.File(files[2], "r") as f:            # index order: demo_0, demo_2, demo_10
        assert list(f["data"].keys()) == ["demo_10"] and int(f["data"].attrs["total"]) == 11
        assert f.attrs["a"] == 1 and "mask" not in f
