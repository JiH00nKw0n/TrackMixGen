"""Copy of a CP-Gen task's prepared source folder with the per-demonstration constraint windows of a reviewed windows file.

    python scripts/cpgen_reviewed_windows.py --source /data/sources/cpgen/hammer_cleanup \
        --windows configs/experiment/generator/cpgen/windows/hammer_cleanup_1212.json --out /data/sources/cpgen/hammer_cleanup_win1212

The code-derived windows of demonstrations 1 to 9 (windows.py, calibrated on demonstration 0) can miss an interaction; a
reviewed file replaces them (the user's Threading windows of 2026-12-07, the Hammer and Mug Cleanup windows of 2026-12-12).
The output folder holds the source file, the annotation, a manifest and the windows report, so that generation reads it with
``task.source=<out>/source.hdf5`` and nothing else changes: CP-Gen's ``load_demos`` reads each demonstration's
``constraint_data`` and only the ``timesteps`` differ from the source folder (checked on the written file, together with the
states and actions). The source folder is not modified. Runs in the CP-Gen image (h5py, tmg).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import h5py

from tmg.core.layout import indexed_keys, key_index
from tmg.generation.generators.cpgen import windows as win
from tmg.generation.generators.cpgen.sources import WINDOWS_SUFFIX, manifest_path


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def constraint_keys(group) -> list[str]:
    """``c0, c1, ...`` in constraint order."""
    return sorted(group.keys(), key=lambda k: int(k[1:]))


def stored_windows(path: Path) -> dict[int, list[list[int]]]:
    with h5py.File(path, "r") as f:
        out = {}
        for key in indexed_keys(f["data"].keys()):
            g = f["data"][key][win.GROUP]
            out[key_index(key)] = [[json.loads(g[c][()])["timesteps"][0], json.loads(g[c][()])["timesteps"][-1] + 1] for c in constraint_keys(g)]
        return out


def check_copy(new: Path, old: Path, windows: dict[int, list[tuple[int, int]]]) -> None:
    """Only the timesteps of the constraint data differ between the two files; the timesteps are the reviewed windows."""
    with h5py.File(new, "r") as h, h5py.File(old, "r") as o:
        assert sorted(h["data"].keys()) == sorted(o["data"].keys())
        for key in h["data"].keys():
            idx, a, b = key_index(key), h["data"][key], o["data"][key]
            for name in ("actions", "states"):
                assert (a[name][()] == b[name][()]).all(), (key, name)
            assert set(a.attrs.keys()) == set(b.attrs.keys()) and a.attrs["model_file"] == b.attrs["model_file"], key
            ca, cb = constraint_keys(a[win.GROUP]), constraint_keys(b[win.GROUP])
            assert ca == cb, key
            for k, c in enumerate(ca):
                x, y = json.loads(a[win.GROUP][c][()]), json.loads(b[win.GROUP][c][()])
                t = x.pop("timesteps")
                y.pop("timesteps")
                assert x == y, (key, c)
                if idx in windows:
                    assert t == list(range(*windows[idx][k])), (key, c)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", required=True, help="prepared source folder (source.hdf5, constraints.json, manifest, windows report)")
    ap.add_argument("--windows", required=True, help="reviewed windows file (JSON)")
    ap.add_argument("--out", required=True, help="new folder; must not exist")
    args = ap.parse_args()
    src, out, wfile = Path(args.source), Path(args.out), Path(args.windows)
    source, annotation = src / "source.hdf5", src / "constraints.json"
    if out.exists():
        raise SystemExit(f"{out} exists; not overwriting")
    doc = json.loads(wfile.read_text())
    constraints = json.loads(annotation.read_text())
    with h5py.File(source, "r") as f:
        lengths = {key_index(k): int(f["data"][k]["actions"].shape[0]) for k in f["data"].keys()}
    windows = win.reviewed_windows(doc, constraints, lengths)
    before = stored_windows(source)

    out.mkdir(parents=True)
    target = out / "source.hdf5"
    shutil.copy2(source, target)
    shutil.copy2(annotation, out / "constraints.json")
    written = win.write_constraint_data(str(target), constraints, windows)
    missing = sorted(i for i in before if written.get(i) != len(constraints) or (i not in windows and i != 0))
    if missing:
        raise SystemExit(f"demos without reviewed windows or not written: {missing}")
    check_copy(target, source, windows)
    after = stored_windows(target)

    report_src = source.with_suffix(WINDOWS_SUFFIX)
    report = json.loads(report_src.read_text()) if report_src.exists() else {}
    report.update({"windows": {str(i): w for i, w in after.items()},
                   "windows_before_review": {str(i): w for i, w in before.items()},
                   "reviewed_windows_file": wfile.name, "reviewed_windows_md5": md5(wfile),
                   "derived_from": str(source)})
    target.with_suffix(WINDOWS_SUFFIX).write_text(json.dumps(report, indent=1))
    manifest = json.loads(manifest_path(source).read_text())
    manifest.update({"path": str(target), "bytes": target.stat().st_size, "md5": md5(target), "annotation": str(out / "constraints.json"),
                     "reviewed_windows": {"file": wfile.name, "md5": md5(wfile), "derived_from": str(source)}})
    manifest_path(target).write_text(json.dumps(manifest, indent=1))
    changed = {i: [(before[i][k], list(w)) for k, w in enumerate(after[i]) if before[i][k] != list(w)] for i in after}
    print(json.dumps({"out": str(out), "md5": manifest["md5"], "changed": {str(i): c for i, c in changed.items() if c}}))
    print("REVIEWED_WINDOWS_OK")


if __name__ == "__main__":
    main()
