"""``tmg close_chunks``: close the unfinished chunks of a stopped pool on the demonstrations they hold.

A pool stopped before its chunks finished (the server went down, the chunk processes were killed) keeps every attempt
its chunk processes wrote, but a rerun of the pool would delete those chunks (``clear_partial_chunk``) and start them from
attempt 0. Closing keeps them instead: each unfinished chunk becomes a finished chunk with the successes it holds, and a
fill pool (a generation of the same settings with seeds of its own) generates the missing successes, which the dataset
step draws together with these (``tmg dataset ... select_from=[<pool>, <fill pool>]``).

A process killed with SIGKILL can leave its last episode half written, in the generator's demonstration file or in the
records. Closing a chunk therefore:

1. opens the demonstration file read-only and pairs its k-th demo with the k-th successful attempt record (the dataset
   step's pairing, ``tmg.data.dataset.chunk_candidates``); the intact prefix ends at the first pair whose demo cannot be
   read in full, lacks a dataset the demo before it has, or whose step counts or record files (attempt npz and the
   layout's per-step record files) do not match the record;
2. writes a copy of the demonstration file with the intact demos only, the original kept as ``<name>.before_close``;
3. writes ``records/attempts.jsonl`` with the attempt lines before the first success that was not kept (the original
   kept as ``attempts.jsonl.before_close``; a last line cut off mid-write is dropped), so the records hold as many
   successes as the file holds demos, which ``validate_records`` and the dataset step's pairing then check;
4. writes ``CHUNK_DONE.json``: the generator's chunk result of the kept attempts (``summarize_chunk``) with
   ``closed_early`` {target, target_counts, successes, reason, ...}. The chunk's ``chunk_spec.json`` is left as it was, so
   the runner sees a finished chunk of its own plan and never deletes or reruns it.

When every chunk of the pool's plan has finished, the pool's ``DONE.json`` is written as the runner writes it.

A chunk is refused while it may still be written: a visible process works in its folder (``/proc``: working directory,
command line or an open file), or a file in it changed within ``min_idle_minutes``. A chunk whose ``chunk_spec.json`` is
not the chunk the given configuration makes is refused too (the runner would call it changed). Closing is idempotent: it
always starts from the originals (the ``.before_close`` files once they exist) and writes ``CHUNK_DONE.json`` last, so a
run that stopped half way is repeated from the start, and a chunk that is finished is left alone.
"""
from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from pathlib import Path

import h5py
import numpy as np

from tmg.config import resolved
from tmg.core.chunks import (
    CHUNK_DONE,
    CHUNK_SPEC,
    POOL_DONE,
    chunk_is_done,
    plan_chunks,
    read_json,
    write_json,
)
from tmg.core.layout import indexed_keys, part_file
from tmg.core.records import ATTEMPTS_JSONL, NPZ_FORMAT, RECORDS_DIR, record_file, validate_records
from tmg.data.dataset import DatasetError, DemoLayout, chunk_candidates, generator_layout, leaf_lengths
from tmg.generation.base import ChunkSpec

BEFORE_CLOSE = ".before_close"          # suffix of the originals a closed chunk keeps


class CloseError(RuntimeError):
    """A chunk cannot be closed (still written, made under another configuration, unreadable)."""


def before_close(path: Path) -> Path:
    """The name the original of ``path`` is kept under once the chunk is closed: ``<name>.before_close``."""
    return path.with_name(path.name + BEFORE_CLOSE)


def original(path: Path) -> Path:
    """The original of a file a close rewrites: ``<name>.before_close`` once it exists, else the file itself."""
    return before_close(path) if before_close(path).exists() else path


# is the chunk still written? ---------------------------------------------------------------------------------------------
def _inside(path: str, folder: Path) -> bool:
    return path == str(folder) or path.startswith(str(folder) + os.sep)


def live_processes(folder: Path, proc: Path = Path("/proc")) -> list[str]:
    """``pid (command)`` of every process visible in ``proc`` whose working directory, command line or an open file is in
    ``folder``. Only this machine's (or this container's) processes are visible; processes of other users or containers
    may be hidden."""
    folder = Path(folder).resolve()
    out = []
    if not proc.is_dir():
        return out
    for entry in proc.iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
            paths = [os.readlink(entry / "cwd")]
            fds = entry / "fd"
            paths += [os.readlink(fd) for fd in fds.iterdir()] if fds.is_dir() else []
        except OSError:                 # gone meanwhile, or another user's process
            continue
        if str(folder) in cmdline or any(_inside(p, folder) for p in paths):
            out.append(f"{entry.name} ({cmdline[:120]})")
    return out


def _written_by_close(path: Path) -> bool:
    """A file an earlier, interrupted close wrote: a ``.part`` file or a rewritten file whose original is kept."""
    return path.suffix == ".part" or before_close(path).exists()


def recent_writes(folder: Path, idle_seconds: float, now: float | None = None) -> list[str]:
    """Files in ``folder`` modified within the last ``idle_seconds`` (relative paths), apart from those a close wrote."""
    now = time.time() if now is None else now
    return sorted(str(p.relative_to(folder)) for p in Path(folder).rglob("*")
                  if p.is_file() and not _written_by_close(p) and now - p.stat().st_mtime < idle_seconds)


def activity(folder: Path, idle_seconds: float) -> list[str]:
    """Why ``folder`` may still be written (``live_processes``, ``recent_writes``); empty when it is quiet."""
    problems = [f"process {p} works in it" for p in live_processes(folder)]
    recent = recent_writes(folder, idle_seconds)
    if recent:
        problems.append(f"{len(recent)} files changed within {idle_seconds / 60:.0f} min, e.g. {recent[:3]}")
    return problems


# what of the chunk is intact ---------------------------------------------------------------------------------------------
def read_attempt_lines(path: Path) -> tuple[list[dict], bool]:
    """The attempt lines of an ``attempts.jsonl`` and whether a last line cut off mid-write was dropped.

    Raises:
        CloseError: a line other than the last is not JSON.
    """
    raw = [line for line in Path(path).read_text().splitlines() if line.strip()] if Path(path).exists() else []
    lines = []
    for i, line in enumerate(raw):
        try:
            lines.append(json.loads(line))
        except json.JSONDecodeError as error:
            if i < len(raw) - 1:
                raise CloseError(f"{path}: line {i + 1} of {len(raw)} is not JSON ({error})") from error
            return lines, True
    return lines, False


def _read_leaves(group: h5py.Group) -> dict[str, int]:
    """``{path: first-axis length}`` of every dataset under ``group``, each read in full (a dataset cut off mid-write
    raises here rather than in the dataset step)."""
    lengths = leaf_lengths(group)
    for path in lengths:
        group[path][()]
    return lengths


def _record_problems(records: Path, attempt: int, n_steps: int, layout: DemoLayout) -> list[str]:
    """Problems of an attempt's record files: the attempt npz (``w_pos`` of ``n_steps`` entries, as ``validate_records``
    checks) and every per-step record file of the layout (``DemoLayout.step_record_formats``), each read in full."""
    problems = []
    npz = record_file(records, NPZ_FORMAT, attempt)
    try:
        with np.load(npz) as z:
            if z["w_pos"].shape[0] != n_steps:
                problems.append(f"{npz.name}: {z['w_pos'].shape[0]} steps, record says {n_steps}")
    except Exception as error:  # noqa: BLE001 - missing, truncated or corrupt: the attempt is not intact
        problems.append(f"{npz.name}: {error!r}")
    for name_format in layout.step_record_formats():
        path = record_file(records, name_format, attempt)
        try:
            with np.load(path) as z:
                wrong = {k: z[k].shape[0] for k in z.files if z[k].shape[0] != n_steps}
            if wrong:
                problems.append(f"{path.name}: arrays without {n_steps} steps {wrong}")
        except Exception as error:  # noqa: BLE001
            problems.append(f"{path.name}: {error!r}")
    return problems


def demo_problems(demo: h5py.Group, record: dict, records: Path, layout: DemoLayout, reference: set[str] | None) -> list[str]:
    """Why a demo and its successful attempt record are not an intact pair; empty when they are.

    Args:
        demo: the demo group of the generator's demonstration file.
        record: its attempt line.
        records: the chunk's records folder.
        layout: where the generator keeps actions, states and per-step record files.
        reference: the dataset paths of the intact demo before it (None for the first demo); a demo cut off mid-write
            lacks some of them.
    """
    n = int(record["n_steps"])
    try:
        lengths = _read_leaves(demo)
    except Exception as error:  # noqa: BLE001
        return [f"unreadable: {error!r}"]
    problems = []
    if reference is not None and set(lengths) != reference:
        problems.append(f"datasets differ from the demo before it: missing {sorted(reference - set(lengths))[:5]}, "
                        f"extra {sorted(set(lengths) - reference)[:5]}")
    per_step = [layout.actions_key] + ([layout.states_key] if layout.states_key else [])
    per_step += [p for p in lengths if p.split("/")[0] in layout.per_step_groups]
    missing = [g for g in (layout.actions_key, *layout.replay_groups) if g not in demo]
    if missing:
        problems.append(f"missing {missing}")
    wrong = {p: lengths[p] for p in per_step if p in lengths and lengths[p] != n}
    if wrong:
        problems.append(f"per-step datasets without the record's {n} steps: {dict(list(wrong.items())[:5])}")
    return problems + _record_problems(records, int(record["attempt"]), n, layout)


def intact_prefix(demo_file: Path | None, lines: list[dict], records: Path, layout: DemoLayout) -> tuple[list[str], dict | None]:
    """The demo keys of the intact prefix (module docstring, step 1) and the first pair that is not intact
    (``{demo_key, attempt, problems}``; None when the prefix ends only because one side has no more entries).

    Raises:
        CloseError: the demonstration file cannot be opened.
    """
    successes = [r for r in lines if r.get("success")]
    if demo_file is None or not successes:
        return [], None
    try:
        f = h5py.File(demo_file, "r")
    except OSError as error:
        raise CloseError(f"{demo_file} cannot be opened read-only ({error}); not closing this chunk") from error
    with f:
        keys = indexed_keys(f["data"].keys()) if "data" in f else []
        kept, reference = [], None
        for key, record in zip(keys, successes):
            problems = demo_problems(f["data"][key], record, records, layout, reference)
            if problems:
                return kept, {"demo_key": key, "attempt": int(record["attempt"]), "problems": problems}
            kept.append(key)
            reference = set(leaf_lengths(f["data"][key]))
    return kept, None


def kept_lines(lines: list[dict], successes: int) -> list[dict]:
    """The attempt lines before the first success beyond the first ``successes`` successes (all lines when there is none)."""
    seen = 0
    for i, line in enumerate(lines):
        if line.get("success"):
            if seen == successes:
                return lines[:i]
            seen += 1
    return list(lines)


# writing ----------------------------------------------------------------------------------------------------------------
def write_demo_subset(src: Path, dst: Path, keys: list[str], actions_key: str) -> None:
    """Write ``dst`` as ``src`` with only the demos ``keys`` under ``data`` (copied unchanged: datasets, attributes, filters).
    Every other group and attribute is copied as it is, except that ``data.attrs["total"]`` (robomimic's step count, when
    present) becomes the kept demos' steps and a ``mask`` group lists only the kept demos."""
    with h5py.File(src, "r") as fin, h5py.File(dst, "w") as fout:
        fout.attrs.update(dict(fin.attrs))
        for name, item in fin.items():
            if name in ("data", "mask"):
                continue
            fin.copy(item, fout, name=name)
        data = fout.create_group("data")
        data.attrs.update(dict(fin["data"].attrs) if "data" in fin else {})
        for key in keys:
            fin.copy(fin["data"][key], data, name=key)
        if "total" in data.attrs:
            data.attrs["total"] = int(sum(data[k][actions_key].shape[0] for k in keys))
        if "mask" in fin:
            mask = fout.create_group("mask")
            for name, ds in fin["mask"].items():
                names = [k for k in ds[()] if (k.decode() if isinstance(k, bytes) else str(k)) in keys]
                mask.create_dataset(name, data=np.array(names, dtype=ds.dtype))


def _replace_keeping_original(path: Path, part: Path) -> None:
    """Move ``part`` to ``path``; the first time, the file at ``path`` is kept as its ``.before_close`` original."""
    if path.exists() and not before_close(path).exists():
        path.replace(before_close(path))
    part.replace(path)


def _demo_file(folder: Path, layout: DemoLayout) -> Path | None:
    """The chunk's demonstration file (``layout.demo_glob``), also when only its ``.before_close`` original is left."""
    hits = sorted(folder.glob(layout.demo_glob)) or [p.with_name(p.name[: -len(BEFORE_CLOSE)])
                                                     for p in sorted(folder.glob(layout.demo_glob + BEFORE_CLOSE))]
    return hits[0] if hits else None


def basic_summary(spec_dict: dict) -> dict:
    """Chunk result without a generator: the attempt and success counts of the records (tests, generators without one)."""
    lines, _ = read_attempt_lines(Path(spec_dict["records_dir"]) / ATTEMPTS_JSONL)
    return {"attempts": len(lines), "successes": sum(1 for r in lines if r.get("success"))}


def close_chunk(folder: Path, layout: DemoLayout, *, reason: str, idle_seconds: float,
                summarize: Callable[[dict], dict] = basic_summary) -> dict:
    """Close one unfinished chunk on its intact demonstrations (module docstring) and return its ``CHUNK_DONE.json``.

    Args:
        folder: the chunk folder (with ``chunk_spec.json``).
        layout: the generator's demo layout (``generator_layout``).
        reason: why the chunk is closed (written into ``closed_early``).
        idle_seconds: refuse when a file of the chunk changed this recently.
        summarize: the chunk result of the kept records from the spec dict (``generator.summarize_chunk``).

    Returns:
        The chunk result; for a chunk that has finished already, its ``CHUNK_DONE.json`` unchanged with ``skipped``.

    Raises:
        CloseError: the chunk may still be written, has no spec, cannot be read, or fails the checks after closing.
    """
    folder = Path(folder)
    if chunk_is_done(folder):
        return {**read_json(folder / CHUNK_DONE), "skipped": "finished already"}
    if not (folder / CHUNK_SPEC).exists():
        raise CloseError(f"{folder.name}: no {CHUNK_SPEC}, so it is not a chunk the runner started")
    busy = activity(folder, idle_seconds)
    if busy:
        raise CloseError(f"{folder.name} may still be written: " + "; ".join(busy))
    spec = read_json(folder / CHUNK_SPEC)
    records = folder / RECORDS_DIR
    jsonl = records / ATTEMPTS_JSONL
    lines, cut_line = read_attempt_lines(original(jsonl))
    demo_file = _demo_file(folder, layout)
    source = original(demo_file) if demo_file is not None else None
    keys, first_problem = intact_prefix(source, lines, records, layout)
    keep = kept_lines(lines, len(keys))

    if demo_file is not None:
        part = part_file(demo_file)
        write_demo_subset(source, part, keys, layout.actions_key)
        _replace_keeping_original(demo_file, part)
    part = part_file(jsonl)
    part.write_text("".join(json.dumps(line) + "\n" for line in keep))
    _replace_keeping_original(jsonl, part)

    validation = validate_records(records, len(keep))
    if not validation["ok"]:
        raise CloseError(f"{folder.name}: the kept records fail validate_records: {validation['error']}")
    try:
        chunk_candidates(folder, layout)               # the dataset step's pairing of demos and successful records
    except DatasetError as error:
        raise CloseError(f"{folder.name}: the closed chunk fails the dataset step's pairing: {error}") from error
    total_successes = sum(1 for r in lines if r.get("success"))
    target = int(spec["chunk"]["attempts"])
    counts = "successes" if bool((spec.get("protocol") or {}).get("guarantee", True)) else "attempts"
    result = summarize(spec)
    result.update(chunk=folder.name, ok=True, closed_early={
        "target": target, "target_counts": counts, "successes": len(keys), "reason": str(reason),
        "attempts_kept": len(keep), "attempts_dropped": len(lines) - len(keep) + int(cut_line),
        "successes_dropped": total_successes - len(keys), "last_line_cut_off": cut_line,
        "first_not_intact": first_problem,
        "originals": sorted(str(p.relative_to(folder)) for p in folder.rglob("*" + BEFORE_CLOSE)),
        "closed": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    write_json(folder / CHUNK_DONE, result)
    return result


# the command ------------------------------------------------------------------------------------------------------------
def close_chunks(cfg) -> dict:
    """Run ``tmg close_chunks`` (module docstring) on the pool of the composed config.

    Returns:
        ``{"ok", "pool", "closed": [chunk results], "skipped": [...], "refused": [...], "pool_done"}``; ``ok`` is false when
        a chunk was refused.
    """
    from tmg.generation.generators import make_generator
    from tmg.generation.runner import spec_differences, spec_in_place_of, summarize_pool

    plain = resolved(cfg)
    generation = plain["generation"]
    pool = Path(str(plain["pool"]))
    generator = make_generator(plain)
    layout = generator_layout(generator)
    chunks = plan_chunks(int(generation["attempts"]), int(generation["chunk"]), int(generation["seed_offset"]))
    wanted = {str(c) for c in plain.get("chunks") or []}
    unknown = wanted - {c.name for c in chunks}
    if unknown:
        raise CloseError(f"chunks {sorted(unknown)} are not in the plan of {pool.name}: {[c.name for c in chunks]}")
    out = {"ok": True, "pool": str(pool), "closed": [], "skipped": [], "refused": [], "pool_done": (pool / POOL_DONE).exists()}
    if out["pool_done"]:
        print(f"[tmg] pool {pool} has finished ({POOL_DONE}); nothing to close", flush=True)
        return out
    for chunk in chunks:
        folder = chunk.folder(pool)
        if (wanted and chunk.name not in wanted) or not folder.exists():
            continue
        if chunk_is_done(folder):
            out["skipped"].append({"chunk": chunk.name, "why": "finished already",
                                   "closed_early": read_json(folder / CHUNK_DONE).get("closed_early") is not None})
            continue
        try:
            differences = spec_differences(folder, spec_in_place_of(generator, chunk, folder))
            if differences:
                raise CloseError(f"{chunk.name}: " + "; ".join(differences) + " (pass the overrides the pool was made with)")
            result = close_chunk(folder, layout, reason=str(plain["reason"]), idle_seconds=60 * float(plain["min_idle_minutes"]),
                                 summarize=lambda spec_dict: generator.summarize_chunk(ChunkSpec(**spec_dict)))
        except CloseError as error:
            out["refused"].append({"chunk": chunk.name, "error": str(error)})
            print(f"[tmg] {chunk.name}: NOT closed: {error}", flush=True)
            continue
        closed = result["closed_early"]
        print(f"[tmg] {chunk.name}: closed with {closed['successes']}/{closed['target']} {closed['target_counts']} "
              f"({closed['successes_dropped']} successes and {closed['attempts_dropped']} attempt lines dropped)", flush=True)
        out["closed"].append(result)
    out["ok"] = not out["refused"]
    if all(chunk_is_done(c.folder(pool)) for c in chunks):
        out["pool_done"] = True
        out["summary"] = summarize_pool(plain, generator, chunks, pool)
    else:
        print(f"[tmg] pool {pool}: {sum(1 for c in chunks if not chunk_is_done(c.folder(pool)))} chunk(s) not finished; "
              f"no {POOL_DONE} written", flush=True)
    return out
