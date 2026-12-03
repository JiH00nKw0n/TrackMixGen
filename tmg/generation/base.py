"""The generator contract every adapter implements and the runner relies on.

A generator adapter knows one official package. It prepares a chunk (writes the generator's own config and a
chunk spec), says how to launch the chunk process, and recognises when a chunk finished. Everything else
(chunk plan, parallel launch, resume, provenance, records) is shared code in ``tmg.generation.runner`` and
``tmg.core``. Adapters may import their official package only inside the chunk process, never at module
import time, because the runner also runs where the package is absent.
"""
from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from tmg.core import egl
from tmg.core.chunks import Chunk
from tmg.core.records import RECORDS_DIR
from tmg.generation.method.fit_layout import FitLayout

# The renderer a chunk spec without one counts as (``tmg.core.egl.renderer``): such a spec was written before 2026-11-22,
# when the robosuite images still could render with Mesa (the A100 did), or by an Isaac Lab image, which renders with Isaac Sim and always compares
# equal to itself. Main renders with EGL only; keeping "mesa" here makes an old Mesa pool refused, not silently mixed.
LEGACY_RENDER = "mesa"
# Task-config keys that say how finished records are READ (``task.fit``: the fit layout of ``tmg fit_coefficients``;
# ``task.replay``: which stored frames ``tmg rerender`` must not trust), not
# how a chunk is generated: left out of the chunk identity, so declaring or changing them keeps finished pools reusable.
NON_IDENTITY_TASK_KEYS = ("fit", "replay")
CALIBRATION = "calibration"         # generation.purpose of the pools tmg fit_coefficients reads (pool_unmix.yaml)


@dataclass
class ChunkSpec:
    """Everything a chunk process needs, written to ``<chunk>/chunk_spec.json``."""
    generator: str
    chunk: dict                     # index, seed, attempts
    folder: str
    records_dir: str
    task: dict
    scene: dict                     # leaf scene with its parent chain inlined under 'parent'
    method: dict
    protocol: dict
    generator_config: str           # path of the official generator's own config file
    expected_outputs: list = field(default_factory=list)   # files that must exist when the chunk finished
    extra: dict = field(default_factory=dict)
    render: str | None = None       # offscreen renderer (tmg.core.egl.renderer); None in specs written before 2026-11-22
    # How the runtime reads a subtask's scene for the records and the mixer (the Isaac Lab adapters: ``held_rule``). Not
    # part of the identity: the values are written into every record (``held_rule``) and into the rule file, and the fit
    # and the mixer refuse records or scenes measured otherwise, so finished chunks stay reusable.
    scene_reading: dict = field(default_factory=dict)

    def identity(self) -> dict:
        """What must be equal for a finished chunk to be reused (machine-specific paths, ``scene_reading`` and the task's
        ``NON_IDENTITY_TASK_KEYS`` excluded). The renderer is part of it: Mesa and EGL images differ (2026-11-22: 50-61 %
        of the pixels), so an old Mesa pool (no ``render``) refuses to continue under EGL."""
        task = {k: v for k, v in self.task.items() if k not in NON_IDENTITY_TASK_KEYS}
        return {"generator": self.generator, "chunk": self.chunk, "task": _without_paths(task),
                "scene": self.scene, "method": _without_paths(self.method), "protocol": self.protocol,
                "extra": self.extra, "render": self.render or LEGACY_RENDER}


def _deep_merge(base: dict, extra: Mapping) -> dict:
    """Copy of ``base`` with ``extra`` merged in; nested mappings merge, other values replace."""
    out = dict(base)
    for k, v in extra.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, Mapping) and isinstance(out.get(k), Mapping) else v
    return out


def apply_method_overrides(method: dict, generator_cfg: Mapping) -> dict:
    """The method config with ``generator_cfg['method_overrides'][method.name]`` merged in.

    Method files (``configs/experiment/method``) hold generator-independent values; a generator lists the few
    values that must differ for it (for example DexMimicGen's 40-degree anchor bound and closure-based hand
    events) under ``method_overrides: {<method name>: {...}}`` in its own config file.
    """
    overrides = (generator_cfg.get("method_overrides") or {}).get(method.get("name"), None) if method else None
    if not overrides:
        return dict(method)
    merged = _deep_merge(method, overrides)
    merged["overrides_from_generator"] = str(generator_cfg.get("name"))
    return merged


def _without_paths(mapping: dict) -> dict:
    """Copy of ``mapping`` without string values that look like paths, so chunk identities compare across
    machines.
    """
    out = {}
    for k, v in mapping.items():
        if isinstance(v, str) and ("/" in v or v.startswith("$")):
            continue
        out[k] = _without_paths(v) if isinstance(v, dict) else v
    return out


class SyntheticDataGenerator(ABC):
    """Base of all generator adapters.

    Class attributes: ``name`` is the generator name (``generator.name`` of its config file); ``entrypoint_module`` is
    the module the default :meth:`chunk_command` runs with ``python -m <module> --spec <path>``.

    What shared code needs to know about a generator is asked here, never derived from its name or its simulator's:
    :meth:`fit_layout` (how ``tmg fit_coefficients`` reads its records), :attr:`simulator` (``generator.simulator``, the key
    of per-simulator machine settings such as ``cluster.max_workers_by_simulator``), :attr:`default_max_workers`
    (``generator.default_max_workers``: how many of its chunk processes a machine runs at once unless the machine says
    otherwise) and :attr:`supports_byte_verify` (``generator.byte_verify``: ``tmg verify_baseline`` can compare its output
    with the official generator's byte for byte).
    """

    name: str = "abstract"
    entrypoint_module: str = ""

    def __init__(self, cfg: dict):
        """``generator`` and ``task`` are always present; ``scene``, ``method`` and ``generation`` only in the
        commands that generate (``sources`` composes none of them). The method config is the generator-independent
        file with the generator's ``method_overrides`` for that method merged in (``apply_method_overrides``)."""
        self.cfg = cfg
        self.generator_cfg = dict(cfg["generator"])
        self.task = dict(cfg["task"])
        self.scene = dict(cfg.get("scene") or {})
        self.method = apply_method_overrides(dict(cfg.get("method") or {}), self.generator_cfg)
        self.generation = dict(cfg.get("generation") or {})
        self.protocol = dict(self.generation.get("protocol") or {})

    @property
    def simulator(self) -> str:
        """``generator.simulator`` of the generator config (empty when it names none)."""
        return str(self.generator_cfg.get("simulator") or "")

    @property
    def default_max_workers(self) -> int | None:
        """``generator.default_max_workers``: the most chunk processes of this generator one pool runs at once with
        ``workers: auto`` on a machine that names no cap of its own for the simulator (None: the machine's
        ``max_workers`` alone). A generator whose chunk process is heavy (an Isaac Sim instance) declares it, so no
        machine starts dozens of them for lack of a setting."""
        value = self.generator_cfg.get("default_max_workers")
        return None if value is None else int(value)

    @property
    def supports_byte_verify(self) -> bool:
        """``generator.byte_verify``: a rerun with the same seed is byte-identical and the generator writes the statistics
        ``tmg verify_baseline`` compares (the Makefile reads the same key)."""
        return bool(self.generator_cfg.get("byte_verify", False))

    def needs_subtask_scenes(self) -> bool:
        """True when the pool is only useful with the scene of every subtask in its records: a pool the SkillMix fit reads
        (``generation.purpose: calibration``) or one of a mixing method (a subtask without its scene is not mixed)."""
        return self.generation.get("purpose") == CALIBRATION or bool((self.method.get("mixing") or {}).get("enabled"))

    def fit_layout(self) -> FitLayout:
        """How ``tmg fit_coefficients`` reads this generator's records (``tmg.generation.method.fit_layout``)."""
        raise NotImplementedError(f"{type(self).__name__} declares no fit layout: tmg fit_coefficients cannot read its records")

    def require_generation_config(self) -> None:
        """Raise ``KeyError`` when the command's config lacks the ``scene``, ``method`` or ``generation`` group."""
        for key in ("scene", "method", "generation"):
            if not getattr(self, key):
                raise KeyError(f"this command needs the '{key}' config group (command {self.cfg.get('command')!r} has none)")

    # sources --------------------------------------------------------------------------------------
    def source_path(self) -> Path:
        """Path of the task's source demonstration file (``task.source``)."""
        return Path(str(self.task["source"])).expanduser()

    def check_sources(self) -> list[str]:
        """Problems that stop generation (missing source files), empty when ready."""
        path = self.source_path()
        return [] if path.exists() else [f"source demonstrations missing: {path} (run 'tmg sources')"]

    @abstractmethod
    def fetch_sources(self) -> dict:
        """Download and prepare the source demonstrations; returns a manifest dict."""

    # chunks ---------------------------------------------------------------------------------------
    @abstractmethod
    def prepare_chunk(self, chunk: Chunk, folder: Path) -> ChunkSpec:
        """Write the official config of the chunk into ``folder`` and return the spec."""

    def _spec(self, chunk: Chunk, folder: Path, *, scene: dict, generator_config: str, expected_outputs: list,
              extra: dict, protocol: dict | None = None, generator: str | None = None) -> ChunkSpec:
        """The ``ChunkSpec`` of ``chunk`` in ``folder`` with the fields every adapter fills the same way.

        ``chunk`` becomes ``{"index", "seed", "attempts"}``, ``records_dir`` is ``<folder>/records``, ``task`` and
        ``method`` are the adapter's, ``protocol`` defaults to the adapter's and ``generator`` to the config's
        ``generator.name``. ``extra`` is written as given: its keys and values are part of the chunk identity, so the
        adapter adds ``graft_hashes`` itself with :meth:`graft_hashes`.
        """
        folder = Path(folder)
        return ChunkSpec(
            generator=self.generator_cfg["name"] if generator is None else generator,
            chunk={"index": chunk.index, "seed": chunk.seed, "attempts": chunk.attempts},
            folder=str(folder), records_dir=str(folder / RECORDS_DIR), task=self.task, scene=scene, method=self.method,
            protocol=self.protocol if protocol is None else protocol, generator_config=generator_config,
            expected_outputs=list(expected_outputs), extra=extra, render=egl.renderer())

    def graft_hashes(self) -> dict:
        """``generator.graft_hashes`` as a plain dict (the pinned source hashes the chunk process verifies)."""
        return dict(self.generator_cfg.get("graft_hashes") or {})

    def chunk_command(self, spec: ChunkSpec, spec_path: Path) -> list[str]:
        """Command line of the chunk process: ``python -m <entrypoint_module> --spec <spec_path>``."""
        if not self.entrypoint_module:
            raise NotImplementedError(f"{type(self).__name__} sets no entrypoint_module and overrides no chunk_command")
        return [sys.executable, "-m", self.entrypoint_module, "--spec", str(spec_path)]

    @abstractmethod
    def chunk_result(self, spec: ChunkSpec) -> dict | None:
        """Summary of a finished chunk (attempts, successes, ...) or None when it did not finish."""

    def summarize_chunk(self, spec: ChunkSpec) -> dict:
        """The chunk result of the attempts a chunk's records hold, whatever the chunk's plan: what ``tmg close_chunks``
        writes into ``CHUNK_DONE.json`` of a chunk it closes on what it held. By default the attempt and success counts;
        an adapter adds what its own :meth:`chunk_result` reports of a finished chunk."""
        from tmg.core.records import read_attempts

        records = read_attempts(Path(spec.records_dir))
        return {"attempts": len(records), "successes": sum(1 for r in records if r.get("success"))}

    @abstractmethod
    def demo_layout(self) -> dict:
        """How ``tmg dataset`` reads this generator's chunk outputs (the ``tmg.data.dataset.DemoLayout`` fields)."""

    def extra_image_sizes(self) -> list[list[int]]:
        """Further ``[height, width]`` at which the pool's records hold the camera frames next to the stored size
        (``tmg.data.dataset.DemoLayout.sized_images``; the Isaac Lab generators: generation.protocol.extra_image_sizes)."""
        return []

    def chunk_environment(self) -> dict:
        """Extra environment variables of a chunk process."""
        return {}

    def prepare_selection(self, chosen: list[dict], *, pool: Path, output: Path, observation: dict) -> tuple[list[dict], dict | None]:
        """Step of ``tmg dataset`` between the selection and the writing (CP-Gen: the noisy-state replay).

        Returns:
            The candidates to write (by default the chosen ones as they are) and a summary for the sidecar, or None.
        """
        return chosen, None
