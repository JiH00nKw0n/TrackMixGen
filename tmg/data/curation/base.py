"""Curation of a training dataset: which successes of a pool the dataset keeps, when not a uniform draw.

``tmg dataset`` draws ``size`` successes of the pool uniformly (``curation=none``). A curator replaces that draw: it
scores a candidate set of successes and the dataset keeps ``size`` of them by score. This is where the demonstration
selection baselines of the literature plug in, so that a baseline is compared on the same pool, the same dataset size
and the same training and evaluation as the uniform draw.

    candidates   ``curation.candidates`` successes drawn uniformly from the pool with the dataset seed (null: all of
                 them). The curator sees only these, so a curated dataset is a subset of a defined candidate set; the
                 uniform draw of the same seed and ``size=<candidates>`` is that same set.
    scores       one number per candidate from the curator (higher: keep), from the candidates' low-dimensional states
                 (the task's ``curation.state_groups`` keys, concatenated) and actions (``DemoTable``).
    keep         ``curation.keep.rule``: ``top`` keeps the ``size`` highest scores; ``threshold`` drops the candidates
                 at or below the curator's own threshold and draws ``size`` of the rest uniformly with the dataset seed.

Curators (``curation.type``, one class each, imported when used since they need torch): ``CURATORS``. A curator is a
class with ``from_config(cfg, *, seed)``, ``scores(table) -> Scores`` and ``describe()``. Adding one: write the class in
this folder, register it in ``CURATORS``, and add ``configs/experiment/curation/<name>.yaml`` with its own ``name`` and
``tag`` (the tag names the dataset file and the run folder, so curated results never share a path with uncurated ones).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib import import_module
from typing import Protocol

import numpy as np

CURATORS: dict[str, str] = {                       # curation.type -> "module:Class"
    "deminf": "tmg.data.curation.deminf:DemInf",
    "demo_score": "tmg.data.curation.demo_score:DemoScore",
}
KEEP_RULES = ("top", "threshold")                  # curation.keep.rule


class CurationError(RuntimeError):
    """The curator cannot score the candidates or the keep rule cannot fill the dataset."""


@dataclass
class DemoTable:
    """The candidates as a curator sees them: per demonstration the state rows and the action rows of its steps."""
    states: list                 # per demo: (T, D) float32, the keys of ``state_keys`` concatenated
    actions: list                # per demo: (T, A) float32
    state_keys: list[str]        # observation keys of the state columns, in order

    def __len__(self) -> int:
        return len(self.states)


@dataclass
class Scores:
    """A curator's result: one score per candidate (higher: keep), its own keep threshold when it has one, and what the
    dataset sidecar records about how the scores were made."""
    values: np.ndarray
    threshold: float | None = None
    about: dict = field(default_factory=dict)


class Curator(Protocol):
    """A demonstration scorer (module docstring)."""
    def scores(self, table: DemoTable) -> Scores:
        ...

    def describe(self) -> dict:
        ...


def curator_class(kind: str):
    """The class registered under ``curation.type``."""
    if kind not in CURATORS:
        raise CurationError(f"curation.type {kind!r} unknown; known: {sorted(CURATORS)}")
    module, _, name = CURATORS[kind].partition(":")
    return getattr(import_module(module), name)


def build_curator(cfg: Mapping | None, *, seed: int) -> Curator | None:
    """The curator of a ``curation`` config block, or None when curation is off (``enabled: false``, the uniform draw).
    ``seed`` is the dataset seed; a curator seeds every random choice from it."""
    cfg = dict(cfg or {})
    if not cfg.get("enabled", False):
        return None
    return curator_class(str(cfg.get("type"))).from_config(cfg, seed=int(seed))


def keep(scores: Scores, size: int, seed: int, rule: str) -> np.ndarray:
    """Indices (ascending) of the ``size`` candidates the dataset keeps (module docstring, ``keep``).

    Raises:
        CurationError: unknown rule, non-finite scores, too few candidates, a ``threshold`` rule without a curator
            threshold, or fewer than ``size`` candidates above the threshold.
    """
    values = np.asarray(scores.values, dtype=float)
    if rule not in KEEP_RULES:
        raise CurationError(f"curation.keep.rule must be one of {KEEP_RULES}, got {rule!r}")
    if not np.all(np.isfinite(values)):
        raise CurationError(f"{int(np.sum(~np.isfinite(values)))} of {len(values)} candidates have no finite score")
    if len(values) < size:
        raise CurationError(f"{len(values)} candidates, dataset needs {size}")
    if rule == "top":
        order = np.argsort(-values, kind="stable")                # ties: the earlier candidate
        return np.sort(order[:size])
    if scores.threshold is None:
        raise CurationError("curation.keep.rule=threshold needs a curator that gives a threshold; this one does not")
    above = np.flatnonzero(values > float(scores.threshold))
    if len(above) < size:
        raise CurationError(f"{len(above)} of {len(values)} candidates score above the threshold {scores.threshold:.4f}, "
                            f"dataset needs {size}; raise curation.candidates or use curation.keep.rule=top")
    rng = np.random.default_rng(int(seed))
    return np.sort(rng.choice(above, size=size, replace=False))
