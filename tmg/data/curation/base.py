"""Curation of a training dataset: which successes of a pool the dataset keeps, when not a uniform draw.

``tmg dataset`` draws ``size`` successes of the pool uniformly (``curation=none``). A curator replaces that draw: it
scores a candidate set of successes and the dataset keeps ``size`` of them by score. This is where the demonstration
selection baselines of the literature plug in, so that a baseline is compared on the same pool, the same dataset size
and the same training and evaluation as the uniform draw.

    candidates   ``curation.candidates`` successes drawn uniformly from the pool with the dataset seed (null: all of
                 them). The curator sees only these, so a curated dataset is a subset of a defined candidate set; the
                 uniform draw of the same seed and ``size=<candidates>`` is that same set. With a union generation
                 (``tmg.data.union``) the candidate set is the union of existing dataset files instead, written as the
                 dataset of ``size=<candidates>``.
    scores       one number per candidate from the curator (higher: keep), from the candidates' low-dimensional states
                 (the task's ``curation.state_groups`` keys, concatenated) and actions (``DemoTable``).
    keep         ``curation.keep.rule``, always exactly ``size`` candidates: ``top`` keeps the ``size`` highest scores;
                 ``threshold`` draws ``size`` uniformly (dataset seed) among the candidates above the curator's own
                 threshold, and when fewer than ``size`` are above it keeps the ``size`` highest scores instead
                 (``filled`` in the record, with the count kept from below the threshold).

Curators (``curation.type``, one class each, imported when used since they need torch): ``CURATORS``. A curator is a
class with ``from_config(cfg, *, seed, context)``, ``scores(table) -> Scores`` and ``describe()``; ``context`` holds what
the dataset step knows and a curator may need (``base_dataset``: the path of the uncurated dataset of the candidate set). Adding one: write the class in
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
    state_widths: list[int] | None = None   # columns of each key, in the same order (None: not known)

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


RUNTIME_KEYS = ("device", "threads")               # how a curator runs, not what it chooses


def settings(cfg: Mapping | None) -> dict:
    """The part of a ``curation`` block that decides which demonstrations are kept (everything but ``RUNTIME_KEYS``).
    Every form of "no curation" reads the same, ``{"name": "none"}``: no block at all (a dataset or run made before
    curation existed, or one fetched from the Hub) and a block that is not ``enabled`` (``curation/none.yaml``, whatever
    other keys it carries). Without this an existing uncurated result would count as made with other settings."""
    if not enabled(cfg):
        return {"name": "none"}
    return {k: v for k, v in dict(cfg).items() if k not in RUNTIME_KEYS}


def check_same_settings(saved: Mapping | None, current: Mapping | None, where: str) -> None:
    """Refuse to reuse a result made with other curation settings.

    Raises:
        CurationError: ``where`` (a dataset file or a run folder) was made with a ``curation`` block that differs from
            the current one in a key that changes the choice. The message lists the keys.
    """
    old, new = settings(saved), settings(current)
    changed = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
    if changed:
        raise CurationError(f"{where} was made with other curation settings ({', '.join(f'{k}: {old.get(k)!r} -> {new.get(k)!r}' for k in changed)}); "
                            f"it is not reused. Rebuild it (overwrite=true) or write to another path")


def torch_setup(device: str, threads: int | None):
    """The torch device of a curator and its CPU thread limit: ``device`` ``auto`` is cuda when available, else cpu;
    ``threads`` caps torch's intra-op threads (``curation.threads``; None leaves torch's default, every core of the
    machine, which on a shared server takes far more cores than these small networks can use)."""
    import torch

    if threads is not None:
        torch.set_num_threads(int(threads))
    return torch.device(("cuda" if torch.cuda.is_available() else "cpu") if str(device) == "auto" else str(device))


def curator_class(kind: str):
    """The class registered under ``curation.type``."""
    if kind not in CURATORS:
        raise CurationError(f"curation.type {kind!r} unknown; known: {sorted(CURATORS)}")
    module, _, name = CURATORS[kind].partition(":")
    return getattr(import_module(module), name)


def enabled(cfg: Mapping | None) -> bool:
    """True when the ``curation`` block chooses a curator (``enabled: true``); false is the uniform draw."""
    return bool(dict(cfg or {}).get("enabled", False))


def build_curator(cfg: Mapping | None, *, seed: int, context: Mapping | None = None) -> Curator | None:
    """The curator of a ``curation`` config block, or None when curation is off (``enabled: false``, the uniform draw).
    ``seed`` is the dataset seed; a curator seeds every random choice from it. ``context``: module docstring."""
    cfg = dict(cfg or {})
    if not enabled(cfg):
        return None
    if cfg.get("candidates") is None:
        raise CurationError(f"curation {cfg.get('name')!r} needs curation.candidates (the size of the candidate set)")
    return curator_class(str(cfg.get("type"))).from_config(cfg, seed=int(seed), context=dict(context or {}))


def keep(scores: Scores, size: int, seed: int, rule: str) -> tuple[np.ndarray, dict]:
    """Indices (ascending) of exactly ``size`` candidates the dataset keeps, and what the record says about the choice
    (module docstring, ``keep``): ``above_threshold`` (candidates above the curator's threshold, when it has one),
    ``below_threshold_kept`` (kept candidates at or below it) and ``filled`` (the ``threshold`` rule had fewer than
    ``size`` candidates above the threshold and filled the rest by score).

    Raises:
        CurationError: unknown rule, non-finite scores, too few candidates, or a ``threshold`` rule without a curator
            threshold.
    """
    values = np.asarray(scores.values, dtype=float)
    if rule not in KEEP_RULES:
        raise CurationError(f"curation.keep.rule must be one of {KEEP_RULES}, got {rule!r}")
    if not np.all(np.isfinite(values)):
        raise CurationError(f"{int(np.sum(~np.isfinite(values)))} of {len(values)} candidates have no finite score")
    if len(values) < size:
        raise CurationError(f"{len(values)} candidates, dataset needs {size}")
    order = np.argsort(-values, kind="stable")                    # ties: the earlier candidate
    if rule == "threshold" and scores.threshold is None:
        raise CurationError("curation.keep.rule=threshold needs a curator that gives a threshold; this one does not")
    info: dict = {}
    above = None if scores.threshold is None else np.flatnonzero(values > float(scores.threshold))
    if rule == "top" or len(above) < size:
        kept = np.sort(order[:size])                              # top, or threshold with too few above: by score
        info["filled"] = rule == "threshold"
    else:
        rng = np.random.default_rng(int(seed))
        kept = np.sort(rng.choice(above, size=size, replace=False))
        info["filled"] = False
    if above is not None:
        info["above_threshold"] = len(above)
        info["below_threshold_kept"] = int(np.sum(values[kept] <= float(scores.threshold)))
    return kept, info
