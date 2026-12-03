"""Duplicate demonstrations across the pools a dataset draws from (``tmg dataset``, ``duplicate_check``).

Two pools whose chunk seeds overlap (a fill pool given the seed offset of the pool it fills, a chunk run twice under one
seed) hold the same demonstrations twice, and a dataset drawn from both would count them twice. A demonstration is
fingerprinted by where it starts and how it starts: its first simulator state (``first_state``: the flat states of the
layout's ``states_key``, else entry 0 of every leaf of its per-step replay groups) and its first ``first_actions`` actions.

* exact duplicates: the same fingerprint bytes (float64). These fail the dataset build.
* near duplicates: the same fingerprint after rounding to ``near_decimals`` decimals, without being exact duplicates.
  A coarse screen (two values on either side of a rounding edge are not caught), reported only.
"""
from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from tmg.data.dataset import Candidate, DatasetError, DemoLayout, candidate_pool, leaf_lengths

LISTED_GROUPS = 20              # duplicate groups listed in the report; the rest are counted


def first_state(demo: h5py.Group, layout: DemoLayout) -> np.ndarray:
    """The demo's first simulator state as one float64 vector: ``demo[layout.states_key][0]`` when the layout keeps flat
    states (MimicGen, CP-Gen), else entry 0 of every leaf of the per-step replay groups in path order (Isaac Lab:
    ``states/articulation/...``, ``states/rigid_object/...``).

    Raises:
        DatasetError: the demo holds no state the layout declares.
    """
    if layout.states_key and layout.states_key in demo:
        return np.asarray(demo[layout.states_key][0], dtype=np.float64).reshape(-1)
    parts = [np.asarray(demo[group][path][0], dtype=np.float64).reshape(-1)
             for group in layout.per_step_groups if isinstance(demo.get(group), h5py.Group)
             for path in sorted(leaf_lengths(demo[group]))]
    if not parts:
        raise DatasetError(f"{demo.name}: no first state (layout states_key {layout.states_key!r}, per-step groups "
                           f"{list(layout.per_step_groups)})")
    return np.concatenate(parts)


@dataclass(frozen=True)
class DuplicateCheck:
    """The fingerprint settings (module docstring)."""

    first_actions: int
    near_decimals: int

    @classmethod
    def from_mapping(cls, settings: Mapping | None) -> DuplicateCheck | None:
        """From ``duplicate_check`` of the dataset command; no check (None) while ``first_actions`` is null."""
        if not settings or settings.get("first_actions") is None:
            return None
        if int(settings["first_actions"]) < 1:
            raise ValueError(f"duplicate_check.first_actions must be >= 1 or null, got {settings['first_actions']}")
        return cls(first_actions=int(settings["first_actions"]), near_decimals=int(settings.get("near_decimals", 3)))

    def fingerprint(self, demo: h5py.Group, layout: DemoLayout) -> np.ndarray:
        """First state and first ``first_actions`` actions of a demo as one float64 vector (``-0.0`` stored as ``0.0``)."""
        actions = np.asarray(demo[layout.actions_key][: self.first_actions], dtype=np.float64).reshape(-1)
        return np.concatenate([first_state(demo, layout), actions]) + 0.0

    def report(self, named: list[dict], vectors: list[np.ndarray]) -> dict:
        """The exact and near duplicate groups among fingerprinted demos (``named[i]`` describes ``vectors[i]``)."""
        def groups(keys) -> list[list[dict]]:
            by_key = defaultdict(list)
            for i, key in enumerate(keys):
                by_key[key].append(i)
            return [members for members in by_key.values() if len(members) > 1]

        def digest(v: np.ndarray) -> str:
            return hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()

        exact_keys = [digest(v) for v in vectors]
        exact = groups(exact_keys)
        near = [m for m in groups(digest(np.round(v, self.near_decimals) + 0.0) for v in vectors)
                if len({exact_keys[i] for i in m}) > 1]

        def listed(found: list[list[int]]) -> list[list[dict]]:
            return [[named[i] for i in members] for members in found[:LISTED_GROUPS]]

        return {"checked": len(vectors), "first_actions": self.first_actions, "near_decimals": self.near_decimals,
                "exact_groups": len(exact), "exact": listed(exact), "near_groups": len(near), "near": listed(near)}

    def run(self, pool: Path, cands: list[Candidate], layout: DemoLayout) -> dict:
        """Fingerprint every candidate (each demonstration file opened once), print a summary and return the report.

        Raises:
            DatasetError: exact duplicates, listed in the message.
        """
        named, vectors = [], []
        by_file = defaultdict(list)
        for c in cands:
            by_file[c["demo_file"]].append(c)
        for demo_file, members in by_file.items():
            with h5py.File(demo_file, "r") as f:
                for c in members:
                    vectors.append(self.fingerprint(f["data"][c["demo_key"]], layout))
                    named.append({"pool": str(candidate_pool(pool, c)), "chunk": c["chunk"], "demo_key": c["demo_key"],
                                  "attempt": int(c["attempt"])})
        report = self.report(named, vectors)
        print(f"[tmg] duplicate check: {report['checked']} demonstrations, {report['exact_groups']} exact and "
              f"{report['near_groups']} near duplicate groups (first state + {self.first_actions} actions, near: "
              f"{self.near_decimals} decimals)", flush=True)
        if report["exact_groups"]:
            raise DatasetError(f"{report['exact_groups']} groups of demonstrations start from the same state with the same "
                               f"first actions (overlapping chunk seeds?): {report['exact']}")
        return report
