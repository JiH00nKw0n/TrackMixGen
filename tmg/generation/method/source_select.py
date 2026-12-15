"""Source selection as a segment mixer (``mixing.type: source_select``): replace the source the generator selected by
the source a rule picks, without blending.

The mixer hook hands every source's segment of a subtask to the mixer, so a selection rule needs no change of the
generator: the mixer returns the picked source's segment, expressed in the frame of the source the generator selected,
and the generator's own transform moves it to the current scene. The generator's own selection still runs (and draws
what it draws); its choice is the fallback when the rule cannot decide and is kept in the record as ``source_a``.

Rules (``mixing.rule``), one class each in ``RULES``:

``min_interpolation``: MinInter (Wang et al., "MinInter: Minimizing Trajectory Interpolation During Data Augmentation
for Imitation Learning", arXiv 2606.24078, IEEE CASE 2026). At the start of an attempt, every source is adapted to the
sampled scene (Eq. 3: ``E_transf = O_now inv(O_src) E_src`` per subtask) and the interpolation the generator would
insert is summed over the junctions (Eq. 5): from the current end-effector pose to the start of the first segment, then
from the end of each segment to the start of the next. The distance between two poses is Eq. 4,

    delta(E1, E2) = (1 - w) * ||p1 - p2||_2 + w * ||R1^-1 R2 - I||_F,        w = ``mixing.rotation_weight`` (paper: 0.5).

The source with the smallest total is used for every subtask of the attempt (Eq. 7: one source per trajectory, no
combination across sources). The object poses are those at the start of the attempt, as in the paper; a reference object
that moves before its subtask starts (a carried object) is therefore scored where it was at the start. No rule file and
no random draw.

A rule that decides once per attempt reads ``MixContext.plan`` (``tmg.generation.method.interfaces.AttemptPlan``), which
a generator runtime fills on the first subtask for mixers with ``wants_plan``. MimicGen's runtime does. A runtime that
does not (SoftMimicGen, DexMimicGen, CP-Gen) refuses the method when it is built
(``tmg.generation.method.interfaces.check_plan_support``), before any attempt runs. CP-Gen re-solves constraints and
plans the free-space motion between them instead of interpolating, so Eq. 4 has no interpolation to measure there and
MinInter is not run on CP-Gen (``docs/BASELINES.md``, section 1).

The attempt record's ``src_demo_inds`` lists the source every subtask was replayed from, so with this mixer the chosen
source. So do each subtask's ``src_demo_ind``, ``src_subtask_start``, ``src_subtask_end`` and ``src_obj_pose``. The generator's
own picks stay in ``selected_src_demo_inds`` (attempt) and ``selected_src_demo_ind`` (subtask).

``ranked_subset``: one source per attempt, drawn uniformly from the ``mixing.top_k`` best sources of the task's
ranking by episode success (``mixing.ranking``, a file of ``tmg.generation.source_ranking``), or from every source when
``top_k`` is null (no ranking file is read then). With ``top_k: 1`` every attempt replays the best source. The draws come
from a stream of their own seeded with ``(chunk seed, SUBSET_SEED)``, one integer per attempt, so a pool is
reproducible. Methods ``source_top1``, ``source_top3`` and ``source_uniform``.

Adding a rule: a class with ``from_config(cfg, *, chunk_seed)``, ``choose(plan) -> (source index, record dict)`` and
``describe()``, registered in ``RULES``, plus a method file that names it under its own ``name``.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

import numpy as np

from tmg.core.poses import invert, transform_all
from tmg.generation.method.interfaces import Arms, AttemptPlan, MixContext, MixedSegment, register_mixer
from tmg.generation.source_ranking import UNIFORM_SUBSET_RULE, load_ranking

SUBSET_SEED = 747474                     # second seed word of the ranked_subset draws (the chunk seed is the first)


def interpolation_distance(a, b, rotation_weight: float) -> float:
    """MinInter Eq. 4 between two 4x4 poses: ``(1 - w) ||p_a - p_b||_2 + w ||R_a^-1 R_b - I||_F``."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    w = float(rotation_weight)
    position = float(np.linalg.norm(a[:3, 3] - b[:3, 3]))
    rotation = float(np.linalg.norm(a[:3, :3].T @ b[:3, :3] - np.eye(3)))        # Frobenius norm
    return (1.0 - w) * position + w * rotation


def adapt(pose, src_object_pose, current_object_pose) -> np.ndarray:
    """MinInter Eq. 3: a source pose moved to the current scene, ``O_now inv(O_src) E_src``; unchanged when the subtask
    has no reference object (the generator then replays the segment where the source recorded it)."""
    pose = np.asarray(pose, dtype=float)
    if src_object_pose is None or current_object_pose is None:
        return pose
    return np.asarray(current_object_pose, dtype=float) @ invert(np.asarray(src_object_pose, dtype=float)) @ pose


def total_interpolation(plan: AttemptPlan, source: int, rotation_weight: float) -> list[float]:
    """MinInter Eq. 5 for one source: the junction distances of the trajectory built from that source alone, one per
    subtask (junction k is from the end of segment k-1, or the current end-effector pose for k = 0, to the start of
    segment k)."""
    out = []
    previous = np.asarray(plan.current_eef_pose, dtype=float)
    for k in range(plan.num_subtasks):
        src_obj, now_obj = plan.src_object_poses[k][source], plan.current_object_poses[k]
        start = adapt(plan.segment_starts[k][source], src_obj, now_obj)
        out.append(interpolation_distance(previous, start, rotation_weight))
        previous = adapt(plan.segment_ends[k][source], src_obj, now_obj)
    return out


class SourceRule(Protocol):
    """A selection rule of ``SourceSelectMixer``: one source for the whole attempt from its plan."""
    def choose(self, plan: AttemptPlan) -> tuple[int, dict]:
        """``(source index, what the record keeps about the choice)``."""
        ...

    def describe(self) -> dict:
        ...


class MinInterpolation:
    """``mixing.rule: min_interpolation`` (module docstring). Ties go to the lowest source index."""
    name = "min_interpolation"

    def __init__(self, rotation_weight: float):
        if not 0.0 <= float(rotation_weight) <= 1.0:
            raise ValueError(f"mixing.rotation_weight must be in [0, 1], got {rotation_weight!r}")
        self.rotation_weight = float(rotation_weight)

    @classmethod
    def from_config(cls, cfg: Mapping, *, chunk_seed: int) -> MinInterpolation:
        """``chunk_seed`` is unused: the rule draws nothing."""
        if cfg.get("rotation_weight") is None:
            raise ValueError("mixing.rule=min_interpolation needs mixing.rotation_weight (the w of MinInter Eq. 4)")
        return cls(rotation_weight=float(cfg["rotation_weight"]))

    def describe(self) -> dict:
        return {"rule": self.name, "rotation_weight": self.rotation_weight}

    def choose(self, plan: AttemptPlan) -> tuple[int, dict]:
        junctions = [total_interpolation(plan, j, self.rotation_weight) for j in range(plan.num_sources)]
        totals = np.array([sum(v) for v in junctions])
        best = int(np.argmin(totals))                                         # first minimum: lowest index on ties
        return best, {"interpolation": [round(float(v), 5) for v in totals],
                      "junctions": [round(float(v), 5) for v in junctions[best]]}


class RankedSubset:
    """``mixing.rule: ranked_subset`` (module docstring): a uniform draw per attempt from the ``top_k`` best sources of a
    ranking, or from every source (``top_k`` None)."""
    name = UNIFORM_SUBSET_RULE

    def __init__(self, top_k: int | None, ranking: str | None, chunk_seed: int):
        if top_k is not None and (isinstance(top_k, bool) or int(top_k) != top_k or int(top_k) < 1):
            raise ValueError(f"mixing.top_k must be a positive integer or null (every source), got {top_k!r}")
        if top_k is not None and not ranking:
            raise ValueError("mixing.rule=ranked_subset with mixing.top_k needs mixing.ranking (<generator>/<task>)")
        self.top_k = None if top_k is None else int(top_k)
        self.ranking = load_ranking(str(ranking)) if self.top_k is not None else None
        self.candidates: list[int] | None = self.ranking.top(self.top_k) if self.ranking is not None else None
        self._rng = np.random.default_rng([int(chunk_seed), SUBSET_SEED])

    @classmethod
    def from_config(cls, cfg: Mapping, *, chunk_seed: int) -> RankedSubset:
        if "top_k" not in cfg:
            raise ValueError("mixing.rule=ranked_subset needs mixing.top_k (a positive integer, or null for every source)")
        return cls(top_k=cfg["top_k"], ranking=cfg.get("ranking"), chunk_seed=chunk_seed)

    def describe(self) -> dict:
        out = {"rule": self.name, "top_k": self.top_k, "candidates": self.candidates}
        if self.ranking is not None:
            out.update(ranking=self.ranking.name, ranking_sha256=self.ranking.sha256)
        return out

    def choose(self, plan: AttemptPlan) -> tuple[int, dict]:
        if self.ranking is not None and self.ranking.num_sources != plan.num_sources:
            raise RuntimeError(f"ranking {self.ranking.path} ranks {self.ranking.num_sources} sources, the attempt has "
                               f"{plan.num_sources}")
        candidates = self.candidates if self.candidates is not None else list(range(plan.num_sources))
        return int(candidates[int(self._rng.integers(len(candidates)))]), {}


RULES: dict[str, type] = {MinInterpolation.name: MinInterpolation, RankedSubset.name: RankedSubset}   # mixing.rule -> class


class SourceSelectMixer:
    """The ``SegmentMixer`` of the module docstring: one source per attempt, chosen by ``rule`` on the first subtask."""
    wants_plan = True                              # runtimes fill MixContext.plan on the first subtask

    def __init__(self, rule: SourceRule):
        self.rule = rule
        self.calls = 0
        self._chosen: int | None = None            # the attempt's source; None until the first subtask decided
        self._about: dict = {}

    @classmethod
    def from_config(cls, cfg: Mapping, *, chunk_seed: int, method_name: str,
                    arms: Arms | None = None) -> SourceSelectMixer:
        """``mixing.rule`` names the rule (``RULES``); the rule reads its own values from the same block and seeds its
        draws, if any, with ``chunk_seed``. The attempt plan has one subtask sequence, so a generator whose arms number
        their own subtasks (``arms.per_arm``) is refused."""
        if arms is not None and Arms.of(arms).per_arm:
            raise ValueError(f"method {method_name!r}: mixing.type=source_select chooses one source per attempt over one "
                             f"subtask sequence; the generator's arms {list(Arms.of(arms).names)} number their own subtasks")
        kind = cfg.get("rule")
        if kind not in RULES:
            raise ValueError(f"method {method_name!r}: mixing.rule {kind!r} unknown for mixing.type=source_select; "
                             f"known: {sorted(RULES)}")
        return cls(RULES[str(kind)].from_config(cfg, chunk_seed=int(chunk_seed)))

    def describe(self) -> dict:
        return {"type": "source_select", **self.rule.describe()}

    def begin_attempt(self) -> None:
        """Called by the runtime when an attempt starts: the next first subtask chooses anew."""
        self._chosen, self._about = None, {}

    def _choose(self, context: MixContext) -> None:
        if context.plan is None:
            raise RuntimeError("mixing.type=source_select needs the attempt plan (MixContext.plan) on the first subtask; "
                               "this generator's runtime does not provide it (MimicGen's does)")
        if context.plan.num_sources != context.num_sources:
            raise RuntimeError(f"attempt plan lists {context.plan.num_sources} sources, the subtask {context.num_sources}")
        self._chosen, self._about = self.rule.choose(context.plan)

    def mix(self, context: MixContext) -> MixedSegment:
        primary = int(context.primary)
        if self._chosen is None:
            if int(context.subtask_ind) != 0:
                raise RuntimeError(f"source_select reached subtask {context.subtask_ind} without a choice; the runtime "
                                   f"must call begin_attempt() and start at subtask 0")
            self._choose(context)
        chosen = int(self._chosen)
        record = {"call": self.calls, "subtask": int(context.subtask_ind), "source_a": primary, "source": chosen,
                  "mixed": chosen != primary, **self.rule.describe(), **self._about}
        self.calls += 1
        if chosen == primary:
            return MixedSegment(context.primary_eef_start, context.primary_targets, context.primary_gripper, record,
                                source=chosen)
        eef, targets, gripper = context.src_segments[chosen]
        eef, targets = np.asarray(eef, dtype=float), np.asarray(targets, dtype=float)
        if context.has_reference_object:
            # into the frame of the source the generator selected, so its transform (current object pose, the selected
            # source's object pose) lands the picked segment where Eq. 3 puts it
            frame = (np.asarray(context.src_object_poses[primary], dtype=float)
                     @ invert(np.asarray(context.src_object_poses[chosen], dtype=float)))
            eef, targets = frame @ eef, transform_all(frame, targets)
        return MixedSegment(eef, targets, np.asarray(gripper), record, source=chosen)


register_mixer("source_select", SourceSelectMixer)
