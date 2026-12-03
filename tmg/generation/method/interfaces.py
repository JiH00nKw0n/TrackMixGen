"""Interfaces of the generation method: what a generator adapter calls, and what a method implementation provides.

``MixContext`` and ``MixedSegment`` are the input and output of a ``SegmentMixer`` (called once per subtask, before the
generator transforms the source segment to the current scene). ``AttemptPlan`` is the whole attempt as seen at its
start, for mixers that decide once per attempt (``wants_plan``). ``Method`` bundles the configured mixer and the
action-label choice; ``build_method`` makes it from a ``method`` config.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


@dataclass
class AttemptPlan:
    """Every subtask of the attempt as known when the attempt starts, for a mixer that decides once per attempt (a mixer
    class with ``wants_plan = True``; the runtime then fills ``MixContext.plan`` on the first subtask).

    Poses are 4x4 in the WORLD frame. A segment is what the generator replays for a subtask; its first and last pose are
    the two ends of the interpolation the generator inserts before it and after it (MimicGen: the first subtask starts at
    the source's end-effector pose, later ones at their first target pose; every segment ends at its last target pose). ``None`` in
    ``current_object_poses`` / ``src_object_poses`` marks a subtask without a reference object: the generator replays
    such a segment where the source recorded it."""
    current_eef_pose: np.ndarray                   # (4,4) end-effector pose when the attempt starts
    current_object_poses: list                     # per subtask: (4,4) reference object pose now, or None
    src_object_poses: list                         # per subtask, per source: (4,4) reference object pose at segment start, or None
    segment_starts: list                           # per subtask, per source: (4,4) first pose of the segment
    segment_ends: list                             # per subtask, per source: (4,4) last pose of the segment

    @property
    def num_subtasks(self) -> int:
        return len(self.segment_starts)

    @property
    def num_sources(self) -> int:
        return len(self.segment_starts[0]) if self.segment_starts else 0


@dataclass
class MixContext:
    """What a mixer sees for one subtask of one attempt. Poses are 4x4 in the WORLD frame of the source
    demos; ``src_object_poses[i]`` is source i's reference-object pose at its segment start, so a mixer
    expresses segments in the object frame itself."""
    subtask_ind: int
    primary: int                                   # selected source index (A)
    primary_eef_start: np.ndarray                  # (4,4) first eef pose of A's segment
    primary_targets: np.ndarray                    # (T,4,4) target poses of A's segment
    primary_gripper: np.ndarray                    # (T,G) gripper commands of A's segment
    src_object_poses: list                         # per source: (4,4) reference object pose at segment start
    src_segments: list                             # per source: (eef_start (4,4), targets (T_i,4,4), gripper (T_i,G))
    num_sources: int
    has_reference_object: bool
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))   # unused by the mixers, see README
    extra: dict = field(default_factory=dict)
    plan: AttemptPlan | None = None                # the whole attempt, on its first subtask, when the mixer has wants_plan


@dataclass
class MixedSegment:
    """Output of a mixer: the segment the generator should transform and execute, plus a record."""
    eef_start: np.ndarray
    targets: np.ndarray
    gripper: np.ndarray
    record: dict                                   # written to the attempt record (mixed, donor, ...)
    source: int | None = None                      # the one source the segment is taken from when the mixer replaces the
                                                   # generator's pick by another whole source (the attempt record's
                                                   # src_demo_inds then lists it); None: the generator's pick stands


class SegmentMixer(Protocol):
    """Replaces a subtask's source segment before the generator transforms it to the current scene."""
    def mix(self, context: MixContext) -> MixedSegment:
        """Return the segment to execute for ``context`` (the selected source's segment, changed or not) with a
        record of what was done."""
        ...

    def begin_attempt(self) -> None:
        """Called by the runtime when an attempt starts (a mixer with per-attempt random choices draws them anew)."""
        ...


@dataclass
class Method:
    """The configured method: a mixer (or None) and the action label kind."""
    name: str
    mixer: SegmentMixer | None
    labels: str = "executed"                       # executed | pre_noise

    @property
    def is_identity(self) -> bool:
        """True when the method changes nothing (no mixer, executed labels)."""
        return self.mixer is None and self.labels == "executed"


def check_plan_support(method: Method, *, provides_plan: bool, runtime: str) -> None:
    """Called when a generator runtime is built. A mixer that decides once per attempt (``wants_plan``) needs a runtime
    that fills ``MixContext.plan`` on the first subtask (``provides_plan``).

    Raises:
        ValueError: the method's mixer wants the attempt plan and ``runtime`` does not provide it. Raised before any
            attempt starts, so a chunk never runs with a mixer the generator cannot serve.
    """
    if method.mixer is not None and getattr(method.mixer, "wants_plan", False) and not provides_plan:
        raise ValueError(f"method {method.name!r}: its mixer decides once per attempt from the attempt plan "
                         f"(MixContext.plan), which {runtime} does not provide")


class MixerType(Protocol):
    """A mixer implementation as ``build_method`` sees it: a class with ``from_config``."""
    def from_config(self, cfg: Mapping, *, chunk_seed: int, method_name: str) -> SegmentMixer:
        """Build the mixer from the ``method.mixing`` block; ``chunk_seed`` seeds its private random choices and
        ``method_name`` is the method's name (a mixer may tie a setting to the folder name its output goes to)."""
        ...


_MIXERS: dict[str, MixerType] = {}                                              # mixing.type -> class; filled lazily


def _mixer_types() -> dict[str, MixerType]:
    """Mixer implementations by ``method.mixing.type``."""
    if not _MIXERS:
        # imported here, not at the top: the mixer module imports MixContext and MixedSegment from this module
        from tmg.generation.method.skillmix import SkillMixer
        from tmg.generation.method.source_select import SourceSelectMixer

        _MIXERS.update(skillmix=SkillMixer, source_select=SourceSelectMixer)
    return _MIXERS


def check_method_config(cfg: Mapping) -> None:
    """Refuse a ``method`` config block this checkout cannot generate with: a ``tracking`` or ``sources`` block (path
    following, rank-based source sampling, removed from the repository) or ``mixing.candidates`` (the nearest-candidate
    mixer of method skillmix_nearest, whose config is here only to name the datasets published with it). Called before
    a pool is planned (``tmg.generation.runner.run_pool``) and by ``build_method``.

    Raises:
        ValueError: the block asks for one of them.
    """
    name = str(cfg.get("name", "none"))
    for removed in ("tracking", "sources"):
        block = cfg.get(removed)
        if block and (removed == "sources" or dict(block).get("enabled", False)):
            raise ValueError(f"method {name!r}: method.{removed} is no longer supported (removed with TrackMix, "
                             f"rank-based sampling and path following)")
    if dict(cfg.get("mixing") or {}).get("candidates"):
        raise ValueError(f"method {name!r}: method.mixing.candidates (the nearest-candidate mixer) is not implemented in "
                         f"this checkout; the method config is here only to train on the datasets published with it")


def build_method(cfg: Mapping, *, chunk_seed: int) -> Method:
    """Build the method of a ``method`` config block (plain mapping), refused by ``check_method_config`` first.

    ``mixing.type`` picks the mixer implementation; a new variant is a class added to ``_mixer_types`` plus a method
    config file naming it.
    """
    check_method_config(cfg)
    name = str(cfg.get("name", "none"))
    mixing = dict(cfg.get("mixing") or {})
    labels = str(cfg.get("labels", "executed"))
    if labels not in ("executed", "pre_noise"):
        raise ValueError(f"method.labels must be executed or pre_noise, got {labels!r}")
    mixer = None
    if mixing.get("enabled", False):
        kind = str(mixing.get("type", "skillmix"))
        types = _mixer_types()
        if kind not in types:
            raise ValueError(f"method.mixing.type {kind!r} unknown; known: {sorted(types)}")
        mixer = types[kind].from_config(mixing, chunk_seed=chunk_seed, method_name=name)
    return Method(name=name, mixer=mixer, labels=labels)
