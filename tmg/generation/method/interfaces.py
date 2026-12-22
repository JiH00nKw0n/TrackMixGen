"""Interfaces of the generation method: what a generator adapter calls, and what a method implementation provides.

``MixContext`` and ``MixedSegment`` are the input and output of a ``SegmentMixer`` (called once per subtask, before the
generator transforms the source segment to the current scene). ``AttemptPlan`` is the whole attempt as seen at its
start, for mixers that decide once per attempt (``wants_plan``). ``Method`` bundles the configured mixer and the
action-label choice; ``build_method`` makes it from a ``method`` config.

Three value objects are shared by every runtime, the mixer, the attempt records and the fit (``tmg fit_coefficients``):

- ``Arms`` and ``SubtaskId``: which end effectors number their own subtasks, and the id of one subtask. A generator with
  one arm (MimicGen, CP-Gen, SoftMimicGen) has ids ``k``; one with two or more arms (DexMimicGen's GR1) numbers the
  subtasks of every arm from 0, so its ids are ``(eef, k)``, written ``<eef>/<k>``. Rule-file blocks, random draws and the
  fit's blocks are keyed by ``SubtaskId``; the arms come from the generator's layout (the generator config), never from
  the records.
- ``SubtaskScene``: the scene of one subtask as SkillMix scores it (reference object now and in every source, the hand and
  what it carries now and in every source). A runtime fills it (``MixContext.scene``), the mixer turns it into features
  (``success_model.source_features``), ``SubtaskScene.record`` writes the selected source's part into the attempt record and
  ``success_model.scene_of_record`` reads it back for the fit, so the mixer and the fit compute the features with one
  function.
- ``HeldRule`` / ``HeldTest``: how a runtime decides whether the hand holds the carried object (distance limits from the
  generator config, recorded with every record and in the rule file). Whether a hand holds the object is asked in one
  place, ``SubtaskScene.holds_now`` / ``source_holds``: the hold test where the runtime makes one, else whether the pose
  is known. The features, the records and the sanity report all go through it.

Mixer implementations register themselves (``register_mixer``); a method config may name the module that does
(``mixing.module``), so a new mixer needs no edit here.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np


# arms and subtask ids -------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SubtaskId:
    """Subtask ``k`` of end effector ``eef`` (None for a generator with one arm)."""
    k: int
    eef: str | None = None

    @property
    def key(self):
        """The key in a rule file and in the fit summary: ``k`` (single arm) or ``"<eef>/<k>"``."""
        return int(self.k) if self.eef is None else f"{self.eef}/{int(self.k)}"

    @classmethod
    def parse(cls, key) -> SubtaskId:
        """From a rule-file key: ``0`` or ``"0"`` (single arm) or ``"right/2"``."""
        text = str(key)
        eef, sep, k = text.rpartition("/")
        if not sep:
            return cls(int(text))
        if not eef:
            raise ValueError(f"subtask key {key!r}: expected <k> or <eef>/<k>")
        return cls(int(k), eef)

    @property
    def order(self) -> tuple:
        """Sort key: by end effector, then by subtask."""
        return (self.eef or "", int(self.k))

    def __str__(self) -> str:
        return str(self.key)


@dataclass(frozen=True)
class Arms:
    """The end effectors of a generator as SkillMix sees them. ``names`` empty: one arm whose records name no end effector
    (MimicGen, CP-Gen). One name: one arm whose records name it (SoftMimicGen's ``robot0``); ids stay ``k``. Two or more:
    every arm numbers its subtasks from 0 and ids are ``(eef, k)``."""
    names: tuple[str, ...] = ()

    @classmethod
    def of(cls, arms) -> Arms:
        """From an ``Arms``, a sequence of end-effector names, or None (one unnamed arm)."""
        if isinstance(arms, Arms):
            return arms
        return cls(tuple(str(a) for a in (arms or ())))

    @property
    def per_arm(self) -> bool:
        return len(self.names) > 1

    def subtask(self, k: int, eef: str | None = None) -> SubtaskId:
        """The id of subtask ``k`` of the end effector a runtime or a record names (``eef``)."""
        if not self.per_arm:
            return SubtaskId(int(k))
        if eef is None or str(eef) not in self.names:
            raise KeyError(f"subtask {k} of end effector {eef!r}: the generator's arms are {list(self.names)}")
        return SubtaskId(int(k), str(eef))

    @property
    def record_eefs(self) -> tuple:
        """The ``eef`` values of the subtask records to read per arm: the names, or ``(None,)`` (every record)."""
        return self.names or (None,)


# the scene of a subtask -----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class HeldRule:
    """When a hand counts as holding an object: its origin within ``rigid_m`` of the end effector (rigid object), or its
    nearest simulation node within ``nodes_m`` (deformable object). ``version`` names the definition; the values come
    from the generator config (``scene_reading.held_rule``)."""
    version: int
    rigid_m: float
    nodes_m: float

    @classmethod
    def from_mapping(cls, m: Mapping | None) -> HeldRule | None:
        if m is None:
            return None
        return cls(version=int(m["version"]), rigid_m=float(m["rigid_m"]), nodes_m=float(m["nodes_m"]))

    def as_dict(self) -> dict:
        return {"version": self.version, "rigid_m": self.rigid_m, "nodes_m": self.nodes_m}

    def limit(self, deformable: bool) -> float:
        return self.nodes_m if deformable else self.rigid_m

    def holds(self, distance: float, deformable: bool) -> bool:
        return float(distance) <= self.limit(deformable)


HELD_DISTANCE_DECIMALS = 4      # hold distances are rounded to 0.1 mm before they are tested and recorded


@dataclass
class HeldTest:
    """The hold test of one subtask: the distances the rule was applied to, now and in every source at its segment start
    (rounded to ``HELD_DISTANCE_DECIMALS`` first, so the recorded distances give the verdict)."""
    rule: HeldRule
    deformable: bool
    now_m: float
    sources_m: list

    def __post_init__(self):
        self.now_m = round(float(self.now_m), HELD_DISTANCE_DECIMALS)
        self.sources_m = [round(float(d), HELD_DISTANCE_DECIMALS) for d in self.sources_m]

    @property
    def now(self) -> bool:
        return self.rule.holds(self.now_m, self.deformable)

    @property
    def sources(self) -> list[bool]:
        return [self.rule.holds(d, self.deformable) for d in self.sources_m]


class SourceDistance(Protocol):
    """How far every source is from the current scene of one subtask, in the measure by which the generator's own source
    selection ranks the sources for that subtask (smaller is nearer). A runtime whose generator ranks by something other
    than the reference-object pose (a deformable object's registration cost) hands one to the mixer
    (``SubtaskScene.source_distance``); a candidate rule (``mixing.candidates``) calls it only when it needs a ranking."""
    def describe(self) -> dict:
        """What is measured and with which settings, for the mix record."""
        ...

    def __call__(self) -> Sequence[float]:
        """One distance per source, in source order."""
        ...


@dataclass
class SubtaskScene:
    """The scene of one subtask of one end effector as SkillMix scores it. Poses are 4x4 world poses (or the 12-number
    record layout); ``None`` is "not known" or, with a hold test, "not in the hand".

    ``carried_object`` is the reference object of the end effector's previous subtask (None for its first subtask):
    the in-hand features compare its pose in the hand now and in every source. ``carried_pose`` and
    ``source_carried_poses[j]`` are None where that pose is not known (CP-Gen: a constraint that does not involve the
    object) or where the hand does not hold the object (``held``, the Isaac Lab runtimes)."""
    subtask: int
    eef: str | None = None                           # the end effector the runtime names, None when it names none
    reference_object: str | None = None
    current_object_pose: np.ndarray | None = None     # reference object now (a deformable object: its nodal frame)
    source_object_poses: list | None = None           # per source at its segment start; None: MixContext.src_object_poses
    eef_pose: np.ndarray | None = None                # end effector now
    source_eef_poses: list | None = None              # per source at its segment start
    carried_object: str | None = None
    carried_pose: np.ndarray | None = None            # carried object now
    source_carried_poses: list | None = None          # per source: the carried object at its segment start
    held: HeldTest | None = None                      # the hold test, when the runtime makes one and something is carried
    held_rule: HeldRule | None = None                 # the runtime's hold rule (also when nothing is carried)
    object_frame: dict | None = None                  # deformable reference object: frame definition and reference hash
    # deformable reference object: the settings with which the runtime registered the other sources (the donors) into the
    # selected source's geometry before handing them to the mixer; None when it registered none
    donor_registration: dict | None = None
    # the distance of the generator's own source selection for this subtask (``SourceDistance``); None: the runtime
    # names none, and a candidate rule measures the reference-object poses above
    source_distance: SourceDistance | None = None

    @property
    def num_sources(self) -> int:
        return len(self.source_object_poses or self.source_eef_poses or [])

    # who holds the carried object: the one place that says so -----------------------------------------
    def holds_now(self) -> bool:
        """The hand holds the carried object now: the hold test's verdict, or without a test that its pose is known."""
        if self.carried_object is None:
            return False
        return self.held.now if self.held is not None else self.carried_pose is not None

    def source_holds(self, j: int) -> bool:
        """Source j's hand holds the carried object at its segment start (as ``holds_now``)."""
        if self.carried_object is None:
            return False
        if self.held is not None:
            return self.held.sources[j]
        return self.source_carried_poses is not None and self.source_carried_poses[j] is not None

    def record(self, selected: int) -> dict:
        """The subtask-record fields of the selected source, what ``success_model.scene_of_record`` reads back. ``objects``
        and ``src_objects`` hold the carried object's pose where the hand holds it; the hold test is recorded as its
        distances (``held_distance``: now, selected source, deformable) and rule (``held_rule``), from which a reader
        rebuilds the ``HeldTest``, never as a second copy of its verdicts."""
        objects, src_objects = {}, {}
        if self.holds_now() and self.carried_pose is not None:
            objects[self.carried_object] = self.carried_pose
        carried_src = None if self.source_carried_poses is None else self.source_carried_poses[selected]
        if self.source_holds(selected) and carried_src is not None:
            src_objects[self.carried_object] = carried_src
        out = {"cur_obj_pose": self.current_object_pose,
               "src_obj_pose": None if self.source_object_poses is None else self.source_object_poses[selected],
               "eef_pose": self.eef_pose, "src_eef_pose": None if self.source_eef_poses is None else self.source_eef_poses[selected],
               "objects": objects, "src_objects": src_objects,
               "carried_object": self.carried_object if self.holds_now() else None,
               "carried_candidate": self.carried_object}
        if self.held is not None:
            out["held_distance"] = {"now": self.held.now_m, "source": self.held.sources_m[selected],
                                    "deformable": self.held.deformable}
        if self.held_rule is not None:
            out["held_rule"] = self.held_rule.as_dict()
        if self.object_frame is not None:
            out["object_frame"] = self.object_frame
        return out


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
    scene: SubtaskScene | None = None              # what the mixer scores; required when the subtask has a reference object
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
    segment_seeds: bool = False                    # reseed the generator's random stream per attempt and per subtask
    reuse_reference: dict | None = None            # subtask -> earlier subtask whose selected source it uses (None: own)

    @property
    def is_identity(self) -> bool:
        """True when the method changes nothing (no mixer, executed labels, the generator's own random stream)."""
        return self.mixer is None and self.labels == "executed" and not self.segment_seeds and not self.reuse_reference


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
    def from_config(self, cfg: Mapping, *, chunk_seed: int, method_name: str, arms: Arms) -> SegmentMixer:
        """Build the mixer from the ``method.mixing`` block; ``chunk_seed`` seeds its private random choices,
        ``method_name`` is the method's name (a mixer may tie a setting to the folder name its output goes to) and
        ``arms`` are the generator's end effectors."""
        ...


_MIXERS: dict[str, MixerType] = {}                                              # mixing.type -> class
# imported on first use; each registers itself
BUILTIN_MIXER_MODULES = ("tmg.generation.method.skillmix", "tmg.generation.method.source_select")


def register_mixer(name: str, mixer: MixerType) -> None:
    """Register a mixer implementation under ``mixing.type`` ``name`` (called by the module that defines it)."""
    if _MIXERS.get(name, mixer) is not mixer:
        raise ValueError(f"mixer type {name!r} is already registered")
    _MIXERS[name] = mixer


def mixer_types(module: str | None = None) -> dict[str, MixerType]:
    """Mixer implementations by ``method.mixing.type``, after importing the built-in mixer modules and ``module`` (a
    method config's ``mixing.module``: the module that registers the mixer it names). Imported here, not at the top: a
    mixer module imports ``MixContext`` and ``MixedSegment`` from this module."""
    import importlib

    for name in (*BUILTIN_MIXER_MODULES, *([module] if module else [])):
        importlib.import_module(name)
    return _MIXERS


def check_method_config(cfg: Mapping) -> None:
    """Refuse a ``method`` config block that names a removed method: a ``tracking`` or ``sources`` block (path following,
    rank-based source sampling). Called before a pool is planned (``tmg.generation.runner.run_pool``) and by
    ``build_method``.

    Raises:
        ValueError: the block asks for one of them.
    """
    name = str(cfg.get("name", "none"))
    for removed in ("tracking", "sources"):
        block = cfg.get(removed)
        if block and (removed == "sources" or dict(block).get("enabled", False)):
            raise ValueError(f"method {name!r}: method.{removed} is no longer supported (removed with TrackMix, "
                             f"rank-based sampling and path following)")


def build_method(cfg: Mapping, *, chunk_seed: int, arms: Arms | Sequence[str] | None = None) -> Method:
    """Build the method of a ``method`` config block (plain mapping), refused by ``check_method_config`` first.
    ``arms``: the generator's end effectors from its layout (``Arms.of``; None for a generator with one unnamed arm),
    handed to the mixer when it is made.

    ``mixing.type`` picks the mixer implementation; a new variant is a class that calls ``register_mixer`` in its module
    plus a method config file naming the type (and, outside this package, the module: ``mixing.module``).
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
        types = mixer_types(mixing.get("module"))
        if kind not in types:
            raise ValueError(f"method.mixing.type {kind!r} unknown; known: {sorted(types)}")
        mixer = types[kind].from_config(mixing, chunk_seed=chunk_seed, method_name=name, arms=Arms.of(arms))
    reuse = {int(k): int(v) for k, v in (cfg.get("reuse_reference") or {}).items()}
    for k, v in reuse.items():
        if v >= k:
            raise ValueError(f"method.reuse_reference: subtask {k} can only use the selected source of an earlier subtask, not {v}")
    return Method(name=name, mixer=mixer, labels=labels, segment_seeds=bool(cfg.get("segment_seeds", False)),
                  reuse_reference=reuse or None)
