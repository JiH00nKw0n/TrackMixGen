"""SkillMix (``mixing.type: skillmix``): at the start of every subtask, blend the source demonstrations with the weights
that maximize the task success predicted by a mixed-effects logistic model of the mixing weights.

The model (fitted by ``tmg fit_coefficients``, one block per subtask k in the rule file
``configs/experiment/generator/<generator>/coefficients/[<folder>/]<task>.yaml``, ``mixing.coefficients``; the
source-selection rule names the file, ``selection.coefficients``, because the selected source anchors the mix):

    P(task succeeds | reached k, weights w) = sigmoid( c0 + sum_j w_j s_j + d * H(w) ),   s_j = a_j + g . phi_j

- ``phi_j`` are source j's features against the current scene (``tmg.generation.method.success_model``): |dx|, |dy|
  and the rotation angle of the reference object, and from the second subtask on the in-hand position and rotation
  distances (0 for subtask 0); a generator with a hold test adds ``inhand_mismatch``. The rule file lists them
  (``features``) and the mixer scores with that list;
- ``a_j`` is source j's own effect, ``g`` the feature slopes shared by all sources, ``d`` the effect of spreading the
  weight (``H(w) = -sum_j w_j log w_j``, 0 for a single source) and ``c0`` the intercept;
- the weights are a point of the simplex over the sources compatible with the selected source.

Maximizing ``sum_j w_j s_j + d H(w)`` over the simplex gives the softmax rule (``mixing.rule: softmax``):

    w_j = exp(s_j / d) / sum_i exp(s_i / d)   over the compatible sources, when d > 0;
    w = one-hot on one compatible source, when d <= 0 (spreading does not help).

With ``d <= 0`` which source gets all the weight is ``mixing.single_source``:

- ``best``: the compatible source with the largest ``s_j``. When the sources' own effects ``a_j`` differ by more than the
  scene terms move them, every scene gets the same source (CP-Gen Threading 2026-11-23: all 1,254 successes from the
  same two sources, one per subtask);
- ``sample``: a source drawn with probability ``softmax(s)`` over the compatible sources, i.e. proportional to
  ``exp(s_j)``, the factor by which source j multiplies the predicted odds of task success. Better sources are drawn
  more often and every source keeps a share. One uniform number per subtask and attempt comes from a stream of its own,
  seeded with ``(chunk seed, SOURCE_SEED)`` (``SourceDraws``), so a pool is reproducible and a re-solved constraint keeps
  its source.

``mixing.candidates`` narrows the sources that may get weight (both rules): ``{type: nearest, k: K}`` keeps K sources, the
selected source and the K - 1 other sources nearest to the current scene (``NearestCandidates``), and of those the
compatible ones. Nearest is
measured as the generator's own source selection measures it for that subtask: the scene's ``source_distance`` where the
runtime names one (the Isaac Lab generators: the official selection strategy of the subtask, i.e. the reference-object
pose distance, or the registration cost of a deformable object), else the reference-object pose distance of MimicGen's
nearest-neighbour selection. The record lists the result under ``candidates`` and ``nearest``, with the measure
(``source_distance``) and every source's distance (``distances``) when a ranking was needed (more sources than K).
Without it every compatible source is a candidate.

Weights below ``MIN_WEIGHT`` are dropped and the rest renormalized. Nothing is set by hand: the scores, the spread effect
(and with it the temperature) come from the fit. Sources whose gripper open/close events do not match those of the
selected source cannot be time-aligned with it and get weight 0 (the record lists them under ``incompatible``).

``mixing.rule: randmix`` makes the pools the fit reads: the weights are drawn at random,
``w ~ Dirichlet(c, ..., c)`` over the compatible sources with ``c ~ LogUniform(0.05, 20)`` per subtask and attempt (small c:
nearly one source, large c: nearly uniform), so the fit sees how task success changes with the weights. The draws come
from a stream of their own seeded with ``(chunk seed, 727272)`` (``RandmixDraws``). Randmix pools are not
training data; they are written under the method name ``skillmix_randmix``.

The blend itself (both rules), for subtask k of one attempt:

1. Symmetry alignment. A source can hold the object in a different but equivalent way: the parallel gripper is the same
   after 180 degrees about its approach axis (the end-effector z axis; only for scalar open/close commands), and an
   object may be symmetric (``mixing.symmetries``: per reference object a list of ``{rot_axis, rot_param, translation}``
   transforms in CP-Gen's annotation format, from the task config's ``mixing_symmetries``; Hammer Cleanup's hammer turned
   180 degrees about its handle axis). Every retained source other than the selected one is re-expressed with the
   combination ``inv(S_obj) @ pose @ S_eef`` closest to the selected source at the key step (the first gripper event of
   each segment, else its last step), with CP-Gen's ``find_best_transform`` score (5 per metre plus 1 per radian). The
   record keeps per source the chosen combination and its distance to the selected source after alignment and without
   it. Without this step two sources that grasp the hammer from opposite sides are averaged into a pose between them,
   rotated about 180 degrees from both (CP-Gen Hammer Cleanup pilot 0/20, 2026-11-13).
2. The retained segments are blended in their own reference-object frames (``event_mix.mix_many``: events at the weighted
   mean event steps, weighted mean positions, weighted rotation mean) and the result is expressed in the frame of the
   source the generator selected, so the generator's own transform moves it to the current scene unchanged.

Blocks, draws and records are keyed by ``SubtaskId`` (``tmg.generation.method.interfaces``). The mixer is built with the
generator's ``Arms`` (from its layout): one arm gives ids ``k`` (MimicGen, CP-Gen, SoftMimicGen; rule-file keys
``0, 1, ...``), two or more arms (DexMimicGen's GR1, which numbers the subtasks of every arm from 0) give ids
``(eef, k)``, rule-file keys ``<eef>/<k>``. A block is looked up by its exact id: a two-armed generator never reads a file
without per-arm blocks, nor a one-armed generator a per-arm file.

What a runtime hands the mixer is a ``SubtaskScene`` (``MixContext.scene``; CP-Gen passes it to ``decide``). Its features
are computed by ``success_model.source_features``, the function the fit uses on the records. A rule file also records
what its records were measured with, and the mixer refuses a scene measured otherwise: the deformable object frame
(``object_frame``), the hold rule (``held_rule``: the distances within which a hand counts as holding the carried
object) and the settings with which a deformable object's donors were registered (``donor_registration``).

The record of every call keeps the rule, the scores, the spread effect, the features, the hold flags and the weights
(``SkillMixer.decide``). CP-Gen re-solves constraints instead of replaying segments: it blends solved poses in its own
module (``tmg.generation.generators.cpgen.mixing``) but takes the weights, the record and the symmetry score from here,
so both generators apply one rule.
"""
from __future__ import annotations

import zlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from tmg.core.poses import invert, rotation_angle, transform_all
from tmg.generation.method.event_mix import _matching_events, events, mix_many
from tmg.generation.method.grippers import SignGripper, build_detector
from tmg.generation.method.interfaces import (
    Arms,
    HeldRule,
    MixContext,
    MixedSegment,
    SourceDistance,
    SubtaskId,
    SubtaskScene,
    register_mixer,
)
from tmg.generation.method.success_model import (
    FEATURES,
    INHAND_FEATURES,
    SCENE_FEATURES,
    check_features,
    held_flags,
    source_features,
)
from tmg.generation.simulators.scenes import generator_config_dir

RULES = ("softmax", "randmix")           # mixing.rule
RANDMIX_METHOD = "skillmix_randmix"  # method name (pool, dataset and run folder) of the randmix rule; a method with
                                     # randmix pools of its own names it (mixing.randmix_method)
COEFFICIENTS_DIR = "coefficients"
MIN_WEIGHT = 1e-3                            # smaller weights are dropped and the rest renormalized
RANDMIX_SEED = 727272                    # second seed word of the randmix draws (the chunk seed is the first)
SOURCE_SEED = 737373                     # second seed word of the single-source draws of mixing.single_source=sample
SINGLE_SOURCE = ("best", "sample")       # mixing.single_source: the one source of the softmax rule when d <= 0
RANDMIX_LOG_C = (np.log(0.05), np.log(20.0))   # c ~ LogUniform(0.05, 20) of the Dirichlet(c, ..., c) weights


# rule file ------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SubtaskRule:
    """The fitted block of one subtask: source effects ``a`` (J,), feature slopes ``g`` (one per feature of the rule
    file), spread effect ``d``, intercept ``c0``."""
    a: np.ndarray
    g: np.ndarray
    d: float
    c0: float

    def scores(self, features) -> np.ndarray:
        """``s_j = a_j + g . phi_j`` for every source; ``features`` (J, F) in the rule file's feature order."""
        return self.a + np.asarray(features, dtype=float) @ self.g


@dataclass(frozen=True)
class SkillMixRule:
    """A task's rule file."""
    name: str                    # "<generator>/<task>"
    num_sources: int
    subtasks: dict               # SubtaskId -> SubtaskRule
    path: str = ""
    object_frame: dict | None = None        # deformable reference object: the frame the fit's records used (soft_frame)
    features: tuple = FEATURES              # the features of ``SubtaskRule.g``, in order
    held_rule: HeldRule | None = None       # the hold rule of the fit's records (generators with a hold test)
    donor_registration: dict | None = None  # deformable reference object: how the donors of the fit's records were registered

    @property
    def per_arm(self) -> bool:
        """True when the blocks are keyed ``<eef>/<k>`` (a file has either per-arm keys or plain ``k`` keys only)."""
        return any(key.eef is not None for key in self.subtasks)

    def block(self, subtask: SubtaskId) -> SubtaskRule:
        """The block of ``subtask`` (KeyError when the file has none, or is keyed for another arm layout)."""
        if subtask not in self.subtasks:
            why = ("the file has per-arm blocks <eef>/<k>, the generator has one arm" if self.per_arm and subtask.eef is None else
                   "the file has no per-arm blocks and the generator has more than one end effector"
                   if not self.per_arm and subtask.eef is not None else "no such block")
            raise KeyError(f"SkillMix rule {self.name}: subtask {subtask.key!r}: {why}")
        return self.subtasks[subtask]

    @classmethod
    def from_mapping(cls, data: Mapping, *, name: str = "", path: str = "") -> SkillMixRule:
        if data.get("rule") != "softmax":
            raise ValueError(f"{path or name}: not a SkillMix softmax rule file (rule: {data.get('rule')!r}); refit it with "
                             f"`make fit-coefficients`")
        n = int(data["num_sources"])
        features = check_features(data.get("features") or FEATURES)
        subtasks = {}
        for key, block in (data.get("subtasks") or {}).items():
            a = np.array([float(block["a"][j]) for j in range(n)])
            g = np.array([float(block["g"][f]) for f in features])
            subtasks[SubtaskId.parse(key)] = SubtaskRule(a=a, g=g, d=float(block["d"]), c0=float(block["c0"]))
        if not subtasks:
            raise KeyError(f"{path or name}: rule file has no subtasks")
        if len({key.eef is None for key in subtasks}) > 1:
            raise ValueError(f"{path or name}: rule file mixes per-arm keys <eef>/<k> and plain subtask keys")
        frame = data.get("object_frame")
        return cls(name=name or f"{data.get('generator', '')}/{data.get('task', '')}", num_sources=n, subtasks=subtasks,
                   path=path, object_frame=None if frame is None else {"version": str(frame["version"]),
                                                                       "reference_sha256": str(frame["reference_sha256"])},
                   features=features, held_rule=HeldRule.from_mapping(data.get("held_rule")),
                   donor_registration=None if data.get("donor_registration") is None else dict(data["donor_registration"]))

    def describe(self) -> dict:
        return {"name": self.name, "path": self.path, "num_sources": self.num_sources,
                "subtasks": [key.key for key in sorted(self.subtasks, key=lambda key: key.order)]}


def rule_path(name: str, root: Path | None = None) -> Path:
    """``configs/experiment/generator/<generator>/coefficients/[<folder>/]<task>.yaml`` for a ``<generator>/<task>`` or
    ``<generator>/<folder>/<task>`` name (``<folder>``: the rule files fitted for one source-selection rule)."""
    generator, *below = str(name).split("/")
    if len(below) not in (1, 2) or not all([generator, *below]):
        raise ValueError(f"rule name must be <generator>/<task> or <generator>/<folder>/<task>, got {name!r}")
    return generator_config_dir(generator, root).joinpath(COEFFICIENTS_DIR, *below[:-1], f"{below[-1]}.yaml")


def load_rule(name: str, root: Path | None = None) -> SkillMixRule:
    """Read a rule file by its name (``rule_path``) or by a path ending in .yaml."""
    path = Path(name) if str(name).endswith(".yaml") else rule_path(name, root)
    if not path.exists():
        raise FileNotFoundError(
            f"SkillMix rule file {path} not found. Build it with `make coefficients GENERATOR=<gen> TASK=<task> SELECTION=<selection>` (a "
            f"randmix pool and an unmix pool, then tmg fit_coefficients); `make generate` does this by itself for "
            f"method skillmix.")
    return SkillMixRule.from_mapping(yaml.safe_load(path.read_text()) or {}, name=str(name), path=str(path))


# weights --------------------------------------------------------------------------------------------------------------
def _drop_small(w: np.ndarray) -> np.ndarray:
    w = np.where(w < MIN_WEIGHT, 0.0, w)
    return w / w.sum()


def single_source(scores, compatible: list[int], u: float | None = None) -> int:
    """The one source of the softmax rule with ``d <= 0`` (module docstring): the compatible source with the largest score
    when ``u`` is None (``best``), else the one that a uniform number ``u`` in [0, 1) picks from ``softmax(s)`` over the
    compatible sources (``sample``, inverse of the cumulative distribution)."""
    s = np.asarray(scores, dtype=float)
    if u is None:
        return max(compatible, key=lambda j: s[j])
    z = s[compatible]
    p = np.exp(z - z.max())
    cumulative = np.cumsum(p / p.sum())
    return compatible[min(int(np.searchsorted(cumulative, float(u), side="right")), len(compatible) - 1)]


def softmax_weights(scores, d: float, compatible: list[int], u: float | None = None) -> np.ndarray:
    """The softmax rule of the module docstring: ``softmax(s / d)`` over ``compatible`` when ``d > 0``, else one source
    (``single_source``; ``u`` None: the best one, else drawn); weights below ``MIN_WEIGHT`` dropped."""
    s = np.asarray(scores, dtype=float)
    w = np.zeros(len(s))
    if not compatible:
        raise ValueError("no compatible source")
    if d <= 0:
        w[single_source(s, compatible, u)] = 1.0
        return w
    z = s[compatible] / float(d)
    e = np.exp(z - z.max())
    w[compatible] = e / e.sum()
    return _drop_small(w)


class ArmStreams:
    """The random streams of one kind of draw (second seed word ``word``). A generator with one arm (MimicGen, CP-Gen,
    SoftMimicGen) has one stream, ``SeedSequence([chunk seed, word])``. With two or more arms (DexMimicGen's GR1) every arm
    has its own stream, ``SeedSequence([chunk seed, word, crc32(eef)])``, so an arm's draws do not depend on the order in
    which the generator builds the arms' subtasks."""

    def __init__(self, chunk_seed: int, word: int, arms: Arms | None = None):
        self.arms = Arms.of(arms)
        if self.arms.per_arm:
            self._rngs = {a: np.random.default_rng(np.random.SeedSequence([int(chunk_seed), int(word), zlib.crc32(a.encode())]))
                          for a in self.arms.names}
        else:
            self._rng = np.random.default_rng(np.random.SeedSequence([int(chunk_seed), int(word)]))

    def rng(self, subtask: SubtaskId) -> np.random.Generator:
        if not self.arms.per_arm:
            return self._rng
        if subtask.eef not in self._rngs:
            raise KeyError(f"no random stream of end effector {subtask.eef!r} (arms {sorted(self._rngs)})")
        return self._rngs[subtask.eef]


class RandmixDraws:
    """The random weights of ``mixing.rule: randmix``: one draw ``(c, gamma variates (J,), fallback index)`` per
    subtask (``SubtaskId``) of an attempt, kept until the next ``begin_attempt`` (CP-Gen may solve a constraint more than
    once). One stream per arm of a two-armed generator (``ArmStreams``)."""

    def __init__(self, chunk_seed: int, arms: Arms | None = None):
        self._streams = ArmStreams(chunk_seed, RANDMIX_SEED, arms)
        self._drawn: dict = {}

    def begin_attempt(self) -> None:
        self._drawn = {}

    def draw(self, subtask: SubtaskId, num_sources: int) -> tuple[float, np.ndarray, int]:
        if subtask not in self._drawn:
            rng = self._streams.rng(subtask)
            c = float(np.exp(rng.uniform(*RANDMIX_LOG_C)))
            gamma = rng.gamma(c, size=int(num_sources))
            fallback = int(rng.integers(int(num_sources)))
            self._drawn[subtask] = (c, gamma, fallback)
        return self._drawn[subtask]


class SourceDraws:
    """The uniform numbers of ``mixing.single_source: sample``: one per subtask of an attempt, kept until the next
    ``begin_attempt`` (CP-Gen may solve a constraint more than once, and keeps the drawn source). Keyed and streamed
    like ``RandmixDraws``."""

    def __init__(self, chunk_seed: int, arms: Arms | None = None):
        self._streams = ArmStreams(chunk_seed, SOURCE_SEED, arms)
        self._drawn: dict = {}

    def begin_attempt(self) -> None:
        self._drawn = {}

    def draw(self, subtask: SubtaskId) -> float:
        if subtask not in self._drawn:
            self._drawn[subtask] = float(self._streams.rng(subtask).random())
        return self._drawn[subtask]


def randmix_weights(draw: tuple[float, np.ndarray, int], compatible: list[int]) -> np.ndarray:
    """Dirichlet(c, ..., c) weights over ``compatible`` from one ``RandmixDraws.draw`` (normalized gamma variates)."""
    _c, gamma, fallback = draw
    w = np.zeros(len(gamma))
    gc = np.asarray(gamma, dtype=float)[compatible]
    if gc.sum() <= 0:
        w[compatible[fallback % len(compatible)]] = 1.0
        return w
    w[compatible] = gc / gc.sum()
    return _drop_small(w)


def object_pose_distances(current_pose, source_poses, position_weight: float = 1.0, rotation_weight: float = 1.0) -> np.ndarray:
    """The distance of the nearest-neighbour source selection (``NearestNeighborObjectStrategy`` of MimicGen and, with the
    same formula, of Isaac Lab Mimic, SoftMimicGen and AutoData) from the current reference-object pose to every source's
    (at the start of its segment): ``position_weight`` x the L2 distance of the positions (m) + ``rotation_weight`` x the
    rotation angle (rad)."""
    c = np.asarray(current_pose, dtype=float)
    return np.array([position_weight * float(np.linalg.norm(np.asarray(s, dtype=float)[:3, 3] - c[:3, 3]))
                     + rotation_weight * float(rotation_angle(np.asarray(s, dtype=float)[:3, :3], c[:3, :3]))
                     for s in source_poses])


@dataclass(frozen=True)
class ObjectPoseDistance:
    """The ``SourceDistance`` of a scene whose runtime names none: ``object_pose_distances`` of its reference object."""
    current_pose: np.ndarray
    source_poses: list
    position_weight: float = 1.0
    rotation_weight: float = 1.0

    def describe(self) -> dict:
        return {"measure": "object_pose", "position_weight": self.position_weight, "rotation_weight": self.rotation_weight}

    def __call__(self) -> np.ndarray:
        return object_pose_distances(self.current_pose, self.source_poses, self.position_weight, self.rotation_weight)


class NearestCandidates:
    """``mixing.candidates: {type: nearest, k: K}``: ``k`` sources, the selected source (the anchor) and the ``k - 1`` other
    sources nearest to the current scene in the measure by which the generator's own source selection ranks them for the
    subtask (decision 2026-11-30: exactly k candidates including the anchor). That measure is the scene's ``source_distance`` (the
    Isaac Lab runtimes: the official selection strategy of the subtask, a registration cost for a deformable object),
    else the reference-object pose distance of MimicGen's ``NearestNeighborObjectStrategy`` (``object_pose_distances`` with
    ``position_weight`` and ``rotation_weight``, both 1 there). Ties keep the source order (stable sort). Where the anchor
    was selected at this subtask among the ``k`` nearest (the ``k`` of the source selection) these are the sources it was
    drawn from; where the subtask keeps the attempt's source, which need not be near this subtask's object, the anchor
    takes the place of the k-th nearest. When there are no more than ``k`` sources all of them are kept and nothing is
    measured.

    ``ties`` says what happens when other sources are exactly as far as the last one kept: ``cut`` (the default) keeps
    ``k`` sources, the tied ones in source order; ``include`` keeps every source tied with the last one kept, so the set
    can exceed ``k``. A reference object that sits at the same pose in every source (GR1 Microwave Opening; the
    refrigerator of Bottle Placement) gives every source the same distance: ``cut`` would keep the lowest-numbered
    sources whatever the scene, ``include`` keeps them all (decision 2026-11-30 for the Isaac Lab generators, whose
    files set it under ``method_overrides``)."""
    name = "nearest"
    TIES = ("cut", "include")

    def __init__(self, k: int, position_weight: float = 1.0, rotation_weight: float = 1.0, ties: str = "cut"):
        if ties not in self.TIES:
            raise ValueError(f"mixing.candidates.ties must be one of {self.TIES}, got {ties!r}")
        self.ties = str(ties)
        if k is None or int(k) < 1:
            raise ValueError(f"mixing.candidates.k must be >= 1, got {k!r} (the nn_k of the source selection: "
                             f"selection.selection_strategy_kwargs.nn_k, or the generator's selection_nn_k)")
        self.k, self.position_weight, self.rotation_weight = int(k), float(position_weight), float(rotation_weight)

    def describe(self) -> dict:
        about = {"type": self.name, "k": self.k, "position_weight": self.position_weight, "rotation_weight": self.rotation_weight}
        return about if self.ties == "cut" else {**about, "ties": self.ties}      # as before where the default is kept

    def measure(self, scene: SubtaskScene) -> SourceDistance:
        """The distance the sources of ``scene`` are ranked by (class docstring)."""
        if scene.source_distance is not None:
            return scene.source_distance
        if scene.object_frame is not None:
            raise ValueError(f"mixing.candidates: subtask {scene.subtask} has a deformable reference object and the runtime "
                             f"named no source distance for it (SubtaskScene.source_distance); the pose of its nodal frame "
                             f"is not what a source selection ranks by")
        return ObjectPoseDistance(scene.current_object_pose, scene.source_object_poses, self.position_weight, self.rotation_weight)

    def nearest(self, scene: SubtaskScene, anchor: int) -> tuple[list[int], dict]:
        """``(the anchor, then the k - 1 nearest other sources (nearest first); what the record keeps about the ranking)``:
        the measure and every source's distance, and under ``ties: include`` the sources kept only because they are
        tied with the last of the k - 1 (``tied``, when there are any). With no more than ``k`` sources: the anchor, then
        the others in source order, and nothing measured."""
        n, anchor = scene.num_sources, int(anchor)
        if self.k >= n:
            return [anchor, *[j for j in range(n) if j != anchor]], {}
        measure = self.measure(scene)
        distances = np.asarray(measure(), dtype=float).reshape(-1)
        if len(distances) != n:
            raise ValueError(f"mixing.candidates: {len(distances)} source distances for {n} sources ({measure.describe()})")
        ranked = [int(j) for j in np.argsort(distances, kind="stable") if int(j) != anchor]
        others = ranked[:self.k - 1]
        about = {"source_distance": measure.describe(),
                 "distances": [round(float(d), 6) if np.isfinite(d) else None for d in distances]}
        if self.ties == "include" and others:
            tied = [j for j in ranked[self.k - 1:] if distances[j] == distances[others[-1]]]
            if tied:
                others, about["tied"] = [*others, *tied], tied
        return [anchor, *others], about


CANDIDATE_RULES = {NearestCandidates.name: NearestCandidates}   # mixing.candidates.type


def build_candidates(cfg: Mapping | None):
    """The candidate rule of a ``mixing.candidates`` block (None: every compatible source is a candidate)."""
    if not cfg:
        return None
    options = dict(cfg)
    kind = str(options.pop("type", ""))
    if kind not in CANDIDATE_RULES:
        raise ValueError(f"mixing.candidates.type must be one of {sorted(CANDIDATE_RULES)}, got {kind!r}")
    return CANDIDATE_RULES[kind](**options)


def compatible_sources(series: list, primary: int) -> list[int]:
    """The sources whose gripper events match the selected source's (the selected source always)."""
    return [j for j in range(len(series)) if j == primary or _matching_events(series[primary], series[j]) is not None]


# blending ---------------------------------------------------------------------------------------------------------------
W_TRANS, W_ROT = 5.0, 1.0                    # CP-Gen find_best_transform's score: 5 per metre, 1 per radian


def symmetry_matrix(params: Mapping) -> np.ndarray:
    """4x4 transform of one ``{rot_axis, rot_param, translation}`` entry (CP-Gen's ``generate_se3_transforms``)."""
    out = np.eye(4)
    if "rot_axis" in params and "rot_param" in params:
        out[:3, :3] = Rotation.from_euler(str(params["rot_axis"]), float(params["rot_param"])).as_matrix()
    if params.get("translation") is not None:
        shift = np.eye(4)
        shift[:3, 3] = np.asarray(params["translation"], dtype=float)
        out = shift @ out
    return out


def symmetry_label(kind: str, params: Mapping, k: int) -> str:
    """Record label of the ``k``-th annotated symmetry of ``kind`` (obj, obj0, obj1, eef), e.g. ``"obj:z180"``."""
    if "rot_axis" in params and "rot_param" in params:
        return f"{kind}:{params['rot_axis']}{int(round(np.degrees(float(params['rot_param']))))}"
    return f"{kind}:{k}"


def gripper_flip() -> np.ndarray:
    """The parallel gripper's own symmetry: 180 degrees about its approach axis (the end-effector z axis)."""
    out = np.eye(4)
    out[:3, :3] = Rotation.from_euler("z", np.pi).as_matrix()
    return out


def symmetry_candidates(object_symmetries, parallel_gripper: bool) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """``(label, S_obj, S_eef)`` combinations (module docstring, step 1), identity first."""
    objs = [("", np.eye(4))] + [(symmetry_label("obj", p, k), symmetry_matrix(p)) for k, p in enumerate(object_symmetries or [])]
    eefs = [("", np.eye(4))]
    if parallel_gripper:
        eefs.append(("eef:z180", gripper_flip()))
    return [("+".join(x for x in (lo, le) if x) or "identity", so, se) for le, se in eefs for lo, so in objs]


def key_step(series) -> int:
    """The first gripper event of a segment, else its last step (module docstring, step 1)."""
    change = events(np.asarray(series, dtype=float).reshape(-1))[1]
    return int(change[0]) if len(change) else len(series) - 1


def pose_distance(a, b) -> tuple[float, float]:
    """``(position distance m, rotation angle rad)`` between two 4x4 poses."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.linalg.norm(a[:3, 3] - b[:3, 3])), float(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude())


def symmetry_score(position_m: float, rotation_rad: float) -> float:
    """How far a candidate pose is from the reference (smaller is closer): CP-Gen ``find_best_transform``'s score."""
    return W_TRANS * position_m + W_ROT * rotation_rad


def align_to_reference(poses, eef, key: int, reference, candidates) -> tuple[np.ndarray, np.ndarray, dict]:
    """Re-express one source's object-frame ``poses`` (T,4,4) and start pose ``eef`` (4x4) with the candidate closest to
    ``reference`` at step ``key``: ``(poses, eef, record)``."""
    poses = np.asarray(poses, dtype=float)
    best = None
    for label, so, se in candidates:
        dp, dr = pose_distance(invert(so) @ poses[key] @ se, reference)
        score = symmetry_score(dp, dr)
        if best is None or score < best[0]:
            best = (score, label, so, se, dp, dr)
    _score, label, so, se, dp, dr = best
    dp0, dr0 = pose_distance(poses[key], reference)
    record = {"symmetry": label, "pos_cm": round(100 * dp, 2), "rot_deg": round(float(np.degrees(dr)), 1),
              "identity_pos_cm": round(100 * dp0, 2), "identity_rot_deg": round(float(np.degrees(dr0)), 1)}
    if label == "identity":
        return poses, np.asarray(eef, dtype=float), record
    return transform_all(invert(so), poses) @ se, invert(so) @ np.asarray(eef, dtype=float) @ se, record


class SkillMixer:
    """The ``SegmentMixer`` of the module docstring. MimicGen and the Isaac Lab generators call ``mix``; CP-Gen, which blends
    solved poses itself, calls ``decide`` (``tmg.generation.generators.cpgen.mixing``). ``rule`` and ``coefficients`` are the
    ``mixing.rule`` and ``mixing.coefficients`` of the method config; ``arms`` are the generator's end effectors (from its
    layout): they fix the subtask ids of the rule blocks and the random streams.

    ``gripper_events`` is the open/closed rule of the gripper commands (``{type: sign}`` for one scalar command per step,
    the default; ``{type: closure, columns: [...]}`` for many-joint hands such as the GR1's). Events found by this rule
    align the segments; with the closure rule the mixed hand commands are the time-warped blend of the sources' joint
    commands (same phase at every step).
    """

    def __init__(self, *, rule: str = "softmax", coefficients: SkillMixRule | None = None, chunk_seed: int = 0,
                 gripper_events: Mapping | None = None, symmetries: Mapping | None = None, single_source: str = "best",
                 arms: Arms | None = None, candidates: Mapping | None = None):
        if rule not in RULES:
            raise ValueError(f"mixing.rule must be one of {RULES}, got {rule!r}")
        if rule == "softmax" and coefficients is None:
            raise ValueError("mixing.rule=softmax needs the task's rule file (mixing.coefficients)")
        if single_source not in SINGLE_SOURCE:
            raise ValueError(f"mixing.single_source must be one of {SINGLE_SOURCE}, got {single_source!r}")
        self.rule = rule
        self.coefficients = coefficients                   # the fitted rule file; None for the randmix rule
        self.single_source = single_source
        self.arms = Arms.of(arms)
        self.draws = RandmixDraws(chunk_seed, self.arms)
        self.sources = SourceDraws(chunk_seed, self.arms)
        self.candidates = build_candidates(candidates)     # None: every compatible source may get weight
        self.detector = build_detector(gripper_events)
        self.chunk_seed = int(chunk_seed)
        self.calls = 0
        self.symmetries = {str(k): [dict(p) for p in v] for k, v in (symmetries or {}).items()}   # object -> transforms

    @classmethod
    def from_config(cls, cfg: Mapping, *, chunk_seed: int, method_name: str, arms: Arms | None = None) -> SkillMixer:
        """``mixing.coefficients``: a rule name (``rule_path``) or a path to a rule file; ``mixing.rule``: softmax | randmix.
        The randmix rule needs no rule file (it draws the weights). Random weights are randmix data, not SkillMix,
        so that rule runs under the randmix method name (``mixing.randmix_method``, by default ``RANDMIX_METHOD``) and
        no other rule does: the name is the pool, dataset and run folder and the key of a generator's
        ``method_overrides``."""
        rule = str(cfg.get("rule", "softmax"))
        randmix_method = str(cfg.get("randmix_method") or RANDMIX_METHOD)
        if (rule == "randmix") != (method_name == randmix_method):
            raise ValueError(f"method {method_name!r} with mixing.rule={rule}: the randmix rule and the method name "
                             f"{randmix_method} go together (method.mixing.rule=randmix method.name={randmix_method})")
        coefficients = None if rule == "randmix" else load_rule(str(cfg["coefficients"]))
        return cls(rule=rule, coefficients=coefficients, chunk_seed=chunk_seed, gripper_events=cfg.get("gripper_events"),
                   symmetries=cfg.get("symmetries"), single_source=str(cfg.get("single_source", "best")), arms=arms,
                   candidates=cfg.get("candidates"))

    def describe(self) -> dict:
        return {"type": "skillmix", "rule": self.rule, "single_source": self.single_source,
                "coefficients": None if self.coefficients is None else self.coefficients.describe(),
                "gripper_events": self.detector.name, "symmetries": self.symmetries, "arms": list(self.arms.names),
                "candidates": None if self.candidates is None else self.candidates.describe()}

    def begin_attempt(self) -> None:
        """Called by the runtime when an attempt starts (forgets the draws of the previous attempt)."""
        self.draws.begin_attempt()
        self.sources.begin_attempt()

    def weights(self, subtask: SubtaskId, scene: SubtaskScene, compatible: list[int]) -> tuple[np.ndarray, dict]:
        """The weights of one subtask under the configured rule, and what the record keeps about them."""
        if self.rule == "randmix":
            draw = self.draws.draw(subtask, scene.num_sources)
            return randmix_weights(draw, compatible), {"dirichlet_c": round(draw[0], 5)}
        block = self.coefficients.block(subtask)
        s = block.scores(source_features(scene, self.coefficients.features))
        about = {"scores": [round(float(v), 4) for v in s], "d": round(block.d, 4)}
        u = None
        if block.d <= 0 and self.single_source == "sample":
            u = self.sources.draw(subtask)
            about["source_draw"] = round(u, 6)
        return softmax_weights(s, block.d, compatible, u), about

    def decide(self, scene: SubtaskScene, primary: int, series: list) -> tuple[np.ndarray, dict]:
        """The decision of one subtask, the same for every generator: ``(weights (J,), record)`` from the scene and the
        sources' gripper event series (``series``, one per source; only sources whose events match the selected source
        ``primary`` can be blended with it). The record keeps the scene and in-hand features of every source (the
        in-hand ones from the second subtask on) and, when the scene has a hold test, who holds the carried object
        (``held``), which is what the fit's rows are rebuilt from (``success_model.mix_record_features``). With a
        candidate rule (``mixing.candidates``) the weights go only to the rule's sources (the selected one among them)
        that are compatible."""
        self.check_scene(scene)
        subtask = self.arms.subtask(scene.subtask, scene.eef)
        compatible = compatible_sources(series, primary)
        candidates = compatible
        if self.candidates is not None:
            near, ranking = self.candidates.nearest(scene, primary)
            candidates = [j for j in compatible if j in near]
        w, about = self.weights(subtask, scene, candidates)
        every = source_features(scene, FEATURES)
        record = {"rule": self.rule, **({"eef": scene.eef} if scene.eef is not None else {}), **about,
                  "weights": [round(float(v), 4) for v in w],
                  "incompatible": [j for j in range(len(series)) if j not in compatible],
                  "scene_features": np.round(every[:, :len(SCENE_FEATURES)], 4).tolist()}
        if self.candidates is not None:
            record.update(candidates=candidates, nearest=near, **ranking)
        if scene.subtask >= 1:
            record["inhand_features"] = np.round(every[:, len(SCENE_FEATURES):len(SCENE_FEATURES) + len(INHAND_FEATURES)], 4).tolist()
        if scene.held is not None:
            now, sources = held_flags(scene)
            record["held"] = {"now": now, "sources": sources}
        if scene.donor_registration is not None:
            record["registration"] = dict(scene.donor_registration)
        return w, record

    def check_scene(self, scene: SubtaskScene) -> None:
        """The scene's features are only comparable with the fit's when both were measured the same way: the nodal frame
        of a deformable object (definition and reference cloud, ``soft_frame``) and the hold rule; and the mixed segments
        are only what the fit saw when the donors were registered with the same settings. The rule file records all
        three; a scene measured or prepared otherwise is refused."""
        fitted = self.coefficients
        if fitted is None:
            return
        if scene.object_frame is not None and dict(scene.object_frame) != fitted.object_frame:
            raise ValueError(f"SkillMix rule {fitted.name}: object frame of the scene {scene.object_frame} differs from the "
                             f"rule file's {fitted.object_frame}; refit the rule on records of this frame")
        if scene.held_rule != fitted.held_rule:
            raise ValueError(f"SkillMix rule {fitted.name}: hold rule of the scene {scene.held_rule} differs from the rule "
                             f"file's {fitted.held_rule}; refit the rule on records of this hold rule")
        if scene.donor_registration is not None and dict(scene.donor_registration) != fitted.donor_registration:
            raise ValueError(f"SkillMix rule {fitted.name}: the donors of the scene were registered with "
                             f"{scene.donor_registration}, those of the rule file's records with {fitted.donor_registration}; "
                             f"refit the rule on records of this registration")

    # events ------------------------------------------------------------------------------------------
    def _scalar_commands(self, commands: np.ndarray) -> bool:
        """True when the commands are one scalar sign command per step, the official robosuite convention, so the raw
        column itself is the event series and the blended scalar is the mixed command."""
        return isinstance(self.detector, SignGripper) and commands.reshape(len(commands), -1).shape[1] == 1

    def _event_series(self, commands) -> np.ndarray:
        """The commands as the scalar series the event functions read: the raw first column for the sign rule (the
        official robosuite convention, zeros carry the state), otherwise +1 closed / -1 open from the detector."""
        g = np.asarray(commands, dtype=float).reshape(len(commands), -1)
        if self._scalar_commands(g):
            return g[:, 0]
        return np.where(self.detector.states(g), 1.0, -1.0)

    def mix(self, context: MixContext) -> MixedSegment:
        primary = int(context.primary)
        scene = context.scene
        eef = None if scene is None else scene.eef
        record = {"call": self.calls, "subtask": int(context.subtask_ind), **({"eef": eef} if eef is not None else {}),
                  "source_a": primary, "mixed": False, "rule": self.rule}
        self.calls += 1
        identity = MixedSegment(context.primary_eef_start, context.primary_targets, context.primary_gripper, record)
        if not context.has_reference_object:
            record["identity_reason"] = "subtask has no reference object"
            return identity
        if scene is None:                                  # a runtime's omission, never a reason to leave a segment unmixed
            raise ValueError(f"subtask {context.subtask_ind} has a reference object but the runtime gave the mixer no scene "
                             f"(MixContext.scene)")
        if scene.current_object_pose is None:
            record["identity_reason"] = "no current object pose"
            return identity
        n = context.num_sources
        series = [self._event_series(np.asarray(context.src_segments[j][2], dtype=float)) for j in range(n)]
        w, decided = self.decide(scene, primary, series)
        record.update(decided)
        keep = [j for j in range(n) if w[j] > 0]
        obj = [np.asarray(context.src_object_poses[j], dtype=float) for j in keep]
        poses = [transform_all(invert(o), np.asarray(context.src_segments[j][1], dtype=float)) for o, j in zip(obj, keep)]
        eef_obj = [invert(o) @ np.asarray(context.src_segments[j][0], dtype=float) for o, j in zip(obj, keep)]
        symmetry = self._align(context, keep, series, poses, eef_obj)
        if symmetry:
            record["symmetry"] = symmetry
        mixed_obj, grip, meta = mix_many(poses, [series[j] for j in keep], w[keep])
        eef_mixed = mix_many([e[None] for e in eef_obj], [np.full(1, series[j][0]) for j in keep], w[keep])[0][0]
        obj_primary = np.asarray(context.src_object_poses[primary], dtype=float)
        gripper = self._grippers(context, keep, w[keep], grip, meta)
        record.update(mixed=len(keep) > 1 or keep[0] != primary,
                      alignment={key: meta[key] for key in ("samples", "segments", "actual_event_steps") if key in meta})
        return MixedSegment(obj_primary @ eef_mixed, transform_all(obj_primary, mixed_obj), gripper, record)

    def _align(self, context: MixContext, keep: list[int], series: list, poses: list, eef_obj: list) -> dict:
        """Step 1 of the module docstring, in place on ``poses`` and ``eef_obj`` (object frames of the ``keep`` sources)."""
        primary = int(context.primary)
        g = np.asarray(context.src_segments[primary][2], dtype=float)
        candidates = symmetry_candidates(self.symmetries.get(str(context.scene.reference_object)),
                                         self._scalar_commands(g.reshape(len(g), -1)))
        if len(candidates) == 1 or keep == [primary]:
            return {}
        frame = invert(np.asarray(context.src_object_poses[primary], dtype=float))
        reference = frame @ np.asarray(context.src_segments[primary][1], dtype=float)[key_step(series[primary])]
        out = {}
        for i, j in enumerate(keep):
            if j == primary:
                continue
            poses[i], eef_obj[i], out[str(j)] = align_to_reference(poses[i], eef_obj[i], key_step(series[j]), reference, candidates)
        return out

    def _grippers(self, context: MixContext, keep: list[int], w: np.ndarray, grip: np.ndarray, meta: dict) -> np.ndarray:
        """Mixed gripper commands in the selected source's layout: the blended scalar for sign commands, otherwise each
        source's joint commands time-warped to the mixed timeline and blended with the pose weights."""
        g0 = np.asarray(context.src_segments[keep[0]][2], dtype=float)
        if self._scalar_commands(g0.reshape(len(g0), -1)):
            return grip.reshape(-1) if np.asarray(context.primary_gripper).ndim == 1 else grip.reshape(-1, 1)
        if len(keep) == 1:
            return g0
        index = meta["source_index"]
        width = g0.reshape(len(g0), -1).shape[1]
        out = np.zeros((meta["samples"], width))
        for i, (wk, k) in enumerate(zip(w, keep)):
            out += wk * np.asarray(context.src_segments[k][2], dtype=float).reshape(-1, width)[np.asarray(index[str(i)])]
        return out.reshape(-1) if g0.ndim == 1 else out


register_mixer("skillmix", SkillMixer)
