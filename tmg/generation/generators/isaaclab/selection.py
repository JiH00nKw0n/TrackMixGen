"""The distance by which the official source selection of a subtask ranks the source demonstrations.

Isaac Lab Mimic, SoftMimicGen and AutoData pick a subtask's source with a selection strategy named in the official task
configuration (``selection_strategy`` and ``selection_strategy_kwargs`` of the subtask): every ranked strategy computes one
distance per source and draws uniformly among the ``nn_k`` smallest. SkillMix's candidate rule
(``mixing.candidates: {type: nearest}``, ``tmg.generation.method.skillmix.NearestCandidates``) keeps the sources nearest
in that same distance, so the runtime hands the mixer an ``OfficialSelectionDistance`` per subtask
(``SubtaskScene.source_distance``). It is computed only when the candidate rule asks for it, on values the runtime read
without touching the generator's random stream.

The strategies are mirrored here by their official ``NAME`` (``MEASURES``); their settings are not written here: they are
the keyword defaults of the official ``select_source_demo`` overlaid with the subtask's ``selection_strategy_kwargs``
(``official_arguments``).

| NAME                      | distance per source                                                              | official code |
|---------------------------|----------------------------------------------------------------------------------|---------------|
| ``nearest_neighbor_object`` | ``pos_weight`` x L2 of the reference-object positions + ``rot_weight`` x rotation angle | ``selection_strategy.py`` of SoftMimicGen c9d146ba (lines 181-211), AutoData 835f4aab (lines 89-110) |
| ``registration_cost``     | ``tps_cost`` of the thin-plate-spline fit (``tps_fit`` with ``bend_coef``, ``rot_reg``) from the source's node cloud at its segment start to the current one; ``inf`` when the fit fails | SoftMimicGen c9d146ba ``selection_strategy.py`` lines 363-424 |

A strategy without a mirror (``random``, which ranks nothing, and ``nearest_neighbor_robot_distance``) raises when a
ranking is asked of it, never before: a method without a candidate rule does not need one.
"""
from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from tmg.generation.method.skillmix import object_pose_distances


def official_array(x) -> np.ndarray:
    """A tensor as the numpy array the official strategies compute on (``.cpu().numpy()``, its own dtype)."""
    return np.asarray(x.detach().cpu().numpy() if hasattr(x, "detach") else x)


def official_arguments(strategy, kwargs: Mapping | None) -> dict:
    """The keyword arguments the official call ``strategy.select_source_demo(..., **kwargs)`` runs with: the defaults of its
    signature overlaid with the subtask's ``selection_strategy_kwargs``."""
    parameters = inspect.signature(strategy.select_source_demo).parameters
    defaults = {name: p.default for name, p in parameters.items() if p.default is not inspect.Parameter.empty}
    return {**defaults, **dict(kwargs or {})}


@dataclass(frozen=True)
class OfficialSelectionDistance:
    """The ``SourceDistance`` of one subtask (``tmg.generation.method.interfaces``): the distance of its official selection
    strategy ``strategy`` run with ``arguments``, on the reference object now and in every source at its segment start
    (rigid: 4x4 poses; deformable: node clouds, and no poses)."""
    strategy: str
    arguments: dict
    current_pose: np.ndarray | None = None
    source_poses: list | None = None
    current_nodes: np.ndarray | None = None
    source_nodes: list | None = None

    def describe(self) -> dict:
        return {"strategy": self.strategy, **self.arguments}

    def __call__(self) -> np.ndarray:
        if self.strategy not in MEASURES:
            raise NotImplementedError(f"the official selection strategy {self.strategy!r} of this subtask has no distance "
                                      f"here (known: {sorted(MEASURES)}); mixing.candidates cannot rank its sources")
        return np.asarray(MEASURES[self.strategy](self), dtype=float)


def _require(distance: OfficialSelectionDistance, *fields: str) -> list:
    values = [getattr(distance, name) for name in fields]
    missing = [name for name, value in zip(fields, values) if value is None]
    if missing:
        raise ValueError(f"selection strategy {distance.strategy!r} ranks by {list(fields)}; the subtask's scene has no {missing}")
    return values


def nearest_neighbor_object(distance: OfficialSelectionDistance) -> np.ndarray:
    current, sources = _require(distance, "current_pose", "source_poses")
    return object_pose_distances(current, sources, float(distance.arguments["pos_weight"]), float(distance.arguments["rot_weight"]))


def registration_cost(distance: OfficialSelectionDistance) -> np.ndarray:
    """The official loop over the sources, with the official library calls and its fallback (a failed fit costs ``inf``);
    the costs go through float32 as the official ``costs_tensor`` does before it is sorted."""
    # the library the official strategy calls (in the SoftMimicGen image)
    from rapprentice.tps import tps_cost, tps_fit

    current, sources = _require(distance, "current_nodes", "source_nodes")
    arguments = distance.arguments
    if arguments["use_tps_rpm"]:
        raise NotImplementedError("registration_cost with use_tps_rpm=True (TPS-RPM costs) is not mirrored; no official task "
                                  "configuration uses it")
    bend_coef, rot_reg = arguments["bend_coef"], arguments["rot_reg"]
    costs = []
    for nodes in sources:
        try:
            lin_ag, trans_g, w_ng = tps_fit(nodes, current, bend_coef, rot_reg)
            costs.append(tps_cost(lin_ag, trans_g, w_ng, nodes, current, bend_coef))
        except Exception:      # noqa: BLE001  the official strategy catches every failure of the fit the same way
            costs.append(float("inf"))
    return np.asarray(costs, dtype=np.float32)


MEASURES: dict[str, Callable[[OfficialSelectionDistance], np.ndarray]] = {     # official strategy NAME -> its distance
    "nearest_neighbor_object": nearest_neighbor_object,
    "registration_cost": registration_cost,
}
