"""The distance of the official source selection of a subtask (tmg/generation/generators/isaaclab/selection.py): the
official strategies' settings are read from their signatures, their distances are mirrored, and nothing is computed
before a candidate rule asks."""
import sys
import types

import numpy as np
import pytest

from tmg.generation.generators.isaaclab.selection import (
    MEASURES,
    OfficialSelectionDistance,
    official_arguments,
    official_array,
)


def pose(x=0.0, y=0.0, z=0.0, yaw=0.0):
    p = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    p[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    p[:3, 3] = [x, y, z]
    return p


class NearestNeighborObjectStrategy:
    """The signature of the official strategy (SoftMimicGen c9d146ba; AutoData 835f4aab has no ``object_nodal_positions``)."""
    NAME = "nearest_neighbor_object"

    def select_source_demo(self, eef_pose, object_pose, object_nodal_positions, src_subtask_datagen_infos,
                           pos_weight=1.0, rot_weight=1.0, nn_k=3):
        raise AssertionError("the official selection is never called: it would draw from the generator's random stream")


class RegistrationCostStrategy:
    NAME = "registration_cost"

    def select_source_demo(self, eef_pose, object_pose, object_nodal_positions, src_subtask_datagen_infos,
                           bend_coef=0.1, rot_reg=1e-3, n_iter=30, nn_k=3, use_tps_rpm=False):
        raise AssertionError("the official selection is never called")


class RandomStrategy:
    NAME = "random"

    def select_source_demo(self, eef_pose, object_pose, object_nodal_positions, src_subtask_datagen_infos):
        raise AssertionError("the official selection is never called")


def official_distances(current, sources, pos_weight=1.0, rot_weight=1.0):
    """``dists_to_minimize`` of the official NearestNeighborObjectStrategy, written out with its own operations."""
    src = np.array(sources)
    pos = np.sqrt(((src[:, :3, 3] - current[:3, 3].reshape(-1, 3)) ** 2).sum(axis=-1))
    delta = np.matmul(src[:, :3, :3], current[:3, :3].T.reshape(-1, 3, 3))
    rot = np.arccos(np.clip((np.trace(delta, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0))
    return pos_weight * pos + rot_weight * rot


def test_the_settings_of_a_strategy_are_its_official_defaults_overlaid_with_the_subtasks_kwargs():
    assert official_arguments(NearestNeighborObjectStrategy(), {"nn_k": 3}) == {"pos_weight": 1.0, "rot_weight": 1.0, "nn_k": 3}
    assert official_arguments(NearestNeighborObjectStrategy(), {"nn_k": 5, "rot_weight": 0.0}) == {"pos_weight": 1.0, "rot_weight": 0.0, "nn_k": 5}
    assert official_arguments(RegistrationCostStrategy(), None) == {"bend_coef": 0.1, "rot_reg": 1e-3, "n_iter": 30, "nn_k": 3,
                                                                  "use_tps_rpm": False}
    assert official_arguments(RandomStrategy(), {}) == {}


def test_nearest_neighbor_object_is_the_official_pose_distance_with_the_subtasks_weights():
    rng = np.random.default_rng(5)
    current = pose(*rng.uniform(-0.3, 0.3, 3), yaw=1.1)
    sources = [pose(*rng.uniform(-0.3, 0.3, 3), yaw=rng.uniform(-3, 3)) for _ in range(10)]
    for kwargs in ({"nn_k": 3}, {"pos_weight": 2.0, "rot_weight": 0.5}):
        arguments = official_arguments(NearestNeighborObjectStrategy(), kwargs)
        distance = OfficialSelectionDistance("nearest_neighbor_object", arguments, current_pose=current, source_poses=sources)
        expected = official_distances(current, sources, arguments["pos_weight"], arguments["rot_weight"])
        np.testing.assert_allclose(distance(), expected, atol=1e-12)
        assert distance.describe() == {"strategy": "nearest_neighbor_object", **arguments}
    with pytest.raises(ValueError, match="current_pose"):               # a deformable subtask has node clouds, no poses
        OfficialSelectionDistance("nearest_neighbor_object", arguments, current_nodes=np.zeros((4, 3)), source_nodes=[])()


def fake_rapprentice(monkeypatch, fail=()):
    """``rapprentice.tps`` with a fit that returns its inputs and a cost that is the mean node distance times bend_coef."""
    calls = []

    def tps_fit(x_na, y_ng, bend_coef, rot_coef):
        calls.append(("fit", float(x_na[0, 0]), bend_coef, rot_coef, x_na.dtype))
        if float(x_na[0, 0]) in fail:
            raise np.linalg.LinAlgError("singular")
        return "lin", "trans", "w"

    def tps_cost(lin_ag, trans_g, w_ng, x_na, y_ng, bend_coef):
        assert (lin_ag, trans_g, w_ng) == ("lin", "trans", "w")
        return float(np.linalg.norm(x_na - y_ng, axis=1).mean()) * bend_coef

    module = types.ModuleType("rapprentice.tps")
    module.tps_fit, module.tps_cost = tps_fit, tps_cost
    monkeypatch.setitem(sys.modules, "rapprentice", types.ModuleType("rapprentice"))
    monkeypatch.setitem(sys.modules, "rapprentice.tps", module)
    return calls


def test_registration_cost_calls_the_official_library_per_source_with_the_official_settings(monkeypatch):
    calls = fake_rapprentice(monkeypatch, fail=(2.0,))
    current = np.zeros((6, 3), dtype=np.float32)
    sources = [np.full((6, 3), v, dtype=np.float32) for v in (3.0, 1.0, 2.0)]
    arguments = official_arguments(RegistrationCostStrategy(), {"nn_k": 3})
    distance = OfficialSelectionDistance("registration_cost", arguments, current_nodes=current, source_nodes=sources)
    assert calls == []                                                   # nothing is computed before it is asked
    costs = distance()
    assert [(c[1], c[2], c[3]) for c in calls] == [(3.0, 0.1, 1e-3), (1.0, 0.1, 1e-3), (2.0, 0.1, 1e-3)]
    assert all(c[4] == np.float32 for c in calls)                        # the node clouds keep the official dtype
    np.testing.assert_allclose(costs[:2], np.float32(0.1) * np.sqrt(3.0) * np.array([3.0, 1.0]), rtol=1e-6)
    assert np.isinf(costs[2])                                            # a failed fit costs inf, as officially
    assert np.argsort(costs, kind="stable").tolist() == [1, 0, 2]
    bent = OfficialSelectionDistance("registration_cost", official_arguments(RegistrationCostStrategy(), {"bend_coef": 0.5}),
                                     current_nodes=current, source_nodes=sources[:1])
    np.testing.assert_allclose(bent(), [np.float32(0.5 * 3.0 * np.sqrt(3.0))], rtol=1e-6)
    rpm = OfficialSelectionDistance("registration_cost", official_arguments(RegistrationCostStrategy(), {"use_tps_rpm": True}),
                                    current_nodes=current, source_nodes=sources)
    with pytest.raises(NotImplementedError, match="use_tps_rpm"):
        rpm()
    with pytest.raises(ValueError, match="current_nodes"):               # a rigid subtask has poses, no node clouds
        OfficialSelectionDistance("registration_cost", arguments, current_pose=pose(), source_poses=[pose()])()


def test_a_strategy_without_a_distance_raises_only_when_a_ranking_is_asked_of_it():
    assert sorted(MEASURES) == ["nearest_neighbor_object", "registration_cost"]
    random = OfficialSelectionDistance("random", official_arguments(RandomStrategy(), {}), current_pose=pose(), source_poses=[pose()])
    assert random.describe() == {"strategy": "random"}
    with pytest.raises(NotImplementedError, match="'random'"):
        random()


def test_official_array_keeps_the_tensors_dtype():
    class Tensor:
        def __init__(self, a):
            self.a = a

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.a

    assert official_array(Tensor(np.ones(3, dtype=np.float32))).dtype == np.float32
    assert official_array([1.0, 2.0]).dtype == np.float64
