"""Source selection as a mixer: the MinInter distance, the per-attempt choice, the returned segment, the MimicGen plan."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from tmg.config import CONFIGS_ROOT
from tmg.core.poses import invert
from tmg.core.records import _jsonable
from tmg.generation.generators.mimicgen.runtime import MimicGenRuntime
from tmg.generation.method.interfaces import AttemptPlan, Method, MixContext, build_method, check_plan_support
from tmg.generation.method.source_select import (
    RULES,
    MinInterpolation,
    SourceSelectMixer,
    adapt,
    interpolation_distance,
    total_interpolation,
)


def pose(x=0.0, y=0.0, z=0.0, yaw=0.0):
    p = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    p[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    p[:3, 3] = [x, y, z]
    return p


def two_subtask_plan():
    """Three sources, two subtasks (both with a reference object). Source 1's first segment starts at the current end
    effector and its second starts 5 cm from where its first ends, so it needs the least interpolation."""
    current_objects = [pose(0.5, 0.0), pose(0.0, 0.5)]
    src_objects = [[pose(0.4, 0.0), pose(0.5, 0.1), pose(0.6, 0.0)], [pose(0.0, 0.4), pose(0.0, 0.5), pose(0.1, 0.5)]]
    starts = [[pose(0.4, 0.3, 0.2), pose(0.5, 0.15, 0.1), pose(0.9, 0.0, 0.3)],
              [pose(0.3, 0.4, 0.2), pose(0.5, 0.1, 0.1), pose(0.4, 0.5, 0.3, yaw=1.0)]]
    ends = [[pose(0.4, 0.0, 0.05), pose(0.5, 0.1, 0.1), pose(0.6, 0.0, 0.05)],
            [pose(0.0, 0.4, 0.05), pose(0.0, 0.5, 0.05), pose(0.1, 0.5, 0.05)]]
    return AttemptPlan(current_eef_pose=pose(0.5, 0.05, 0.1), current_object_poses=current_objects,
                       src_object_poses=src_objects, segment_starts=starts, segment_ends=ends)


def context(plan, k, primary, *, with_plan=True, has_object=True):
    n = plan.num_sources
    segments = [(plan.segment_starts[k][j], np.stack([plan.segment_starts[k][j], plan.segment_ends[k][j]]),
                 np.full((2, 1), float(j))) for j in range(n)]
    return MixContext(subtask_ind=k, primary=primary, primary_eef_start=segments[primary][0],
                      primary_targets=segments[primary][1], primary_gripper=segments[primary][2],
                      src_object_poses=plan.src_object_poses[k], src_segments=segments, num_sources=n,
                      has_reference_object=has_object, plan=plan if (with_plan and k == 0) else None)


def test_interpolation_distance_is_equation_4():
    a, b = pose(0.0, 0.0, 0.0), pose(0.3, 0.4, 0.0, yaw=np.pi / 2)
    rotation = np.linalg.norm(a[:3, :3].T @ b[:3, :3] - np.eye(3))               # Frobenius norm of R1^-1 R2 - I
    assert rotation == pytest.approx(2.0)                                        # a 90 degree turn
    assert interpolation_distance(a, b, 0.5) == pytest.approx(0.5 * 0.5 + 0.5 * 2.0)
    assert interpolation_distance(a, b, 0.0) == pytest.approx(0.5) and interpolation_distance(a, b, 1.0) == pytest.approx(2.0)
    assert interpolation_distance(a, a, 0.5) == 0.0


def test_adapt_is_equation_3_and_leaves_a_segment_without_reference_object_in_place():
    e, src, now = pose(0.2, 0.1, 0.3, yaw=0.2), pose(0.1, 0.0, yaw=0.1), pose(0.5, -0.2, yaw=0.9)
    assert np.allclose(adapt(e, src, now), now @ invert(src) @ e)
    assert np.allclose(invert(now) @ adapt(e, src, now), invert(src) @ e)        # same pose relative to the object
    assert np.allclose(adapt(e, None, None), e)


def test_total_interpolation_sums_the_junctions_of_one_source():
    plan = two_subtask_plan()
    for j in range(3):
        first = adapt(plan.segment_starts[0][j], plan.src_object_poses[0][j], plan.current_object_poses[0])
        end = adapt(plan.segment_ends[0][j], plan.src_object_poses[0][j], plan.current_object_poses[0])
        second = adapt(plan.segment_starts[1][j], plan.src_object_poses[1][j], plan.current_object_poses[1])
        expected = [interpolation_distance(plan.current_eef_pose, first, 0.5), interpolation_distance(end, second, 0.5)]
        assert total_interpolation(plan, j, 0.5) == pytest.approx(expected)


def test_min_interpolation_picks_the_source_with_the_least_total_and_breaks_ties_low():
    plan = two_subtask_plan()
    rule = MinInterpolation(rotation_weight=0.5)
    chosen, about = rule.choose(plan)
    totals = [sum(total_interpolation(plan, j, 0.5)) for j in range(3)]
    assert chosen == int(np.argmin(totals)) == 1
    assert about["interpolation"] == pytest.approx(totals, abs=1e-5) and about["junctions"] == pytest.approx(total_interpolation(plan, 1, 0.5), abs=1e-5)
    same = AttemptPlan(current_eef_pose=pose(), current_object_poses=[pose()], src_object_poses=[[pose(), pose()]],
                       segment_starts=[[pose(0.1), pose(0.1)]], segment_ends=[[pose(0.1), pose(0.1)]])
    assert rule.choose(same)[0] == 0
    with pytest.raises(ValueError, match="rotation_weight must be in"):
        MinInterpolation(rotation_weight=1.5)


def test_mixer_keeps_one_source_for_the_attempt_and_lands_its_segment_where_equation_3_puts_it():
    plan = two_subtask_plan()
    mixer = SourceSelectMixer(MinInterpolation(0.5))
    mixer.begin_attempt()
    for k, primary in ((0, 2), (1, 0)):                                         # the generator's own picks differ per subtask
        ctx = context(plan, k, primary)
        out = mixer.mix(ctx)
        assert out.record["source"] == 1 and out.record["source_a"] == primary and out.record["mixed"] is True
        assert out.record["rule"] == "min_interpolation" and out.record["rotation_weight"] == 0.5
        # the generator transforms with the object pose of ITS source: current @ inv(primary object) @ returned pose
        transform = plan.current_object_poses[k] @ invert(plan.src_object_poses[k][primary])
        wanted_start = adapt(plan.segment_starts[k][1], plan.src_object_poses[k][1], plan.current_object_poses[k])
        wanted_end = adapt(plan.segment_ends[k][1], plan.src_object_poses[k][1], plan.current_object_poses[k])
        assert np.allclose(transform @ out.eef_start, wanted_start)
        assert np.allclose(transform @ out.targets[-1], wanted_end)
        assert np.all(out.gripper == 1.0)                                       # source 1's own commands, not blended
    assert [mixer.calls, mixer.describe()["type"]] == [2, "source_select"]


def test_mixer_returns_the_generators_segment_untouched_when_it_already_selected_the_best_source():
    plan = two_subtask_plan()
    mixer = SourceSelectMixer(MinInterpolation(0.5))
    mixer.begin_attempt()
    ctx = context(plan, 0, 1)
    out = mixer.mix(ctx)
    assert out.record["mixed"] is False and out.eef_start is ctx.primary_eef_start and out.targets is ctx.primary_targets


def test_mixer_chooses_anew_every_attempt_and_replays_a_segment_without_reference_object_in_place():
    plan = two_subtask_plan()
    mixer = SourceSelectMixer(MinInterpolation(0.5))
    mixer.begin_attempt()
    assert mixer.mix(context(plan, 0, 0)).record["source"] == 1
    out = mixer.mix(context(plan, 1, 0, has_object=False))
    assert np.allclose(out.eef_start, plan.segment_starts[1][1]) and np.allclose(out.targets[-1], plan.segment_ends[1][1])
    other = two_subtask_plan()
    other.current_eef_pose = adapt(other.segment_starts[0][2], other.src_object_poses[0][2], other.current_object_poses[0])
    other.segment_starts[1][2] = other.segment_ends[1][2] = pose(0.6, 0.0, 0.05)   # source 2 now needs no interpolation
    other.src_object_poses[1][2] = other.current_object_poses[1]
    mixer.begin_attempt()
    assert mixer.mix(context(other, 0, 0)).record["source"] == 2


def test_mixer_errors_name_what_is_missing():
    plan = two_subtask_plan()
    mixer = SourceSelectMixer(MinInterpolation(0.5))
    mixer.begin_attempt()
    with pytest.raises(RuntimeError, match="needs the attempt plan"):
        mixer.mix(context(plan, 0, 0, with_plan=False))
    with pytest.raises(RuntimeError, match="reached subtask 1 without a choice"):
        mixer.mix(context(plan, 1, 0))


def test_a_runtime_without_the_attempt_plan_refuses_the_method_when_it_is_built():
    cfg = yaml.safe_load((Path(CONFIGS_ROOT) / "experiment" / "method" / "mininter.yaml").read_text())
    method = build_method(cfg, chunk_seed=0)
    check_plan_support(method, provides_plan=True, runtime="the MimicGen runtime")
    check_plan_support(Method(name="none", mixer=None), provides_plan=False, runtime="the CP-Gen runtime")
    with pytest.raises(ValueError, match="method 'mininter': .* which the CP-Gen runtime does not provide"):
        check_plan_support(method, provides_plan=False, runtime="the CP-Gen runtime")
    assert MimicGenRuntime.provides_plan is True


def test_the_attempt_record_lists_the_sources_the_mixer_replayed():
    plan = two_subtask_plan()
    mixer = SourceSelectMixer(MinInterpolation(0.5))
    mixer.begin_attempt()
    assert [mixer.mix(context(plan, k, 2 * k)).source for k in range(2)] == [1, 1]   # the generator picked 0, then 2
    runtime = MimicGenRuntime(Method(name="mininter", mixer=mixer), 0, None)
    runtime.begin_attempt(SimpleNamespace())
    assert runtime.replayed_sources([0, 2]) == [0, 2] and "selected_src_demo_inds" not in runtime.rec.extra
    runtime._replaced = {0: 1, 1: 1}
    assert runtime.replayed_sources([0, 2]) == [1, 1] and runtime.rec.extra["selected_src_demo_inds"] == [0, 2]


def test_the_mininter_method_file_builds_the_mixer_with_the_papers_weight():
    cfg = yaml.safe_load((Path(CONFIGS_ROOT) / "experiment" / "method" / "mininter.yaml").read_text())
    method = build_method(cfg, chunk_seed=3)
    assert method.name == "mininter" and method.labels == "executed" and not method.is_identity
    assert isinstance(method.mixer, SourceSelectMixer) and method.mixer.wants_plan
    assert method.mixer.describe() == {"type": "source_select", "rule": "min_interpolation", "rotation_weight": 0.5}
    assert sorted(RULES) == ["min_interpolation", "ranked_subset"]
    with pytest.raises(ValueError, match="mixing.rule 'nearest' unknown"):
        build_method({"name": "x", "mixing": {"enabled": True, "type": "source_select", "rule": "nearest"}}, chunk_seed=0)
    with pytest.raises(ValueError, match="needs mixing.rotation_weight"):
        build_method({"name": "x", "mixing": {"enabled": True, "type": "source_select", "rule": "min_interpolation"}}, chunk_seed=0)


def test_mimicgen_attempt_plan_reads_every_subtask_of_every_source_at_this_attempts_boundaries():
    def info(shift):
        steps = 10
        eef = np.stack([pose(shift + 0.01 * t) for t in range(steps)])
        return SimpleNamespace(eef_pose=eef, target_pose=np.stack([pose(shift + 0.01 * t, z=0.5) for t in range(steps)]),
                               object_poses={"nut": np.stack([pose(shift, y=0.1 * t) for t in range(steps)])})

    generator = SimpleNamespace(src_dataset_infos=[info(0.0), info(1.0)],
                                task_spec=[{"object_ref": "nut"}, {"object_ref": None}])
    all_inds = np.array([[[0, 4], [4, 10]], [[0, 6], [6, 10]]])                  # (sources, subtasks, 2)
    cur = SimpleNamespace(eef_pose=pose(0.2, 0.2, 0.2), object_poses={"nut": pose(0.7, 0.7)})
    plan = MimicGenRuntime.attempt_plan(generator, {"all_subtask_inds": all_inds, "cur_datagen_info": cur})
    assert plan.num_subtasks == 2 and plan.num_sources == 2
    assert np.allclose(plan.current_eef_pose, pose(0.2, 0.2, 0.2))
    assert np.allclose(plan.current_object_poses[0], pose(0.7, 0.7)) and plan.current_object_poses[1] is None
    assert plan.src_object_poses[1] == [None, None]
    assert np.allclose(plan.src_object_poses[0][1], pose(1.0, y=0.0))            # object pose at the segment start
    assert np.allclose(plan.segment_starts[0][0], pose(0.0)) and np.allclose(plan.segment_starts[0][1], pose(1.0))   # eef pose
    # a later subtask replays only target poses (official generate()): it starts at the first TARGET pose of the segment
    assert np.allclose(plan.segment_starts[1][0], pose(0.04, z=0.5)) and np.allclose(plan.segment_starts[1][1], pose(1.06, z=0.5))
    leading = MimicGenRuntime.attempt_plan(generator, {"all_subtask_inds": all_inds, "cur_datagen_info": cur,
                                                       "transform_first_robot_pose": True})
    assert np.allclose(leading.segment_starts[1][0], pose(0.04)) and np.allclose(leading.segment_starts[1][1], pose(1.06))
    assert np.allclose(plan.segment_ends[0][0], pose(0.03, z=0.5))               # last TARGET pose of the segment
    assert np.allclose(plan.segment_ends[0][1], pose(1.05, z=0.5)) and np.allclose(plan.segment_ends[1][1], pose(1.09, z=0.5))


def test_a_replaced_subtasks_record_describes_the_source_it_was_replayed_from():
    """The runtime's two hooks on one subtask: the generator picked source 0, MinInter replays source 1, and the subtask
    record's source fields are source 1's (the generator's pick is kept as ``selected_src_demo_ind``)."""
    def info(shift, steps=10):
        return SimpleNamespace(eef_pose=np.stack([pose(shift + 0.01 * t) for t in range(steps)]),
                               target_pose=np.stack([pose(shift + 0.01 * t, z=0.5) for t in range(steps)]),
                               gripper_action=np.zeros((steps, 1)),
                               object_poses={"nut": np.stack([pose(shift, y=0.1 * t) for t in range(steps)])})

    infos = [info(3.0), info(0.0)]                                               # source 1 starts at the current end effector
    all_inds = np.array([[[0, 4]], [[2, 6]]])
    generator = SimpleNamespace(src_dataset_infos=infos, task_spec=[{"object_ref": "nut", "num_interpolation_steps": 5,
                                                                     "num_fixed_steps": 0, "action_noise": 0.05}])
    cur = SimpleNamespace(eef_pose=pose(0.02), object_poses={"nut": pose(0.0, y=0.2)})
    local = {"self": generator, "subtask_ind": 0, "subtask_object_name": "nut", "all_subtask_inds": all_inds,
             "cur_datagen_info": cur, "cur_object_pose": cur.object_poses["nut"], "selected_src_demo_ind": 0,
             "selected_src_subtask_inds": all_inds[0, 0], "src_subtask_object_pose": infos[0].object_poses["nut"][0],
             "src_subtask_eef_poses": infos[0].eef_pose[0:4], "src_subtask_target_poses": infos[0].target_pose[0:4],
             "src_subtask_gripper_actions": infos[0].gripper_action[0:4]}
    runtime = MimicGenRuntime(Method(name="mininter", mixer=SourceSelectMixer(MinInterpolation(0.5))), 0, None)
    runtime.begin_attempt(SimpleNamespace())
    _eef, targets, _grippers = runtime.mix_segment(generator, local)
    assert len(targets) == 4 and runtime._replaced == {0: 1}                    # source 1's segment [2, 6)
    local.update(init_sequence=[SimpleNamespace(pose=pose(0.02))], transformed_eef_poses=[pose(0.02)])
    runtime.record_subtask(local)
    record = runtime.rec.subtasks[-1]
    assert [record["src_demo_ind"], record["src_subtask_start"], record["src_subtask_end"]] == [1, 2, 6]
    assert record["selected_src_demo_ind"] == 0 and record["mix"]["source"] == 1 and record["mix"]["source_a"] == 0
    recorded = np.asarray(record["src_obj_pose"], dtype=float).reshape(-1)
    assert np.allclose(recorded, np.asarray(_jsonable(infos[1].object_poses["nut"][2]), dtype=float).reshape(-1))   # at ITS segment start
    # the generator's own pick stands: nothing is replaced and no pick is recorded beside it
    runtime.begin_attempt(SimpleNamespace())
    local.update(selected_src_demo_ind=1, selected_src_subtask_inds=all_inds[1, 0],
                 src_subtask_object_pose=infos[1].object_poses["nut"][2], src_subtask_eef_poses=infos[1].eef_pose[2:6],
                 src_subtask_target_poses=infos[1].target_pose[2:6], src_subtask_gripper_actions=infos[1].gripper_action[2:6])
    runtime.mix_segment(generator, local)
    runtime.record_subtask(local)
    record = runtime.rec.subtasks[-1]
    assert record["src_demo_ind"] == 1 and "selected_src_demo_ind" not in record
