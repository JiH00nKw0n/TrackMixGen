"""Callbacks grafted into MimicGen's ``DataGenerator.generate`` and ``WaypointTrajectory.execute``.

This module only maps MimicGen's local variables onto the shared pieces: the attempt recorder
(``tmg.core.records``), the segment mixer (``tmg.generation.method``) and the execution bookkeeping
(``tmg.generation.execution``, which owns the record segments and the labels).

Anchors (by the name the official statement assigns):

generate():
  after  ``new_initial_state = env.get_state()``                 -> _tmg.begin_attempt(env)
  after  ``need_source_demo_selection = ...``                     -> _tmg.begin_subtask(subtask_ind)
  wrap   ``selected_src_demo_ind = self.select_source_demo(...)``  -> _tmg.select_reference(subtask_ind, ...)
  after  ``src_subtask_object_pose = ...``                       -> segment mixer (identity returns inputs)
  after  ``transformed_seq = WaypointSequence.from_poses(...)``   -> _tmg.record_subtask(locals())
  before the final ``return results``                            -> _tmg.end_attempt(results)
execute():
  first statement of ``for seq in self.waypoint_sequences``      -> _tmg.begin_segment(seq, self)
  after  ``action_pose = env_interface.target_pose_to_action(...)`` -> _tmg.pre_noise(action_pose)
  after  ``datagen_info = env_interface.get_datagen_info(...)``   -> _tmg.record_step(waypoint, datagen_info, play_action)
  after  ``cur_success_metrics = env.is_success()``               -> _tmg.record_success(cur_success_metrics, env_interface)

With ``method.segment_seeds`` the global numpy random stream (MimicGen's source selection, subtask boundaries, scene
resets and action noise all draw from it) is reseeded per attempt and per subtask (``segment_seed``): after every attempt
for the next one's scene, and at the start of every subtask before its source is selected. Two methods that differ only in
a later subtask then share the scenes, the earlier subtasks and the random numbers of every subtask bit for bit (the first
attempt of a chunk keeps the chunk seed MimicGen sets). Off by default; the identity method never reseeds.

With ``method.reuse_reference: {to: from}`` subtask ``to`` replays the source selected for the earlier subtask ``from``
(the reference the mixer aligns to and blends around) instead of its own pick. The official selection still runs and
draws its random numbers, so the random stream is the same as without the option; only its result is replaced. The
record keeps the drawn pick as ``reference_drawn``.

With the identity method every callback only records: no random draw, no changed value, no changed file. A mixer
changes only the source segment the official code transforms; the official source selection and noise draws are kept.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from tmg.core.records import AttemptRecorder
from tmg.generation.execution import TrajectoryExecution, WaypointView
from tmg.generation.generators._shared import record_error_guard
from tmg.generation.graft import Graft, Installed, install_grafts
from tmg.generation.method.interfaces import AttemptPlan, Method, MixContext, SubtaskScene, check_plan_support
from tmg.generation.simulators.robosuite import SCENE_META_ATTR

EEF = "robot0"                      # MimicGen's robosuite tasks have one arm
_INSTALLED: Installed | None = None  # the grafts of this process (apply installs once; restore undoes it)


SEGMENT_SEED_WORD = 515151           # separates the per-segment seeds from every other stream derived from a chunk seed


def segment_seed(chunk_seed: int, attempt: int, segment: int) -> int:
    """The numpy seed of segment ``segment`` of attempt ``attempt`` (segment 0: the scene reset, k + 1: subtask k)."""
    return int(np.random.SeedSequence([int(chunk_seed), SEGMENT_SEED_WORD, int(attempt), int(segment)]).generate_state(1)[0])


class MimicGenRuntime:
    """The ``_tmg`` object the grafted MimicGen functions call (see the module docstring for the anchors)."""
    provides_plan = True                               # fills MixContext.plan on the first subtask (attempt_plan)

    def __init__(self, method: Method, chunk_seed: int, records_dir: Path | None):
        """Args:
            method: configured method.
            chunk_seed: seed of the chunk (kept for the entrypoint's call signature).
            records_dir: records folder, or None to record nothing.
        """
        check_plan_support(method, provides_plan=self.provides_plan, runtime="the MimicGen runtime")
        self.method = method
        self.chunk_seed = int(chunk_seed)
        self._seeds: dict = {}
        self._selected: dict[int, int] = {}            # subtask -> source selected (after reuse_reference)
        self._drawn: dict[int, int] = {}               # subtask -> the official selection's own pick
        self.rec = AttemptRecorder()
        self.rec.configure(records_dir)
        self.records_dir = records_dir
        self.exec = TrajectoryExecution(method, self.rec)
        self._last_mix = None
        self._traj = None
        self._replaced: dict[int, int] = {}
        self._replaced_from: dict[int, dict] = {}

    # generate() -----------------------------------------------------------------------------------
    def begin_attempt(self, env):
        """Grafted after ``env.reset()``: start the attempt record and read the scene metadata."""
        self.rec.begin_attempt()
        self.rec.set_scene_meta(getattr(getattr(env, "env", None), SCENE_META_ATTR, None))
        self.exec.begin_attempt()
        if self.method.mixer is not None:
            self.method.mixer.begin_attempt()              # a new attempt draws new randmix weights
        self._last_mix = None
        self._traj = None
        self._carried = None
        self._selected, self._drawn = {}, {}
        self._replaced: dict[int, int] = {}                # subtask -> source a mixer replayed instead of the generator's pick
        self._replaced_from: dict[int, dict] = {}          # subtask -> that source's record fields, when it differs from the pick

    def select_reference(self, subtask_ind: int, selected):
        """Wraps the official ``select_source_demo`` result: with ``method.reuse_reference`` the source selected for an
        earlier subtask replaces it (module docstring); the official pick is kept for the record."""
        k = int(subtask_ind)
        self._drawn[k] = int(selected)
        reuse = self.method.reuse_reference or {}
        if k in reuse:
            if reuse[k] not in self._selected:
                raise ValueError(f"method.reuse_reference: subtask {k} uses the source of subtask {reuse[k]}, which selected none")
            selected = self._selected[reuse[k]]
        self._selected[k] = int(selected)
        return selected

    def begin_subtask(self, subtask_ind: int) -> None:
        """Grafted before a subtask's source is selected: with ``method.segment_seeds`` reseed the numpy stream for
        subtask ``subtask_ind`` of this attempt (module docstring)."""
        if self.method.segment_seeds:
            seed = segment_seed(self.chunk_seed, self.rec.attempt, int(subtask_ind) + 1)
            np.random.seed(seed)
            self._seeds[f"subtask_{int(subtask_ind)}"] = seed

    def subtask_scene(self, local_vars: dict, infos, all_inds, subtask_ind: int, object_name, object_poses: list) -> SubtaskScene:
        """What SkillMix scores of the current scene: the reference object's pose the segment is moved to and in every
        source and, from the second subtask on, the end-effector pose and the pose of the previous subtask's reference
        object (the in-hand pose) now and in every source at the start of its segment. The same quantities as the
        attempt record's ``cur_obj_pose``, ``eef_pose`` and ``objects`` (``tmg fit_coefficients`` reads those)."""
        current = local_vars.get("cur_object_pose")
        scene = SubtaskScene(subtask=subtask_ind, reference_object=object_name,
                             current_object_pose=None if current is None else np.array(current),
                             source_object_poses=object_poses)
        carried = self._carried
        if carried is not None:
            cur = local_vars["cur_datagen_info"]
            starts = [int(all_inds[i, subtask_ind][0]) for i in range(len(infos))]
            scene.carried_object = carried
            scene.eef_pose, scene.carried_pose = np.array(cur.eef_pose), np.array(cur.object_poses[carried])
            scene.source_eef_poses = [np.array(info.eef_pose[t]) for info, t in zip(infos, starts)]
            scene.source_carried_poses = [np.array(info.object_poses[carried][t]) for info, t in zip(infos, starts)]
        return scene

    @staticmethod
    def attempt_plan(generator, local_vars: dict) -> AttemptPlan:
        """The whole attempt as ``generate`` will build it from each source, for a mixer that decides once per attempt
        (``wants_plan``): per subtask the reference object's pose now and in every source, and the first and last pose of
        every source's segment, cut at this attempt's (randomized) subtask boundaries ``all_subtask_inds``. The segment
        ``generate`` replays is the source's target poses, preceded by its end-effector pose at the segment start only on
        the first subtask (or on every subtask with ``transform_first_robot_pose``); so a later segment starts at its
        first target pose, and the interpolation into it runs from the previous segment's last target pose."""
        all_inds = np.asarray(local_vars["all_subtask_inds"])
        infos = generator.src_dataset_infos
        cur = local_vars["cur_datagen_info"]
        leading_eef_pose = bool(local_vars.get("transform_first_robot_pose", False))
        current_objects, src_objects, starts, ends = [], [], [], []
        for k, spec in enumerate(generator.task_spec):
            name = spec["object_ref"]
            bounds = [(int(all_inds[i, k][0]), int(all_inds[i, k][1])) for i in range(len(infos))]
            current_objects.append(None if name is None else np.array(cur.object_poses[name]))
            src_objects.append([None if name is None else np.array(info.object_poses[name][a]) for info, (a, _b) in zip(infos, bounds)])
            first = "eef_pose" if (k == 0 or leading_eef_pose) else "target_pose"
            starts.append([np.array(getattr(info, first)[a]) for info, (a, _b) in zip(infos, bounds)])
            ends.append([np.array(info.target_pose[b - 1]) for info, (_a, b) in zip(infos, bounds)])
        return AttemptPlan(current_eef_pose=np.array(cur.eef_pose), current_object_poses=current_objects,
                           src_object_poses=src_objects, segment_starts=starts, segment_ends=ends)

    def mix_segment(self, generator, local_vars: dict):
        """Grafted after the source segment is extracted: return the (possibly mixed) first eef pose array,
        target poses and gripper commands of the selected source. Identity when no mixer is configured.
        """
        eef = local_vars["src_subtask_eef_poses"]
        targets = local_vars["src_subtask_target_poses"]
        grippers = local_vars["src_subtask_gripper_actions"]
        self._last_mix = None
        if self.method.mixer is None:
            return eef, targets, grippers
        subtask_ind = int(local_vars["subtask_ind"])
        object_name = local_vars["subtask_object_name"]
        all_inds = np.asarray(local_vars["all_subtask_inds"])
        infos = generator.src_dataset_infos
        segments, object_poses = [], []
        for i, info in enumerate(infos):
            start, end = (int(v) for v in all_inds[i, subtask_ind])
            segments.append((np.array(info.eef_pose[start]), np.array(info.target_pose[start:end]),
                             np.array(info.gripper_action[start:end])))
            object_poses.append(None if object_name is None else np.array(info.object_poses[object_name][start]))
        scene = self.subtask_scene(local_vars, infos, all_inds, subtask_ind, object_name, object_poses)
        self._carried = object_name
        context = MixContext(
            subtask_ind=subtask_ind, primary=int(local_vars["selected_src_demo_ind"]),
            primary_eef_start=np.array(eef[0]), primary_targets=np.array(targets), primary_gripper=np.array(grippers),
            src_object_poses=object_poses, src_segments=segments, num_sources=len(infos),
            has_reference_object=object_name is not None, scene=scene)
        if subtask_ind == 0 and getattr(self.method.mixer, "wants_plan", False):
            context.plan = self.attempt_plan(generator, local_vars)
        mixed = self.method.mixer.mix(context)
        self._last_mix = mixed.record
        if mixed.source is not None:
            self._replaced[subtask_ind] = int(mixed.source)
            if int(mixed.source) != context.primary:
                start, end = (int(v) for v in all_inds[int(mixed.source), subtask_ind])
                self._replaced_from[subtask_ind] = {"src_demo_ind": int(mixed.source), "src_subtask_start": start,
                                                    "src_subtask_end": end, "src_obj_pose": object_poses[int(mixed.source)]}
        if not mixed.record.get("mixed"):
            return eef, targets, grippers
        new_eef = np.concatenate([np.asarray(mixed.eef_start)[None], np.asarray(eef)[1:]], axis=0)
        return new_eef, np.asarray(mixed.targets), np.asarray(mixed.gripper)

    def record_subtask(self, local_vars: dict):
        """Grafted after the transformed segment is built: record the subtask's source, poses, junction and
        stitch settings (plus the mix record), and the initial object poses on subtask 0. ``src_demo_ind``,
        ``src_subtask_start``, ``src_subtask_end`` and ``src_obj_pose`` describe the source the subtask was replayed from:
        the generator's pick, or the source a mixer replaced it by (then ``selected_src_demo_ind`` holds the pick).
        """
        subtask_ind = int(local_vars["subtask_ind"])
        info = local_vars["cur_datagen_info"]
        if subtask_ind == 0:
            self.rec.set_objects_init(info.object_poses)
        spec = local_vars["self"].task_spec[subtask_ind]
        meta = dict(
            subtask_ind=subtask_ind,
            object_name=local_vars["subtask_object_name"],
            src_demo_ind=int(local_vars["selected_src_demo_ind"]),
            src_subtask_start=int(local_vars["selected_src_subtask_inds"][0]),
            src_subtask_end=int(local_vars["selected_src_subtask_inds"][1]),
            cur_obj_pose=local_vars["cur_object_pose"],
            src_obj_pose=local_vars["src_subtask_object_pose"],
            junction_start_pose=np.array(local_vars["init_sequence"][0].pose),
            junction_target_pose=np.array(local_vars["transformed_eef_poses"][0]),
            num_interpolation_steps=int(spec["num_interpolation_steps"]),
            num_fixed_steps=int(spec["num_fixed_steps"]),
            action_noise=float(spec["action_noise"]),
            objects=info.object_poses,
            eef_pose=np.array(info.eef_pose),
        )
        replaced = self._replaced_from.get(subtask_ind)
        if replaced is not None:
            # a mixer replayed another whole source (MinInter): the subtask's source fields describe that source, and the
            # generator's own pick is kept beside them
            meta.update(replaced, selected_src_demo_ind=meta["src_demo_ind"])
        if self._last_mix is not None:
            meta["mix"] = self._last_mix
        if self.method.reuse_reference:
            meta["reference_drawn"] = self._drawn.get(subtask_ind)
        self.rec.add_subtask(**meta)

    def end_attempt(self, results: dict):
        """Grafted before ``generate`` returns: swap in pre-noise labels when configured, then flush the attempt
        record. A record-writing failure leaves ``RECORD_ERROR.json`` and re-raises so the chunk fails visibly.
        """
        labels = self.exec.label_actions(results["actions"])
        if labels is not results["actions"]:
            results["actions_executed"] = np.array(results["actions"])
            results["actions"] = labels
        self.rec.add_extra(labels=self.method.labels)
        if self.method.segment_seeds:
            self.rec.add_extra(segment_seeds=dict(self._seeds))
        with record_error_guard(self.records_dir, self.rec):
            self.rec.flush(success=bool(results["success"]), src_demo_inds=self.replayed_sources(results["src_demo_inds"]))
        if self.method.segment_seeds:            # the next attempt's scene reset draws from its own seed
            seed = segment_seed(self.chunk_seed, self.rec.attempt + 1, 0)
            np.random.seed(seed)
            self._seeds = {"scene": seed}

    def replayed_sources(self, selected) -> list[int]:
        """The source every subtask was replayed from: the generator's picks ``selected``, with those a mixer replaced
        by another whole source (``MixedSegment.source``). When they differ the generator's picks are kept in the attempt
        record as ``selected_src_demo_inds``."""
        selected = [int(i) for i in selected]
        replayed = [self._replaced.get(k, j) for k, j in enumerate(selected)]
        if replayed != selected:
            self.rec.add_extra(selected_src_demo_inds=selected)
        return replayed

    # execute() ------------------------------------------------------------------------------------
    @staticmethod
    def _views(seq):
        """A MimicGen ``WaypointSequence`` as a list of ``WaypointView`` (single end effector ``robot0``)."""
        return [WaypointView(poses={EEF: np.asarray(w.pose)}, grippers={EEF: np.asarray(w.gripper_action)}, noise=w.noise)
                for w in seq.sequence]

    def begin_segment(self, seq, traj):
        """Grafted at the start of each waypoint sequence: on the first sequence of a trajectory, hand the whole
        trajectory to the execution bookkeeping; then select the sequence's record segment.
        """
        if self._traj is not traj:
            self._traj = traj
            self.exec.begin_trajectory([self._views(s) for s in traj.waypoint_sequences])
        self.exec.enter_sequence(next(i for i, s in enumerate(traj.waypoint_sequences) if s is seq))

    def pre_noise(self, action_pose):
        """Grafted after the arm action is computed, before the official noise: keep the pre-noise copy."""
        self.exec.keep_pre_noise(action_pose)

    def record_step(self, waypoint, datagen_info, play_action):
        """Grafted after ``get_datagen_info``: hand the step's target, measured pose, executed action and gripper
        command to the execution bookkeeping.
        """
        self.exec.before_step(target_poses={EEF: np.asarray(waypoint.pose)},
                              measured_poses={EEF: np.asarray(datagen_info.eef_pose)},
                              executed_action=play_action, grippers={EEF: np.asarray(waypoint.gripper_action)},
                              noise_of_waypoint=waypoint.noise)

    def record_success(self, metrics, env_interface):
        """Grafted after ``env.is_success()``: complete the step record with the task predicate and the
        termination signals of the new state.
        """
        self.exec.after_step(task_success=bool(metrics["task"]), term_signals=env_interface.get_subtask_term_signals())


def build_grafts(generate, execute, graft_hashes: dict) -> tuple[Graft, Graft]:
    """The edits of ``DataGenerator.generate`` and ``WaypointTrajectory.execute`` (module docstring), on any pair of
    functions with those anchors; ``graft_hashes`` holds the pinned hashes under ``generate`` and ``execute``."""
    gen = Graft(generate, expected_hash=graft_hashes.get("generate"), label="DataGenerator.generate")
    gen.insert_after_assign("new_initial_state", "_tmg.begin_attempt(env)")
    gen.insert_after_assign("need_source_demo_selection", "_tmg.begin_subtask(subtask_ind)")
    gen.wrap_assign_value("selected_src_demo_ind", "_tmg.select_reference", ("subtask_ind",), occurrence=1)
    gen.insert_after_assign(
        "src_subtask_object_pose",
        "src_subtask_eef_poses, src_subtask_target_poses, src_subtask_gripper_actions = _tmg.mix_segment(self, locals())")
    gen.insert_after_assign("transformed_seq", "_tmg.record_subtask(locals())")
    gen.insert_before_final_return("_tmg.end_attempt(results)")
    exe = Graft(execute, expected_hash=graft_hashes.get("execute"), label="WaypointTrajectory.execute")
    exe.insert_at_for_start("seq", "_tmg.begin_segment(seq, self)")
    exe.insert_after_assign("action_pose", "_tmg.pre_noise(action_pose)", occurrence=0)
    exe.insert_after_assign("datagen_info", "_tmg.record_step(waypoint, datagen_info, play_action)")
    exe.insert_after_assign("cur_success_metrics", "_tmg.record_success(cur_success_metrics, env_interface)")
    return gen, exe


def apply(method: Method, *, chunk_seed: int, records_dir: Path | None, graft_hashes: dict) -> dict:
    """Install the grafted functions; returns a description for the chunk log."""
    global _INSTALLED
    from mimicgen.datagen.data_generator import DataGenerator
    from mimicgen.datagen.waypoint import WaypointTrajectory

    if _INSTALLED is not None:
        raise RuntimeError("MimicGen runtime already applied in this process")
    runtime = MimicGenRuntime(method, chunk_seed, records_dir)
    gen, exe = build_grafts(DataGenerator.generate, WaypointTrajectory.execute, graft_hashes)
    _INSTALLED = install_grafts([(DataGenerator, "generate", gen), (WaypointTrajectory, "execute", exe)], {"_tmg": runtime})
    return {**_INSTALLED.info, "method": method.name, "labels": method.labels,
            "records_dir": None if records_dir is None else str(records_dir)}


def restore() -> None:
    """Put the original MimicGen functions back (tests and interactive use)."""
    global _INSTALLED
    if _INSTALLED is None:
        return
    _INSTALLED.restore()
    _INSTALLED = None
