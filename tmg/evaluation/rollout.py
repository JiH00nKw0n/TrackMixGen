"""``tmg eval``: play the fixed scenes of a (task, scene) with a served checkpoint.

The environment is robomimic's ``EnvRobosuite`` wrapper around the registered scene class, with the cameras
and image size of the observation config (``image``: the task's cameras; ``low_dim``: none, so nothing is rendered),
so observations are produced exactly as MimicGen produced the training images (same renderer, same vertical flip). Each episode:

1. ``env.reset_to({"states", "model"})`` restores one stored scene and ``sync_controllers`` re-anchors the arm
   controllers to it (robomimic leaves them at the goal of the fresh reset that precedes the restore);
2. the policy server is told ``reset`` with the episode's policy seed (``SeedSequence([eval seed, training
   seed, reset index])``), then asked for an action every control step from the observation dict
   (``observation.images.<cam>`` (3, H, W) uint8, ``observation.state`` = the robot state keys and, low-dim,
   ``observation.environment_state`` = the object state keys, all from the observation config);
3. the episode ends at task success or at the task horizon.

``episodes.jsonl`` gets one line per episode (``reset_index``, ``split``, ``success``, ``steps``,
``policy_seed``, ``checkpoint``, ``error``, and for a task with stage signals ``term_first``: the first step at which each
signal turned on, ``tmg.evaluation.stages``); a rerun plays only the missing reset indices. ``shard=[k, n]`` plays
only the scenes with reset index modulo n equal to k, so n processes (each with its own policy server) can
share one checkpoint's evaluation; they append to the same file, and a final run without ``shard`` writes the
summary. ``eval_summary.json`` holds the success rate per split with a Wilson 95% interval and, under ``stages``, the
share of episodes that reached each stage signal. The output folder is
``<run folder>/eval/<split>_h<horizon>/<checkpoint name>`` unless ``output`` is given, so evaluations of different
checkpoints or step limits never share a file. With ``append_validation`` the summary of the ``val`` split is also
appended as one row to the training run's ``validation.jsonl`` (what ``tmg select_checkpoint`` reads).

The loop itself (server checks, per-episode seeds, episode rows) is ``tmg.evaluation.session``; this module adds the
robosuite environment and episode. Isaac Lab generators (SoftMimicGen, DexMimicGen) take the same command and write
the same files; their episodes are played by ``tmg.evaluation.isaaclab_rollout`` (Isaac Sim in the generator's
image, scenes fixed by seeds).
"""
from __future__ import annotations

import traceback
from pathlib import Path

import numpy as np

from tmg.config import dump_yaml, load_plain, resolved
from tmg.core.io_json import append_jsonl, read_jsonl, write_json
from tmg.core.layout import (
    EPISODES,
    RESOLVED_CONFIG,
    SUMMARY,
    VALIDATION_JSONL,
    eval_output,
    run_dir_of_checkpoint,
)
from tmg.core.provenance import write_provenance
from tmg.core.rollouts import missing_rollouts, state_row, task_state_keys, write_rollout
from tmg.evaluation.client import PolicyClient
from tmg.evaluation.envs import ROBOSUITE_EVAL_KWARGS, is_isaaclab
from tmg.evaluation.resets import read_resets, resets_path
from tmg.evaluation.session import (  # noqa: F401  re-exported: tests and scripts import them from here
    Scene,
    check_server,
    episode_seed,
    play_scenes,
    policy_input,
    select_scenes,
    summarize,
    wilson,
)
from tmg.evaluation.stages import StageRecord, stage_record_of
from tmg.generation.simulators.robosuite import load_scene_chain, register_env_class

__all__ = ["EPISODES", "SUMMARY", "eval_output", "wilson", "summarize", "episode_seed", "check_server", "select_scenes",
           "policy_input", "make_env", "scene_env", "sync_controllers", "run_episode", "append_validation_row", "evaluate"]

POLICY_SEED_RULE = "SeedSequence([evaluation.seed, training_seed, reset_index])"


def make_env(env_name: str, observation: dict, robot: str, env_meta: dict | None = None):
    """The evaluation environment. With ``env_meta`` (the dataset's ``env_args``; CP-Gen) the generation
    environment is rebuilt from it (``tmg.evaluation.envs``). Otherwise: robomimic ``EnvRobosuite`` built exactly as MimicGen builds it for data collection
    (``create_for_data_processing``): it registers the cameras as rgb observations in robomimic's modality table,
    so ``get_observation`` returns the same vertically flipped uint8 (H, W, 3) images the generation wrote. With no
    cameras (low-dim) robomimic creates the environment without an offscreen renderer."""
    if env_meta is not None:
        from tmg.evaluation.envs import make_env_from_meta

        return make_env_from_meta(env_meta, env_name, observation)
    from robomimic.envs.env_robosuite import EnvRobosuite
    from robosuite.controllers import load_controller_config

    cameras = list(observation.get("cameras") or [])
    h, w = (int(v) for v in observation["image_size"]) if cameras else (84, 84)
    return EnvRobosuite.create_for_data_processing(
        env_name, camera_names=cameras, camera_height=h, camera_width=w,
        robots=robot, controller_configs=load_controller_config(default_controller="OSC_POSE"), **ROBOSUITE_EVAL_KWARGS)


def sync_controllers(env) -> None:
    """Re-anchor the robosuite arm controllers to the restored state.

    robomimic's ``reset_to`` first does a fresh ``reset()`` (which draws new initial-joint noise and sets the
    controller goal to that pose) and then overwrites the simulator state with the stored one without touching
    the controllers. The OSC controller therefore keeps a goal pose that belongs to the discarded reset, and the
    first commanded deltas are applied relative to the wrong end-effector pose. Generation never hits this (it
    plays from a fresh ``reset()``), so without this call every evaluation episode starts with a jump that the
    training data does not contain. The fix mirrors what ``Robot.reset`` does after setting the joints: initial
    joints, controller state and goal from the restored simulator state."""
    robosuite_env = getattr(env, "env", env)
    for robot in getattr(robosuite_env, "robots", []):
        controller = getattr(robot, "controller", None)
        if controller is None or not hasattr(controller, "reset_goal"):
            continue                 # robosuite 1.5 composite controllers (CP-Gen, absolute actions): no stale delta goal
        controller.update_initial_joints(robot.sim.data.qpos[robot._ref_joint_pos_indexes])
        controller.update(force=True)
        controller.reset_goal()


def run_episode(env, policy: PolicyClient, reset: Scene, task: dict, observation: dict, *, horizon: int, seed: int,
                state_log: list | None = None, state_keys: list[str] | None = None, stages: StageRecord | None = None,
                sim_log: list | None = None, action_log: list | None = None) -> dict:
    """Play one stored scene; returns ``{"success", "steps", "error"}``. With ``state_log`` (a list), the observation keys
    ``state_keys`` of every observation the policy acts on are appended to it, one row per step (``rollouts.record``);
    with ``sim_log`` and ``action_log`` also the simulator state at that observation (MuJoCo ``get_state``, flattened:
    time, qpos, qvel; read only) and the action the policy returned for it (``rollouts.sim_states``).
    With ``stages`` (the task's stage record, ``tmg.evaluation.stages``) the result also has ``term_first``: per stage
    signal the index of the first step after which it was on (-1 when never), as in the generation records."""
    try:
        obs = env.reset_to({"states": reset["states"], "model": reset["model"]})
        sync_controllers(env)
        obs = env.get_observation()
        policy.reset(seed, task.get("instruction"))
        if stages is not None:
            stages.begin()
        success, steps = False, 0
        for steps in range(1, horizon + 1):
            if state_log is not None:
                state_log.append(state_row(obs, state_keys))
            if sim_log is not None:
                sim_log.append(np.asarray(env.env.sim.get_state().flatten(), dtype=np.float64))
            action = policy.act(policy_input(obs, observation))
            if action_log is not None:
                action_log.append(np.asarray(action, dtype=np.float32).reshape(-1))
            obs, _, _, _ = env.step(action)
            if stages is not None:
                stages.step()
            if env.is_success()["task"]:
                success = True
                break
        result = {"success": bool(success), "steps": int(steps), "error": None}
        if stages is not None:
            result["term_first"] = stages.first_on()
        return result
    except Exception:  # noqa: BLE001  simulator or transport failures count as failures and are recorded
        return {"success": False, "steps": 0, "error": traceback.format_exc()}


def _load_done(log: Path, checkpoint: str) -> dict[int, dict]:
    """The episodes of ``checkpoint`` already in ``episodes.jsonl`` by reset index (a rerun plays only the others).

    Raises:
        RuntimeError: the file holds episodes of another checkpoint (two evaluations must never share a folder).
    """
    done = {}
    for row in read_jsonl(log):
        if row.get("checkpoint") != checkpoint:
            raise RuntimeError(f"{log} holds episodes of another checkpoint ({row.get('checkpoint')}); "
                               f"use another output folder for {checkpoint}")
        if row.get("error"):      # an infrastructure failure (lost server, crashed simulator), not a policy outcome: play it again
            continue
        done[row["reset_index"]] = row
    return done


def training_dataset(checkpoint: Path) -> str:
    """The dataset file the checkpoint's run trained on (``dataset.path`` of the run folder's ``resolved_config.yaml``),
    or "" when the checkpoint is not under a ``tmg train`` run folder. Stored with every recorded rollout so that a
    curator can refuse rollouts of a policy trained on other data (``tmg.core.rollouts.check_rollouts``)."""
    config = run_dir_of_checkpoint(checkpoint) / RESOLVED_CONFIG
    if not config.exists():
        return ""
    return str((load_plain(config).get("dataset") or {}).get("path") or "")


def check_rollout_files(output: Path, done: dict[int, dict]) -> None:
    """With ``rollouts.record``: every finished episode of the log must have its rollout file.

    Raises:
        RuntimeError: the folder was evaluated before without ``rollouts.record`` (finished scenes are not played
            again, so their rollouts would be missing and a curator would read a biased subset).
    """
    missing = missing_rollouts(output, done)
    if missing:
        raise RuntimeError(f"{output}: {len(missing)} of {len(done)} finished episodes have no recorded rollout (scenes "
                           f"{missing[:10]}{' ...' if len(missing) > 10 else ''}); the folder was evaluated without "
                           f"rollouts.record. Evaluate into another output folder with rollouts.record=true")


def scene_env(plain: dict, task: dict, scene: dict, observation: dict | None = None):
    """The robosuite evaluation environment of a composed config: the registered class of (task, scene) through
    ``make_env``, rebuilt from the ``env_args`` of ``plain["dataset"]`` when that is set (CP-Gen). ``observation``
    replaces the config's observation block (``tmg rerender`` renders the same environment at another image size)."""
    env_name = register_env_class(task, scene)
    env_meta = None
    if plain.get("dataset"):
        from tmg.evaluation.envs import env_meta_from_dataset

        env_meta = env_meta_from_dataset(Path(plain["dataset"]))
        print(f"[tmg] environment from the dataset's env_args ({plain['dataset']})", flush=True)
    return make_env(env_name, observation or plain["observation"], str(plain.get("robot", "Panda")), env_meta)


def _play_robosuite(plain: dict, task: dict, scene: dict, todo: list[Scene], checkpoint: str, horizon: int, record,
                    output: Path) -> None:
    """Build the robosuite evaluation environment and play ``todo`` through the shared loop (``session.play_scenes``).
    With ``rollouts.record`` every episode that ended without an error also writes its per-step states under
    ``output`` (``tmg.core.rollouts``)."""
    obs_cfg, ev = plain["observation"], plain["evaluation"]
    env = scene_env(plain, task, scene)
    stages = stage_record_of(str(plain["generator"]["name"]), task, env.env)

    rollouts = dict(plain.get("rollouts") or {})
    state_keys = task_state_keys(task, rollouts.get("state_groups")) if rollouts.get("record") else None
    with_sim = bool(rollouts.get("record") and rollouts.get("sim_states"))
    resets_file, trained_on = str(resets_path(plain)), training_dataset(Path(checkpoint))

    def run_one(policy, reset, seed):
        state_log = [] if state_keys is not None else None
        sim_log, action_log = ([], []) if with_sim else (None, None)
        result = run_episode(env, policy, reset, task, obs_cfg, horizon=horizon, seed=seed, state_log=state_log,
                             state_keys=state_keys, stages=stages, sim_log=sim_log, action_log=action_log)
        if state_log is not None and not result["error"]:
            write_rollout(output, reset_index=reset["index"], states=state_log, success=result["success"], keys=state_keys,
                          checkpoint=checkpoint, split=str(reset["split"]), resets=resets_file, dataset=trained_on,
                          sim_states=sim_log, actions=action_log)
        return result

    play_scenes(todo, server=ev["server"], checkpoint=checkpoint, obs_cfg=obs_cfg, eval_seed=ev["seed"],
                training_seed=plain.get("training_seed", 0), run_one=run_one, record=record)
    env.env.close()


def append_validation_row(run_dir: Path, *, checkpoint: str, summary: dict, horizon: int, output: Path) -> dict:
    """Append the ``val`` block of ``summary`` (the whole summary when it has no ``val`` split) to the run's
    ``validation.jsonl``; returns the row written (what ``tmg select_checkpoint`` reads)."""
    block = summary["by_split"].get("val") or summary["all"]
    row = {"checkpoint": checkpoint, "success_rate": block["success_rate"], "n": block["n"], "n_success": block["n_success"],
           "horizon": horizon, "eval_output": str(output)}
    append_jsonl(Path(run_dir) / VALIDATION_JSONL, row)
    return row


def evaluate(cfg) -> dict:
    """Run ``tmg eval`` (see the module docstring); returns the summary."""
    plain = resolved(cfg)
    task = plain["task"]
    print(f"[tmg] task instruction: {task.get('instruction')!r}"
          f"{' (from ' + str(plain['instruction_file']) + ')' if plain.get('instruction_file') else ''}", flush=True)
    scene = plain["scene"] if is_isaaclab(plain) else load_scene_chain(plain["scene"], plain["generator"]["name"])
    horizon = int(task["horizon"])
    output = Path(plain["output"]) if plain.get("output") else eval_output(Path(plain["checkpoint"]), str(plain.get("split")), horizon)
    output.mkdir(parents=True, exist_ok=True)
    dump_yaml(plain, output / RESOLVED_CONFIG)
    write_provenance(output, extra={"command": "eval", "output": str(output)})
    split = plain.get("split")
    scenes = read_resets(resets_path(plain), split if split != "all" else None)
    if not scenes:
        raise FileNotFoundError(f"no scenes of split {split!r} in {resets_path(plain)}")
    shard = plain.get("shard")
    scenes = select_scenes(scenes, limit=plain.get("max_scenes"), shard=shard, indices=plain.get("reset_indices"))
    log = output / EPISODES
    checkpoint = str(plain["checkpoint"])
    done = _load_done(log, checkpoint)
    todo = [s for s in scenes if s["index"] not in done]
    print(f"[tmg] eval {checkpoint} on {len(scenes)} scenes ({len(todo)} to play) of {task['name']}/{scene['name']}", flush=True)

    def record(row: dict) -> None:
        append_jsonl(log, row)
        done[row["reset_index"]] = row
        print(f"[tmg]   reset {row['reset_index']} ({row['split']}): {'success' if row['success'] else 'fail'} in {row['steps']} steps", flush=True)

    if (plain.get("rollouts") or {}).get("record"):
        if is_isaaclab(plain):
            raise NotImplementedError("rollouts.record is implemented for the robosuite generators only")
        check_rollout_files(output, done)
    if todo and is_isaaclab(plain):
        from tmg.evaluation.isaaclab_rollout import play_isaaclab

        play_isaaclab(plain, todo, checkpoint, horizon, record)
    elif todo:
        _play_robosuite(plain, task, scene, todo, checkpoint, horizon, record, output)
    rows = [done[s["index"]] for s in scenes]
    summary = {"checkpoint": checkpoint, "task": task["name"], "scene": scene["name"], "split": split, "horizon": horizon, **summarize(rows),
               "policy_seed_rule": POLICY_SEED_RULE}
    if shard is not None:
        print(f"[tmg] eval shard {list(shard)} done: {summary['all']['n_success']}/{summary['all']['n']} successes "
              f"(no summary written; run once more without shard to merge)", flush=True)
        return summary
    if summary["all"]["errors"]:
        # an error is a failed evaluation, not a failed episode: no summary and no validation row, so the checkpoint
        # stays unvalidated and a rerun plays the failed scenes again (2026-11-02, Dex validations scored 0/25 from a lost server)
        raise RuntimeError(f"{summary['all']['errors']} of {summary['all']['n']} episodes ended in an error; "
                           f"no summary written for {checkpoint}")
    write_json(output / SUMMARY, summary)
    print(f"[tmg] eval done: {summary['all']['n_success']}/{summary['all']['n']} successes", flush=True)
    if plain.get("append_validation"):
        append_validation_row(Path(plain["append_validation"]), checkpoint=checkpoint, summary=summary, horizon=horizon,
                              output=output)
    return summary
