"""Isaac Lab side of ``tmg rerender`` (SoftMimicGen, DexMimicGen): stored scene states drawn again by the cameras.

Runs inside the generator's image with the GPU, one Isaac Sim per render process. The environment is the one ``tmg eval``
plays in (``isaaclab_rollout.build_env``: the task id, the scene, the low-dim terms and the camera size of the
observation, ``simulators.isaaclab.apply_camera_size``). A frame state is the recorder's nested scene state
(``{articulation | rigid_object | deformable_object ...: {asset: {field: array}}}``, relative to the environment origin,
``tmg.data.rerender.GroupFrameStates``) and is written into the simulator with the environment's own ``reset_to``, the
call Isaac Lab's ``replay_demos.py`` restores a recorded state with: root poses and velocities, joint positions and
velocities, nodal positions and velocities of deformable objects. No action is applied and no environment step is taken,
so the scene drawn is the stored one. ``reset_to`` renders once after writing the state (``rerender_on_reset``, switched
on here) and the camera terms are read back through ``isaaclab_rollout.camera_frames``, the function the evaluation
reads its policy images with. ``generator.replay.settle_renders`` adds render calls before the cameras are read.

``generator.replay.sync_physics_seconds`` (DexMimicGen: 1e-6). On the DexMimicGen stack (Isaac Lab 3.0) the RTX renderer
draws the USD scene, which receives the simulator's state only at a physics call: after ``reset_to`` the written state
reads back exactly, yet the cameras return the previous picture (measured 2026-11-30, Microwave: mean absolute
difference 40 against the stored frames). With the key set, one PhysX ``simulate`` of that duration follows the state
write (no action, no environment step) and the cameras are rendered and read again. In one microsecond the joints move
by at most 0.003 rad (the controller's targets act for that long) and the stored frames are reproduced at the level of
the renderer's own noise (1.3 to 3.0 per frame; the same state drawn twice differs by 1.8). User decision 2026-11-30.

What a stored state does not hold cannot be restored and is the environment's own at reset: static scene parts, lights
and materials. ``tmg rerender`` verifies before it writes anything that the states drawn at the stored image size
reproduce the stored frames, which is what decides whether a dataset can be rendered again.

Importable without Isaac Sim: the simulator is started by ``IsaacLabStateRenderer`` in the render process.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tmg.data.rerender import ReplayBackend, StateRenderer, replay_layout


def state_tensors(state: dict, as_tensor) -> dict:
    """The nested frame state with every array converted by ``as_tensor`` (same keys and nesting)."""
    return {key: state_tensors(value, as_tensor) if isinstance(value, dict) else as_tensor(value) for key, value in state.items()}


class IsaacLabStateRenderer:
    """``StateRenderer`` on the Isaac Lab evaluation environment of a composed config, with cameras of ``image_size``."""

    def __init__(self, plain: dict, image_size):
        import torch

        from tmg.evaluation import isaaclab_rollout as rollout
        from tmg.generation.simulators.isaaclab import camera_rendering

        task, generator = plain["task"], plain["generator"]
        self.observation = {**plain["observation"], "image_size": [int(v) for v in image_size]}
        replay = generator.get("replay") or {}
        self.settle_renders = int(replay.get("settle_renders", 0))
        sync = replay.get("sync_physics_seconds")
        self.sync_physics_seconds = None if sync is None else float(sync)
        device = str((plain.get("cluster") or {}).get("device", "cuda:0"))
        rollout.launch_app(generator, device)            # stays up until the process exits
        if task.get("external_callback"):
            rollout.register_arena_environment(task, device)
        rollout.import_task_modules(generator, task)
        self.env, _, task_id = rollout.build_env({**plain, "observation": self.observation}, device)
        if not hasattr(self.env, "reset_to"):
            raise RuntimeError(f"the environment {task_id} has no reset_to; its stored states cannot be written back")
        self.env.cfg.rerender_on_reset = True            # reset_to renders after writing the state, so the cameras show it
        self._torch, self._env_ids = torch, torch.tensor([0], device=self.env.device)
        self.cameras = camera_rendering(self.env.cfg, self.observation["cameras"], self.observation["image_size"])
        self.env.reset()
        print(f"[tmg] Isaac Lab environment {task_id} on {device}; cameras {self.cameras}; settle_renders {self.settle_renders}", flush=True)

    def describe(self) -> dict:
        """How the cameras produce the image size (rendered directly, or rendered larger and resized), the settle renders
        and the physics call that hands a written state to the renderer."""
        return {"cameras": self.cameras, "settle_renders": self.settle_renders, "sync_physics_seconds": self.sync_physics_seconds}

    def _read_cameras(self) -> dict:
        """Render and read the observation again. The render context refreshes its scene state once per physics step
        count (Isaac Lab 3.0), so it is told that its state is stale where it keeps such a marker."""
        env = self.env
        context = getattr(env.sim, "render_context", None)
        if context is not None and hasattr(context, "_last_scene_state_step"):
            context._last_scene_state_step = None
        env.sim.forward()
        env.sim.render()
        env.scene.update(dt=env.physics_dt)              # marks the camera buffers stale, so the terms read the new render
        return env.observation_manager.compute()

    def start_demo(self, model: str | None, states) -> None:
        """Nothing to prepare: an Isaac Lab demonstration stores no scene description, and every frame state is complete."""

    def render(self, state: dict) -> dict[str, np.ndarray]:
        from tmg.evaluation.isaaclab_rollout import camera_frames

        env = self.env
        tensors = state_tensors(state, lambda a: self._torch.as_tensor(np.asarray(a), device=env.device))
        env.reset_to(tensors, self._env_ids, is_relative=True)
        obs = env.obs_buf
        if self.sync_physics_seconds is not None:
            # one PhysX call of that duration (no action, not an environment step): the simulator hands the written state
            # to the scene the renderer draws, which it does at a physics call only (module docstring)
            import omni.physx

            physx = omni.physx.get_physx_simulation_interface()
            physx.simulate(self.sync_physics_seconds, 0.0)
            physx.fetch_results()
            obs = self._read_cameras()
        for _ in range(self.settle_renders):
            obs = self._read_cameras()
        return camera_frames(obs, self.observation)


@dataclass(frozen=True)
class IsaacLabRendererFactory:
    """``factory(image_size) -> IsaacLabStateRenderer`` of one composed config; picklable, so every render process starts
    its own Isaac Sim from it."""

    plain: dict

    def __call__(self, image_size) -> StateRenderer:
        return IsaacLabStateRenderer(self.plain, image_size)


def isaaclab_backend(plain: dict) -> ReplayBackend:
    """The Isaac Lab generators: the evaluation environment, the renderer the generator names (``generator.replay.renderer``;
    these images have one), the recorder's nested states (``generator.replay.states``); ``env_args`` hold no camera size
    and are copied."""
    replay = plain["generator"].get("replay") or {}
    return ReplayBackend(factory=IsaacLabRendererFactory(plain), renderer=str(replay["renderer"]) if replay.get("renderer") else None,
                         layout=replay_layout(plain), env_args_of=None)
