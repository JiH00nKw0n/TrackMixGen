"""Camera pictures of an Isaac Lab environment whose state was just written: at a reset and at a state replay.

An Isaac Lab environment computes its observations at the end of ``reset()`` from the camera buffers as they are. Whether
those buffers already show the reset scene is the environment's own setting (``num_rerenders_on_reset``, before Isaac Lab
3.0 the flag ``rerender_on_reset``). Isaac Lab-Arena's environments leave it at 0, so the first observation of every
episode was the last picture of the episode before (measured 2026-11-30 on Microwave and Bottle Door: stored frame 0
against frame 1 differs by 51.8 and 19.1 where consecutive frames differ by 7.2 and 3.5; docs/HIGHRES_RERENDER.md). That
is wrong for the stored demonstrations and for a policy's first input alike, so the generation and the evaluation both
make the picture current through this module, with the settings of the generator config (``generator.reset_render``; a
task may override keys with ``task.reset_render``):

``num_rerenders``
    at least this many renders inside the environment's own reset, written into the environment config
    (``ResetRender.configure``). 0 leaves the config alone.
``sync_physics_seconds``
    null, or the duration of ONE PhysX call made after the reset (no action, not an environment step), after which the
    cameras are rendered and the observation is computed again (``ResetRender.refresh``). For a stack whose renderer
    takes the simulator's state only at a physics call (``tmg rerender`` on the DexMimicGen stack, ``generator.replay``).
``settle_renders``
    further render-and-read passes of ``refresh``.
``first_reset_renders``
    render-and-read passes of ``refresh`` after the FIRST reset of a process only. The first observation of a freshly
    started simulator can show a picture that is not the reset scene even where the later resets are right (measured
    2026-11-30: in the regenerated Microwave pools the only demonstrations whose frame 0 still jumps are attempt 0 of
    each chunk process). 0 (the default) does nothing and is left out of the chunk spec, so chunks made before the key
    existed keep their identity.

``sync_physics`` and ``render_observation`` are the two steps themselves; ``tmg rerender`` (``tmg.evaluation.isaaclab_replay``)
draws a written state with the same two functions.

Importable without Isaac Sim: the simulator modules are imported inside the functions that need them.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

RERENDER_COUNT = "num_rerenders_on_reset"      # Isaac Lab 3.0: how many renders a reset makes
RERENDER_FLAG = "rerender_on_reset"            # Isaac Lab 2.x: whether a reset renders once


def sync_physics(seconds: float) -> None:
    """One PhysX call of ``seconds`` (no action, not an environment step): the simulator hands its state to the scene the
    renderer draws, which some stacks do at a physics call only."""
    import omni.physx

    physx = omni.physx.get_physx_simulation_interface()
    physx.simulate(float(seconds), 0.0)
    physx.fetch_results()


def render_observation(env) -> dict:
    """Render the scene as it is and compute the observation again; returns the observation groups.

    The render context of Isaac Lab 3.0 refreshes its scene state once per physics step count, so it is told that its
    state is stale where it keeps such a marker. ``scene.update`` marks the camera buffers stale, so the camera terms read
    the new render."""
    context = getattr(env.sim, "render_context", None)
    if context is not None and hasattr(context, "_last_scene_state_step"):
        context._last_scene_state_step = None
    env.sim.forward()
    env.sim.render()
    env.scene.update(dt=env.physics_dt)
    return env.observation_manager.compute()


@dataclass(frozen=True)
class ResetRender:
    """How the first observation after a reset is made to show the reset scene (module docstring)."""

    num_rerenders: int = 0
    sync_physics_seconds: float | None = None
    settle_renders: int = 0
    first_reset_renders: int = 0

    def __post_init__(self):
        if self.num_rerenders < 0 or self.settle_renders < 0 or self.first_reset_renders < 0:
            raise ValueError(f"reset_render: the render counts must not be negative ({self})")
        if self.sync_physics_seconds is not None and self.sync_physics_seconds <= 0:
            raise ValueError(f"reset_render.sync_physics_seconds must be positive or null, got {self.sync_physics_seconds}")

    @classmethod
    def from_mapping(cls, settings: Mapping | None) -> ResetRender:
        """From a ``reset_render`` block (None or empty: nothing is done). Unknown keys are an error."""
        settings = dict(settings or {})
        unknown = sorted(set(settings) - set(cls.__dataclass_fields__))
        if unknown:
            raise KeyError(f"reset_render has unknown keys {unknown}; known: {sorted(cls.__dataclass_fields__)}")
        sync = settings.get("sync_physics_seconds")
        return cls(num_rerenders=int(settings.get("num_rerenders") or 0),
                   sync_physics_seconds=None if sync is None else float(sync),
                   settle_renders=int(settings.get("settle_renders") or 0),
                   first_reset_renders=int(settings.get("first_reset_renders") or 0))

    @classmethod
    def from_config(cls, generator_cfg: Mapping, task: Mapping) -> ResetRender:
        """``generator.reset_render`` with the keys of ``task.reset_render`` written over it."""
        return cls.from_mapping({**dict(generator_cfg.get("reset_render") or {}), **dict(task.get("reset_render") or {})})

    def as_dict(self) -> dict:
        """The settings as written into a chunk spec; ``first_reset_renders`` only when it is set (module docstring)."""
        out = asdict(self)
        if not self.first_reset_renders:
            del out["first_reset_renders"]
        return out

    def refreshes(self, first: bool = False) -> bool:
        """Whether ``refresh`` does anything after a reset (``first``: the first reset of the process)."""
        return self.sync_physics_seconds is not None or self.settle_renders > 0 or (first and self.first_reset_renders > 0)

    def configure(self, env_cfg) -> dict:
        """Make the environment's own reset render at least ``num_rerenders`` times; never lowers what the config has.

        Returns ``{config field: value now set}``; empty when nothing was asked for or changed.

        Raises:
            AttributeError: renders are asked for and the config has neither field.
        """
        if self.num_rerenders <= 0:
            return {}
        if hasattr(env_cfg, RERENDER_COUNT):
            current = int(getattr(env_cfg, RERENDER_COUNT) or 0)
            # the deprecated flag counts as one render (Isaac Lab 3.0 turns it into the count when the environment is built)
            have = max(current, 1 if getattr(env_cfg, RERENDER_FLAG, False) else 0)
            if have >= self.num_rerenders:
                return {}
            setattr(env_cfg, RERENDER_COUNT, self.num_rerenders)
            return {RERENDER_COUNT: self.num_rerenders}
        if hasattr(env_cfg, RERENDER_FLAG):
            if getattr(env_cfg, RERENDER_FLAG):
                return {}
            setattr(env_cfg, RERENDER_FLAG, True)
            return {RERENDER_FLAG: True}
        raise AttributeError(f"reset_render.num_rerenders = {self.num_rerenders}, but the environment config has neither "
                             f"{RERENDER_COUNT} nor {RERENDER_FLAG}")

    def refresh(self, env, first: bool = False) -> dict | None:
        """After a reset: the physics call (when set), then the cameras rendered and the observation computed again, once
        plus ``settle_renders`` times, and ``first_reset_renders`` more times after the ``first`` reset of the process. The
        new observation also replaces ``env.obs_buf`` (what the recorder and the frame capture of a generation read).
        Returns it, or None when nothing is to be done."""
        if not self.refreshes(first):
            return None
        obs = None
        if self.sync_physics_seconds is not None:
            sync_physics(self.sync_physics_seconds)
            obs = render_observation(env)
        for _ in range(self.settle_renders + (self.first_reset_renders if first else 0)):
            obs = render_observation(env)
        env.obs_buf = obs
        return obs
