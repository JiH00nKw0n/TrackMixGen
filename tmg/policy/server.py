"""``tmg serve``: a websocket policy server around one checkpoint.

The evaluation loop runs in the simulator image and cannot import the policy stack (different Python and
torch), so it talks to this server. Protocol (msgpack, ``tmg.core.wire``), one request per message:

    {"type": "info"}                      -> {"policy": name, "checkpoint": path, "cameras": [...], "state_dim": D,
                                              "env_state_dim": E (0 for image policies), "action_dim": A}
    {"type": "reset", "seed": int|None, "task": str|None} -> {"ok": true}  episode start: clears queues/hidden state; the
                                             task instruction (π0) is kept for the episode
    {"type": "act", "obs": {...}}         -> {"action": (A,) float32}

``obs`` carries ``observation.images.<cam>`` as (3, H, W) uint8, ``observation.state`` as (D,) float32 and, for a
low-dim policy, ``observation.environment_state`` as (E,) float32, exactly the dataset layout. The server adds the batch axis and runs the checkpoint's ``PolicyIO`` (our
normalizer, or LeRobot's pipelines for π0) before ``select_action`` and after it. One connection serves one
episode at a time; connections are handled sequentially per policy instance (the hidden state is per policy).
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import torch

from tmg.config import resolved
from tmg.core.features import ENV_STATE, STATE, TASK, camera_of, image_feature
from tmg.core.layout import PRETRAINED_DIR
from tmg.core.wire import MAX_MESSAGE, pack, unpack
from tmg.policy import inference as inference_options
from tmg.policy.io import load_io
from tmg.policy import rotation
from tmg.policy.lerobot_policies import load_policy, policy_name_of


class PolicyRunner:
    """Holds the policy and answers the three request types."""

    def __init__(self, checkpoint: Path, device: str, inference: dict | None = None):
        self.checkpoint = Path(checkpoint)
        self.device = device
        self.policy = load_policy(self.checkpoint, device)
        self.policy.eval()
        # serve.inference (tmg.policy.inference): how the checkpoint is run, not what it learned; {} = its own config
        self.inference = inference_options.apply(self.policy, inference)
        cfg = self.policy.config
        self.policy_name = policy_name_of(cfg)
        self.io = load_io(self.checkpoint, self.policy_name, cfg, device)
        self.task = None
        # LeRobot π0/π0.5 add empty_camera_<i> slots (config empty_cameras) that the policy fills itself; they are no cameras
        self.cameras = [camera_of(k) for k in cfg.image_features if not camera_of(k).startswith("empty_camera_")]
        self.state_dim = int(cfg.robot_state_feature.shape[0])
        self.env_state_dim = int(cfg.env_state_feature.shape[0]) if cfg.env_state_feature is not None else 0
        # a policy trained on 6D-rotation actions (CP-Gen, tmg.policy.rotation) answers in the environment's 7 numbers
        self.action_rotation = rotation.load(self.checkpoint)
        self.action_dim = int(cfg.action_feature.shape[0]) - (3 if self.action_rotation == rotation.ROTATION_6D else 0)
        self._lock = asyncio.Lock()

    def info(self) -> dict:
        # "policy" is the LeRobot type (tmg_bc_rnn, diffusion, pi0), not our name (self.policy_name): kept so the reply
        # a running server gives does not change; nothing in the repository reads the field
        return {"policy": self.policy.name, "checkpoint": str(self.checkpoint), "cameras": self.cameras,
                "state_dim": self.state_dim, "env_state_dim": self.env_state_dim, "action_dim": self.action_dim,
                "device": self.device, "inference": getattr(self, "inference", {})}

    def reset(self, seed: int | None = None, task: str | None = None) -> None:
        self.task = task
        if seed is not None:
            torch.manual_seed(int(seed))
            np.random.seed(int(seed) % (2**32))
        self.policy.reset()
        inference_options.on_reset(self.policy)

    @torch.no_grad()
    def act(self, obs: dict) -> np.ndarray:
        """One action for one observation dict (layout in the module docstring)."""
        batch = {}
        for cam in self.cameras:
            batch[image_feature(cam)] = torch.as_tensor(obs[image_feature(cam)])[None]
        batch[STATE] = torch.as_tensor(obs[STATE], dtype=torch.float32)[None]
        if self.env_state_dim:
            batch[ENV_STATE] = torch.as_tensor(obs[ENV_STATE], dtype=torch.float32)[None]
        if self.task is not None:
            batch[TASK] = [self.task]
        batch = self.io.prepare(batch)
        action = self.policy.select_action(batch)
        action = self.io.postprocess(action)[0].detach().cpu().numpy().astype(np.float32)
        return rotation.decode(action) if self.action_rotation == rotation.ROTATION_6D else action

    def answer(self, req: dict) -> dict:
        """The reply to one request."""
        kind = req.get("type")
        if kind == "info":
            return self.info()
        if kind == "reset":
            self.reset(req.get("seed"), req.get("task"))
            return {"ok": True}
        if kind == "act":
            return {"action": self.act(req["obs"])}
        return {"error": f"unknown request type {kind!r}"}

    async def handle(self, websocket):
        """Serve one connection until it closes. The request runs in a worker thread so the event loop keeps answering
        the client's keepalive pings: on a busy T4 the first Diffusion Policy action took over 40 s, the client's ping
        went unanswered and it closed the connection, and every scene of that validation failed at step 0 (2026-11-01)."""
        async for raw in websocket:
            req = unpack(raw)
            async with self._lock:
                reply = await asyncio.to_thread(self.answer, req)
            await websocket.send(pack(reply))


async def serve_forever(runner: PolicyRunner, host: str, port: int) -> None:
    import websockets

    async with websockets.serve(runner.handle, host, port, max_size=MAX_MESSAGE, ping_interval=None):   # no keepalive pings (2026-11-02)
        print(f"[tmg] policy server {runner.policy.name} from {runner.checkpoint} on ws://{host}:{port}"
              f" (inference options {getattr(runner, 'inference', {}) or 'none'})", flush=True)
        await asyncio.Future()


def serve(cfg) -> None:
    """Run the server for ``cfg.checkpoint`` on ``cfg.server.host:port`` until killed."""
    plain = resolved(cfg)
    checkpoint = Path(plain["checkpoint"])
    if not (checkpoint / PRETRAINED_DIR).exists():
        raise FileNotFoundError(f"{checkpoint} has no {PRETRAINED_DIR}/")
    runner = PolicyRunner(checkpoint, str(plain.get("device", "cuda")), plain.get("inference"))
    asyncio.run(serve_forever(runner, str(plain["server"]["host"]), int(plain["server"]["port"])))
