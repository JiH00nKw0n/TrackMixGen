"""serve.inference (tmg.policy.inference): options that change how a checkpoint is run, applied to a stand-in policy (no
torch), and SERVE_OVERRIDES passing them to every policy server the Makefile starts (dry runs)."""
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tmg.config import compose, resolved
from tmg.policy import inference

REPO = Path(__file__).resolve().parents[2]


class Model:
    def __init__(self):
        self.calls = 0
        self.rng = np.random.default_rng(0)

    def sample_noise(self, shape, device):
        self.calls += 1
        return self.rng.normal(size=shape)


def flow_policy():
    return SimpleNamespace(config=SimpleNamespace(chunk_size=10, n_action_steps=5, num_inference_steps=10), model=Model())


def test_defaults_leave_the_checkpoint_as_it_is():
    policy = flow_policy()
    original = policy.model.sample_noise
    assert inference.apply(policy, None) == {} and inference.apply(policy, {"noise": "fresh", "n_action_steps": None}) == {}
    assert policy.config.n_action_steps == 5 and policy.config.num_inference_steps == 10 and policy.model.sample_noise == original
    assert resolved(compose("serve", ["checkpoint=/x"]))["inference"] == {"n_action_steps": None, "num_inference_steps": None,
                                                                          "noise": "fresh"}


def test_steps_and_episode_noise():
    policy = flow_policy()
    chosen = inference.apply(policy, {"n_action_steps": 10, "num_inference_steps": 50, "noise": "episode"})
    assert chosen == {"n_action_steps": 10, "num_inference_steps": 50, "noise": "episode"}
    assert policy.config.n_action_steps == 10 and policy.config.num_inference_steps == 50
    inference.on_reset(policy)
    first = policy.model.sample_noise((1, 10, 32), "cpu")
    assert policy.model.sample_noise((1, 10, 32), "cpu") is first            # the same sample for the whole episode
    inference.on_reset(policy)                                                # the next episode draws a new one
    second = policy.model.sample_noise((1, 10, 32), "cpu")
    assert second is not first and not np.allclose(second, first) and policy.model.sample_noise.original.__self__.calls == 2


@pytest.mark.parametrize(("options", "message"), [
    ({"n_action_steps": 11}, "exceeds the chunk of 10"),
    ({"n_action_steps": 0}, "at least 1"),
    ({"noise": "fixed"}, "noise must be one of"),
    ({"temperature": 0.5}, "unknown keys"),
])
def test_bad_options_are_refused(options, message):
    with pytest.raises(ValueError, match=message):
        inference.apply(flow_policy(), options)


def test_options_a_policy_cannot_take_are_refused():
    rnn = SimpleNamespace(config=SimpleNamespace(), model=SimpleNamespace())
    with pytest.raises(ValueError, match="no action queue"):
        inference.apply(rnn, {"n_action_steps": 2})
    with pytest.raises(ValueError, match="no flow-matching integration"):
        inference.apply(rnn, {"num_inference_steps": 20})
    with pytest.raises(ValueError, match="draws no flow-matching noise"):
        inference.apply(rnn, {"noise": "episode"})


@pytest.mark.skipif(shutil.which("make") is None, reason="make not installed")
@pytest.mark.parametrize("cluster", ["local", "kakao"])
def test_serve_overrides_reach_the_policy_server(cluster):
    env = {k: v for k, v in os.environ.items() if k not in ("MAKEFLAGS", "CLUSTER", "SERVE_OVERRIDES", "HF_HOME_DIR")}

    def serve(*more):
        out = subprocess.run(["make", "-n", "-C", str(REPO), "serve-detached", f"CLUSTER={cluster}", "CKPT=/c", "PORT=9100", *more],
                             env=env, capture_output=True, text=True, check=True).stdout
        return "\n".join(line for line in out.splitlines() if "serve checkpoint=" in line or "serve-start" in line)

    plain = serve()
    assert "inference." not in plain
    chosen = serve("SERVE_OVERRIDES=inference.n_action_steps=10 inference.noise=episode")
    if cluster == "kakao":                                                   # native runtime: one --override each
        assert "--override inference.n_action_steps=10 --override inference.noise=episode" in chosen
    else:                                                                    # docker: appended to tmg serve
        assert "server.port=9100 inference.n_action_steps=10 inference.noise=episode" in chosen
