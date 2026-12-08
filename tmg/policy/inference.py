"""Inference options of ``tmg serve`` that change how a trained checkpoint acts, never what it learned
(``serve.inference``; all off by default, so a server answers exactly as the checkpoint's config says):

- ``n_action_steps``: actions executed from each predicted chunk before the next prediction (LeRobot's action queue,
  ``config.n_action_steps``); at most the chunk length (``config.chunk_size``).
- ``num_inference_steps``: integration steps of a flow-matching policy (π0, π0.5) per prediction.
- ``noise``: ``fresh`` (the default: a new noise sample at every prediction, from the generator seeded once per episode) or
  ``episode`` (one noise sample per episode, drawn at the episode reset right after the seed, reused at every prediction
  of that episode). The first prediction of an episode gets the same noise under both, since both draw it first from
  the generator seeded with the episode's policy seed.

The options are applied to the loaded LeRobot policy (``apply``) and re-armed at every episode reset (``on_reset``).
"""
from __future__ import annotations

from collections.abc import Mapping

NOISE_MODES = ("fresh", "episode")
KEYS = ("n_action_steps", "num_inference_steps", "noise")


def settings(inference: Mapping | None) -> dict:
    """The options that are set (None and ``noise: fresh`` are the checkpoint's own behaviour and are left out).

    Raises:
        ValueError: an unknown key or noise mode, or a step count below 1.
    """
    inference = dict(inference or {})
    unknown = sorted(set(inference) - set(KEYS))
    if unknown:
        raise ValueError(f"serve.inference: unknown keys {unknown}; known: {list(KEYS)}")
    out = {}
    for key in ("n_action_steps", "num_inference_steps"):
        if inference.get(key) is not None:
            value = int(inference[key])
            if value < 1:
                raise ValueError(f"serve.inference.{key} must be at least 1, got {value}")
            out[key] = value
    noise = inference.get("noise") or "fresh"
    if noise not in NOISE_MODES:
        raise ValueError(f"serve.inference.noise must be one of {NOISE_MODES}, got {noise!r}")
    if noise != "fresh":
        out["noise"] = noise
    return out


class EpisodeNoise:
    """Replaces a flow-matching model's ``sample_noise``: the first call after ``rearm`` draws from the original sampler,
    every later call of the episode returns that same sample."""

    def __init__(self, original):
        self.original = original
        self.sample = None

    def rearm(self) -> None:
        self.sample = None

    def __call__(self, shape, device):
        if self.sample is None or tuple(self.sample.shape) != tuple(shape):
            self.sample = self.original(shape, device)
        return self.sample


def apply(policy, inference: Mapping | None) -> dict:
    """Apply ``settings(inference)`` to a loaded policy; returns them (what the server reports in ``info``).

    Raises:
        ValueError: an option the policy cannot take (no action queue, no flow-matching integration, no noise sampler,
            or more executed actions than the chunk holds).
    """
    chosen = settings(inference)
    config = policy.config
    if "n_action_steps" in chosen:
        if not hasattr(config, "n_action_steps"):
            raise ValueError(f"policy {type(policy).__name__} has no action queue (config.n_action_steps)")
        chunk = getattr(config, "chunk_size", None)
        if chunk is not None and chosen["n_action_steps"] > int(chunk):
            raise ValueError(f"serve.inference.n_action_steps {chosen['n_action_steps']} exceeds the chunk of {chunk} actions")
        config.n_action_steps = chosen["n_action_steps"]
    if "num_inference_steps" in chosen:
        if not hasattr(config, "num_inference_steps"):
            raise ValueError(f"policy {type(policy).__name__} has no flow-matching integration (config.num_inference_steps)")
        config.num_inference_steps = chosen["num_inference_steps"]
    if chosen.get("noise") == "episode":
        model = getattr(policy, "model", None)
        if model is None or not hasattr(model, "sample_noise"):
            raise ValueError(f"policy {type(policy).__name__} draws no flow-matching noise (model.sample_noise)")
        model.sample_noise = EpisodeNoise(model.sample_noise)
    return chosen


def on_reset(policy) -> None:
    """Call after the episode's seed is set and before its first prediction: a new episode draws a new noise sample."""
    sampler = getattr(getattr(policy, "model", None), "sample_noise", None)
    if isinstance(sampler, EpisodeNoise):
        sampler.rearm()
