"""Learning-rate schedules of our own, next to the presets of the LeRobot policy configs.

A policy config picks its schedule with ``schedule`` (``tmg.policy.lerobot_policies.build_scheduler``): ``preset`` is the
scheduler of the LeRobot config (``config.get_scheduler_preset()``), any other name is a class of this module.

``WarmupThenCosine`` is openpi's ``CosineDecaySchedule`` (``optax.warmup_cosine_decay_schedule``): the cosine starts when
the warmup ends. LeRobot 0.6.1's ``CosineDecayWithWarmupSchedulerConfig`` counts its cosine from update 0 instead, so the
rate drops by a step at the end of the warmup (2.4 % with 3,000 warmup updates of 30,000), and it rescales the warmup and
the decay when the training budget is shorter than the decay; this class does neither.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


def warmup_then_cosine(update: int, *, warmup: int, decay: int, peak: float, end: float) -> float:
    """The learning rate after ``update`` optimizer steps.

    Linear from ``peak / (warmup + 1)`` at update 0 to ``peak`` at update ``warmup``, then half a cosine from ``peak`` to
    ``end`` at update ``decay``, and ``end`` afterwards (openpi's ``CosineDecaySchedule``; ``decay`` counts from update 0
    and includes the warmup, as in optax).
    """
    if update < warmup:
        start = peak / (warmup + 1)
        return start + (peak - start) * max(update, 0) / warmup
    progress = min((update - warmup) / (decay - warmup), 1.0)
    return end + (peak - end) * 0.5 * (1.0 + math.cos(math.pi * progress))


@dataclass(frozen=True)
class WarmupThenCosine:
    """``warmup_then_cosine`` as a scheduler factory with the fields and the ``build`` call of LeRobot's
    ``CosineDecayWithWarmupSchedulerConfig``, so the training loop treats both alike."""

    num_warmup_steps: int
    num_decay_steps: int
    peak_lr: float
    decay_lr: float

    def __post_init__(self):
        if not 0 <= self.num_warmup_steps < self.num_decay_steps:
            raise ValueError(f"the warmup ({self.num_warmup_steps} updates) must end before the decay does "
                             f"({self.num_decay_steps} updates)")
        if self.peak_lr <= 0:
            raise ValueError(f"peak_lr must be positive, got {self.peak_lr}")

    def rate(self, update: int) -> float:
        """The learning rate after ``update`` optimizer steps."""
        return warmup_then_cosine(update, warmup=self.num_warmup_steps, decay=self.num_decay_steps, peak=self.peak_lr,
                                  end=self.decay_lr)

    def build(self, optimizer, num_training_steps: int):
        """A ``LambdaLR`` on ``optimizer``, whose learning rate must be ``peak_lr`` (the lambda is the rate over the peak).
        ``num_training_steps`` does not change the schedule: a shorter training stops part-way through it."""
        from torch.optim.lr_scheduler import LambdaLR

        return LambdaLR(optimizer, lambda update: self.rate(update) / self.peak_lr, -1)


SCHEDULES = {"warmup_then_cosine": WarmupThenCosine}
