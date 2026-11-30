"""Demo-SCORE (``curation.type: demo_score``): keep the demonstrations that look like the successful rollouts of a
policy trained on all of them.

Chen et al., "Curating Demonstrations using Online Experience" (RSS 2025), official code alessing/demo-score. Ported
from its step-wise classifier (``demo_score/train_stepwise_classifier.py``, ``models.py::StepwiseMLPClassifier``,
``filters/classifier_filter_robodiff.py``); the values named below are the keys of the ``curation`` block and the
committed file holds those of the official example sweep.

1. Rollouts. A base policy is trained on the candidate set (the uniform dataset of ``size=<curation.candidates>`` and
   the same seed) and evaluated with ``rollouts.record=true`` at several checkpoints; ``tmg eval`` then stores the
   low-dimensional state of every step and the episode's success (``tmg.core.rollouts``). ``rollouts.train`` lists the
   evaluation output folders the classifier learns from and ``rollouts.cross_val`` those that choose its epoch (the
   paper: rollouts of earlier checkpoints for training, of a later one for cross-validation).
2. Classifier (``classifier``). An MLP of ``hidden_sizes`` with ReLU and dropout ``dropout`` and a sigmoid output reads
   one step's state and predicts the success of its episode. Trained on every step of the training rollouts with a
   weighted binary cross-entropy (a failed step weighs ``1 / (weight_ratio - 1)``, a successful one that plus 1), AdamW
   at ``lr`` with ``weight_decay``, ``batch_size`` steps, ``epochs`` epochs. After every epoch the step-wise
   cross-entropy on the cross-validation rollouts is measured, and the epoch with the lowest one is kept.
3. Score. A demonstration's (and a rollout's) score is the mean prediction over its steps. The threshold is the mean
   score of the training rollouts at the kept epoch; the official filter keeps the demonstrations above it
   (``curation.keep.rule: threshold``).

The state columns of the rollouts and of the demonstrations must be the same keys in the same order: both come from
``curation.state_groups`` / ``rollouts.state_groups`` of the task, and the keys stored with the rollouts are checked.

Differences from the official code: one classifier of one size instead of a sweep over sizes and seeds chosen by
cross-validation loss; the input is the state keys above (the official robomimic format feeds the action and the object
observation). Needs torch (train image).
"""
from __future__ import annotations

from collections.abc import Mapping
from itertools import pairwise
from pathlib import Path

import numpy as np

from tmg.core.rollouts import Rollout, read_rollouts
from tmg.data.curation.base import CurationError, DemoTable, Scores


def load_rollouts(folders, state_keys: list[str]) -> list[Rollout]:
    """The recorded episodes of every folder, checked against the demonstrations' state keys.

    Raises:
        CurationError: no folder given, or a rollout was recorded with other state keys.
    """
    if not folders:
        raise CurationError("curation.rollouts.train and curation.rollouts.cross_val must each list at least one evaluation "
                            "output folder recorded with rollouts.record=true")
    out = []
    for folder in folders:
        episodes = read_rollouts(Path(folder))
        wrong = next((r for r in episodes if r.keys != list(state_keys)), None)
        if wrong is not None:
            raise CurationError(f"{folder}: rollouts were recorded with the state keys {wrong.keys}, the demonstrations use "
                                f"{list(state_keys)}; record them with the same state groups")
        out.extend(episodes)
    return out


def step_rows(episodes: list[Rollout]):
    """``(states (N, D), labels (N,), episode index (N,))`` of every step of the episodes."""
    states = np.concatenate([r.states for r in episodes]).astype(np.float32)
    labels = np.concatenate([np.full(len(r.states), float(r.success), dtype=np.float32) for r in episodes])
    episode = np.repeat(np.arange(len(episodes)), [len(r.states) for r in episodes])
    return states, labels, episode


def mean_by_group(values: np.ndarray, group: np.ndarray, n: int) -> np.ndarray:
    """Mean of ``values`` per group index ``0..n-1``."""
    return np.bincount(group, weights=values, minlength=n) / np.bincount(group, minlength=n)


class DemoScore:
    """The curator of the module docstring."""

    def __init__(self, *, rollouts: Mapping, classifier: Mapping, seed: int, device: str = "auto"):
        self.rollouts = {k: [str(p) for p in (rollouts.get(k) or [])] for k in ("train", "cross_val")}
        self.classifier = dict(classifier)
        if float(self.classifier["weight_ratio"]) <= 1.0:
            raise CurationError(f"curation.classifier.weight_ratio must be above 1, got {self.classifier['weight_ratio']}")
        self.seed, self.device = int(seed), str(device)

    @classmethod
    def from_config(cls, cfg: Mapping, *, seed: int) -> DemoScore:
        return cls(rollouts=cfg["rollouts"], classifier=cfg["classifier"], seed=seed, device=str(cfg.get("device", "auto")))

    def describe(self) -> dict:
        return {"type": "demo_score", "rollouts": self.rollouts, "classifier": self.classifier, "seed": self.seed}

    def _model(self, dim: int):
        from torch import nn

        sizes = [dim, *(int(h) for h in self.classifier["hidden_sizes"])]
        layers = []
        for a, b in pairwise(sizes):
            layers += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(float(self.classifier["dropout"]))]
        return nn.Sequential(*layers, nn.Linear(sizes[-1], 1), nn.Sigmoid())

    def scores(self, table: DemoTable) -> Scores:
        import torch
        from torch.nn import functional as F

        device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if self.device == "auto" else self.device)
        train = load_rollouts(self.rollouts["train"], table.state_keys)
        cross = load_rollouts(self.rollouts["cross_val"], table.state_keys)
        outcomes = {name: [int(sum(r.success for r in eps)), len(eps)] for name, eps in (("train", train), ("cross_val", cross))}
        if outcomes["train"][0] in (0, outcomes["train"][1]):
            raise CurationError(f"the training rollouts hold {outcomes['train'][0]} successes of {outcomes['train'][1]} "
                                f"episodes; the classifier needs both outcomes")
        x, y, episode = step_rows(train)
        xc, yc, _ = step_rows(cross)
        demo_states = [np.asarray(s, dtype=np.float32).reshape(len(s), -1) for s in table.states]
        if demo_states[0].shape[1] != x.shape[1]:
            raise CurationError(f"rollout states have {x.shape[1]} columns, demonstration states {demo_states[0].shape[1]}")
        torch.manual_seed(self.seed)
        generator = torch.Generator().manual_seed(self.seed)
        model = self._model(x.shape[1]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(self.classifier["lr"]),
                                      weight_decay=float(self.classifier["weight_decay"]))
        x_t, y_t = torch.as_tensor(x, device=device), torch.as_tensor(y, device=device)
        xc_t, yc_t = torch.as_tensor(xc, device=device), torch.as_tensor(yc, device=device)
        weight = y_t + 1.0 / (float(self.classifier["weight_ratio"]) - 1.0)
        batch = int(self.classifier["batch_size"])
        best_loss, best_epoch, best_state = float("inf"), -1, None
        for epoch in range(int(self.classifier["epochs"])):
            model.train()
            order = torch.randperm(len(x_t), generator=generator).to(device)
            for start in range(0, len(order), batch):
                idx = order[start:start + batch]
                loss = F.binary_cross_entropy(model(x_t[idx]).squeeze(1), y_t[idx], weight=weight[idx])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            model.eval()
            with torch.no_grad():
                cross_loss = float(F.binary_cross_entropy(model(xc_t).squeeze(1), yc_t))
            if cross_loss < best_loss:
                best_loss, best_epoch = cross_loss, epoch
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            train_steps = model(x_t).squeeze(1).cpu().numpy()
            lengths = [len(s) for s in demo_states]
            demo_steps = model(torch.as_tensor(np.concatenate(demo_states), device=device)).squeeze(1).cpu().numpy()
        rollout_scores = mean_by_group(train_steps, episode, len(train))
        values = mean_by_group(demo_steps, np.repeat(np.arange(len(demo_states)), lengths), len(demo_states))
        return Scores(values=values, threshold=float(rollout_scores.mean()),
                      about={"rollout_successes": outcomes, "epoch": best_epoch, "cross_val_loss": round(best_loss, 6),
                             "state_dim": int(x.shape[1]), "device": str(device)})
