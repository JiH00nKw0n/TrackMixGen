"""Demo-SCORE (``curation.type: demo_score``): keep the demonstrations that look like the successful rollouts of a
policy trained on all of them.

Chen et al., "Curating Demonstrations using Online Experience" (RSS 2025), official code alessing/demo-score. Ported
from its step-wise classifier (``demo_score/train_stepwise_classifier.py``, ``models.py::StepwiseMLPClassifier``,
``filters/classifier_filter_robodiff.py``) and its sweep over checkpoints (``experiments/example/
step2_classifier_sweep.py``); the values named below are the keys of the ``curation`` block and the committed file holds
those of the official example.

1. Rollouts. A base policy is trained on the candidate set (the uncurated dataset of ``size=<curation.candidates>`` and
   the same seed) and several of its checkpoints are evaluated with ``rollouts.record=true``; ``tmg eval`` then stores
   the low-dimensional state of every step and the episode's success (``tmg.core.rollouts``). ``rollouts.train`` lists
   one evaluation output folder per checkpoint, and ``rollouts.cross_val`` the folders of the last checkpoint.
2. One classifier per checkpoint (``classifier``). For every folder of ``rollouts.train``, an MLP of ``hidden_sizes``
   with ReLU and dropout ``dropout`` and a sigmoid output reads one step's state and predicts the success of its
   episode. It is trained on the steps of that folder's rollouts with a weighted binary cross-entropy (a failed step
   weighs ``1 / (weight_ratio - 1)``, a successful one that plus 1), AdamW at ``lr`` with ``weight_decay``,
   ``batch_size`` steps, ``epochs`` epochs. After every epoch the step-wise cross-entropy on the cross-validation
   rollouts is measured, and the classifier keeps its epoch with the lowest one.
3. The classifier with the lowest cross-validation loss is chosen (the official sweep's train x cross_val choice). A
   folder whose rollouts all succeeded or all failed trains no classifier and is recorded as skipped.
4. Score. A demonstration's (and a rollout's) score is the chosen classifier's mean prediction over its steps. The
   threshold is the mean score of the chosen classifier's own training rollouts; the official filter keeps the
   demonstrations above it (``curation.keep.rule: threshold``).

Guards (``tmg.core.rollouts.check_rollouts``): rollouts of the test split are refused, and so are rollouts of a policy
that was not trained on the uncurated dataset of the candidate set (``context["base_dataset"]``). The state columns of
the rollouts and of the demonstrations must be the same keys in the same order: both come from ``curation.state_groups``
/ ``rollouts.state_groups`` of the task, and the keys stored with the rollouts are checked.

The record (``Scores.about``) lists every classifier (folder, successes and episodes, kept epoch, cross-validation loss,
or why it was skipped), the chosen one, and the scene files the rollouts were played on (``scene_files``). The scene
file must not be the one whose validation scenes select the final checkpoint: the curator cannot know that file, so
this is checked by reading ``scene_files``.

Differences from the official code: the input is the state keys above (the official robomimic format feeds the action,
optionally with the object observation). Needs torch (CPU is enough; ``curation.threads`` caps the threads).
"""
from __future__ import annotations

from collections.abc import Mapping
from itertools import pairwise
from pathlib import Path

import numpy as np

from tmg.core.rollouts import Rollout, check_rollouts, read_rollouts
from tmg.data.curation.base import CurationError, DemoTable, Scores, torch_setup


def load_rollouts(folder, state_keys: list[str], base_dataset: str | None) -> list[Rollout]:
    """The recorded episodes of one evaluation output folder, checked against the demonstrations' state keys, the split
    and the dataset of the policy (``check_rollouts``).

    Raises:
        CurationError: a rollout was recorded with other state keys, is of the test split, or comes from a policy trained
            on another dataset than ``base_dataset``.
    """
    episodes = read_rollouts(Path(folder))
    wrong = next((r for r in episodes if r.keys != list(state_keys)), None)
    if wrong is not None:
        raise CurationError(f"{folder}: rollouts were recorded with the state keys {wrong.keys}, the demonstrations use "
                            f"{list(state_keys)}; record them with the same state groups")
    try:
        check_rollouts(Path(folder), episodes, dataset=base_dataset)
    except ValueError as error:
        raise CurationError(str(error)) from error
    return episodes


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

    def __init__(self, *, rollouts: Mapping, classifier: Mapping, seed: int, device: str = "auto", threads: int | None = None,
                 base_dataset: str | None = None):
        self.threads = None if threads is None else int(threads)
        self.rollouts = {k: [str(p) for p in (rollouts.get(k) or [])] for k in ("train", "cross_val")}
        self.classifier = dict(classifier)
        if float(self.classifier["weight_ratio"]) <= 1.0:
            raise CurationError(f"curation.classifier.weight_ratio must be above 1, got {self.classifier['weight_ratio']}")
        self.seed, self.device = int(seed), str(device)
        self.base_dataset = None if base_dataset is None else str(base_dataset)

    @classmethod
    def from_config(cls, cfg: Mapping, *, seed: int, context: Mapping | None = None) -> DemoScore:
        return cls(rollouts=cfg["rollouts"], classifier=cfg["classifier"], seed=seed, device=str(cfg.get("device", "auto")),
                   threads=cfg.get("threads"), base_dataset=(context or {}).get("base_dataset"))

    def describe(self) -> dict:
        return {"type": "demo_score", "rollouts": self.rollouts, "classifier": self.classifier, "seed": self.seed,
                "base_dataset": self.base_dataset}

    def _model(self, dim: int):
        from torch import nn

        sizes = [dim, *(int(h) for h in self.classifier["hidden_sizes"])]
        layers = []
        for a, b in pairwise(sizes):
            layers += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(float(self.classifier["dropout"]))]
        return nn.Sequential(*layers, nn.Linear(sizes[-1], 1), nn.Sigmoid())

    def _train(self, episodes: list[Rollout], cross, device, seed: int):
        """Step 2 for one checkpoint: ``(model at its best epoch, best epoch, cross-validation loss, score of every
        training rollout)``. ``cross`` is ``(states, labels)`` of the cross-validation steps on ``device``."""
        import torch
        from torch.nn import functional as F

        x, y, episode = step_rows(episodes)
        torch.manual_seed(seed)
        generator = torch.Generator().manual_seed(seed)
        model = self._model(x.shape[1]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(self.classifier["lr"]),
                                      weight_decay=float(self.classifier["weight_decay"]))
        x_t, y_t = torch.as_tensor(x, device=device), torch.as_tensor(y, device=device)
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
                cross_loss = float(F.binary_cross_entropy(model(cross[0]).squeeze(1), cross[1]))
            if cross_loss < best_loss:
                best_loss, best_epoch = cross_loss, epoch
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            rollout_scores = mean_by_group(model(x_t).squeeze(1).cpu().numpy(), episode, len(episodes))
        return model, best_epoch, best_loss, rollout_scores

    def scores(self, table: DemoTable) -> Scores:
        import torch

        device = torch_setup(self.device, self.threads)
        if not self.rollouts["train"] or not self.rollouts["cross_val"]:
            raise CurationError("curation.rollouts.train (one evaluation output folder per checkpoint) and "
                                "curation.rollouts.cross_val (the last checkpoint's) must each list at least one folder "
                                "recorded with rollouts.record=true")
        cross_episodes = [r for folder in self.rollouts["cross_val"]
                          for r in load_rollouts(folder, table.state_keys, self.base_dataset)]
        xc, yc, _ = step_rows(cross_episodes)
        demo_states = [np.asarray(s, dtype=np.float32).reshape(len(s), -1) for s in table.states]
        if demo_states[0].shape[1] != xc.shape[1]:
            raise CurationError(f"rollout states have {xc.shape[1]} columns, demonstration states {demo_states[0].shape[1]}")
        cross = (torch.as_tensor(xc, device=device), torch.as_tensor(yc, device=device))
        classifiers, best = [], None
        scene_files = {r.meta.get("resets", "") for r in cross_episodes}
        for i, folder in enumerate(self.rollouts["train"]):
            episodes = load_rollouts(folder, table.state_keys, self.base_dataset)
            successes = int(sum(r.success for r in episodes))
            entry = {"folder": folder, "successes": successes, "episodes": len(episodes)}
            scene_files |= {r.meta.get("resets", "") for r in episodes}
            classifiers.append(entry)
            if successes in (0, len(episodes)):
                entry["skipped"] = "its rollouts hold one outcome only"
                continue
            model, epoch, loss, rollout_scores = self._train(episodes, cross, device, self.seed + i)
            entry.update(epoch=epoch, cross_val_loss=round(loss, 6), threshold=round(float(rollout_scores.mean()), 6))
            print(f"[tmg] demo_score classifier {i} ({folder}): {successes}/{len(episodes)} successes, epoch {epoch}, "
                  f"cross-validation loss {loss:.4f}", flush=True)
            if best is None or loss < best[1]:
                best = (i, loss, model, float(rollout_scores.mean()))
        if best is None:
            raise CurationError(f"no classifier could be trained: every folder of curation.rollouts.train holds one outcome "
                                f"only ({[(c['successes'], c['episodes']) for c in classifiers]}); a classifier needs both")
        chosen, _loss, model, threshold = best
        with torch.no_grad():
            lengths = [len(s) for s in demo_states]
            demo_steps = model(torch.as_tensor(np.concatenate(demo_states), device=device)).squeeze(1).cpu().numpy()
        values = mean_by_group(demo_steps, np.repeat(np.arange(len(demo_states)), lengths), len(demo_states))
        return Scores(values=values, threshold=threshold,
                      about={"classifiers": classifiers, "chosen": chosen, "chosen_folder": self.rollouts["train"][chosen],
                             "cross_val": {"successes": int(sum(r.success for r in cross_episodes)), "episodes": len(cross_episodes)},
                             "scene_files": sorted(scene_files - {""}), "state_dim": int(xc.shape[1]), "device": str(device)})
