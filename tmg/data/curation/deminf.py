"""DemInf (``curation.type: deminf``): score a demonstration by the mutual information between its states and actions.

Hejna et al., "Robot Data Curation with Mutual Information Estimators" (RSS 2025), official code
jhejna/demonstration-information. Ported from its robomimic state pipeline (``configs/quality/vae_robomimic_state.py``,
``scripts/quality/quality_estimators.py::ksg_estimator``); the values named below are the keys of the ``curation`` block
and the committed file holds the official ones.

1. Normalize the state columns and the action columns of the candidates to zero mean and unit variance.
2. Train two beta-VAEs on single steps, one on states and one on actions (``vae``: an MLP encoder and decoder of
   ``hidden`` units, latent sizes ``state_z_dim`` and ``action_z_dim``, loss = squared error summed over the columns +
   ``beta`` * KL, Adam at ``lr`` for ``steps`` updates of ``batch_size``). A step is encoded by the latent mean.
3. KSG estimate (``ksg``). Take a random batch of ``batch_size`` steps from all candidates. For step i, with the
   distance between two steps the larger of their state-latent and action-latent L2 distances, let ``eps_k`` be the
   distance to its k-th nearest step of the batch, and ``n_s``, ``n_a`` the number of steps (itself included) closer than
   ``eps_k`` in state latents and in action latents alone. The step's score is ``-mean_k [digamma(n_s) + digamma(n_a)]``
   over ``ks``: when states determine actions, the steps near i in the joint space are few among those near it in each
   space alone, the counts are small and the score is high. ``passes`` passes are made over a random
   ``1 - discard_fraction`` of the steps each (official robomimic config: 4 passes, nothing discarded). The estimate
   depends on the batch size, so with ``drop_remainder`` a last batch shorter than ``batch_size`` is not scored.
4. The step scores of all passes are clipped to their ``clip_percentiles`` percentiles and standardized
   (``standardize``); a demonstration's score is the mean of its steps' standardized scores.

DemInf has no threshold of its own (the paper filters a chosen fraction), so it goes with ``curation.keep.rule: top``.

Differences from the official code: PyTorch instead of JAX; the states are the task's low-dimensional state keys for
every policy (the official robomimic image pipeline trains image VAEs); batches are a random permutation of the steps
instead of the official shuffle buffer. Needs torch (CPU is enough; ``curation.threads`` caps the threads).
"""
from __future__ import annotations

from collections.abc import Mapping
from itertools import pairwise

import numpy as np

from tmg.data.curation.base import CurationError, DemoTable, Scores, torch_setup

STD_FLOOR = 1e-6                                   # a constant column is left at zero instead of divided by zero


def normalize(x: np.ndarray) -> np.ndarray:
    """Columns to zero mean and unit variance (constant columns to zero)."""
    x = np.asarray(x, dtype=np.float32)
    std = x.std(axis=0)
    return (x - x.mean(axis=0)) / np.where(std < STD_FLOOR, 1.0, std)


def standardize(scores: np.ndarray, clip_percentiles) -> np.ndarray:
    """Step 4's normalization of the step scores of all passes together, as the official ``estimate_quality``: clip to
    the ``clip_percentiles`` (low, high) percentiles, then zero mean and unit variance."""
    low, high = (float(np.percentile(scores, float(q))) for q in clip_percentiles)
    clipped = np.clip(scores, low, high)
    return (clipped - clipped.mean()) / clipped.std()


def ksg_scores(z_state, z_action, ks) -> np.ndarray:
    """Step 3 of the module docstring on one batch: ``(B,)`` scores from the latents ``(B, d_s)`` and ``(B, d_a)``
    (torch tensors)."""
    import torch

    exact = "donot_use_mm_for_euclid_dist"                                    # the default mode leaves a nonzero diagonal
    d_state = torch.cdist(z_state, z_state, compute_mode=exact)
    d_action = torch.cdist(z_action, z_action, compute_mode=exact)
    joint = torch.maximum(d_state, d_action)
    eps = torch.sort(joint, dim=-1).values[:, list(ks)]                      # (B, K): k-th nearest, index 0 is the step itself
    n_state = (d_state[:, :, None] < eps[:, None, :]).sum(dim=1)             # (B, K), counts the step itself (distance 0)
    n_action = (d_action[:, :, None] < eps[:, None, :]).sum(dim=1)
    return -(torch.digamma(n_state.double()) + torch.digamma(n_action.double())).mean(dim=-1)


def train_vae(x: np.ndarray, *, z_dim: int, hidden, beta: float, lr: float, steps: int, batch_size: int, generator, device,
              label: str = "vae", log_every: int = 5000):
    """Step 2: a beta-VAE fitted on the rows of ``x``; returns the encoder as ``encode(rows) -> latent means``. Prints the
    loss every ``log_every`` updates under ``label``."""
    import torch
    from torch import nn

    def mlp(sizes):
        layers = []
        for a, b in pairwise(sizes):
            layers += [nn.Linear(a, b), nn.ReLU()]
        return nn.Sequential(*layers)

    hidden = [int(h) for h in hidden]
    dim = x.shape[1]
    encoder = nn.Sequential(mlp([dim, *hidden]), nn.Linear(hidden[-1], 2 * z_dim)).to(device)
    decoder = nn.Sequential(mlp([z_dim, *hidden]), nn.Linear(hidden[-1], dim)).to(device)
    optimizer = torch.optim.Adam([*encoder.parameters(), *decoder.parameters()], lr=float(lr))
    data = torch.as_tensor(x, dtype=torch.float32, device=device)
    for step in range(int(steps)):
        rows = data[torch.randint(len(data), (int(batch_size),), generator=generator).to(device)]
        mean, logvar = encoder(rows).chunk(2, dim=-1)
        z = mean + torch.exp(0.5 * logvar) * torch.randn(mean.shape, generator=generator).to(device)
        reconstruction = ((decoder(z) - rows) ** 2).sum(dim=-1).mean()
        kl = (0.5 * (-logvar - 1.0 + logvar.exp() + mean ** 2).sum(dim=-1)).mean()
        optimizer.zero_grad()
        (reconstruction + float(beta) * kl).backward()
        optimizer.step()
        if (step + 1) % int(log_every) == 0 or step + 1 == int(steps):
            print(f"[tmg] deminf {label} VAE: update {step + 1}/{int(steps)}, reconstruction {float(reconstruction.detach()):.4f}, "
                  f"KL {float(kl.detach()):.4f}", flush=True)
    encoder.eval()

    def encode(rows):
        with torch.no_grad():
            return encoder(rows).chunk(2, dim=-1)[0]

    return encode, data


class DemInf:
    """The curator of the module docstring."""

    def __init__(self, *, vae: Mapping, ksg: Mapping, seed: int, device: str = "auto", threads: int | None = None):
        self.vae, self.ksg = dict(vae), dict(ksg)
        self.threads = None if threads is None else int(threads)
        self.ks = [int(k) for k in self.ksg["ks"]]
        self.seed, self.device = int(seed), str(device)
        if int(self.ksg["batch_size"]) <= max(self.ks) + 1:
            raise CurationError(f"curation.ksg.batch_size {self.ksg['batch_size']} must exceed the largest k ({max(self.ks)}) + 1")

    @classmethod
    def from_config(cls, cfg: Mapping, *, seed: int, context: Mapping | None = None) -> DemInf:
        return cls(vae=cfg["vae"], ksg=cfg["ksg"], seed=seed, device=str(cfg.get("device", "auto")), threads=cfg.get("threads"))

    def describe(self) -> dict:
        return {"type": "deminf", "vae": self.vae, "ksg": self.ksg, "seed": self.seed}

    def scores(self, table: DemoTable) -> Scores:
        import torch

        device = torch_setup(self.device, self.threads)
        generator = torch.Generator().manual_seed(self.seed)
        torch.manual_seed(self.seed)                                          # network initialization
        lengths = np.array([len(s) for s in table.states])
        demo_of_step = np.repeat(np.arange(len(table)), lengths)
        states = normalize(np.concatenate([np.asarray(s).reshape(len(s), -1) for s in table.states]))
        actions = normalize(np.concatenate([np.asarray(a).reshape(len(a), -1) for a in table.actions]))
        if len(states) != len(actions):
            raise CurationError(f"{len(states)} state rows and {len(actions)} action rows: a demonstration's states and "
                                f"actions differ in length")
        common = {k: self.vae[k] for k in ("hidden", "beta", "lr", "steps", "batch_size")}
        print(f"[tmg] deminf: {len(table)} demonstrations, {len(states)} steps, state {states.shape[1]} and action "
              f"{actions.shape[1]} columns, device {device}, threads {torch.get_num_threads()}", flush=True)
        encode_s, data_s = train_vae(states, z_dim=int(self.vae["state_z_dim"]), generator=generator, device=device,
                                     label="state", **common)
        encode_a, data_a = train_vae(actions, z_dim=int(self.vae["action_z_dim"]), generator=generator, device=device,
                                     label="action", **common)
        z_s, z_a = encode_s(data_s), encode_a(data_a)
        batch = int(self.ksg["batch_size"])
        keep_steps = round((1.0 - float(self.ksg["discard_fraction"])) * len(states))
        step_index, step_score = [], []
        for _ in range(int(self.ksg["passes"])):
            order = torch.randperm(len(states), generator=generator)[:keep_steps]
            for start in range(0, len(order), batch):
                idx = order[start:start + batch]
                if len(idx) < batch and (self.ksg["drop_remainder"] or len(idx) <= max(self.ks) + 1):
                    continue                                                  # the estimate depends on the batch size
                on_device = idx.to(device)
                step_score.append(ksg_scores(z_s[on_device], z_a[on_device], self.ks).cpu().numpy())
                step_index.append(idx.numpy())
        if not step_score:
            raise CurationError(f"no full KSG batch: {keep_steps} steps per pass, curation.ksg.batch_size {batch}")
        step_index, step_score = np.concatenate(step_index), standardize(np.concatenate(step_score), self.ksg["clip_percentiles"])
        total, count = np.zeros(len(table)), np.zeros(len(table))
        np.add.at(total, demo_of_step[step_index], step_score)
        np.add.at(count, demo_of_step[step_index], 1)
        if np.any(count == 0):
            raise CurationError(f"{np.count_nonzero(count == 0)} demonstrations had no step in any KSG batch; raise "
                                f"curation.ksg.passes or lower curation.ksg.discard_fraction")
        return Scores(values=total / count, about={"steps": len(states), "state_dim": int(states.shape[1]),
                                                   "action_dim": int(actions.shape[1]), "device": str(device)})
