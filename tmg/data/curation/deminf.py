"""DemInf (``curation.type: deminf``): score a demonstration by the mutual information between its states and actions.

Hejna et al., "Robot Data Curation with Mutual Information Estimators" (RSS 2025), official code
jhejna/demonstration-information. Ported from its robomimic state pipeline (``configs/quality/vae_robomimic_state.py``,
``scripts/quality/quality_estimators.py::ksg_estimator``); the values named below are the keys of the ``curation`` block
and the committed file holds the official ones.

1. Normalize the state columns and the action columns of the candidates (``normalization``, per column ``gaussian``:
   zero mean and unit variance; ``bounds``: the column's minimum and maximum to -1 and 1; ``none``: as it is). The
   committed values are the official ``structure``: every state column gaussian except the gripper opening, which is
   left as it is, and every action column gaussian except the gripper command, which is scaled by its bounds.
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
every policy (the official robomimic image pipeline trains image VAEs), with both gripper finger positions where the
official state keeps the first; the normalization statistics are over every step (the official ones leave out each
episode's last step); batches are a random permutation of the steps instead of the official shuffle buffer. Needs
torch (CPU is enough; ``curation.threads`` caps the threads).
"""
from __future__ import annotations

from collections.abc import Mapping
from itertools import pairwise

import numpy as np

from tmg.data.curation.base import CurationError, DemoTable, Scores, torch_setup


def _divide_no_nan(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a / b`` per column with 0 where ``b`` is 0 (``tf.math.divide_no_nan``, as the official ``_normalize``): a constant
    column becomes zero instead of dividing by zero."""
    return np.divide(a, b, out=np.zeros_like(a), where=np.broadcast_to(b, a.shape) != 0)


def _gaussian(x: np.ndarray) -> np.ndarray:
    return _divide_no_nan(x - x.mean(axis=0), x.std(axis=0))


def _bounds(x: np.ndarray) -> np.ndarray:
    low, high = x.min(axis=0), x.max(axis=0)
    return 2.0 * _divide_no_nan(x - low, high - low) - 1.0


SCALERS = {"gaussian": _gaussian, "bounds": _bounds, "none": lambda x: x}     # the official NormalizationType values in use


def column_modes(spec: Mapping | None, width: int, keys: list[str] | None = None, widths: list[int] | None = None) -> list[str]:
    """The normalization mode of each of ``width`` columns from a ``normalization.state`` or ``.action`` block:
    ``default`` for every column, replaced for the columns of the observation keys named in ``keys`` (``{key: mode}``; the
    table's ``state_keys`` and ``state_widths`` say which columns those are) and for single columns in ``columns``
    (``[{index, mode}]``, negative indices from the end). No block: every column ``gaussian``.

    Raises:
        CurationError: an unknown mode, a key the table does not have, or a column index outside the table.
    """
    spec = dict(spec or {})
    modes = [str(spec.get("default", "gaussian"))] * int(width)
    by_key = dict(spec.get("keys") or {})
    if by_key:
        if keys is None or widths is None or sum(widths) != width:
            raise CurationError(f"normalization by observation key {sorted(by_key)} needs the table's key widths")
        unknown = sorted(set(by_key) - set(keys))
        if unknown:
            raise CurationError(f"normalization names the keys {unknown}, the table has {list(keys)}")
        start = 0
        for key, n in zip(keys, widths):
            if key in by_key:
                modes[start:start + n] = [str(by_key[key])] * n
            start += n
    for entry in spec.get("columns") or []:
        index = int(entry["index"])
        if not -width <= index < width:
            raise CurationError(f"normalization column {index} is outside the {width} columns")
        modes[index] = str(entry["mode"])
    wrong = sorted(set(modes) - set(SCALERS))
    if wrong:
        raise CurationError(f"normalization modes {wrong} unknown; known: {list(SCALERS)}")
    return modes


def normalize(x: np.ndarray, modes: list[str] | None = None) -> np.ndarray:
    """Step 1: every column of ``x`` by its mode (``column_modes``; None: all ``gaussian``), as the official
    ``openx.data.transforms._normalize``."""
    x = np.asarray(x, dtype=np.float32)
    modes = ["gaussian"] * x.shape[1] if modes is None else list(modes)
    if len(modes) != x.shape[1]:
        raise CurationError(f"{len(modes)} normalization modes for {x.shape[1]} columns")
    out = x.copy()
    for mode in set(modes):
        columns = [i for i, m in enumerate(modes) if m == mode]
        out[:, columns] = SCALERS[mode](x[:, columns])
    return out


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

    def __init__(self, *, vae: Mapping, ksg: Mapping, seed: int, device: str = "auto", threads: int | None = None,
                 normalization: Mapping | None = None):
        self.vae, self.ksg = dict(vae), dict(ksg)
        self.normalization = {k: dict((normalization or {}).get(k) or {}) for k in ("state", "action")}
        self.threads = None if threads is None else int(threads)
        self.ks = [int(k) for k in self.ksg["ks"]]
        self.seed, self.device = int(seed), str(device)
        if int(self.ksg["batch_size"]) <= max(self.ks) + 1:
            raise CurationError(f"curation.ksg.batch_size {self.ksg['batch_size']} must exceed the largest k ({max(self.ks)}) + 1")

    @classmethod
    def from_config(cls, cfg: Mapping, *, seed: int, context: Mapping | None = None) -> DemInf:
        return cls(vae=cfg["vae"], ksg=cfg["ksg"], seed=seed, device=str(cfg.get("device", "auto")), threads=cfg.get("threads"),
                   normalization=cfg.get("normalization"))

    def describe(self) -> dict:
        return {"type": "deminf", "vae": self.vae, "ksg": self.ksg, "normalization": self.normalization, "seed": self.seed}

    def scores(self, table: DemoTable) -> Scores:
        import torch

        device = torch_setup(self.device, self.threads)
        generator = torch.Generator().manual_seed(self.seed)
        torch.manual_seed(self.seed)                                          # network initialization
        lengths = np.array([len(s) for s in table.states])
        demo_of_step = np.repeat(np.arange(len(table)), lengths)
        states = np.concatenate([np.asarray(s).reshape(len(s), -1) for s in table.states])
        actions = np.concatenate([np.asarray(a).reshape(len(a), -1) for a in table.actions])
        states = normalize(states, column_modes(self.normalization["state"], states.shape[1], table.state_keys, table.state_widths))
        actions = normalize(actions, column_modes(self.normalization["action"], actions.shape[1]))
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
