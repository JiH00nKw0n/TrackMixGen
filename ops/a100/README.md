# `ops/a100/`: A100 (singularity images), the prior-work baselines (`topup_1201/`)

| Script | What it does |
|---|---|
| `train_q.sh` | One queue for the baseline policies on GPUs 6 and 7 (`baselines/train_queue_v3.txt`): interrupted runs resume first, at most one training per GPU, gated by `GPU_FREE_<g>` flags. |
| `gpu_watch.sh` | Every 5 minutes, local `nvidia-smi` only: writes `GPU_FREE_<g>` for a GPU with no other user's process and enough free memory. |
| `publish_lane.sh` | Per baseline dataset: publish the 84x84 file after its check, re-render at 224x224 (GPU 6 or 7), check and publish it. |
| `ds_base.sh <task> <gpu>` | Demo-SCORE base Diffusion Policy of a task (1,500 union demos), resumed from its newest checkpoint. |
| `demoscore_rollouts.sh <task> [gpu] [first port]` | Demo-SCORE step 3: the recorded rollouts of the base policy's checkpoints on a scene file of their own. |
| `ds_filter.sh <task>` | Demo-SCORE step 4 (CPU): the classifiers, the curated dataset and its check. |
| `ckpt_lane.sh`, `ckpt_upload.py` | Uploads the selected checkpoint of every tested run to the private checkpoint repository, reads it back, then removes the run's checkpoint data. |
| `cleanup2.sh` | Removes bulky duplicate dataset files only (each checked and logged; no folder removal). |
| `nas_delete.sh` | Empties the named folders of `$NAS_OLD` and `$NAS_NEW`, one at a time, logged. |
| `RESUME_NOTES_20261203.md` | Where each lane stood after the 2026-12-03 reboot. |

The three variants of `scripts/run_mimicgen_baseline.sh` on the A100 (`run_mimicgen_baseline_p.sh`, `run_baseline_2x.sh`,
`.run_baseline_port.sh`) are not kept: `PORT_BASE` and the log-folder suffix they added are `PORT_BASE` and `RUN_NAME` of
that script now.
