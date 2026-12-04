# `ops/`: server operation scripts

The scripts that ran the experiments on the servers, kept in the repository so they are versioned with the code. They are
not part of the `tmg` package and no test runs them; each folder's README says what each script does. They run on the
server they are named after, from a copy in that server's work folder, as they did there.

| Folder | Content |
|---|---|
| `common/` | Tools for every server: the π0.5 driver on the published 224x224 datasets and the secret scan |
| `kakao/` | Kakao B200 pods: native environments, π0.5 lanes, Soft/Dex training queue, Hub staging and transfers |
| `isaac/` | Isaac server: Soft/Dex image pools, the dev-endpoint lanes, the evaluation queue, Hub transfers, the 2026-12-03 outage |
| `a100/` | A100: the prior-work baselines (top-up, Demo-SCORE, publishing, training queue, checkpoint and disk clean-up) |
| `bench/` | Benchmarks (`load/`: the dataset loading of `tmg train` before and after the threaded loader) |

Variables. No script holds a server path or a user name. Set them in the environment before a script runs:

- `TMG_HOME`: the work folder of the user on that server (the folder that holds the checkouts, `tmg_data`, the logs and
  `.env`). Every script that needs it stops at once with a message when it is not set.
- `NAS_OLD`, `NAS_NEW` (A100 `nas_delete.sh` only): the two NAS folders it empties.
- `LW_API_ENDPOINT` (Isaac `dev_lane.sh` only): LightWheel's dev endpoint.
- The user name of the process checks is `$(id -un)`.

Running from a checkout. A script runs from its place in a TrackMixGen checkout on the server (for example
`$TMG_HOME/TrackMixGen/ops/kakao/softdex_1202/hub.py`), not from a loose copy: the uploaders import the secret scanner
of that same checkout by their own location (`../../common/secret_scan.py`: `softdex_1202/hub.py`,
`hf_ckpt_upload/hf_ckpt_mover.py`, `hub_stage/nearest_rerender.sh`) and stop with a message when it is not there, so
an upload never runs without the scan. Files a script keeps next to itself (`softdex_1202/hub_targets.json`) are
placed there on the server; they are not in the repository.

Tokens. The Hugging Face token is read from `$TMG_HOME/.env` inside the Python process (or by `huggingface_hub` from
`HF_TOKEN_PATH`) and never printed. `common/secret_scan.py` checks every file before an upload to a public repository, and
`tests/unit/test_ops.py` runs it over this folder.
