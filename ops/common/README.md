# `ops/common/`

| Script | What it does |
|---|---|
| `run_pi05_base.sh <generator> <task> <baseline\|ours> <gpu> <first port>` | π0.5 recipe of 2026-12-01 (lerobot/pi05_base, 30,000 updates, the defaults of `configs/experiment/policy/pi05.yaml`) on a generator's published 224x224 datasets through `scripts/task_policy_pipeline.sh`. The generation comes from `make print-hub-highres GENERATOR METHOD KIND` (`OURS_METHOD`, `OURS_SELECTION` for the SkillMix variant, e.g. `skillmix_nearest` with `nearest`). Isaac Lab generators are only trained (`EVALUATE=0`). Needs `REV` (the checkout `$TMG_HOME/TrackMixGen_pi05base_<REV>`), `SEED`; `CLUSTER` (default `kakao`). |
| `secret_scan.py <file or folder> ...` | Secret scan before an upload to a public repository: Hugging Face tokens, keyed secrets, authorization headers, private keys, IPv4 addresses, URLs with keys, `.env` lines, the values of `$TMG_HOME/.env`, and forbidden file names. Exit 1 with the hits (values masked). |
