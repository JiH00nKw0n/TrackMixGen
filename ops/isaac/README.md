# `ops/isaac/`: Isaac server (docker images, Isaac Lab generators)

| Script | What it does |
|---|---|
| `rebuild.sh` | Scheduler of the Soft/Dex image pools (both image sizes, corrected first frame): one pool per free GPU, RAM-gated, in the order of `jobs.txt`; datasets checked by `verify_dataset.py`. |
| `verify_dataset.py <dataset folder>` | Checks a regenerated dataset pair (image, image_highres): first-frame continuity, states present, the same demos. |
| `dev_lane.sh <lane> <job id> ...` | Generation with the Arena assets of LightWheel's dev endpoint (`LW_API_ENDPOINT`), one lane per GPU. |
| `train_queue_v8.sh` | The evaluation queue: BC-RNN baseline and SkillMix runs on the regenerated 128x128 datasets, RAM-gated. |
| `hf_ckpt/ckpt_fetch.sh` | Brings the runs trained on Kakao from the Hub into their run folders (size and sha256 checked), so the queue only validates and tests them. |
| `hf_ckpt/hub.py` | Hub transfers inside the train image (token from `HF_TOKEN_PATH`): upload, listed, complete, fetch. |
| `hf_ckpt/keep_selected/keep_batch.sh`, `hf_keep_selected.py` | Keeps only the selected checkpoint of every tested run in the checkpoint repositories (plan, then apply; one commit per run). |
| `hf_upload/hf_upload_datasets.py` | Uploads the Soft/Dex datasets to the private dataset repositories, one folder per upload, read back. |
| `outage/outage_20261203/` | Record of the server move on 2026-12-03: `hold.sh` (no new work), `upload_stop_at_boundary.sh` and `policy_upload_stop.sh`, `stop.sh` and `fixup.sh` (stop and mark the stopped work), `restart.sh`, `verify.sh`, `scheduler.sh` (the steps at fixed times); `common.sh` holds the shared paths. |
