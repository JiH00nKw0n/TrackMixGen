# `ops/kakao/`: Kakao B200 pods (native environments, no containers)

| Script | What it does |
|---|---|
| `setup/install.sh` | Installs the native environments (`train`, `robosuite`, `cpgen`, the `sysgl` GL libraries, CUDA 12.8) and the pinned source checkouts under `$TMG_HOME`. |
| `setup/env.sh [train\|robosuite\|cpgen\|openpi]` | Sourced: caches, `TMG_NATIVE_ROOT`, `TMG_DATA_ROOT` and the chosen environment (EGL rendering for the simulators). |
| `pi05_30k_hr/vla_lane5.sh` | One π0.5 lane: takes the items of an items file in order, each claimed with `mkdir` so no item runs twice; runs `common/run_pi05_base.sh` per item. |
| `pi05_softdex/pi05sd_lane.sh` | A lane of the π0.5 Soft/Dex queue (trained here, evaluated on Isaac), with the same claim rule. |
| `pi05_softdex/pi05sd_upload.sh` | Uploads each finished π0.5 Soft/Dex run once (`softdex_1202/hub.py`), every 15 minutes. |
| `pi05_softdex/pi05sd_verify_delete.py` | After an upload: checks every file against the Hub, then removes the local checkpoints and logs the deletion. |
| `hf_ckpt_upload/hf_ckpt_mover.py` | Moves finished π0.5 checkpoints (MimicGen, CP-Gen under `cpgen/`) to the checkpoint repository, verifies them file by file, then frees the disk. Path `<task>/<kind>/seed<seed>`, the kind from `KINDS` per (generator, selection, method, generation): `baseline` (hub_baseline_highres; CP-Gen hub_rerender_baseline), `official_regen` (hub_baseline_highres_regen), `skillmix` (hub_highres; CP-Gen hub_rerender), `skillmix_nearest` (hub_highres_nearest; CP-Gen skillmix_nearest on hub_rerender); anything else `<selection>-<method>-<generation>`. |
| `softdex_1202/queue.sh <policy> <gpu> <checkout> <jobs file>` | Trains the Soft/Dex policies of one policy class on one GPU and hands each run to the Hub; queues on two nodes share `state/`. |
| `softdex_1202/hub.py` | Hub transfers of the Soft/Dex work (upload, listed, fetch); a public target is written only after the secret scan. |
| `softdex_1202/softdex_prune.py` | Removes the training-state files of finished Soft/Dex runs, every 10 minutes, one log line per deletion. |
| `regen_st3_1202/vla_swap_tasks.sh <task> ...` | Replaces the official 224x224 datasets the π0.5 baseline lanes read by the regenerated files on the Hub (size and sha256 checked). |
| `hub_stage/cpgen_hr_fetch.sh` | Downloads the CP-Gen 224x224 datasets once each into a staging folder (size and sha256 against the Hub). |
| `hub_stage/place_cpgen.sh` | Moves each verified staged CP-Gen file into its dataset path, so `tmg dataset` downloads nothing. |
| `hub_stage/resets_fetch.sh` | Fetches the CP-Gen evaluation scenes this server lacks (md5 checked) into `tmg_data/resets`. |
| `hub_stage/nearest_rerender.sh` | Renders the MimicGen skillmix_nearest datasets (Square, Stack Three) again at 224x224 by exact state replay and uploads them to the public `-highresolution` repository after the secret scan. |
