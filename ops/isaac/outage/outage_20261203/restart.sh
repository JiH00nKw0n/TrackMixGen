#!/bin/bash
# Outage step 5: start everything again, lanes first (they resume their pools; a partial chunk is cleared and run again),
# then the evaluation queue, the checkpoint receiver and the dataset upload (verified records are skipped).
. $(dirname $0)/common.sh; t=$(date +%m%d%H%M)
[ -f $H/steps/outage_hold.running ] && mv $H/steps/outage_hold.running $SUP/outage_hold.running.$t
[ -f $H/hf_ckpt/stop ] && mv $H/hf_ckpt/stop $H/hf_ckpt/stop.outage_$t
cd $H
# lanes: only those with an unfinished job (A: bddev_official; B: bddev_skillmix). AFTER_LANE empty: no waiting order now.
# lane A (bddev_official pool) is NOT restarted (coordinator 2026-12-03): the runner would delete its four unfinished chunks
# (clear_partial_chunk). Their records and generated.hdf5 stay until the user decides: partial chunks or a new pool.
sleep 20
[ -f $H/steps/bddev_skillmix.complete ] || { AFTER_LANE= nohup setsid $H/dev_lane.sh B bddev_skillmix >> $H/logs/dev_lane_B.log 2>&1 < /dev/null & }
sleep 20
cd "$HOME"; nohup setsid $H/train_queue.sh >> $H/logs/train_queue.log 2>&1 < /dev/null &
sleep 5
nohup setsid $H/hf_ckpt/ckpt_fetch.sh >> $H/hf_ckpt/logs/fetch_loop.log 2>&1 < /dev/null &
# policy-checkpoint upload: not restarted (2026-12-03 05:13 check: uploader ALL_DONE 12-02 18:53, 39th group ALL_DONE 19:16, READMEs
# uploaded by readme_waiter; a restart would upload the READMEs again)
cd $H
docker run -d --rm --name jk_hf_upload_datasets --cpus 16 --memory 48g -u $(id -u):$(id -g) --entrypoint python \
  -e HOME=/tmp -e HF_HOME=/tmp/hf_home -e HF_TOKEN_PATH=/run/hf_token -e HF_XET_CHUNK_CACHE_SIZE_BYTES=0 -e HF_XET_HIGH_PERFORMANCE=1 -e HF_HUB_DISABLE_TELEMETRY=1 -e HF_HUB_DISABLE_PROGRESS_BARS=1 -e PYTHONUNBUFFERED=1 \
  -v $W/.hf_token:/run/hf_token:ro -v $D/datasets:/data/datasets:ro -v $H:/ops:ro -v $U/records:/out -v $U:/code:ro \
  tmg/train:latest /code/hf_upload_datasets.py /code/jobs_mw_first.jsonl < /dev/null > /dev/null
sleep 5; nohup docker logs -f jk_hf_upload_datasets > $U/upload_after_outage.log 2>&1 < /dev/null &
log "RESTARTED: lanes (unfinished jobs), train_queue.sh v6, ckpt_fetch.sh, policy-checkpoint uploader + readme_waiter, upload container (jobs_mw_first.jsonl, log hf_upload/upload_after_outage.log)"
sleep 60; . $O/verify.sh
