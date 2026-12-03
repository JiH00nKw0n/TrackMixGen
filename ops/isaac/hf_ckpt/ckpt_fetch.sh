#!/bin/bash
export TMG_HOME="${TMG_HOME:?set TMG_HOME to the work folder of this server, ops/README.md}"
# 2026-12-02: brings the runs trained on Kakao from the Hub (Mayfull/softdex-policy-ckpts, <policy>/<task>/<label>/seed<seed>)
# into their run folders here, so the training queue only validates and tests them. Every POLL seconds one listing call
# finds the paths whose upload is complete; each is downloaded once into its run folder, checked (size and sha256 against
# the Hub's listing) and marked steps/ckpt_<id>_seed<seed>.verified (bc_rnn; other policies: ckpt_<policy>_<id>_seed<seed>),
# which the queue waits for. A failed download leaves .failed and is not tried again. A jobs line (read again each round):
# <id> <generator> <task> <selection> <method> <generation> <label on the Hub>. The token is mounted read-only into the
# container and read by huggingface_hub only.
W="$TMG_HOME"; H=$W/rebuild_1130; D=$W/tmg_data; U=$H/hf_ckpt; POLL=1200
# 2026-12-03 (user: private storage nearly full): new runs go to the public repo; runs already uploaded stay in the private one.
REPOS="Mayfull/softdex-policy-ckpts Mayfull/softdex-policy-ckpts-public"
mkdir -p $U/logs; log() { echo "$(date -Is) checkpoints: $*" >> $H/status.txt; }
hub() { docker run --rm --cpus 4 --memory 16g -u $(id -u):$(id -g) --entrypoint python -e HOME=/tmp -e HF_HOME=/tmp/hf_home -e HF_TOKEN_PATH=/run/hf_token \
    -e HF_XET_CHUNK_CACHE_SIZE_BYTES=0 -e HF_HUB_DISABLE_TELEMETRY=1 -e HF_HUB_DISABLE_PROGRESS_BARS=1 -e PYTHONUNBUFFERED=1 \
    -v $W/.hf_token:/run/hf_token:ro -v $D:/data -v $U:/code:ro tmg/train:latest -I /code/hub.py "$@" < /dev/null; }
echo $$ > $U/ckpt_fetch.pid; log "fetcher v3 started pid $$ (one listing of each of $REPOS every $((POLL / 60)) minutes)"
while :; do
  for REPO in $REPOS; do c=$U/complete_${REPO#Mayfull/}.txt
  hub complete $REPO model "" > $c 2> $U/logs/listing_${REPO#Mayfull/}.err || log "listing of $REPO failed (logs/listing_${REPO#Mayfull/}.err); next round in $((POLL / 60)) minutes"
  for policy in bc_rnn diffusion_policy pi05; do obs=image; [ $policy = pi05 ] && obs=image_highres    # pi05: 224x224 data (12-03)
    while read -r id gen task sel method generation label; do case "$id" in ''|\#*) continue;; esac
      for path in $(grep "^$policy/$task/$label/seed" $c); do seed=${path##*/seed}
        key=${id}_seed$seed; [ $policy = bc_rnn ] || key=${policy}_$key
        [ -f $H/steps/ckpt_$key.verified ] || [ -f $H/steps/ckpt_$key.failed ] && continue
        run=runs/$gen/$task/ours/$sel/$method/$generation/$obs/$policy/seed$seed
        if [ -f $D/$run/train_result.json ] && [ ! -f $D/$run/FETCHED.json ]; then continue; fi          # a run trained here
        if hub fetch $REPO model $path /data/$run > $U/logs/fetch_$key.log 2>&1 && [ -f $D/$run/train_result.json ]; then
          touch $H/steps/ckpt_$key.verified; log "$key: $(tail -1 $U/logs/fetch_$key.log | cut -c1-160)"
        else touch $H/steps/ckpt_$key.failed; log "$key FETCH FAILED (hf_ckpt/logs/fetch_$key.log): $(tail -1 $U/logs/fetch_$key.log | cut -c1-200)"; fi
      done
    done < $U/jobs.txt
  done
  done
  cat $U/complete_*.txt > $U/complete.txt 2> /dev/null
  [ -f $U/stop ] && break
  sleep $POLL
done
