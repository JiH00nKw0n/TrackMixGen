#!/bin/bash
export TMG_HOME="${TMG_HOME:?set TMG_HOME to the work folder of this server, ops/README.md}"
# 2026-12-03 (coordinator): the finished π0.5 Soft/Dex runs (trained on Kakao, evaluated on Isaac) go to the Hub once each:
# hub.py upload Mayfull/softdex-policy-ckpts model pi05/<task>/<label>/seed<seed> <run folder>; hub_targets.json sends it to the
# PUBLIC Mayfull/softdex-policy-ckpts-public after the secret scan (hub.py); hub.py reads it back and writes HUB_UPLOADED.json.
# Label: official (method none), skillmix, skillmix_nearest. A run qualifies when train_result.json and SELECTED.json exist, SELECTED.json
# is at least SETTLE seconds old and no tmg process names the run. One attempt per run (state/<key>.done or .failed); a done
# run gets its uploaded.txt line in the queue's format. Then (user 12/3: "mimicgen cp-gen이랑 동일하게") pi05sd_verify_delete.py
# checks the upload against the Hub as hf_ckpt_mover.py does and only then removes the run's checkpoints/ (state/<key>.deleted);
# a failed check deletes nothing (state/<key>.keep). No ssh. Every 15 minutes; ends when no π0.5 lane is left and nothing is pending.
B="$TMG_HOME"; Q=$B/softdex_1202; L=$B/logs/pi05_softdex; ST=$L/upload_state; R=$B/tmg_data/runs
CKPT_REPO=Mayfull/softdex-policy-ckpts; SETTLE=600; POLL=900
mkdir -p $ST
say() { echo "$(date -Is) pi05 upload: $*" >> $L/queue_status.txt; }
say "uploader start pid $$"
while :; do pending=0
  for run in $R/{softmimicgen,dexmimicgen}/*/ours/*/*/hub_twosize*/image_highres/pi05/seed2026[0-9][0-9]; do [ -d $run ] || continue
    IFS=/ read gen task scene sel method generation obs pol seeddir <<< "${run#$R/}"; seed=${seeddir#seed}
    label=$([ $method = none ] && echo official || echo $method); key=pi05.$gen.$task.$label.seed$seed
    [ -f $ST/$key.done ] || [ -f $ST/$key.failed ] && continue
    pending=1
    [ -f $run/train_result.json ] && [ -f $run/SELECTED.json ] || continue
    [ $(( $(date +%s) - $(stat -c %Y $run/SELECTED.json) )) -ge $SETTLE ] || continue
    ps -eww -o args= | grep -v grep | grep -q -e "$run" -e "task=$task .*selection=$sel method=$method .*seed=$seed" && continue
    say "$key uploading $run -> $CKPT_REPO/pi05/$task/$label/seed$seed (hub_targets: public, secret scan first)"
    if ( source $B/setup/env.sh train > /dev/null 2>&1; export HF_HOME=$Q/hf_home HF_TOKEN_PATH=$Q/hf_home/no_token_file HF_XET_CHUNK_CACHE_SIZE_BYTES=0 HF_HUB_DISABLE_PROGRESS_BARS=1
         python -I $Q/hub.py upload $CKPT_REPO model pi05/$task/$label/seed$seed $run ) > $L/upload_$key.log 2>&1 < /dev/null; then
      repo=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['repo'])" $run/HUB_UPLOADED.json)
      echo "$(date -Is) $run $(du -sb $run/checkpoints | cut -f1) bytes of checkpoints; sizes and sha256 in $run/HUB_UPLOADED.json; on the Hub: $repo/pi05/$task/$label/seed$seed" >> $Q/uploaded.txt
      touch $ST/$key.done; say "$key uploaded and verified: $repo/pi05/$task/$label/seed$seed ($(grep -m1 'secret scan' $L/upload_$key.log))"
      if ( source $B/setup/env.sh train > /dev/null 2>&1; export HF_HOME=$Q/hf_home HF_TOKEN_PATH=$Q/hf_home/no_token_file HF_HUB_DISABLE_PROGRESS_BARS=1
           python -I $L/pi05sd_verify_delete.py $run ) > $L/delete_$key.log 2>&1 < /dev/null; then touch $ST/$key.deleted; say "$key local checkpoints removed: $(tail -1 $L/delete_$key.log)"
      else touch $ST/$key.keep; say "$key local checkpoints KEPT: $(tail -1 $L/delete_$key.log | cut -c1-200)"; fi
    else touch $ST/$key.failed; say "$key UPLOAD FAILED (upload_$key.log): $(tail -1 $L/upload_$key.log | cut -c1-200)"; fi
  done
  [ $pending = 0 ] && ! pgrep -f "pi05sd_lane.sh" > /dev/null && { say "uploader ends: nothing pending, no lane left"; exit 0; }
  sleep $POLL
done
