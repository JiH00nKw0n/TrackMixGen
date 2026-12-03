#!/bin/bash
export TMG_HOME="${TMG_HOME:?set TMG_HOME to the work folder of this server, ops/README.md}"
# 2026-12-03 (user: "노드 1 6,7에서 DP나 bc-rnn이 다 돌면 VLA로 자연스럽게 넘어가게 배분해줘"): one lane of the π0.5 Soft/Dex
# queue (replaces the single-GPU pi05sd_queue.sh). Lanes share the item list and claim each item with mkdir in
# claims_pi05sd/ (atomic on GPFS), so no item runs twice and the order stays: rope official, rope ours, towel official,
# towel ours, microwave official, microwave ours, pick_place official, pick_place ours (skillmix_nearest; 4th field ->
# OURS_METHOD). Seed 202601, pi05_base recipe, code 54fe1d1, training only (Isaac evaluates).
# A lane first waits until WAIT_PID has exited (node1 GPU 6: the Soft/Dex DP queue; GPU 7: the run already training), then
# starts each claimed item when its GPU has NEED_MIB free and the disk MIN_DISK_GB (every 5 minutes). The lane's first run
# is watched by loss_watch.sh (falling loss by 2,000 updates). Ports are fixed per item (28400 + 40 x index), not per lane.
#   pi05sd_lane.sh <gpu> <wait pid, 0 for none>
B="$TMG_HOME"; REV=54fe1d1; N=$B/TrackMixGen_pi05base_$REV; L=$B/logs/pi05_softdex; C=$L/claims_pi05sd
NEED_MIB=130000; MIN_DISK_GB=150; SEED=202601; GPU=$1; WAIT_PID=$2
ITEMS="softmimicgen:rope:baseline softmimicgen:rope:ours softmimicgen:towel:baseline softmimicgen:towel:ours dexmimicgen:microwave:baseline dexmimicgen:microwave:ours dexmimicgen:pick_place:baseline dexmimicgen:pick_place:ours:skillmix_nearest"
mkdir -p $C; cd $N || exit 1
export HF_TOKEN=$(sed -n 's/^HF_TOKEN=//p' $B/.env | head -1 | tr -d "\"'") HF_TOKEN_PATH=$L/no_token_file
say() { echo "$(date -Is) lane GPU $GPU: $*" >> $L/queue_status.txt; }
free_mib() { nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $GPU | awk -F, '{print $1 - $2}'; }
disk_gb() { df -BG --output=avail $B | tail -1 | tr -dc 0-9; }
say "start pid $$ (code $REV), waits for pid $WAIT_PID to exit"
while [ "$WAIT_PID" != 0 ] && kill -0 $WAIT_PID 2>/dev/null; do sleep 300; done
[ "$WAIT_PID" != 0 ] && say "pid $WAIT_PID has exited; taking items"
i=0; first=1
for it in $ITEMS; do port=$((28400 + 40 * i)); i=$((i + 1)); IFS=: read gen task var method <<< "$it"
  key=${gen}_${task}_${var}${method:+_$method}; mkdir $C/$key 2>/dev/null || continue
  until [ "$(free_mib)" -ge $NEED_MIB ] && [ "$(disk_gb)" -ge $MIN_DISK_GB ]; do say "$key waits: GPU $GPU free $(free_mib) MiB (need $NEED_MIB), disk $(disk_gb) GB"; sleep 300; done
  log=$L/pi05_${gen}_${task}_${var}${method:+_$method}_seed$SEED.log
  say "$key start (claimed; GPU $GPU free $(free_mib) MiB, disk $(disk_gb) GB) ports $port.."
  OURS_METHOD=${method:-skillmix} REV=$REV SEED=$SEED bash setup/run_pi05_base.sh $gen $task $var $GPU $port > $log 2>&1 < /dev/null &
  rp=$!
  [ $first = 1 ] && { setsid nohup $L/loss_watch2.sh $$ $log $rp > /dev/null 2>&1 < /dev/null & first=0; }
  wait $rp; say "$key end exit $? ($(grep -o 'loss[^,]*' $log | tail -1))"
done
say "no unclaimed items left; lane ends"
