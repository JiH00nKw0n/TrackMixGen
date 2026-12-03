#!/bin/bash
ME=$(id -un)                 # the user whose processes these checks count
export TMG_HOME="${TMG_HOME:?set TMG_HOME to the work folder of this server, ops/README.md}"
# gpu_watch.sh v5 (user 12/3 18:26 "기다리자 임의의 번호로 2개를 기다리자"): every 5 min, local nvidia-smi only, all GPUs 0-7.
# A GPU is free when NO other user's process is on it (even a small one), >= 75 GB is free for us, and it is not busy
# (> 30 % utilisation) without anything of ours; free at two consecutive checks -> we may claim it, at most 2 GPUs held
# (HELD_<g>). A held GPU gets GPU_FREE_<g> (train_q starts jobs only there) while no other user's process is on it; if one
# appears, GPU_FREE_<g> is removed (no new job; ours keep running; nothing of theirs is touched) and it is logged. A held GPU is
# released when nothing of ours has run on it for 3 checks (15 min) and it was claimed more than 30 min ago, so the next free
# GPU can be claimed. Starts nothing; status in GPU_FREE_STATUS.txt and status.txt.
L="$TMG_HOME"/tmg_data/scratch_calib/topup_1201; MAXHOLD=2
declare -A STREAK IDLE WAS; for g in 0 1 2 3 4 5 6 7; do STREAK[$g]=0; IDLE[$g]=0; WAS[$g]=""; done
say() { echo "$(date -Is) [gpu_watch] $*" >> $L/status.txt; }
while :; do
  SMI=$(nvidia-smi); APPS=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits)
  for g in 0 1 2 3 4 5 6 7; do
    read uuid total used util <<< "$(nvidia-smi -i $g --query-gpu=uuid,memory.total,memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')"
    others=$(echo "$SMI" | awk -v g=$g '/Processes:/{p=1} p && $2==g && $6 ~ /^(C|G)$/ {print $5}' | while read pid; do u=$(ps -o user= -p $pid 2>/dev/null); [ "$u" = "$ME" ] || echo "${u:-?}:$pid"; done | tr '\n' ' ')
    ours=$(echo "$APPS" | grep "$uuid" | while IFS=', ' read u p m; do [ -n "$p" ] && [ "$(ps -o user= -p $p 2>/dev/null)" = "$ME" ] && echo $m; done | awk '{s+=$1} END {print s+0}')
    forus=$(( (total - used + ours) / 1024 )); unl=0; [ "$ours" = 0 ] && [ "${util:-0}" -gt 30 ] && unl=1
    if [ -z "$others" ] && [ $forus -ge 75 ] && [ $unl = 0 ]; then STREAK[$g]=$((STREAK[$g] + 1)); else STREAK[$g]=0; fi
    held=$(ls $L/HELD_* 2>/dev/null | wc -l)
    if [ -f $L/HELD_$g ]; then
      if [ -z "$others" ]; then [ -f $L/GPU_FREE_$g ] || say "GPU $g (held) has no other user's process: our jobs may start there"; touch $L/GPU_FREE_$g
      else [ -f $L/GPU_FREE_$g ] && say "another user's process on held GPU $g: $others; no new job there, ours keep running, nothing of theirs touched"; rm -f -- "$L/GPU_FREE_$g"; fi
      if [ "$ours" = 0 ] && [ $(( $(date +%s) - $(stat -c %Y $L/HELD_$g) )) -gt 1800 ]; then IDLE[$g]=$((IDLE[$g] + 1)); else IDLE[$g]=0; fi
      [ ${IDLE[$g]} -ge 3 ] && { rm -f -- "$L/HELD_$g" "$L/GPU_FREE_$g"; IDLE[$g]=0; say "GPU $g released (nothing of ours on it for 15 min)"; }
    elif [ ${STREAK[$g]} -ge 2 ] && [ $held -lt $MAXHOLD ]; then touch $L/HELD_$g $L/GPU_FREE_$g; say "GPU $g claimed (fully free at two checks; we now hold $((held + 1)))"; fi
    [ -f $L/HELD_$g ] && [ -n "$others" ] && [ "${WAS[$g]}" != "$others" ] && say "GPU $g (held) others now: [$others]"
    WAS[$g]=$others
    echo "$(date -Is) GPU $g used=${used}MiB ours=${ours}MiB free_for_us=${forus}GB util=${util}% others=[${others}] streak=${STREAK[$g]} held=$([ -f $L/HELD_$g ] && echo yes || echo no) flag=$([ -f $L/GPU_FREE_$g ] && echo yes || echo no)" >> $L/GPU_FREE_STATUS.txt
  done
  sleep 300; done
