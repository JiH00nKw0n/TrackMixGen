#!/bin/bash
export TMG_HOME="${TMG_HOME:?set TMG_HOME to the work folder of this server, ops/README.md}"
# 2026-12-03 (user: "응 그렇게 해"): a π0.5 lane that takes the items of an items file in order, each claimed with mkdir in a
# claim dir shared by all lanes (no item runs twice). The items file is read again before every claim, so items can be
# appended later (the CP-Gen runs, once their configs exist). A line: <key> [VAR=value ...] -- <driver> <args...>; the driver
# is run as `SEED=... VAR=... bash <driver> <args...> <gpu> <port>` (run_pi05_mimicgen_base.sh, run_pi05_base.sh), logged to
# $LOGD/<key>.q5.log. A lane first waits until WAIT_PID has exited (the GPU's vla_queue4 lane, or the job on the GPU), starts an
# item only with NEED_MIB free on its GPU and MIN_DISK_GB on the disk, never after STOP_AT (epoch; 0 = no limit), and ends
# when every item is claimed and the file has a line END, or at STOP_AT. Every start and end goes to vla_queue.log.
#   vla_lane5.sh <gpu> <port> <wait pid|0> <items file> <claim dir> <stop-at epoch|0>
GPU=$1 PORT=$2 WAIT_PID=$3 ITEMS=$4 CL=$5 STOP_AT=$6
B="$TMG_HOME"; L=$B/logs/pi05_30k_hr; LOGD=$L/q5logs; NEED_MIB=130000; MIN_DISK_GB=150; POLL=900
mkdir -p $CL $LOGD
log() { echo "$(date '+%F %T') [$(hostname) GPU $GPU q5] $*" >> $L/vla_queue.log; }
free_mib() { nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $GPU | awk -F, '{print $1 - $2}'; }
disk_gb() { df -BG --output=avail $B | tail -1 | tr -dc 0-9; }
late() { [ "$STOP_AT" != 0 ] && [ $(date +%s) -ge $STOP_AT ]; }
log "lane start pid $$ (items $ITEMS, claims $CL, waits for pid $WAIT_PID, no start after $( [ $STOP_AT = 0 ] && echo never || date -d @$STOP_AT '+%F %T %Z'))"
while [ "$WAIT_PID" != 0 ] && kill -0 $WAIT_PID 2>/dev/null; do sleep 300; done
while :; do
  late && { log "no new start after the stop time; lane ends"; exit 0; }
  picked=""; open=0
  while read -r key rest; do case "$key" in ''|\#*|END) continue;; esac
    [ -d $CL/$key ] && continue; open=1
    until [ "$(free_mib)" -ge $NEED_MIB ] && [ "$(disk_gb)" -ge $MIN_DISK_GB ]; do late && break 2; log "$key waits: GPU free $(free_mib) MiB, disk $(disk_gb) GB"; sleep 300; done
    mkdir $CL/$key 2>/dev/null || continue
    picked=$key; break
  done < $ITEMS
  if [ -z "$picked" ]; then
    [ $open = 0 ] && grep -qx END $ITEMS && { log "all items claimed; lane ends"; exit 0; }
    sleep $POLL; continue; fi
  line=$(grep -m1 "^$picked " $ITEMS); envs=${line#"$picked "}; envs=${envs%% -- *}; cmd=${line#* -- }
  log "start $picked port $PORT: $envs -- $cmd"
  env $envs bash $cmd $GPU $PORT > $LOGD/$picked.q5.log 2>&1 < /dev/null
  log "end $picked exit $?"
done
