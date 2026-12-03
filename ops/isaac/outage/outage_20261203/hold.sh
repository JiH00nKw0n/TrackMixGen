#!/bin/bash
# Outage step 2 (about 12:00 KST = 03:00 UTC): no new work. Nothing is killed here.
#  - steps/outage_hold.running holds a RAM grant of 999 GB: train_queue.sh v6 starts no new evaluation run and dev_lane.sh
#    starts no new pool or top-up (both add every steps/*.running before a start). Runs and pools already going continue.
#  - hf_ckpt/stop: the checkpoint receiver ends after its current round.
#  - upload_stop_at_boundary.sh stops the dataset upload container after its current file.
. $(dirname $0)/common.sh
echo 999 > $H/steps/outage_hold.running
touch $H/hf_ckpt/stop
cd $O; nohup setsid $O/upload_stop_at_boundary.sh > $O/upload_stop.out 2>&1 < /dev/null &
cd $O; nohup setsid $O/policy_upload_stop.sh > $O/policy_stop.out 2>&1 < /dev/null &   # policy-checkpoint upload: readme_waiter now, uploader at its next group boundary
snapshot $O/hold_snapshot.txt
log "HOLD: steps/outage_hold.running (999 GB grant: no new evaluation, pool or top-up), hf_ckpt/stop, upload stops at the next file boundary; snapshot outage_20261203/hold_snapshot.txt"
cat $O/hold_snapshot.txt
