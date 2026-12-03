#!/bin/bash
# Outage step 3b (right after stop.sh): markers of the stopped work go to steps/superseded with suffix .outage_<time>,
# so nothing counts as failed and every runner starts it again. Nothing is deleted.
. $(dirname $0)/common.sh; t=$(date +%m%d%H%M); R=$O/fixup.txt; echo "== fixup $(date -u)" >> $R
mv_() { [ -e "$1" ] && mv "$1" $SUP/$(basename $1).outage_$t && echo "superseded $(basename $1)" >> $R; }
for f in $H/steps/train_*.running $H/steps/train_gpu*.* $H/steps/gpu*.busy $H/steps/lane_*.gpu $H/steps/bddev_*.running $H/steps/reserved_gpu; do mv_ $f; done
# .failed markers written after the hold (by a runner that saw its child killed)
for f in $(find $H/steps -maxdepth 1 -name "*.failed" -newer $H/steps/outage_hold.running 2>/dev/null); do mv_ $f; done
for f in $(find $H/hf_ckpt/../steps -maxdepth 1 -name "ckpt_*.failed" -newer $H/steps/outage_hold.running 2>/dev/null); do mv_ $f; done
log "FIXUP: $(grep -c superseded $R) markers moved to steps/superseded (.outage_$t); outage_hold.running and hf_ckpt/stop stay until restart"
cat $R
