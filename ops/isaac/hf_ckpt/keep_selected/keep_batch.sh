#!/bin/bash
export TMG_HOME="${TMG_HOME:?set TMG_HOME to the work folder of this server, ops/README.md}"
# softdex-policy-ckpts: keep only the Isaac-selected checkpoint of every tested run (coordinator 2026-12-03, user approved).
# plan, then apply only when the plan has runs; one commit per run; a failed run is never tried again (script skips it).
W="$TMG_HOME"; H=$W/rebuild_1130; D=$W/tmg_data; K=$H/hf_ckpt/keep_selected; ts=$(date -u +%m%d%H%M)
dock() { docker run --rm --cpus 2 --memory 4g -u $(id -u):$(id -g) --entrypoint python -e HOME=/tmp -e HF_HOME=/tmp/hf_home -e HF_TOKEN_PATH=/run/hf_token -e HF_HUB_DISABLE_TELEMETRY=1 -e HF_HUB_DISABLE_PROGRESS_BARS=1 \
  -v $W/.hf_token:/run/hf_token:ro -v $D/runs:/data/runs:ro -v $K:/k tmg/train:latest -I /k/hf_keep_selected.py "$@" < /dev/null 2>&1 | grep -v -E "hf_[A-Za-z0-9]{10,}" | cut -c1-300; }
date -u; dock plan /k/plan_$ts.json > $K/plan_$ts.out; grep -E "^(PLAN|TOTAL|SKIP)" $K/plan_$ts.out
n=$(grep -o "^TOTAL [0-9]*" $K/plan_$ts.out | awk '{print $2}')
if [ "${n:-0}" -gt 0 ]; then dock apply /k/plan_$ts.json | tee $K/plan_$ts.apply.out
  echo "$(date -Is) hub: softdex-policy-ckpts keep-selected batch $ts: $(grep -c '^OK' $K/plan_$ts.apply.out) runs OK, $(grep -c '^FAILED\|^CHECK' $K/plan_$ts.apply.out) failed/check (hf_ckpt/keep_selected/plan_$ts.*)" >> $H/status.txt; fi
