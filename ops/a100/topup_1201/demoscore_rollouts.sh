#!/bin/bash
export TMG_HOME="${TMG_HOME:?set TMG_HOME to the work folder of this server, ops/README.md}"
# demoscore_rollouts.sh <task> [gpu 6|7] [first port] (v3: GPU and ports as arguments, after the 12/3 port clash) (A100, 2026-12-03, Demo-SCORE test settings set by the coordinator): step 3 of docs/BASELINES.md
# section 4 for the base DP (seed 202601, n1500 union): a separate scene file (evaluation.seed 202700, 100 validation scenes),
# a 1-scene check that the recorded rollouts hold the state keys (object), then 100 recorded rollouts of each of the
# checkpoints 30000, 60000, 100000 (4 shards, GPU 7). The validation row goes to a scratch folder, not to the base run.
# Checkout 86ac635, NUMPY_MADVISE_HUGEPAGE=0. Step 4 (the curated dataset) is started separately. Deletes nothing.
G=${2:-7}; P0=${3:-18000}; case "$G" in [0-7]) ;; *) echo "GPU must be 0-7"; exit 2;; esac
B="$TMG_HOME"; D=$B/tmg_data; L=$D/scratch_calib/topup_1201; BL=$L/baselines; C=$B/TrackMixGen_publish_86ac635; t=$1
DPRUN=$D/runs/mimicgen/$t/ours/official/none/union_topup/image/diffusion_policy/seed202601
OUT=$D/scratch_calib/demoscore_rollouts/$t; SCR=$OUT/valrows/seed202601; mkdir -p $SCR
EV="evaluation.seed=202700 evaluation.val_scenes=100"
export NUMPY_MADVISE_HUGEPAGE=0 SINGULARITYENV_NUMPY_MADVISE_HUGEPAGE=0 CUDA_VISIBLE_DEVICES=$G SINGULARITYENV_CUDA_VISIBLE_DEVICES=$G
say() { echo "$(date -Is) [demoscore rollouts $t] $*" >> $L/status.txt; }
ck() { echo $DPRUN/checkpoints/$(printf %07d $1); }   # v2: the base run is DPRUN (v1 took the scratch RUN by mistake)
cd $C || exit 1
until [ -f $(ck 30000)/checkpoint.json ]; do sleep 300; done
say "30k checkpoint present; drawing the rollout scene file ($EV)"
[ -f $D/resets/mimicgen/$t/ours/val100_test300_seed202700.hdf5 ] || make -s resets GENERATOR=mimicgen TASK=$t SCENE=ours CLUSTER=a100 OVERRIDES="$EV" > $OUT/resets.log 2>&1 < /dev/null || { say "STOP: make resets failed ($OUT/resets.log)"; exit 1; }
say "object-key check: 1 scene recorded with the 30k checkpoint"
K=$(ck 30000); RUN=$SCR CKPT=$K TASK=$t SCENE=ours OBSERVATION=image CLUSTER=a100 SPLIT=val PORT=$P0 SHARDS=1 \
  EXTRA="rollouts.record=true output=${OUT/#$D//data}/check_0030000 max_scenes=1 $EV" bash scripts/evaluate_checkpoint.sh > $OUT/check.log 2>&1 < /dev/null \
  || { say "STOP: the 1-scene recorded rollout failed ($OUT/check.log; a missing key is named there)"; exit 1; }
n=$(ls $OUT/check_0030000/rollouts/*.npz 2>/dev/null | wc -l); [ "$n" -ge 1 ] || { say "STOP: no rollout file written"; exit 1; }
say "object-key check passed: rollout file written with the state groups robot_state and object_state ($OUT/check_0030000)"
for u in 30000 60000 100000; do
  until [ -f $(ck $u)/checkpoint.json ]; do sleep 300; done
  say "rollouts of checkpoint $u started (100 scenes, 4 shards)"
  K=$(ck $u); RUN=$SCR CKPT=$K TASK=$t SCENE=ours OBSERVATION=image CLUSTER=a100 SPLIT=val PORT=$((P0 + 10)) SHARDS=4 \
    EXTRA="rollouts.record=true output=${OUT/#$D//data}/ckpt_$(printf %07d $u) $EV" bash scripts/evaluate_checkpoint.sh > $OUT/rollouts_$u.log 2>&1 < /dev/null \
    || { say "STOP: rollouts of checkpoint $u failed ($OUT/rollouts_$u.log)"; exit 1; }
  say "rollouts of checkpoint $u done: $(ls $OUT/ckpt_$(printf %07d $u)/rollouts/*.npz | wc -l) files"; done
say "all rollouts done; curated dataset (step 4) waits for the coordinator's rollouts.train / cross_val choice"
