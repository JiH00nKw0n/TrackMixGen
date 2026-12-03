#!/bin/bash
export TMG_HOME="${TMG_HOME:?set TMG_HOME to the work folder of this server, ops/README.md}"
# ds_base.sh <task> <gpu> (12/3): Demo-SCORE base DP of <task> (seed 202601, n1500 union) resumes from its newest
# checkpoint on GPU 7 (86ac635, NUMPY_MADVISE_HUGEPAGE=0); the settings file is copied into the run folder at the end.
B="$TMG_HOME"; D=$B/tmg_data; L=$D/scratch_calib/topup_1201; BL=$L/baselines; C=$B/TrackMixGen_publish_86ac635
T=$1; G=${2:-7}; case "$G" in [0-7]) ;; *) echo "GPU must be 0-7"; exit 2;; esac
RUN=$D/runs/mimicgen/$T/ours/official/none/union_topup/image/diffusion_policy/seed202601
say() { echo "$(date -Is) [demoscore $T base] $*" >> $L/status.txt; }
[ -f $BL/$T.demoscore_settings.txt ] || sed "s/coffee/$T/g" $BL/coffee.demoscore_settings.txt > $BL/$T.demoscore_settings.txt   # same settings as the coffee test
say "base DP on GPU $G (all 1,500 union demos; resumes from the newest checkpoint if any)"
cd $C && SINGULARITYENV_CUDA_VISIBLE_DEVICES=$G CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=8 NUMPY_MADVISE_HUGEPAGE=0 SINGULARITYENV_NUMPY_MADVISE_HUGEPAGE=0 \
  make -s train GENERATOR=mimicgen TASK=$T SCENE=ours SELECTION=official METHOD=none GENERATION=union_topup OBSERVATION=image \
  POLICY=diffusion_policy SEED=202601 CLUSTER=a100 OVERRIDES="dataset.size=1500" > $BL/demoscore_base_${T}.log 2>&1 < /dev/null; rc=$?
cp $BL/$T.demoscore_settings.txt $RUN/DEMO_SCORE_TEST_SETTINGS.txt 2>/dev/null
say "training ended rc=$rc"; exit $rc
