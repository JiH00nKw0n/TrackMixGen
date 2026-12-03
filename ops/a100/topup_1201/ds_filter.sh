#!/bin/bash
export TMG_HOME="${TMG_HOME:?set TMG_HOME to the work folder of this server, ops/README.md}"
# ds_filter.sh <task> (12/3, CPU only): Demo-SCORE step 4 with the settings decided on 12/3: one classifier per checkpoint on the
# rollouts of 30k and 60k (rollouts.train), the 100k rollouts held out to choose the classifier (rollouts.cross_val), threshold
# as in the code, kept=1000 fixed (code default). Then dataset_check curated --trace union; pass -> baselines/<task>.demo_score.VERIFIED_84.
B="$TMG_HOME"; D=$B/tmg_data; L=$D/scratch_calib/topup_1201; BL=$L/baselines; C=$B/TrackMixGen_publish_86ac635; SIF=$D/images/tmg_robosuite.sif; t=$1
MG="GENERATOR=mimicgen IMAGE=robosuite SCENE=ours SELECTION=official CLUSTER=a100"; R=/data/scratch_calib/demoscore_rollouts/$t
dir=$D/datasets/mimicgen/$t/ours/official/none/union_topup/image; F=$dir/n1000_seed0_demo_score_c1500.hdf5
say() { echo "$(date -Is) [demoscore $t filter] $*" >> $L/status.txt; }
export CUDA_VISIBLE_DEVICES= SINGULARITYENV_CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 NUMPY_MADVISE_HUGEPAGE=0 SINGULARITYENV_NUMPY_MADVISE_HUGEPAGE=0
for u in 0030000 0060000 0100000; do n=$(ls $D/scratch_calib/demoscore_rollouts/$t/ckpt_$u/rollouts/*.npz 2>/dev/null | wc -l); [ "$n" -ge 100 ] || { say "STOP: ckpt_$u has $n rollout files (< 100)"; touch $BL/$t.demo_score.FAILED_rollouts; exit 1; }; done
cd $C && make -s dataset $MG TASK=$t METHOD=none GENERATION=union_topup OBSERVATION=image CURATION=demo_score \
  OVERRIDES="curation.candidates=1500 curation.rollouts.train=[$R/ckpt_0030000,$R/ckpt_0060000] curation.rollouts.cross_val=[$R/ckpt_0100000]" > $BL/demoscore_filter_$t.log 2>&1 < /dev/null \
  || { touch $BL/$t.demo_score.FAILED_dataset; say "STOP: curated dataset failed ($BL/demoscore_filter_$t.log)"; exit 1; }
( SINGULARITYENV_PYTHONPATH=$C singularity exec -B $B:$B $SIF python -m tmg.data.dataset_check curated --file $F --resolution 84 --demos 1000 --trace union --union $dir/n1500_seed0.hdf5 --out $BL/$t.demo_score.check_84.json ) > $BL/$t.demo_score.check_84.log 2>&1 \
  && { touch $BL/$t.demo_score.VERIFIED_84; say "curated 1,000-demo dataset built and checked ($F)"; } \
  || { touch $BL/$t.demo_score.FAILED_check_84; say "STOP: dataset_check failed"; exit 1; }
