#!/bin/bash
export TMG_HOME="${TMG_HOME:?set TMG_HOME to the work folder of this server, ops/README.md}"
# π0.5 recipe of 2026-12-01 on any generator's published 224x224 datasets (the generalisation of run_pi05_mimicgen_base.sh):
# lerobot/pi05_base, batch 16, 30,000 updates, lr 5e-5 with 3,000 warmup updates then the cosine to 1e-6, 10 predicted
# actions with 5 executed, last checkpoint; all of it the default of the checkout (configs/experiment/policy/pi05.yaml),
# so no training override is passed.
#   setup/run_pi05_base.sh <generator> <task> <baseline|ours|mininter|deminf|demo_score> <gpu> <first port>        (SEED and REV required)
# The dataset is fetched from the Hub when missing (FETCH_HUB=1, the train env). Generators simulated in Isaac Lab
# (generator config `simulator: isaaclab`) are only trained here: their rollouts run on the Isaac server (EVALUATE=0).
# OURS_METHOD: the SkillMix variant of the published files (skillmix; skillmix_nearest for MimicGen Square/Stack Three and
# DexMimicGen Pick Place); OURS_SELECTION: its source selection (ours; nearest for the MimicGen skillmix_nearest data).
# The generation of each kind comes from the generator config, hub_highres_<kind>_<OURS_METHOD> else hub_highres_<kind>
# (`make print-hub-highres` where the checkout has it, the same lookup otherwise), so a baseline run paired with a
# skillmix_nearest run takes the official files that data was paired with (MimicGen: hub_baseline_highres_regen).
# Optional environment for a smoke run: TRAIN_OVERRIDES, EXTRA (tmg eval overrides), TEST_SHARDS.
B="$TMG_HOME"; REV=${REV:?checkout revision}; N=$B/TrackMixGen_pi05base_$REV
source $B/setup/env.sh "" >/dev/null 2>&1; export TMG_NATIVE_ROOT=$B TMG_REVISION=$REV
GENERATOR=$1 TASK=$2 VARIANT=$3 GPU=$4 PORT0=$5
cd $N || exit 1
value() { sed -n "s/^$1:[[:space:]]*\([A-Za-z0-9_.-]*\).*/\1/p" configs/experiment/generator/$GENERATOR.yaml; }
OM=${OURS_METHOD:-skillmix}
hub_highres() {   # hub_highres <kind>: the generation of GENERATOR's published 224x224 datasets of that kind
  if grep -q '^print-hub-highres:' Makefile; then make -s print-hub-highres GENERATOR=$GENERATOR METHOD=$OM KIND=$1
  else local g; g=$(value hub_highres_$1_$OM); echo ${g:-$(value hub_highres_$1)}; fi; }
SIM=$(value simulator)
case "$VARIANT" in
  baseline) export SELECTION=official METHOD=none GENERATION=$(hub_highres baseline) ;;
  ours)     export SELECTION=${OURS_SELECTION:-ours} METHOD=$OM GENERATION=$(hub_highres ours) ;;   # the method the published file names
  *)        # a curation baseline (mininter, deminf, demo_score): the generator config's hub_highres_<variant>; its selection and
            # method are those the published files were made with (the generation config's hub.made_with)
            GENERATION=$(hub_highres $VARIANT); G=configs/experiment/generation/$GENERATION.yaml
            made() { sed -n "s/^[[:space:]]*made_with:.*[{ ]$1:[[:space:]]*\([A-Za-z0-9_]*\).*/\1/p" $G; }
            [ -n "$GENERATION" ] && [ -f $G ] || { echo "variant $VARIANT: generator $GENERATOR names no hub_highres_$VARIANT"; exit 1; }
            export SELECTION=$(made selection) METHOD=$(made method) GENERATION
            [ -n "$SELECTION" ] && [ -n "$METHOD" ] || { echo "variant $VARIANT: $G states no made_with selection and method"; exit 1; } ;;
esac
[ -n "$GENERATION" ] || { echo "generator $GENERATOR names no hub_highres generation for $VARIANT/$OM"; exit 1; }
# Isaac Lab rollouts run on the Isaac server; the simulator image of the others is the generator config's (pipeline default)
[ "$SIM" = isaaclab ] && EVALUATE=0 || EVALUATE=1
export CLUSTER=${CLUSTER:-kakao} GPU SEED=${SEED:?} GENERATOR SCENE=ours OBSERVATION=image_highres POLICY=pi05 SIZE=1000 \
       FETCH_HUB=1 EVALUATE VAL_PARALLEL=2 TEST_SHARDS=${TEST_SHARDS:-6} CUDA_VISIBLE_DEVICES=$GPU EGL_DEVICE_ID=$GPU \
       TRAIN_OVERRIDES="${TRAIN_OVERRIDES:-}"
[ -n "${EXTRA:-}" ] && export EXTRA
echo "[driver $(date '+%F %T')] pi05_base recipe $REV $GENERATOR $TASK $VARIANT seed $SEED ($SELECTION/$METHOD/$GENERATION, evaluate $EVALUATE) GPU $GPU ports $PORT0.. host $(hostname)"
exec bash scripts/task_policy_pipeline.sh $TASK $PORT0
