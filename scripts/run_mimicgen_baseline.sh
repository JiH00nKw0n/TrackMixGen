#!/bin/bash
# MimicGen or CP-Gen baseline on one machine (GENERATOR=mimicgen | cpgen): the official generator with its official source selection
# (selection official, method none), scene ours, the generator's tasks (MimicGen seven, CP-Gen five), image observations (agentview and eye-in-hand, 84x84), Diffusion Policy and BC-RNN, three training
# seeds. Stage A (CPU): per task the source demonstrations, an image pool that is extended until it holds at least SIZE
# successes, the fixed evaluation scenes and the SIZE-demonstration dataset; POOL_LANES tasks at a time, each pool with the
# cluster's worker count. Stage B (GPU): per task x policy x seed, scripts/task_policy_pipeline.sh (train, validate every
# checkpoint on the 25 validation scenes, select, test on the 300 test scenes), POLICY_PARALLEL runs at a time, each with its
# own block of 40 server ports. Everything is resumable: finished pools, datasets, trainings and test results are kept and
# skipped on a rerun. Results are bundled per policy under <data root>/reports/<BUNDLE_NAME>_<policy>.
#   CLUSTER=local GPU=0 scripts/run_mimicgen_baseline.sh
#   CLUSTER=a100 GPU=5 GENERATOR=cpgen scripts/run_mimicgen_baseline.sh     (CP-Gen: cuRobo plans on the GPU, so one pool at a time
#   with CPGEN_WORKERS chunk processes; the fixed scenes are drawn after the dataset, from its env_args)
# Variables: CLUSTER (local), GPU (0: CUDA device of training, policy servers and CP-Gen's planner), GENERATOR (mimicgen), TASKS
#   (the generator's tasks), CPGEN_WORKERS (16), POLICIES
#   ("diffusion_policy bc_rnn"), SEEDS ("202601 202602 202603"), SIZE (1000), POOL_LANES (2: pools generated at the same time),
#   POLICY_PARALLEL (2: policy pipelines on the GPU at the same time), VAL_PARALLEL (4: checkpoints validated at a time per run),
#   TEST_SHARDS (6: parallel shards of the 300 test scenes), SELECTION (official: the generator's source selection rule; ours = a source
#   chosen at random for every subtask), METHOD (none: the baseline; a method config such as skillmix runs the same pipeline
#   with that method, writes under <...>/<selection>/<method>/ and logs to logs/<generator>_<method>; the evaluation scenes are
#   shared with the baseline; `make generate` first builds the task's SkillMix rule file if it is missing),
#   GENERATION (pool_robosuite_image; hub: download the published SkillMix datasets instead of generating, hub_baseline: the
#   published MimicGen official datasets, with SELECTION=official METHOD=none; see README 3.10),
#   OBSERVATION (image; low_dim: the low-dim dataset and policies of the same pool, with a generation config without images
#   such as pool_robosuite_lowdim), RUN_NAME (<generator>_baseline or <generator>_<method>: the log folder logs/<RUN_NAME> with
#   the driver's FAILURES and DONE files, and the default bundle name; two drivers that share a generator and method, for
#   example an image run and a low-dim run, need different names),
#   ONLY_GENERATION (1: stop after the datasets), BUNDLE_NAME, PORT_BASE (8800: first policy-server port; run k uses
#   PORT_BASE + 40 k ... + 40 k + 39, so two drivers on one machine need bases at least 40 x their runs apart),
#   MINI (1: an end-to-end check at toy scale: a 200-attempt pool in the folder pilot50, 10-demonstration datasets, 200 training
#   updates, 6 evaluation scenes per split; same code path as the real run).
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
CLUSTER=${CLUSTER:-local}; GPU=${GPU:-0}
GENERATOR=${GENERATOR:-mimicgen}
PORT_BASE=${PORT_BASE:-8800}   # first policy-server port; a second driver on the same machine needs its own range
if [ "$GENERATOR" = cpgen ]; then DEFAULT_TASKS="three_piece_assembly hammer_cleanup mug_cleanup threading coffee"; IMAGE=cpgen
else DEFAULT_TASKS="three_piece_assembly square stack_three mug_cleanup hammer_cleanup threading coffee"; IMAGE=robosuite; fi
TASKS=${TASKS:-$DEFAULT_TASKS}   # longest pools first
POLICIES=${POLICIES:-"diffusion_policy bc_rnn"}; SEEDS=${SEEDS:-"202601 202602 202603"}; SIZE=${SIZE:-1000}
POOL_LANES=${POOL_LANES:-2}; POLICY_PARALLEL=${POLICY_PARALLEL:-2}; VAL_PARALLEL=${VAL_PARALLEL:-4}; TEST_SHARDS=${TEST_SHARDS:-6}
SCENE=ours; METHOD=${METHOD:-none}; OBSERVATION=${OBSERVATION:-image}; SELECTION=${SELECTION:-official}
GENERATION=${GENERATION:-pool_robosuite_image}; GEN_OVERRIDES=${GEN_OVERRIDES:-}; TRAIN_OVERRIDES=${TRAIN_OVERRIDES:-}; EVAL_EXTRA=${EVAL_EXTRA:-}
# first attempt counts per task: about 1.1x the attempts that gave 1,000 successes in the 2026-10 low-dim pools (per-subtask random
# selection); the pool is extended by 25 % steps until it holds SIZE successes, so a lower success rate only costs time
declare -A ATTEMPTS=( [coffee]=2500 [threading]=6250 [hammer_cleanup]=7000 [mug_cleanup]=8750 [stack_three]=9500 [square]=15000 [three_piece_assembly]=17000 )
if [ "$GENERATOR" = cpgen ]; then
  # CP-Gen: Coffee gave 47/200 (23.5 %) in the 2026-10-29 smoke pool (scene ours, official selection); the other tasks start at
  # 5,000 attempts and are extended like the MimicGen pools. cuRobo shares the GPU, so one pool at a time.
  ATTEMPTS=( [coffee]=4750 [threading]=5000 [hammer_cleanup]=5000 [mug_cleanup]=5000 [three_piece_assembly]=5000 )
  POOL_LANES=1; GEN_OVERRIDES="cluster.max_workers=${CPGEN_WORKERS:-16} $GEN_OVERRIDES"
fi
if [ "${MINI:-0}" = 1 ]; then
  GENERATION=test/pilot50; SIZE=10; VAL_PARALLEL=1; TEST_SHARDS=2; POLICY_PARALLEL=1
  GEN_OVERRIDES="generation.attempts=200 generation.chunk=50 $GEN_OVERRIDES"
  for t in $TASKS; do ATTEMPTS[$t]=200; done
  TRAIN_OVERRIDES="training.by_policy.diffusion_policy.image.updates=200 training.by_policy.diffusion_policy.low_dim.updates=200 training.by_policy.bc_rnn.image.updates=200 training.by_policy.bc_rnn.low_dim.updates=200 training.updates_per_epoch=100 training.checkpoint_every_epochs=2 $TRAIN_OVERRIDES"
  EVAL_EXTRA="max_scenes=6 $EVAL_EXTRA"
  BUNDLE_NAME=${BUNDLE_NAME:-${GENERATOR}_mini_$(date +%Y%m%d)}
fi
GEN_NAME=${GENERATION##*/}
# a generation config with a `hub:` block (generation=hub) names a published dataset: `make dataset` downloads it, no pool
FROM_HUB=0; grep -q '^hub:' "$REPO/configs/experiment/generation/$GENERATION.yaml" 2>/dev/null && FROM_HUB=1
export SINGULARITYENV_CUDA_VISIBLE_DEVICES=$GPU CUDA_VISIBLE_DEVICES=$GPU
DATA_ROOT=$(make -s -C "$REPO" print-data-root CLUSTER="$CLUSTER")
if [ "$METHOD" = none ]; then DEFAULT_RUN_NAME=${GENERATOR}_baseline; else DEFAULT_RUN_NAME=${GENERATOR}_${METHOD}; fi
RUN_NAME=${RUN_NAME:-$DEFAULT_RUN_NAME}
LOG=$DATA_ROOT/logs/$RUN_NAME; mkdir -p "$LOG"
BUNDLE_NAME=${BUNDLE_NAME:-${RUN_NAME}_$(date +%Y%m%d)}
log() { echo "[driver $(date '+%F %T')] $*" | tee -a "$LOG/driver.log"; }
fail() { log "$1 FAILED (see $2)"; echo "$1" >> "$LOG/FAILURES"; }
M() { make -s -C "$REPO" "$@"; }
dataset_of() { echo "$DATA_ROOT/datasets/$GENERATOR/$1/$SCENE/$SELECTION/$METHOD/$GEN_NAME/$OBSERVATION/n${SIZE}_seed0.hdf5"; }
resets_of() { echo "$DATA_ROOT/resets/$GENERATOR/$1/$SCENE/val25_test300_seed202600.hdf5"; }   # robosuite resets store states (.hdf5); .json is the Isaac Lab seed list
run_of() { echo "$DATA_ROOT/runs/$GENERATOR/$1/$SCENE/$SELECTION/$METHOD/$GEN_NAME/$OBSERVATION/$2/seed$3"; }
pool_successes() { python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(d.get('successes', 0))" "$DATA_ROOT/pools/$GENERATOR/$1/$SCENE/$SELECTION/$METHOD/$GEN_NAME/DONE.json" 2>/dev/null || echo 0; }

pool_task() {   # one task's sources and pool (extended until SIZE successes); returns 2 when its dataset and scenes exist
  local t=$1 attempts=${ATTEMPTS[$t]} common="GENERATOR=$GENERATOR IMAGE=$IMAGE TASK=$t CLUSTER=$CLUSTER SELECTION=$SELECTION"
  if [ -f "$(dataset_of $t)" ] && [ -f "$(resets_of $t)" ]; then log "[$t] dataset and resets exist, generation skipped"; return 2; fi
  if [ "$FROM_HUB" = 1 ]; then log "[$t] GENERATION=$GENERATION: the dataset comes from the Hugging Face Hub, no pool"; return 0; fi
  log "[$t] sources"
  M sources $common > "$LOG/sources_$t.log" 2>&1 || { fail "sources $t" "$LOG/sources_$t.log"; return 1; }
  while :; do
    log "[$t] pool: $attempts attempts ($GENERATION)"
    M generate $common SCENE=$SCENE METHOD=$METHOD GENERATION=$GENERATION OVERRIDES="generation.attempts=$attempts $GEN_OVERRIDES" \
      > "$LOG/pool_$t.log" 2>&1 || { fail "pool $t" "$LOG/pool_$t.log"; return 1; }
    local succ; succ=$(pool_successes $t)
    log "[$t] pool: $succ successes in $attempts attempts"
    [ "$succ" -ge "$SIZE" ] && break
    [ "${MINI:-0}" = 1 ] && { fail "pool $t (MINI: fewer than $SIZE successes in $attempts attempts)" "$LOG/pool_$t.log"; return 1; }
    attempts=$(( (attempts * 5 / 4 + 249) / 250 * 250 ))         # 25 % more, rounded up to whole chunks of 250
  done
}

finish_task() {   # one task's dataset (for CP-Gen with the noisy-state replay) and fixed evaluation scenes
  local t=$1 common="GENERATOR=$GENERATOR IMAGE=$IMAGE TASK=$t CLUSTER=$CLUSTER SELECTION=$SELECTION"
  M dataset $common SCENE=$SCENE METHOD=$METHOD GENERATION=$GENERATION OBSERVATION=$OBSERVATION OVERRIDES="size=$SIZE" \
    > "$LOG/dataset_$t.log" 2>&1 || { fail "dataset $t" "$LOG/dataset_$t.log"; return 1; }
  local reset_overrides=""          # CP-Gen rebuilds its environment from the dataset's env_args (container path of the dataset)
  [ "$GENERATOR" = cpgen ] && reset_overrides="dataset=$(dataset_of $t | sed "s|^$DATA_ROOT|$(M print-runtime-data-root CLUSTER=$CLUSTER)|")"
  M resets $common SCENE=$SCENE OVERRIDES="$reset_overrides" > "$LOG/resets_$t.log" 2>&1 || { fail "resets $t" "$LOG/resets_$t.log"; return 1; }
  log "[$t] dataset written: $(dataset_of $t)"
}

generation_task() { pool_task $1; local code=$?; [ $code = 2 ] && return 0; [ $code = 0 ] && finish_task $1; }

generation_lane() {
  if [ "$POOL_LANES" = 1 ]; then
    # one pool at a time (CP-Gen: cuRobo holds the GPU): a task's dataset step (noisy replay and rendering, about 3 h, on the
    # CPU) runs beside the next task's pool, so the GPU does not sit empty between pools (2026-10-31: another user took
    # GPU 5 during Hammer Cleanup's dataset step)
    local finishing=()
    for t in $TASKS; do
      pool_task $t; local code=$?
      [ $code = 0 ] && { finish_task $t & finishing+=($!); }
    done
    [ ${#finishing[@]} -gt 0 ] && wait "${finishing[@]}"
  else
    for t in $TASKS; do
      while [ "$(jobs -rp | wc -l)" -ge "$POOL_LANES" ]; do wait -n || true; done
      generation_task $t &
    done
    wait
  fi
  log "generation lane done"
}

policy_lane() {   # task x policy x seed, POLICY_PARALLEL pipelines at a time; a pipeline starts when its task's dataset exists
  local port=$PORT_BASE
  for t in $TASKS; do
    until [ -f "$(dataset_of $t)" ] && [ -f "$(resets_of $t)" ]; do
      grep -q "pool $t\|dataset $t\|sources $t\|resets $t" "$LOG/FAILURES" 2>/dev/null && { log "[$t] generation failed, policies skipped"; continue 2; }
      sleep 120
    done
    for policy in $POLICIES; do for seed in $SEEDS; do
      local run; run=$(run_of $t $policy $seed)
      if compgen -G "$run/eval/test_h*/*/eval_summary.json" > /dev/null; then log "[$t $policy seed $seed] test result exists, skipped"; continue; fi
      while [ "$(jobs -rp | wc -l)" -ge "$POLICY_PARALLEL" ]; do wait -n || true; done
      log "[$t $policy seed $seed] train, validate, select, test (ports $port..$((port + 39)))"
      local skip=0; [ -f "$run/train_result.json" ] && skip=1
      CLUSTER=$CLUSTER GPU=$GPU GENERATOR=$GENERATOR IMAGE=$IMAGE SCENE=$SCENE SELECTION=$SELECTION METHOD=$METHOD GENERATION=$GENERATION OBSERVATION=$OBSERVATION \
        POLICY=$policy SEED=$seed SIZE=$SIZE VAL_PARALLEL=$VAL_PARALLEL TEST_SHARDS=$TEST_SHARDS SKIP_TRAIN=$skip \
        TRAIN_OVERRIDES="$TRAIN_OVERRIDES" EXTRA="$EVAL_EXTRA" \
        "$REPO/scripts/task_policy_pipeline.sh" $t $port > "$LOG/policy_${t}_${policy}_seed$seed.log" 2>&1 \
        || fail "policy $t $policy seed $seed" "$LOG/policy_${t}_${policy}_seed$seed.log" &
      port=$((port + 40)); sleep 30
    done; done
  done
  wait
  log "policy lane done"
}

collect_bundles() {
  local policy args=()
  for t in $TASKS; do args+=(--job "$GENERATOR/$t/$SCENE/$SELECTION/$METHOD/$GEN_NAME/$OBSERVATION"); done
  for policy in $POLICIES; do
    python3 "$REPO/scripts/collect_results.py" --data-root "$DATA_ROOT" --out "$DATA_ROOT/reports/${BUNDLE_NAME}_$policy" \
      --policy "$policy" --seeds $SEEDS "${args[@]}" --logs "$LOG" > "$LOG/collect_$policy.log" 2>&1 \
      && log "bundle: $DATA_ROOT/reports/${BUNDLE_NAME}_$policy.tar.gz" || fail "collect $policy" "$LOG/collect_$policy.log"
  done
}

log "start: cluster $CLUSTER, GPU $GPU, method $METHOD, tasks: $TASKS, policies: $POLICIES, seeds: $SEEDS, selection $SELECTION, generation $GENERATION, observation $OBSERVATION, size $SIZE${MINI:+, MINI mode}"
if [ -f "$LOG/FAILURES" ]; then mv "$LOG/FAILURES" "$LOG/FAILURES.$(date +%Y%m%d_%H%M%S)"; fi
if [ -f "$LOG/DONE" ]; then mv "$LOG/DONE" "$LOG/DONE.$(date +%Y%m%d_%H%M%S)"; fi
generation_lane &
if [ "${ONLY_GENERATION:-0}" = 1 ]; then wait; else policy_lane & wait; fi
[ "${ONLY_GENERATION:-0}" = 1 ] || collect_bundles
if [ -f "$LOG/FAILURES" ]; then log "FAILURES: $(tr '\n' ';' < "$LOG/FAILURES")"; exit 1; fi
echo "${GENERATOR^^}_BASELINE_DONE $(date)" > "$LOG/DONE"; log "done"
