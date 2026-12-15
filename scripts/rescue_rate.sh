#!/bin/bash
# Rescue-rate experiment of one task: on the same SCENES scenes, the generator with each source demonstration
# alone (method none, one source for the whole attempt) and the mixing method (METHOD, its own selection), one attempt per
# scene; then scripts/rescue_report.py: the scenes where every single source fails, and on how many of those the method
# succeeds. Scene i is chunk i of generation test/rescue_pilot (one attempt per chunk, chunk seed 90000 + i + 1) in every
# pool, so all runs of a scene start from the same object poses (the report checks it). Resumable: finished chunks are
# kept, and a larger SCENES extends every pool with the next chunks.
#   CLUSTER=isaac TASK=threading SCENES=15 scripts/rescue_rate.sh
# Variables:
#   TASK (required), CLUSTER (local), SCENE (ours_hard), SCENES (100), METHOD (skillmix), MIX_SELECTION (ours: the
#   selection the method's pools are made and its rule files fitted with), BASE_SELECTION (official), MAKE_ARGS (extra
#   make variables of every `make generate`, e.g. "DOCKER_GPU=" for a container without GPUs: nothing is rendered),
#   SEEDS_FILE (one chunk seed per line, e.g. the scenes scripts/rescue_screen.py selected; SCENES is then its line count)
#   WORKERS (the cluster's: chunk processes of each pool runner at once; cluster.workers and cluster.max_workers),
#   GENERATOR (mimicgen; an Isaac Lab generator reads each source alone from scripts/rescue_split_sources.py's files),
#   GPUS (e.g. "0 1 2 3", for a generator whose simulator takes one GPU, its generator config's gpu_variable: every pool
#   runs as one shard per listed GPU, generation.shard, at the same time),
#   and POOL_NAME (rescue_pilot: the pools are <POOL_NAME>_src<k> and <POOL_NAME>; give a run on chosen seeds its own name).
# The number of sources is the task config's num_sources. Logs and the report: <data root>/logs/rescue_<task>_<scene>/.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
GENERATOR=${GENERATOR:-mimicgen}   # single-source runs: generation.protocol.num_source_demos 1 + source_demo_start k
GPUS=${GPUS:-}
GPU_VARIABLE=$(sed -nE 's/^gpu_variable: *([A-Za-z_]+).*/\1/p' "$REPO/configs/experiment/generator/$GENERATOR.yaml")
[ -z "$GPUS" ] || [ -n "$GPU_VARIABLE" ] || { echo "GPUS given but generator $GENERATOR names no gpu_variable" >&2; exit 2; }
: "${TASK:?set TASK, e.g. TASK=threading}"
CLUSTER=${CLUSTER:-local}; SCENE=${SCENE:-ours_hard}; SCENES=${SCENES:-100}; METHOD=${METHOD:-skillmix}
MIX_SELECTION=${MIX_SELECTION:-ours}; BASE_SELECTION=${BASE_SELECTION:-official}; MAKE_ARGS=${MAKE_ARGS:-}
GENERATION=test/rescue_pilot; NAME=${POOL_NAME:-${GENERATION##*/}}; SEEDS_FILE=${SEEDS_FILE:-}
PLAN="${WORKERS:+cluster.workers=$WORKERS cluster.max_workers=$WORKERS}"
if [ -n "$SEEDS_FILE" ]; then
  [ -s "$SEEDS_FILE" ] || { echo "SEEDS_FILE $SEEDS_FILE is empty or missing" >&2; exit 2; }
  SCENES=$(grep -c . "$SEEDS_FILE")
  PLAN="$PLAN generation.seeds=[$(grep . "$SEEDS_FILE" | paste -sd, -)]"
fi
TASK_FILE=$REPO/configs/experiment/generator/$GENERATOR/task/$TASK.yaml
[ -f "$TASK_FILE" ] || { echo "unknown task $TASK: no $TASK_FILE" >&2; exit 2; }
NUM_SOURCES=$(sed -nE 's/^num_sources: *([0-9]+).*/\1/p' "$TASK_FILE")
[ -n "$NUM_SOURCES" ] || { echo "$TASK_FILE has no num_sources" >&2; exit 2; }
DATA_ROOT=$(make -s -C "$REPO" print-data-root CLUSTER="$CLUSTER")
POOLS=$DATA_ROOT/pools/$GENERATOR/$TASK/$SCENE
LOG=$DATA_ROOT/logs/rescue_${TASK}_$SCENE${POOL_NAME:+_$POOL_NAME}; mkdir -p "$LOG"
log() { echo "[rescue $(date '+%F %T')] $*" | tee -a "$LOG/driver.log"; }

make_generate() {   # make_generate <log> <selection> <method> <overrides> [make variables]: one pool runner
  local out=$1 sel=$2 method=$3 overrides=$4; shift 4
  # shellcheck disable=SC2086
  make -s -C "$REPO" generate $MAKE_ARGS "$@" GENERATOR=$GENERATOR TASK="$TASK" CLUSTER="$CLUSTER" SCENE="$SCENE" \
      SELECTION="$sel" METHOD="$method" GENERATION=$GENERATION OVERRIDES="generation.attempts=$SCENES $PLAN $overrides" > "$out" 2>&1
}

generate() {   # generate <label> <selection> <method> <overrides>: one pool of SCENES chunks (one shard per GPU of GPUS);
  local label=$1 start=$SECONDS rc=0 i=0 n g   # a failed chunk does not stop the rest
  if [ -z "$GPUS" ]; then
    make_generate "$LOG/$label.log" "$2" "$3" "$4" || rc=1
  else
    n=$(echo $GPUS | wc -w)
    for g in $GPUS; do
      make_generate "$LOG/$label.shard$i.gpu$g.log" "$2" "$3" "$4 generation.shard=[$i,$n]" "$GPU_VARIABLE=$g" &
      i=$((i + 1))
    done
    for g in $GPUS; do wait -n || rc=1; done
  fi
  [ $rc = 0 ] && log "[$label] done in $((SECONDS - start)) s" \
    || log "[$label] finished with failed chunks or an error in $((SECONDS - start)) s (see $LOG/$label*.log)"
}

log "start: task $TASK, scene $SCENE, $SCENES scenes${SEEDS_FILE:+ (seeds of $SEEDS_FILE)}, pools $NAME, $NUM_SOURCES single-source runs + $METHOD ($MIX_SELECTION) per scene, cluster $CLUSTER"
make -s -C "$REPO" sources GENERATOR=$GENERATOR TASK="$TASK" CLUSTER="$CLUSTER" $MAKE_ARGS > "$LOG/sources.log" 2>&1 \
  || { log "sources FAILED (see $LOG/sources.log)"; exit 1; }
base_pools=()
for k in $(seq 0 $((NUM_SOURCES - 1))); do
  generate "src$k" "$BASE_SELECTION" none \
    "generation.name=${NAME}_src$k generation.protocol.num_source_demos=1 generation.protocol.source_demo_start=$k"
  base_pools+=("$POOLS/$BASE_SELECTION/none/${NAME}_src$k")
done
generate "$METHOD" "$MIX_SELECTION" "$METHOD" "generation.name=$NAME"
python3 "$REPO/scripts/rescue_report.py" --base "${base_pools[@]}" --mix "$POOLS/$MIX_SELECTION/$METHOD/$NAME" \
  --json "$LOG/report_n$SCENES.json" > "$LOG/report_n$SCENES.txt" 2>&1 \
  && log "report: $LOG/report_n$SCENES.txt" || log "report FAILED (see $LOG/report_n$SCENES.txt)"
log "end"
