#!/bin/bash
# One task's policy stage for the baseline experiment: train BC-RNN (low-dim) on the task's dataset, validate every
# checkpoint on the 25 validation scenes (VAL_PARALLEL checkpoints at a time), select the checkpoint, evaluate it
# on the test scenes (evaluation.test_scenes, 300) in TEST_SHARDS parallel shards.
#   scripts/task_policy_pipeline.sh <task> <first port>      (the task uses ports <first port> .. <first port>+39:
#   validation ports <first port>+<checkpoint index>, test shards from <first port>+20)
# Variables: CLUSTER (a100), GPU (CUDA device for the train image, 1), GENERATOR (mimicgen), IMAGE (simulator image of the
# rollouts, the generator config's `image`), SELECTION (source selection rule, official), METHOD (none), GENERATION (pool_robosuite_lowdim), OBSERVATION (low_dim), POLICY (bc_rnn), SEED (1), SCENE (ours),
# SIZE (dataset demos, 1000), VAL_PARALLEL (5), TEST_SHARDS (6), SKIP_TRAIN (1: the run is already trained),
# TRAIN_OVERRIDES (extra `tmg train` overrides), EXTRA (extra `tmg eval` overrides, e.g. max_scenes=6),
# FETCH_HUB (1: `make dataset` before training, for a GENERATION with a `hub` block: downloads the published file when it
# is missing; run in the train image, since a download needs no simulator), EVALUATE (0: stop after the checkpoint
# selection, e.g. where the simulator of the rollouts is on another machine), HF_HOME_DIR (a host Hugging Face cache the
# policy servers read offline and read-only, e.g. the PaliGemma tokenizer of π0.5 where the server has no token; Makefile).
# A curated dataset (docs/BASELINES.md): CURATION (none | deminf | demo_score), CANDIDATES (curation.candidates) and
# CURATION_TAG, the `tag` of that curation config as it stands in the dataset file name and the run folder
# (e.g. CURATION=deminf CANDIDATES=1400 CURATION_TAG=_deminf_c1400). The dataset itself is built before, with `make dataset`.
set -uo pipefail
TASK=$1; PORT0=$2
REPO="$(cd "$(dirname "$0")/.." && pwd)"
CLUSTER=${CLUSTER:-a100}; GPU=${GPU:-1}; METHOD=${METHOD:-none}; GENERATION=${GENERATION:-pool_robosuite_lowdim}
OBSERVATION=${OBSERVATION:-low_dim}; POLICY=${POLICY:-bc_rnn}; SEED=${SEED:-1}; SCENE=${SCENE:-ours}; SELECTION=${SELECTION:-official}
VAL_PARALLEL=${VAL_PARALLEL:-5}; TEST_SHARDS=${TEST_SHARDS:-6}; GENERATOR=${GENERATOR:-mimicgen}; SIZE=${SIZE:-1000}
IMAGE=${IMAGE:-$(make -s -C "$REPO" print-image GENERATOR="$GENERATOR")}   # the generator config's image unless given
CURATION=${CURATION:-none}; CANDIDATES=${CANDIDATES:-}; CURATION_TAG=${CURATION_TAG:-}; CURATION_OVERRIDES=""
if [ "$CURATION" != none ]; then
  [ -n "$CANDIDATES" ] && [ -n "$CURATION_TAG" ] || { echo "CURATION=$CURATION needs CANDIDATES and CURATION_TAG"; exit 1; }
  CURATION_OVERRIDES="curation.candidates=$CANDIDATES"
elif [ -n "$CURATION_TAG" ]; then echo "CURATION_TAG=$CURATION_TAG without CURATION"; exit 1; fi
export SINGULARITYENV_CUDA_VISIBLE_DEVICES=$GPU CUDA_VISIBLE_DEVICES=$GPU
DATA_ROOT=$(make -s -C "$REPO" print-data-root CLUSTER="$CLUSTER")
RUNTIME_DATA_ROOT=$(make -s -C "$REPO" print-runtime-data-root CLUSTER="$CLUSTER")
RUN=$DATA_ROOT/runs/$GENERATOR/$TASK/$SCENE/$SELECTION/$METHOD/${GENERATION##*/}/$OBSERVATION/$POLICY$CURATION_TAG${RUN_TAG:-}/seed$SEED
DATASET_C=$RUNTIME_DATA_ROOT/datasets/$GENERATOR/$TASK/$SCENE/$SELECTION/$METHOD/${GENERATION##*/}/$OBSERVATION/n${SIZE}_seed0$CURATION_TAG.hdf5
export GENERATOR IMAGE
# CP-Gen evaluates in the generation environment rebuilt from its dataset's env_args (robosuite 1.5); the Isaac Lab
# generators build their environment from the task id and need nothing from the dataset
[ "$GENERATOR" = cpgen ] && export EXTRA="dataset=$DATASET_C ${EXTRA:-}"
# per-policy protocol (π0.5, decision 2026-11-20): `training.by_policy.<policy>.selection: last` skips the checkpoint
# validation, and `evaluation.test_scenes_by_policy.<policy>: n` plays only the first n test scenes
policy_key() {  # policy_key <yaml> <top-level block> [key]: under <block>, the value of <POLICY> (no key) or of
                #   <POLICY>.<key> (two-space indented yaml, one value per line)
  awk -v blk="$2:" -v pol="$POLICY:" -v key="${3:+$3:}" '
    /^[^ #]/ {inb = ($1 == blk); inp = 0; next}
    inb && /^  [^ #]/ {inp = ($1 == pol); if (inp && key == "") {print $2; exit}; next}
    inb && inp && key != "" && $1 == key {print $2; exit}' "$1"
}
SELECT_RULE=$(policy_key "$REPO/configs/experiment/training/default.yaml" by_policy selection)
TEST_LIMIT=$(policy_key "$REPO/configs/experiment/evaluation/default.yaml" test_scenes_by_policy)
[ -n "$TEST_LIMIT" ] && export EXTRA="max_scenes=$TEST_LIMIT ${EXTRA:-}"
C="GENERATOR=$GENERATOR TASK=$TASK SCENE=$SCENE SELECTION=$SELECTION METHOD=$METHOD GENERATION=$GENERATION OBSERVATION=$OBSERVATION POLICY=$POLICY SEED=$SEED CLUSTER=$CLUSTER CURATION=$CURATION"
log() { echo "[$TASK $(date +%H:%M:%S)] $*"; }
validated() { [ -f "$RUN/validation.jsonl" ] && grep -q "/$1\"" "$RUN/validation.jsonl"; }
port_busy() { python3 -c "import socket,sys; s=socket.socket(); s.settimeout(1); sys.exit(0 if s.connect_ex(('127.0.0.1', int(sys.argv[1])))==0 else 1)" "$1"; }

if [ "${FETCH_HUB:-0}" = 1 ]; then
log "dataset from the Hub ($GENERATION)"
make -s -C "$REPO" dataset GENERATOR=$GENERATOR IMAGE=train TASK=$TASK SCENE=$SCENE SELECTION=$SELECTION METHOD=$METHOD GENERATION=$GENERATION \
  OBSERVATION=$OBSERVATION CLUSTER=$CLUSTER OVERRIDES="size=$SIZE" || { log "DATASET FAILED"; exit 1; }
fi
log "train -> $RUN"
if [ "${SKIP_TRAIN:-0}" = 1 ]; then log "train skipped (SKIP_TRAIN=1)"; else
make -s -C "$REPO" train GENERATOR=$GENERATOR TASK=$TASK SCENE=$SCENE SELECTION=$SELECTION METHOD=$METHOD GENERATION=$GENERATION OBSERVATION=$OBSERVATION POLICY=$POLICY SEED=$SEED CLUSTER=$CLUSTER CURATION=$CURATION \
  OVERRIDES="dataset.size=$SIZE $CURATION_OVERRIDES ${TRAIN_OVERRIDES:-}" || { log "TRAIN FAILED"; exit 1; }
fi
# two passes: the second validates again the checkpoints whose first validation failed (an evaluation with an error
# writes no row), so one lost server or crashed simulator does not stop the run at the check below (2026-11-02)
if [ "$SELECT_RULE" = last ]; then log "selection rule last: checkpoints are not validated"; else
for pass in 1 2; do
log "validate checkpoints ($VAL_PARALLEL at a time, pass $pass)"
i=0; pids=""
for d in "$RUN"/checkpoints/[0-9]*/; do
  d=${d%/}; [ -f "$d/checkpoint.json" ] || continue
  validated "$(basename "$d")" && continue
  while [ "$(jobs -rp | wc -l)" -ge "$VAL_PARALLEL" ]; do wait -n || true; done
  # one port per checkpoint (never reused while another validation may still hold it): PORT0 .. PORT0+19; a port
  # another process holds (a shared machine) is skipped
  port=$((PORT0 + i)); i=$((i + 1))
  while port_busy "$port"; do log "port $port is busy, skipping it"; port=$((port + 1)); i=$((i + 1)); done
  [ "$i" -le 20 ] || { log "more than 20 checkpoints or busy ports; the port block of 40 is too small"; exit 1; }
  make -s -C "$REPO" validate RUN="$RUN" CKPT="$d" GENERATOR=$GENERATOR TASK=$TASK SCENE=$SCENE OBSERVATION=$OBSERVATION CLUSTER=$CLUSTER HF_HOME_DIR="${HF_HOME_DIR:-}" PORT=$port \
    > "$RUN/validate_$(basename "$d").log" 2>&1 || log "VALIDATE $(basename "$d") FAILED (see $RUN/validate_$(basename "$d").log)" &
  sleep 20      # stagger server start-ups
done
wait
done
for d in "$RUN"/checkpoints/[0-9]*/; do d=${d%/}; [ -f "$d/checkpoint.json" ] && ! validated "$(basename "$d")" && { log "checkpoint $(basename "$d") has no validation row"; exit 1; }; done
fi
log "select checkpoint"
make -s -C "$REPO" select-checkpoint $C OVERRIDES="dataset.size=$SIZE $CURATION_OVERRIDES" || { log "SELECT FAILED"; exit 1; }
SEL=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['checkpoint'])" "$RUN/SELECTED.json")
SEL_HOST="${SEL/#$RUNTIME_DATA_ROOT/$DATA_ROOT}"
[ "${EVALUATE:-1}" = 0 ] && { log "selected $(basename "$SEL_HOST"); not evaluated (EVALUATE=0)"; log "done"; exit 0; }
# the test shards need TEST_SHARDS consecutive free ports from PORT0+20
tport=$((PORT0 + 20))
while :; do ok=1; for p in $(seq "$tport" $((tport + TEST_SHARDS - 1))); do port_busy "$p" && { ok=0; break; }; done; [ "$ok" = 1 ] && break; tport=$((tport + 1)); done
log "evaluate $(basename "$SEL_HOST") on the test scenes${TEST_LIMIT:+ (first $TEST_LIMIT)} ($TEST_SHARDS shards, ports $tport..$((tport + TEST_SHARDS - 1)))"
make -s -C "$REPO" evaluate RUN="$RUN" CKPT="$SEL_HOST" GENERATOR=$GENERATOR TASK=$TASK SCENE=$SCENE OBSERVATION=$OBSERVATION CLUSTER=$CLUSTER HF_HOME_DIR="${HF_HOME_DIR:-}" SPLIT=test \
  PORT=$tport SHARDS=$TEST_SHARDS || { log "evaluate failed once, retrying the scenes without a result"; \
  make -s -C "$REPO" evaluate RUN="$RUN" CKPT="$SEL_HOST" GENERATOR=$GENERATOR TASK=$TASK SCENE=$SCENE OBSERVATION=$OBSERVATION CLUSTER=$CLUSTER HF_HOME_DIR="${HF_HOME_DIR:-}" SPLIT=test \
  PORT=$tport SHARDS=$TEST_SHARDS; } || { log "EVALUATE FAILED"; exit 1; }
python3 - "$RUN" "$SEL_HOST" <<'PY'
import json, sys, pathlib
run, sel = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
folders = sorted(list((run / "eval").glob("test_h*/" + sel.name + "/eval_summary.json"))
                 + list((run / "eval").glob("test/" + sel.name + "/eval_summary.json")), key=lambda p: p.stat().st_mtime)
summary = json.load(open(folders[-1]))
b = summary["by_split"].get("test") or summary["all"]
print(f"RESULT {run.parts[-8]} {run.parts[-2]} {sel.name} horizon {summary.get('horizon')}: test success {b['n_success']}/{b['n']} = {b['success_rate']:.3f} "
      f"(95% CI {b['ci_low']:.3f}-{b['ci_high']:.3f})")
PY
log "done"
