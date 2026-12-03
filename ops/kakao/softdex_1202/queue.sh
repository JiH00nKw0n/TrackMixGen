#!/bin/bash
export TMG_HOME="${TMG_HOME:?set TMG_HOME to the work folder of this server, ops/README.md}"
# Per-node version (2026-12-03, queue_node.sh on Kakao) of the first queue.sh, with three changes so queues on two nodes share state/ (user rule 12/3: new
# work on node1, the node2 runs finish there): the pid file is state/queue_<policy>_<host>.pid, status lines carry @<host>,
# and a .running marker holds the host that started it, so MAXPAR counts only this node's runs. Everything else is queue.sh.
# 2026-12-02 (user: "isaac에서 하는 학습을 카카오에서 해버리고 허깅페이스 기반으로 옮겨서 아이작에서 평가", "bc-rnn 노드 2 7번 쓰고
# diffusion 노드 2 6번 써줘"): trains the Soft/Dex policies of one policy class on one GPU of this node and hands each
# finished run to the Hub; Isaac validates and tests it. Usage: queue.sh <policy> <gpu> <checkout> <jobs file>
# A jobs line: <id> <generator> <task> <selection> <method> <generation> <dataset repo> <label on the Hub> <seeds,comma>
# (the file is read again every round, so later tasks are added as lines). A run starts when its dataset is here (fetched
# from the Hub once, checked by size and sha256; the Hub is asked whether it is there at most every 15 minutes), the GPU
# has room beside the other user's process (never touched) and the disk has MIN_DISK_GB free. No retries: a failed fetch,
# training or upload leaves a .failed marker and the queue goes on. Markers in state/: <policy>.<id>.seed<seed>.running
# becomes .ended when the run's work is over, beside .done or .failed. Kakao copies are not deleted here: verified runs
# are listed in uploaded.txt for the coordinator.
POLICY=$1; GPU=$2; CODE=$3; JOBS=$4
B="$TMG_HOME"; Q=$B/softdex_1202; D=$B/tmg_data; S=$Q/state; CKPT_REPO=Mayfull/softdex-policy-ckpts
MAXPAR=${MAXPAR:-4}; GUESS_MIB=${GUESS_MIB:-8000}; MARGIN_MIB=10000; MIN_RAM_GB=150; MIN_DISK_GB=150; CHECK=180; HUB_POLL=900
mkdir -p $S $Q/logs $Q/hf_home
HOST=$(hostname -s)
say() { echo "$(date -Is) $POLICY gpu$GPU@$HOST: $*" >> $Q/status.txt; }
py() { ( source $B/setup/env.sh train > /dev/null 2>&1; export HF_HOME=$Q/hf_home HF_TOKEN_PATH=$HOME/.cache/huggingface/token HF_XET_CHUNK_CACHE_SIZE_BYTES=0 HF_HUB_DISABLE_PROGRESS_BARS=1; python -I $Q/hub.py "$@" ); }
gpu_free() { nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $GPU | awk -F, '{print $1 - $2}'; }
disk_free() { df -BG --output=avail $B | tail -1 | tr -dc 0-9; }
running() { grep -lx "$HOST" $S/$POLICY.*.running 2> /dev/null | wc -l; }
fits() { [ "$(running)" -lt $MAXPAR ] && [ "$(gpu_free)" -ge $((GUESS_MIB + MARGIN_MIB)) ] && [ "$(free -g | awk 'NR==2{print $7}')" -ge $MIN_RAM_GB ] && [ "$(disk_free)" -ge $MIN_DISK_GB ]; }
# the dataset of a job: here and checked, or fetched now (one fetch per dataset over both queues: the lock folder)
dataset_ready() { local id=$1 gen=$2 task=$3 sel=$4 method=$5 generation=$6 repo=$7 dir last=0 ok=1
  dir=$D/datasets/$gen/$task/ours/$sel/$method/$generation/image
  [ -f $dir/FETCHED.json ] && [ -f $dir/n1000_seed0.hdf5 ] && return 0
  [ -f $S/dataset_$id.failed ] && return 1
  mkdir $S/dataset_$id.lock 2> /dev/null || return 1                       # the other queue is fetching it
  [ -f $S/dataset_$id.asked ] && last=$(stat -c %Y $S/dataset_$id.asked)
  if [ $(( $(date +%s) - last )) -ge $HUB_POLL ]; then touch $S/dataset_$id.asked
    if [ "$(disk_free)" -lt $MIN_DISK_GB ]; then say "dataset $id not fetched: disk $(disk_free) GB free"
    elif py listed Mayfull/$repo dataset $task/128 > /dev/null 2>&1; then
      say "dataset $id: fetching Mayfull/$repo $task/128"
      if py fetch Mayfull/$repo dataset $task/128 $dir > $Q/logs/fetch_$id.log 2>&1; then ok=0; say "dataset $id: $(tail -1 $Q/logs/fetch_$id.log)"
      else touch $S/dataset_$id.failed; say "dataset $id FETCH FAILED (logs/fetch_$id.log): $(tail -1 $Q/logs/fetch_$id.log | cut -c1-200)"; fi
    fi
  fi
  rmdir $S/dataset_$id.lock; return $ok; }
ended() { mv -f $S/$1.running $S/$1.ended; }
run_one() { local id=$1 gen=$2 task=$3 sel=$4 method=$5 generation=$6 label=$7 seed=$8 key=$POLICY.$1.seed$8 run rc
  run=$D/runs/$gen/$task/ours/$sel/$method/$generation/image/$POLICY/seed$seed
  if [ ! -f $run/train_result.json ]; then
    ( source $B/setup/env.sh "" > /dev/null 2>&1; export TMG_NATIVE_ROOT=$B CUDA_VISIBLE_DEVICES=$GPU; cd $CODE
      make -s train GENERATOR=$gen TASK=$task SCENE=ours SELECTION=$sel METHOD=$method GENERATION=$generation OBSERVATION=image POLICY=$POLICY SEED=$seed CLUSTER=kakao OVERRIDES="dataset.size=1000" ) > $Q/logs/train_$key.log 2>&1 < /dev/null; rc=$?
    if [ $rc != 0 ] || [ ! -f $run/train_result.json ]; then touch $S/$key.failed; ended $key; say "$key TRAIN FAILED (exit $rc, logs/train_$key.log): $(tail -1 $Q/logs/train_$key.log | cut -c1-200)"; return; fi
    say "$key trained ($(du -sh $run/checkpoints | cut -f1) of checkpoints)"
  fi
  if py upload $CKPT_REPO model $POLICY/$task/$label/seed$seed $run > $Q/logs/upload_$key.log 2>&1; then
    touch $S/$key.done; echo "$(date -Is) $run $(du -sb $run/checkpoints | cut -f1) bytes of checkpoints; sizes and sha256 in $run/HUB_UPLOADED.json; on the Hub: $CKPT_REPO/$POLICY/$task/$label/seed$seed" >> $Q/uploaded.txt
    say "$key uploaded and verified: $CKPT_REPO/$POLICY/$task/$label/seed$seed"
  else touch $S/$key.failed; say "$key UPLOAD FAILED (logs/upload_$key.log): $(tail -1 $Q/logs/upload_$key.log | cut -c1-200)"; fi
  ended $key; }
echo $$ > $S/queue_${POLICY}_$HOST.pid; say "queue started pid $$ on $(hostname), code $(cut -c1-7 $CODE/COMMIT), at most $MAXPAR runs at once (GPU $GPU free now $(gpu_free) MiB)"
while :; do left=0
  while read -r id gen task sel method generation repo label seeds; do case "$id" in ''|\#*) continue;; esac
    for seed in ${seeds//,/ }; do key=$POLICY.$id.seed$seed
      [ -f $S/$key.done ] || [ -f $S/$key.failed ] && continue
      left=1; [ -f $S/$key.running ] && continue
      fits || continue
      dataset_ready $id $gen $task $sel $method $generation $repo || continue
      echo $HOST > $S/$key.running; say "$key started (GPU $GPU free before start $(gpu_free) MiB, RAM available $(free -g | awk 'NR==2{print $7}') GB, disk $(disk_free) GB)"
      [ -f $S/first_start_$POLICY ] || date -Is > $S/first_start_$POLICY
      run_one $id $gen $task $sel $method $generation $label $seed < /dev/null &
      sleep 120                                         # the next start sees this run's GPU memory
    done
  done < $JOBS
  [ $left = 0 ] && [ ! -f $S/more_jobs_coming ] && break
  sleep $CHECK
done
wait; say "queue finished: $(ls $S | grep -c "^$POLICY\..*\.done$") done, $(ls $S | grep -c "^$POLICY\..*\.failed$") failed"
