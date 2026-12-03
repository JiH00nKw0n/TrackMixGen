#!/bin/bash
export TMG_HOME="${TMG_HOME:?set TMG_HOME to the work folder of this server, ops/README.md}"
# 2026-11-30 (user: "다 고쳐", every Soft/Dex image dataset generated anew with the first frame corrected and the cameras
# recorded at 128x128 and 224x224 in the same run). Scheduler of the image pools of branch isaaclab-reset-render:
# one pool per free GPU, RAM-gated, in the order of jobs.txt. A job is
#   <id> <gpus> <generator> <task> <selection> <method> <workers per gpu> <wait file | -> <rule file to copy | -> [overrides...]
#   gpus: "any" (the first free GPU nobody has reserved) or a pinned list "1" / "2,3" (reserved for this job until it is done)
#   wait file: the job starts only when this file exists (the running nearest chains' fit: nearest_chain/steps/<task>.fit.done)
#   rule file: the SkillMix rule file of the method, copied into the checkout when it is not there (never fitted here: a
#     job whose rule file is missing fails instead of letting `make generate` start calibration pools)
# Steps of a job (user decision 2026-12-01: demonstrations whose first frame jumps are replaced by newly generated ones):
#   pool (GENERATION=pool_isaac_twosize, 1,000 successes)
#   -> topup (GENERATION=pool_isaac_twosize_topup: 12 further successes, same settings and rule file, chunk seed 31001,
#      one process; DexMimicGen: generator.reset_render.first_reset_renders=3)
#   -> final datasets image and image_highres n1000 with exclude_first_frame_jump threshold 15, ratio 3 and
#      refill_from=[pool_isaac_twosize_topup] (manifest <stem>.REPLACEMENTS.json); a dataset file made before (without the
#      rule) is renamed aside first, <stem>.before_replacement.*, never deleted
#   -> verify (verify_dataset.py -> verify_<id>.txt).
# A job is complete with steps/<id>.complete; the marker <id>.done of the earlier version of this script (datasets without
# the rule) does not count, so such a job runs its remaining steps (its pool is kept: steps/<id>.pool.done).
# A GPU is free when no compute process is on it, no job of this scheduler holds it and no pending pinned job reserves it
# (so an evaluation server and a pool never share a GPU, and the running chains are not disturbed). No retries: a failed
# step writes steps/<id>.<step>.failed and that job stops; the others go on. Finished steps (steps/*.done) are skipped, so
# running the scheduler again resumes. The checkout is read from checkout.txt at each job start. Status: status.txt.
set -u
W="$TMG_HOME"; H=$W/rebuild_1130; D=$W/tmg_data; LIMIT_GB=215; PER_PROCESS_GB=17; BASE_GB=8; POLL=300
# RAM (measured 2026-11-30): 8 image chunk processes (Microwave 20-22 GB, Pick Place 16-17 GB resident) make `free` report
# 137 GB used, 17 GB per process. A job starts only when BOTH hold: what the running jobs were granted plus this job plus
# BASE_GB is below LIMIT_GB (a job that has just started has not taken its memory yet), and used now plus this job is.
GENERATION=pool_isaac_twosize; TOPUP=pool_isaac_twosize_topup
RULE="exclude_first_frame_jump.threshold=15 exclude_first_frame_jump.ratio=3 refill_from=[$TOPUP]"; FIRST_RESET_RENDERS=3
mkdir -p $H/steps $H/logs
log() { echo "$(date -Is) $*" >> $H/status.txt; }
used() { free -g | awk '/Mem:/ {print $3}'; }
gpu_processes() { local uuid; uuid=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v i=$1 '$1 == i {print $2}')
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$uuid"; }
state() { local id=$1; [ -f $H/steps/$id.complete ] && { echo done; return; }; ls $H/steps/$id.*.failed > /dev/null 2>&1 && { echo failed; return; }
  [ -f $H/steps/$id.running ] && { echo running; return; }; echo pending; }
reserved() { # GPUs pinned by jobs that are not done or failed
  awk '$1 !~ /^#/ && NF >= 9 && $2 != "any" {print $1, $2}' $H/jobs.txt | while read -r id gpus; do case $(state $id) in pending|running) echo "${gpus//,/ }";; esac; done | tr ' ' '\n' | sort -u; }
gpu_free() { [ ! -f $H/steps/gpu$1.busy ] && [ "$(gpu_processes $1)" = 0 ]; }
run_job() { local id=$1 gpus=($2) g=$3 t=$4 sel=$5 method=$6 workers=$7 rule_from=$8; shift 8; local more="$*" N A P rule i n rc=0 pids=()
  N=$(cat $H/checkout.txt); A="GENERATOR=$g TASK=$t SCENE=ours CLUSTER=isaac SELECTION=$sel METHOD=$method"; n=${#gpus[@]}
  P=$D/pools/$g/$t/ours/$sel/$method/$GENERATION
  fail() { touch $H/steps/$id.$1.failed; log "$id: $1 FAILED ($2); job stopped"; rm -f $H/steps/$id.running; for i in "${gpus[@]}"; do rm -f $H/steps/gpu$i.busy; done; exit 1; }
  cd $N || fail pool "no checkout $N"
  case $method in none) rule=;; skillmix) rule=$N/configs/experiment/generator/$g/coefficients/$t.yaml;; *) rule=$N/configs/experiment/generator/$g/coefficients/$method/$t.yaml;; esac
  if [ -n "$rule" ] && [ ! -f "$rule" ]; then
    [ "$rule_from" != - ] && [ -f "$rule_from" ] || fail pool "rule file $rule is missing and $rule_from does not exist"
    mkdir -p $(dirname $rule) && cp -n "$rule_from" "$rule" && log "$id: rule file copied from $rule_from (md5 $(md5sum < $rule | cut -c1-12))"
  fi
  if [ ! -f $H/steps/$id.pool.done ]; then
    log "$id: pool started on GPU ${gpus[*]} ($workers Isaac Lab processes per GPU, code $(cat $N/COMMIT)), $P"
    if [ $n -gt 1 ]; then
      for i in "${!gpus[@]}"; do
        ( export ISAAC_GPU=${gpus[$i]} CUDA_VISIBLE_DEVICES=${gpus[$i]}
          exec make -s generate $A GENERATION=$GENERATION OVERRIDES="$more generator.default_max_workers=$workers generation.shard=[$i,$n]" > $H/logs/$id.pool.gpu${gpus[$i]}.log 2>&1 < /dev/null ) &
        pids+=($!); sleep 90
      done
      for i in "${!pids[@]}"; do wait ${pids[$i]} || rc=$?; done
      [ $rc = 0 ] || fail pool "a shard ended with an error, see logs/$id.pool.gpu*.log"
    fi
    ( export ISAAC_GPU=${gpus[0]} CUDA_VISIBLE_DEVICES=${gpus[0]}
      exec make -s generate $A GENERATION=$GENERATION OVERRIDES="$more generator.default_max_workers=$workers" > $H/logs/$id.pool.log 2>&1 < /dev/null ) || fail pool "make generate exit $?, see logs/$id.pool.log"
    [ -f $P/DONE.json ] || fail pool "no $P/DONE.json"
    touch $H/steps/$id.pool.done; log "$id: pool done ($(grep -o '"attempts": [0-9]*' $P/DONE.json | head -1), $(du -s --block-size=1G $P | cut -f1) GB)"
  fi
  local T=$D/pools/$g/$t/ours/$sel/$method/$TOPUP DS=$D/datasets/$g/$t/ours/$sel/$method/$GENERATION f
  # further renders inside the first reset: for the stack whose environment counts its reset renders (Isaac Lab 3.0, the
  # DexMimicGen generator); SoftMimicGen's environments render once at their own reset and take no count
  local first=; [ $g = dexmimicgen ] && first="generator.reset_render.first_reset_renders=$FIRST_RESET_RENDERS"
  if [ ! -f $H/steps/$id.topup.done ]; then
    log "$id: top-up pool started on GPU ${gpus[0]} (1 process, code $(cat $N/COMMIT)), $T"
    ( export ISAAC_GPU=${gpus[0]} CUDA_VISIBLE_DEVICES=${gpus[0]}
      exec make -s generate $A GENERATION=$TOPUP OVERRIDES="$more generator.default_max_workers=1 $first" > $H/logs/$id.topup.log 2>&1 < /dev/null ) || fail topup "make generate exit $?, see logs/$id.topup.log"
    [ -f $T/DONE.json ] || fail topup "no $T/DONE.json"
    touch $H/steps/$id.topup.done; log "$id: top-up pool done ($(grep -o '"attempts": [0-9]*' $T/DONE.json | head -1))"
  fi
  for obs in image image_highres; do
    [ -f $H/steps/$id.final_$obs.done ] && continue
    for f in $DS/$obs/n1000_seed0.*; do      # a dataset made without the rule: kept under another name
      case "$f" in *before_replacement*) continue;; esac
      [ -e "$f" ] && [ ! -e $DS/$obs/n1000_seed0.REPLACEMENTS.json ] && mv -n "$f" "$DS/$obs/n1000_seed0.before_replacement.${f##*n1000_seed0.}"
    done
    ( export ISAAC_GPU=${gpus[0]} CUDA_VISIBLE_DEVICES=${gpus[0]}
      exec make -s dataset $A GENERATION=$GENERATION OBSERVATION=$obs OVERRIDES="size=1000 $RULE $more" > $H/logs/$id.final_$obs.log 2>&1 < /dev/null ) || fail final_$obs "make dataset exit $?, see logs/$id.final_$obs.log"
    touch $H/steps/$id.final_$obs.done
    log "$id: dataset $obs done, $(grep -o 'first-frame jumps: [0-9]* of [0-9]* demonstrations replaced' $H/logs/$id.final_$obs.log | tail -1) ($DS/$obs/n1000_seed0.hdf5)"
  done
  [ -f $H/verify_$id.txt ] && mv -n $H/verify_$id.txt $H/verify_$id.before_replacement.txt
  docker run --rm --entrypoint /opt/venv/bin/python -v $D:/data:ro -v $H:/h:ro tmg/isaaclab-dex:latest /h/verify_dataset.py /data/datasets/$g/$t/ours/$sel/$method/$GENERATION < /dev/null > $H/verify_$id.txt 2>&1
  touch $H/steps/$id.complete; rm -f $H/steps/$id.running; for i in "${gpus[@]}"; do rm -f $H/steps/gpu$i.busy; done; log "$id: complete (verify_$id.txt)"; }
echo $$ > $H/scheduler.pid; log "scheduler started pid $$"
while :; do
  left=0
  while read -r id gpus g t sel method workers wait_file rule_from more; do
    case "$id" in ''|\#*) continue;; esac
    case $(state $id) in done|failed) continue;; running) left=1; continue;; esac
    left=1
    [ "$wait_file" != - ] && [ ! -f "$wait_file" ] && continue
    if [ "$gpus" = any ]; then
      pick=; for i in $(cat $H/gpus.txt); do reserved | grep -qx "$i" && continue; gpu_free $i && { pick=$i; break; }; done
      [ -n "$pick" ] || continue
    else
      pick="${gpus//,/ }"; ok=1; for i in $pick; do gpu_free $i || ok=0; done; [ $ok = 1 ] || continue
    fi
    n=$(echo $pick | wc -w); need=$(( n * workers * PER_PROCESS_GB ))
    [ -f $H/steps/$id.pool.done ] && need=$PER_PROCESS_GB      # only the one-process top-up and the datasets are left
    granted=$(cat $H/steps/*.running 2>/dev/null | awk '{s += $1} END {print s + 0}')
    if [ $(( granted + need + BASE_GB )) -ge $LIMIT_GB ] || [ $(( $(used) + need )) -ge $LIMIT_GB ]; then      # said once per job, not at every poll
      [ -f $H/steps/$id.ramwait ] || { touch $H/steps/$id.ramwait; log "$id waits for RAM (running jobs granted $granted GB, used $(used) GB, this job $need GB, limit $LIMIT_GB GB)"; }
      continue
    fi
    rm -f $H/steps/$id.ramwait
    echo $need > $H/steps/$id.running; for i in $pick; do touch $H/steps/gpu$i.busy; done      # the marker holds the RAM granted
    run_job "$id" "$pick" "$g" "$t" "$sel" "$method" "$workers" "$rule_from" $more < /dev/null &
    sleep 120      # the next job sees this one's processes and RAM
  done < $H/jobs.txt
  [ $left = 0 ] && break
  sleep $POLL
done
wait; log "scheduler finished: every job is done or failed"
