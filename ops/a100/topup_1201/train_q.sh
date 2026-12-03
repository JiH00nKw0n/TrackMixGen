#!/bin/bash
ME=$(id -un)                 # the user whose processes these checks count
export TMG_HOME="${TMG_HOME:?set TMG_HOME to the work folder of this server, ops/README.md}"
# train_q.sh (A100, after the 12/3 16:24 KST reboot; user GO 17:25): ONE queue for the prior-work baseline policies on GPUs 6/7.
# Order (user): runs interrupted by the reboot first (each resumes from its newest checkpoint; finished trainings go straight to
# validation and test), then the BC-RNN queue (MinInter, then DemInf), then DP. Shortcut (user): at most ONE training per GPU
# (every `tmg train` of ours on that GPU counts, the Demo-SCORE base included); validation and test of earlier runs keep running
# beside it. At most MAX_PIPES pipelines in all; RAM >= 100 GB and disk >= 100 GB to start. NUMPY_MADVISE_HUGEPAGE=0 in every job.
# A job starts only when its dataset passed its check (baselines/<task>.<b>.VERIFIED_84). Jobs with a test result are skipped.
# v3 (12/3): Demo-SCORE steps per task (dsbase = base DP, a training; dsroll = rollouts, after its base started; dsfilt = classifier
# and filtering on CPU after its rollouts) and the demo_score baseline. v2 (user 12/3 17:35): a job starts on GPU g only while topup_1201/GPU_FREE_<g> exists (gpu_watch.sh) and g has free memory for
# the job plus 4 GB. Lines "dsbase coffee - -" and "dsroll coffee - -" start the Demo-SCORE base resume and its rollouts. A failed
# job leaves <key>.failed in baselines/train_q and the queue moves on (no retry). Any GPU the watcher holds (GPU_FREE_<g>, at most 2; user 12/3 18:26).
# Queue file: lines "<baseline> <task> <policy> <seed>", read in order every round. Checkout 86ac635.
B="$TMG_HOME"; D=$B/tmg_data; L=$D/scratch_calib/topup_1201; BL=$L/baselines; C=$B/TrackMixGen_publish_86ac635
GPUS="0 1 2 3 4 5 6 7"; Q=${Q:-$BL/train_queue.txt}; MAX_PIPES=${MAX_PIPES:-8}; LOG=$BL/train_q; mkdir -p $LOG
say() { echo "$(date -Is) [train_q] $*" >> $L/status.txt; echo "$(date -Is) $*" >> $LOG/sched.log; }
free_mib() { nvidia-smi -i $1 --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | awk -F", " '{print $1 - $2}'; }
need_mib() { case $1 in dsbase|diffusion_policy) echo $((14 * 1024));; bc_rnn) echo $((10 * 1024));; *) echo $((8 * 1024));; esac; }   # job + 4 GB margin (measured: DP 7.6 GB, servers 0.8 GB each)
usable() { [ -f $L/GPU_FREE_$1 ] && [ "$(free_mib $1)" -ge "$2" ]; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
disk_gb() { df --output=avail -BG "$TMG_HOME" | tail -1 | tr -dc 0-9; }
top_pipes() { pgrep -u "$ME" -f "scripts/task_policy_pipeline.sh" | while read p; do ps -o args= -p $(ps -o ppid= -p $p | tr -d ' ') 2>/dev/null | grep -q task_policy_pipeline || echo $p; done; }
trainings_on() { pgrep -u "$ME" -f "bin/tmg train " | while read p; do tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -qx "CUDA_VISIBLE_DEVICES=$1" && echo $p; done | wc -l; }
pipes_on() { top_pipes | while read q; do tr '\0' '\n' < /proc/$q/environ 2>/dev/null | grep -qx "GPU=$1" && echo $q; done | wc -l; }
spec() { case $1 in mininter) echo "mininter pool_robosuite_image none - -";; deminf) echo "none union_topup deminf 1500 _deminf_c1500";;
  demo_score) echo "none union_topup demo_score 1500 _demo_score_c1500";; esac; }
run_of() { read m g cur cand tag <<< "$(spec $1)"; [ "$tag" = - ] && tag=""; echo $D/runs/mimicgen/$2/ours/official/$m/$g/image/$3$tag/seed$4; }
declare -A STARTED=(); k=0
say "v3 started pid=$$ (GPU_FREE flags gate every start; queue $Q, at most one training per GPU 6/7, at most $MAX_PIPES pipelines)"
while :; do
  left=0; k=0
  while read -r b t p s; do [ -z "$b" ] && continue; k=$((k + 1)); key="$b $t $p $s"
    [ -n "${STARTED[$key]:-}" ] && continue
    if [ "$b" = dsbase ] || [ "$b" = dsroll ] || [ "$b" = dsfilt ]; then   # Demo-SCORE steps of task $t (markers per task)
      m=$LOG/${b}_$t; { [ -f $m.done ] || [ -f $m.failed ]; } && { STARTED[$key]=1; continue; }
      left=$((left + 1))
      case $b in
        dsfilt) [ -f $LOG/dsroll_$t.done ] || continue        # CPU only; waits for its rollouts without holding the queue
          say "[$key] Demo-SCORE $t classifier and filtering (CPU)"; ( bash $L/ds_filter.sh $t && touch $m.done || touch $m.failed ) > /dev/null 2>&1 &
          STARTED[$key]=1; continue;;
        dsroll) [ -f $LOG/dsbase_$t.started ] || continue     # its script waits for each checkpoint itself
          g=""; for x in $GPUS; do usable $x $(need_mib eval) || continue; [ -z "$g" ] || [ "$(pipes_on $x)" -lt "$(pipes_on $g)" ] && g=$x; done
          [ -n "$g" ] || continue
          port=$((18000 + 100 * $(echo "coffee threading stack_three three_piece_assembly square hammer_cleanup mug_cleanup" | tr ' ' '\n' | grep -nx $t | cut -d: -f1)))
          say "[$key] Demo-SCORE $t rollouts 30k/60k/100k on GPU $g (ports $port..)"; touch $m.started
          ( bash $L/demoscore_rollouts.sh $t $g $port && touch $m.done || touch $m.failed ) > /dev/null 2>&1 &
          STARTED[$key]=1; sleep 120; break;;
        dsbase) g=""; for x in $GPUS; do [ "$(trainings_on $x)" = 0 ] || continue; usable $x $(need_mib dsbase) || continue
            [ -z "$g" ] || [ "$(pipes_on $x)" -lt "$(pipes_on $g)" ] && g=$x; done
          [ -n "$g" ] || break                                  # a training: keeps the queue order
          say "[$key] Demo-SCORE $t base DP on GPU $g"; touch $m.started
          ( bash $L/ds_base.sh $t $g && touch $m.done || touch $m.failed ) > /dev/null 2>&1 &
          STARTED[$key]=1; sleep 180; break;;
      esac; fi
    r=$(run_of $b $t $p $s)
    compgen -G "$r/eval/test_h*/*/eval_summary.json" > /dev/null && { STARTED[$key]=1; say "[$key] test result exists, skipped"; continue; }
    ls $BL/$t.$b.FAILED_* > /dev/null 2>&1 && { STARTED[$key]=1; say "[$key] skipped: dataset failed"; continue; }
    left=$((left + 1))
    [ -f $BL/$t.$b.VERIFIED_84 ] || continue
    [ "$(top_pipes | wc -l)" -lt $MAX_PIPES ] && [ "$(free_gb)" -ge 100 ] && [ "$(disk_gb)" -ge 100 ] || break
    trained=0; [ -f $r/train_result.json ] && trained=1
    g=""; for x in $GPUS; do [ $trained = 1 ] || [ "$(trainings_on $x)" = 0 ] || continue
      if [ $trained = 1 ]; then usable $x $(need_mib eval) || continue; else usable $x $(need_mib $p) || continue; fi
      [ -z "$g" ] || [ "$(pipes_on $x)" -lt "$(pipes_on $g)" ] && g=$x; done
    [ -n "$g" ] || break                                   # no GPU free for a training: keep the order, wait
    read m gen cur cand tag <<< "$(spec $b)"; [ "$tag" = - ] && tag=""; [ "$cand" = - ] && cand=""
    say "[$key] start on GPU $g ($([ $trained = 1 ] && echo 'validation and test only' || echo 'training, resumes from the newest checkpoint if any'); ports $((20000 + 40 * k))..+39)"
    ( cd $C && CLUSTER=a100 GPU=$g GENERATOR=mimicgen IMAGE=robosuite SCENE=ours SELECTION=official METHOD=$m GENERATION=$gen OBSERVATION=image \
      POLICY=$p SEED=$s SIZE=1000 VAL_PARALLEL=3 TEST_SHARDS=4 SKIP_TRAIN=$trained TRAIN_OVERRIDES="" EXTRA="" CURATION=$cur CANDIDATES=$cand \
      CURATION_TAG=$tag OMP_NUM_THREADS=8 NUMPY_MADVISE_HUGEPAGE=0 SINGULARITYENV_NUMPY_MADVISE_HUGEPAGE=0 RUN_DIR_HINT=$r \
      setsid bash $C/scripts/task_policy_pipeline.sh $t $((20000 + 40 * k)) > $LOG/policy_${b}_${t}_${p}_seed$s.log 2>&1 < /dev/null; \
      rc=$?; [ $rc = 0 ] || touch "$LOG/$(echo $key | tr ' ' '_').failed"; echo "$(date -Is) [train_q] [$key] ended rc=$rc: $(grep -h '^RESULT' $LOG/policy_${b}_${t}_${p}_seed$s.log | tail -1)" >> $L/status.txt ) &
    STARTED[$key]=1; sleep 180; break                      # one start per round, so the GPU readings settle
  done < $Q
  [ $left = 0 ] && break
  sleep 120; done
wait; say "queue done"
