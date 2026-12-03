#!/bin/bash
export TMG_HOME="${TMG_HOME:?set TMG_HOME to the work folder of this server, ops/README.md}"
# 2026-12-02 (user: "3개 다 끝나면 3개만 bc-rnn 기준선 우리꺼 학습 및 평가 시작하게 해줘"). Image BC-RNN on the regenerated 128x128
# datasets of Pick Place, Rope and Towel: official baseline (selection official, method none) and SkillMix (ours: Rope and
# Towel method skillmix, Pick Place method skillmix_nearest), seeds 202601-202603 = 18 runs, each one call of
# scripts/run_isaaclab_baseline.sh (the protocol of the other image BC-RNN results: 100,000 updates at batch 16, a
# checkpoint every 10,000 updates, each validated on 25 scenes, the best one tested on 300 scenes; horizon 400 for Rope
# and Towel, 600 for Pick Place: configs/experiment/training/default.yaml, evaluation/default.yaml, the task files).
# A task's six runs start as soon as THAT task's two datasets (official and SkillMix) are complete with the first-frame
# rule applied and their checks passed (rebuild.sh: steps/<id>.complete and verify_<id>.txt; user 2026-12-02: "과제별로
# 준비되는 대로 바로 시작해"). One run per free GPU, and as many free GPUs are left alone as generation jobs of rebuild.sh
# are still waiting to start (a pool decides when the next task's datasets exist). RUNS_PER_GPU runs per GPU, and each
# run evaluates with up to SIMS_PER_GPU Isaac Sim processes at once (ISAAC_SIMS_PER_GPU of scripts/evaluate_checkpoint.sh,
# whose default of one made the 10 validations and the 3 test shards of a run wait for each other: about 55 minutes per
# 25 Pick Place scenes, measured 2026-12-02). Measured for the RAM grant: 14-24 GB resident while training (24 while the
# dataset loads, about 100 minutes on one core), 16 GB per evaluation simulator: a GPU with any compute process (a
# generation pool) or a busy marker is never used, and the busy marker keeps rebuild.sh from putting a pool there. RAM:
# the run's peak is granted in steps/train_<id>.running, which rebuild.sh counts too. Local checks only, no outbound
# connection. Microwave (user 2026-12-02: its Arena asset comes from LightWheel's dev endpoint while the production API is
# down) is queued like the others once its two datasets are complete; its evaluation containers get the docker options of
# docker_extra_microwave (the endpoint and the asset cache) through MAKEFLAGS. A GPU for a generation step is asked for
# with steps/reserve_gpu.request: the next free GPU is not given to a run, its number is written to steps/reserved_gpu
# and its busy marker stays until the generation removes both. No retries: a failed run writes steps/train_<id>.failed. Finished runs are skipped on a restart.
# 2026-12-02 15:00 KST (user: "isaac에서 하는 학습을 카카오에서 해버리고 허깅페이스 기반으로 옮겨서 아이작에서 평가"): a run that has not
# started here is trained on Kakao. This queue starts it only when its checkpoints are in its run folder, downloaded
# from the Hub and checked (steps/ckpt_<id>.verified, written by the download step after the sizes and sha256 agree,
# and train_result.json, which makes the driver skip training): Isaac then only validates and tests it. Runs that were
# already training or evaluating here go on as they are. One queue per policy class: POLICY (bc_rnn) and CODE (the
# checkout its evaluation runs from; Diffusion Policy: the merge with main's image statistics, as its training on Kakao)
# come from the environment; the markers of another policy than bc_rnn carry its name (steps/train_<policy>_<id>...).
set -u
W="$TMG_HOME"; H=$W/rebuild_1130; D=$W/tmg_data; N=${CODE:-$W/TrackMixGen_isaaclab_resetrender_1ce1937}
LIMIT_GB=215; BASE_GB=8; POLL=300; RUNS_PER_GPU=1; SIMS_PER_GPU=3; GENERATION=pool_isaac_twosize; POLICY=${POLICY:-bc_rnn}; OUT=$D/results_regen_${POLICY}_20261202
M=; PORT0=12000; [ $POLICY = bc_rnn ] || { M=${POLICY}_; PORT0=22000; }      # marker prefix and first port of this policy
# v8 (2026-12-03, coordinator): strict alternation between the bc_rnn and diffusion_policy queues. steps/eval_turn names the
# policy whose queue may start the next run; after a start it names the other one. A queue whose turn it is not starts a run
# anyway when the other queue has nothing ready (steps/eval_ready_<other>: runs it could start in its last round; missing or
# older than 15 minutes counts as nothing), so no queue waits for an idle one.
OTHER=diffusion_policy; [ $POLICY = bc_rnn ] || OTHER=bc_rnn
turn_ok() { local t r f=$H/steps/eval_ready_$OTHER; t=$(cat $H/steps/eval_turn 2> /dev/null || echo $POLICY); [ "$t" = $POLICY ] && return 0
  r=0; [ -f $f ] && [ $(( $(date +%s) - $(stat -c %Y $f) )) -lt 900 ] && r=$(cat $f); [ "$r" = 0 ]; }
# condition id, generator, task, selection, method, RAM granted to one run in GB (measured 2026-12-02: four runs in every
# stage together use 125 GB), and the generation when it is not $GENERATION (Bottle Door: the dev-endpoint pools)
CONDITIONS="pp_official:dexmimicgen:pick_place:official:none:40 pp_skillmix:dexmimicgen:pick_place:ours:skillmix_nearest:40
rope_official:softmimicgen:rope:official:none:40 rope_skillmix:softmimicgen:rope:ours:skillmix:40
towel_official:softmimicgen:towel:official:none:40 towel_skillmix:softmimicgen:towel:ours:skillmix:40
mw_official:dexmimicgen:microwave:official:none:40 mw_skillmix:dexmimicgen:microwave:ours:skillmix:40
bddev_official:dexmimicgen:bottle_door:official:none:40:pool_isaac_twosize_devapi bddev_skillmix:dexmimicgen:bottle_door:ours:skillmix_nearest:40:pool_isaac_twosize_devapi"
SEEDS="202601 202602 202603"
mkdir -p $H/steps $H/logs $OUT
log() { echo "$(date -Is) evaluation $POLICY: $*" >> $H/status.txt; }
used() { free -g | awk '/Mem:/ {print $3}'; }
gpu_processes() { local uuid; uuid=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v i=$1 '$1 == i {print $2}')
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$uuid"; }
gpu_free() { [ ! -f $H/steps/gpu$1.busy ] && [ "$(gpu_processes $1)" = 0 ]; }
# runs of this queue on a GPU (steps/train_gpu<N>.<id>); a GPU takes a run when it is free, or when it already holds
# runs of this queue (its busy marker is then ours) and fewer than RUNS_PER_GPU of them
runs_on() { ls $H/steps/train_gpu$1.* 2> /dev/null | wc -l; }
gpu_takes_run() { local k; k=$(runs_on $1); if [ $k = 0 ]; then gpu_free $1; else [ $k -lt $RUNS_PER_GPU ]; fi; }
verified() { local v=$H/verify_$1.txt; [ -f $H/steps/$1.complete ] && grep -q "^image: 1000 demos" $v && grep -q "^image_highres: 1000 demos" $v \
  && grep -q "same demo lengths in both datasets: True" $v && ! grep -Eq "> 15: [1-9]" $v && ! grep -Eq "without state groups [1-9]" $v; }
run_of() { echo "$D/runs/$1/$2/ours/$3/$4/${6:-$GENERATION}/image/$POLICY/seed$5"; }
tested() { compgen -G "$(run_of "$@")/eval/test_h*/*/eval_summary.json" > /dev/null; }
run_one() { local id=$1 g=$2 gen=$3 task=$4 sel=$5 method=$6 seed=$7 port=$8 generation=$9 soft= dex= rc
  [ $gen = softmimicgen ] && soft=$task || dex=$task
  ( cd $N; [ -f $H/docker_extra_$task ] && export MAKEFLAGS="DOCKER_EXTRA=$(sed 's/ /\\ /g' $H/docker_extra_$task)"
    CLUSTER=isaac GPU=$g METHOD=$method SELECTION=$sel GENERATION=$generation OBSERVATION=image POLICY=$POLICY SOFT_TASKS="$soft" DEX_TASKS="$dex" \
      SEEDS="$seed" SEED_PARALLEL=1 VAL_PARALLEL=$SIMS_PER_GPU TEST_SHARDS=$SIMS_PER_GPU ISAAC_SIMS_PER_GPU=$SIMS_PER_GPU PORT_BASE=$port TMG_RESULTS_ROOT=$OUT/$id BUNDLE_NAME=regen_${POLICY}_$id \
      scripts/run_isaaclab_baseline.sh > $H/logs/train_$id.log 2>&1 < /dev/null ); rc=$?
  if [ $rc = 0 ] && tested $gen $task $sel $method $seed $generation; then touch $H/steps/train_$id.done; log "$id finished: $(python3 -c "
import glob, json; j = json.load(open(glob.glob('$(run_of $gen $task $sel $method $seed $generation)/eval/test_h*/*/eval_summary.json')[0])); a = j['all']; print('test', a['n_success'], '/', a['n'], 'checkpoint', j['checkpoint'].split('/')[-1])" 2>/dev/null)"
  else touch $H/steps/train_$id.failed; log "$id FAILED (driver exit $rc; logs/train_$id.log, $OUT/$id/logs/isaaclab_baseline)"; fi
  rm -f $H/steps/train_$id.running $H/steps/train_gpu$g.$id; [ "$(runs_on $g)" = 0 ] && rm -f $H/steps/gpu$g.busy; }
# generation jobs of rebuild.sh that are listed (not held with #), not complete, not failed and not running yet
pending_pools() { local id rest k=0; while read -r id rest; do case "$id" in ''|\#*) continue;; esac
    [ -f $H/steps/$id.complete ] || [ -f $H/steps/$id.running ] || ls $H/steps/$id.*.failed > /dev/null 2>&1 || k=$((k + 1)); done < $H/jobs.txt; echo $k; }
free_gpus() { local i k=0; for i in 0 1 2 3; do gpu_free $i && k=$((k + 1)); done; echo $k; }
echo $$ > $H/train_queue${M:+_$POLICY}.pid; log "queue v8 started pid $$ (runs not started here are trained on Kakao and only evaluated here, once their checkpoints are downloaded and verified)"
n=0
while :; do left=0; n=0; ready=0
  if [ -f $H/steps/reserve_gpu.request ] && [ ! -f $H/steps/reserved_gpu ]; then        # a generation step asked for the next free GPU
    for i in 0 1 2 3; do gpu_free $i && { touch $H/steps/gpu$i.busy; echo $i > $H/steps/reserved_gpu; rm -f $H/steps/reserve_gpu.request; log "GPU $i reserved for a generation step (no run started on it)"; break; }; done
  fi
  for f in $H/steps/train_gpu*.*; do [ -e "$f" ] || continue; [ -f $H/steps/train_${f#*train_gpu?.}.running ] || rm -f "$f"; done   # slots of runs that ended
  for c in $CONDITIONS; do IFS=: read -r cid gen task sel method peak generation <<< "$c"; generation=${generation:-$GENERATION}
    peak=${PEAK_GB:-$peak}                         # PEAK_GB: the measured grant of this policy (DP 2026-12-03: 47 GB per run)
    for seed in $SEEDS; do id=$M${cid}_seed$seed; n=$((n + 1))
      [ -f $H/steps/train_$id.done ] || [ -f $H/steps/train_$id.failed ] && continue
      left=1; [ -f $H/steps/train_$id.running ] && continue
      t=${cid%_*}                                   # the task's two datasets must be complete and verified
      if ! { verified ${t}_official && verified ${t}_skillmix; }; then continue; fi
      [ -f $H/steps/train_ready_$t ] || { touch $H/steps/train_ready_$t; log "$t: both datasets complete and verified, its 6 runs are queued"; }
      [ "$(pending_pools)" = 0 ] || [ "$(free_gpus)" -gt "$(pending_pools)" ] || continue        # a waiting generation pool gets its GPU first
      if tested $gen $task $sel $method $seed $generation; then touch $H/steps/train_$id.done; continue; fi
      [ -f $H/steps/ckpt_$id.verified ] && [ -f "$(run_of $gen $task $sel $method $seed $generation)/train_result.json" ] || continue   # trained on Kakao: wait for its checkpoints
      ds=$D/datasets/$gen/$task/ours/$sel/$method/$generation/image/n1000_seed0.hdf5; rs=$D/resets/$gen/$task/ours/val25_test300_seed202600.json
      if [ ! -f $ds ] || [ ! -f $rs ]; then touch $H/steps/train_$id.failed; log "$id FAILED before start: missing $([ -f $ds ] || echo $ds) $([ -f $rs ] || echo $rs) (the driver would generate a pool)"; continue; fi
      ready=$((ready + 1)); turn_ok || continue                         # strict alternation with the other policy's queue
      pick=; for k in $(seq 0 $((RUNS_PER_GPU - 1))); do for i in 0 1 2 3; do      # the emptiest GPUs first
          [ "$(runs_on $i)" = $k ] && gpu_takes_run $i && { pick=$i; break 2; }; done; done
      [ -n "$pick" ] || continue
      granted=$(cat $H/steps/*.running 2>/dev/null | awk '{s += $1} END {print s + 0}')
      [ $((granted + peak + BASE_GB)) -lt $LIMIT_GB ] && [ $(( $(used) + peak )) -lt $LIMIT_GB ] || continue
      echo $peak > $H/steps/train_$id.running; touch $H/steps/gpu$pick.busy $H/steps/train_gpu$pick.$id; echo $OTHER > $H/steps/eval_turn
      log "$id evaluation of the Kakao checkpoints started on GPU $pick (granted $peak GB; ports $((PORT0 + 200 * n)).., results $OUT/$id)"
      run_one $id $pick $gen $task $sel $method $seed $((PORT0 + 200 * n)) $generation &
      sleep 180
    done
  done
  echo $ready > $H/steps/eval_ready_$POLICY
  [ $left = 0 ] && break
  sleep $POLL
done
wait; log "queue finished: $(ls $H/steps | grep -c "^train_$M[a-z]*_[a-z]*_seed.*\.done$") runs done, $(ls $H/steps | grep -c "^train_$M[a-z]*_[a-z]*_seed.*\.failed$") failed"
