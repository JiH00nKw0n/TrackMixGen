#!/bin/bash
export TMG_HOME="${TMG_HOME:?set TMG_HOME to the work folder of this server, ops/README.md}"
# 2026-12-02. Generation with the Arena assets of LightWheel's dev endpoint. Usage: dev_lane.sh <lane> <job id> ...
# One lane = one GPU, its jobs one after the other; lanes run side by side (user 2026-12-02: no new training on Isaac, each
# GPU that frees goes to generation: Microwave top-ups first, then Bottle Door official, Bottle Door SkillMix in parallel).
# A lane takes a GPU that has no compute process and no busy marker (never one with a training or evaluation process) and
# marks it steps/gpu<N>.busy, which keeps the evaluation queue off it. Before a pool starts, the RAM its processes need
# (GB_PER_PROCESS each, measured 17-22) must fit under LIMIT_GB with what is used and granted; the grant is
# steps/<id>.running, which the other schedulers add up too. The jobs:
#  1. Microwave (user: "Microwave는 개발 서버 쓰자"): the top-up pools of official and SkillMix (the 1,000-success pools of
#     2026-11-30 stay; the dev Microwave039 gave identical states and renders), then the datasets with the first-frame rule.
#  2. Bottle Door (user: "응 둘 다 다시 만들어"): official and SkillMix-nearest pools made anew with the dev scene, generation
#     pool_isaac_twosize_devapi (new folders; the production pools and datasets are not touched), their top-ups, datasets
#     and checks.
# Every job: pool (if it has none) -> top-up -> datasets image and image_highres with the first-frame rule -> verify ->
# ASSETS.json next to pool and datasets (endpoint, version markers and md5 of the asset files in the cache at that time).
# The scene file's md5 is taken before the first Bottle Door pool; if the cache holds another file later (the dev server
# served a new version), the script stops before the next step and says so. No retries: a failed step is logged, the
# job is left, the next one starts. Finished steps are skipped on a restart.
set -u
LANE=$1; shift; JOBS="$*"; LIMIT_GB=215; GB_PER_PROCESS=22
W="$TMG_HOME"; H=$W/rebuild_1130; D=$W/tmg_data; T=$W/lw_devapi_test_20261201; N=$W/TrackMixGen_isaaclab_resetrender_1ce1937
EP=${LW_API_ENDPOINT:?set LW_API_ENDPOINT to the LightWheel dev endpoint}; CACHE=$T/home/.cache; EXTRA="--shm-size 8g -e LW_API_ENDPOINT=$EP -v $CACHE:/tmp/.cache"
RULE="exclude_first_frame_jump.threshold=15 exclude_first_frame_jump.ratio=3"
log() { echo "$(date -Is) devgen $LANE: $*" >> $H/status.txt; }
used() { free -g | awk '/Mem:/ {print $3}'; }
gpu_processes() { local uuid; uuid=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v i=$1 '$1 == i {print $2}')
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$uuid"; }
# the RAM of a step with $2 processes fits: its grant is written, or the lane waits
ram_grant() { local id=$1 need=$(($2 * GB_PER_PROCESS)) told=0 granted
  while :; do granted=$(cat $H/steps/*.running 2> /dev/null | awk '{s += $1} END {print s + 0}')
    [ $(( $(used) + need )) -lt $LIMIT_GB ] && [ $((granted + need)) -lt $LIMIT_GB ] && { echo $need > $H/steps/$id.running; return; }
    [ $told = 0 ] && { told=1; log "$id waits for RAM ($need GB needed, $(used) GB used, $granted GB granted)"; }; sleep 300; done; }
ram_return() { mkdir -p $H/steps/superseded; mv -f $H/steps/$1.running $H/steps/superseded/$1.running.$(date +%H%M%S); }
py() { docker run --rm --entrypoint /opt/venv/bin/python "$@" < /dev/null; }
assets() { python3 - "$CACHE/lightwheel_sdk" "$EP" <<'PY'
import hashlib, json, os, sys
root, endpoint = sys.argv[1:3]
def md5(p): return hashlib.md5(open(p, "rb").read()).hexdigest()
out = {"lightwheel_endpoint": endpoint, "cache": root}
obj = os.path.join(root, "object", "Microwave039")
if os.path.isdir(obj): out["object_Microwave039"] = {"usd_md5": md5(os.path.join(obj, "Microwave039.usd")), "usd_bytes": os.path.getsize(os.path.join(obj, "Microwave039.usd")), "file_version_ids": sorted(f[:-4] for f in os.listdir(obj) if f.endswith(".txt"))}
fp = os.path.join(root, "floorplan")
if os.path.isdir(fp):
    name = "robocasa-robocasakitchen-1-2"; scene = os.path.join(fp, name, "scene.usd")
    out["floorplan_" + name] = {"scene_usd_md5": md5(scene), "scene_usd_bytes": os.path.getsize(scene), "usd_version": json.load(open(os.path.join(fp, "usd_version.json"))).get(name)}
print(json.dumps(out, indent=1))
PY
}
scene_md5() { md5sum $CACHE/lightwheel_sdk/floorplan/robocasa-robocasakitchen-1-2/scene.usd | cut -d' ' -f1; }
echo $$ > $H/dev_lane_$LANE.pid; log "lane started pid $$ (jobs: $JOBS); waiting for a GPU without processes"
[ -n "${AFTER_LANE:-}" ] && until [ -f $H/steps/lane_$AFTER_LANE.gpu ]; do sleep 120; done      # that lane gets the first free GPU
g=
until [ -n "$g" ]; do
  if mkdir $H/steps/claim.lock 2> /dev/null; then
    # 2026-12-02 08:30: a GPU whose evaluation run is between validation and test has no process for a moment; its slot
    # marker steps/train_gpu<N>.<id> (evaluation queue) still holds it, so a GPU with such a marker is never taken
    for i in 0 1 2 3; do [ ! -f $H/steps/gpu$i.busy ] && ! compgen -G "$H/steps/train_gpu$i.*" > /dev/null && [ "$(gpu_processes $i)" = 0 ] && { touch $H/steps/gpu$i.busy; g=$i; break; }; done
    rmdir $H/steps/claim.lock
  fi
  [ -n "$g" ] || sleep 300
done
echo $g > $H/steps/lane_$LANE.gpu; log "GPU $g taken for the dev-endpoint generation ($JOBS)"
for t in microwave bottle_door; do echo "$EXTRA" > $H/docker_extra_$t; done        # the evaluation containers of these tasks' runs get the same endpoint and cache
make_() { ( export ISAAC_GPU=$g CUDA_VISIBLE_DEVICES=$g; cd $N; make -s "$@" < /dev/null ); }
# job: id task selection method generation top-up-generation workers
job() { local id=$1 task=$2 sel=$3 method=$4 gen=$5 top=$6 workers=$7 obs f
  [ -f $H/steps/$id.complete ] && return 0
  mkdir -p $H/steps/superseded; for f in $H/steps/$id.*.failed; do [ -e $f ] && mv $f $H/steps/superseded/$(basename $f).$(date +%H%M); done
  local A="GENERATOR=dexmimicgen TASK=$task SCENE=ours CLUSTER=isaac SELECTION=$sel METHOD=$method"
  local P=$D/pools/dexmimicgen/$task/ours/$sel/$method/$gen TP=$D/pools/dexmimicgen/$task/ours/$sel/$method/$top DS=$D/datasets/dexmimicgen/$task/ours/$sel/$method/$gen
  if [ $task = bottle_door ]; then
    [ -f $T/scene_md5_bottle_door.txt ] || scene_md5 > $T/scene_md5_bottle_door.txt
    [ "$(scene_md5)" = "$(cat $T/scene_md5_bottle_door.txt)" ] || { touch $H/steps/$id.scene.failed; log "$id: STOPPED, the cached scene.usd is not the one the first Bottle Door pool started with (the dev server served another version)"; return 1; }
  fi
  if [ ! -f $P/DONE.json ]; then
    ram_grant $id $workers; log "$id: pool started on GPU $g ($workers processes, dev endpoint), $P"
    make_ generate $A GENERATION=$gen DOCKER_EXTRA="$EXTRA" OVERRIDES="generator.default_max_workers=$workers" > $H/logs/$id.pool.log 2>&1; ram_return $id
    [ -f $P/DONE.json ] || { touch $H/steps/$id.pool.failed; log "$id: pool FAILED (logs/$id.pool.log)"; return 1; }
    log "$id: pool done ($(grep -o '"attempts": [0-9]*' $P/DONE.json | head -1), $(du -s --block-size=1G $P | cut -f1) GB)"; assets > $P/ASSETS.json
  fi
  if [ ! -f $TP/DONE.json ]; then
    ram_grant $id 1; log "$id: top-up pool started on GPU $g (1 process, dev endpoint)"
    make_ generate $A GENERATION=$top DOCKER_EXTRA="$EXTRA" OVERRIDES="generator.default_max_workers=1 generator.reset_render.first_reset_renders=3" > $H/logs/$id.topup.log 2>&1; ram_return $id
    [ -f $TP/DONE.json ] || { touch $H/steps/$id.topup.failed; log "$id: top-up FAILED (logs/$id.topup.log)"; return 1; }
    log "$id: top-up pool done ($(grep -o '"attempts": [0-9]*' $TP/DONE.json | head -1))"; assets > $TP/ASSETS.json
  fi
  for obs in image image_highres; do
    for f in $DS/$obs/n1000_seed0.*; do case "$f" in *before_replacement*) continue;; esac
      [ -e "$f" ] && [ ! -e $DS/$obs/n1000_seed0.REPLACEMENTS.json ] && mv -n "$f" "$DS/$obs/n1000_seed0.before_replacement.${f##*n1000_seed0.}"; done
    if [ ! -f $DS/$obs/n1000_seed0.REPLACEMENTS.json ]; then
      make_ dataset $A GENERATION=$gen OBSERVATION=$obs OVERRIDES="size=1000 $RULE refill_from=[$top]" > $H/logs/$id.final_$obs.log 2>&1 \
        || { touch $H/steps/$id.final_$obs.failed; log "$id: dataset $obs FAILED (logs/$id.final_$obs.log)"; return 1; }
      log "$id: dataset $obs done, $(grep -o 'first-frame jumps: [0-9]* of [0-9]* demonstrations replaced' $H/logs/$id.final_$obs.log | tail -1)"
    fi
    assets > $DS/$obs/n1000_seed0.ASSETS.json; cp -p $TP/ASSETS.json $DS/$obs/n1000_seed0.REFILL_ASSETS.json
  done
  [ -f $H/verify_$id.txt ] && mv -n $H/verify_$id.txt $H/verify_$id.before_replacement.txt
  py -v $D:/data:ro -v $H:/h:ro tmg/isaaclab-dex:latest /h/verify_dataset.py /data/datasets/dexmimicgen/$task/ours/$sel/$method/$gen > $H/verify_$id.txt 2>&1
  touch $H/steps/$id.complete; log "$id: complete (verify_$id.txt)"; }
spec() { case $1 in
  mw_official) echo "microwave official none pool_isaac_twosize pool_isaac_twosize_topup 4";;
  mw_skillmix) echo "microwave ours skillmix pool_isaac_twosize pool_isaac_twosize_topup 4";;
  bddev_official) echo "bottle_door official none pool_isaac_twosize_devapi pool_isaac_twosize_devapi_topup 4";;
  bddev_skillmix) echo "bottle_door ours skillmix_nearest pool_isaac_twosize_devapi pool_isaac_twosize_devapi_topup 4";;
  *) log "unknown job $1";; esac; }
for j in $JOBS; do a=$(spec $j); [ -n "$a" ] && job $j $a; done
mkdir -p $H/steps/superseded; mv -f $H/steps/gpu$g.busy $H/steps/superseded/gpu$g.busy.lane_$LANE.$(date +%H%M%S)
log "GPU $g released (lane finished: $(for j in $JOBS; do [ -f $H/steps/$j.complete ] && echo -n "$j complete; " || echo -n "$j NOT complete; "; done))"
