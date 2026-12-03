#!/bin/bash
ME=$(id -un)                 # the user whose processes these checks count
export TMG_HOME="${TMG_HOME:?set TMG_HOME to the work folder of this server, ops/README.md}"
# publish_lane.sh (A100, 2026-12-03; uploads approved by the user via the coordinator): per baseline dataset, one at a time:
#   84: after <task>.<b>.VERIFIED_84 -> tmg.data.publish to Mayfull/Mimicgen-<repo> (--sidecars never, size+sha256 read back)
#   224: (disk >= 150 GB) make rerender GENERATION=hub_<b>_highres -> dataset_check curated --resolution 224 --source <84>
#        --renderer egl -> publish to Mayfull/Mimicgen-<repo>-highresolution -> local 224 copy deleted (logged; 84 kept)
# v2: re-render on GPU 6 or 7 only (never GPU 0). One try per step; a failure writes <task>.<b>.FAILED_<step> and that task stops. Checkout 0f6546d (cards without citations).
B="$TMG_HOME"; D=$B/tmg_data; L=$D/scratch_calib/topup_1201; BL=$L/baselines; N=$B/TrackMixGen_publish_0f6546d; SIF=$D/images/tmg_robosuite.sif
export NUMPY_MADVISE_HUGEPAGE=0 SINGULARITYENV_NUMPY_MADVISE_HUGEPAGE=0
MG="GENERATOR=mimicgen IMAGE=robosuite SCENE=ours SELECTION=official CLUSTER=a100"
TASKS="coffee threading stack_three three_piece_assembly square hammer_cleanup mug_cleanup"
say() { echo "$(date -Is) [publish] $*" >> $L/status.txt; }
fail() { touch $BL/$1.$2.FAILED_$3; say "BASELINE STOP $1 $2 at $3: $4"; }
disk_gb() { df --output=avail -BG "$TMG_HOME" | tail -1 | tr -dc 0-9; }
py() { ( cd $N && SINGULARITYENV_PYTHONPATH=$N singularity exec -B $B:$B $SIF python "$@" ); }
spec() {   # baseline -> method generation tag repo card highres_generation trace
  case $1 in
    mininter)   echo "mininter pool_robosuite_image - Mimicgen-mininter mimicgen_mininter hub_mininter_highres pool";;
    deminf)     echo "none union_topup _deminf_c1500 Mimicgen-deminf mimicgen_deminf hub_deminf_highres union";;
    demo_score) echo "none union_topup _demo_score_c1500 Mimicgen-demoscore mimicgen_demo_score hub_demo_score_highres union";; esac; }
rr_gpu() {   # v2 (user 12/3: never GPU 0): GPU 6 or 7, whichever has less memory in use
  nvidia-smi -i 6,7 --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -n 1 | cut -d, -f1; }
step() { local b=$1 t=$2 m g tag repo card hg trace dir F U H log state
  read m g tag repo card hg trace <<< "$(spec $b)"; [ "$tag" = - ] && tag=""
  dir=$D/datasets/mimicgen/$t/ours/official/$m/$g/image; F=$dir/n1000_seed0$tag.hdf5; U=$dir/n1500_seed0.hdf5
  H=$D/datasets/mimicgen/$t/ours/official/$m/$hg/image_highres/n1000_seed0.hdf5; log=$BL/publish_${b}_$t.log; state=$BL/publish_$b
  ls $BL/$t.$b.FAILED_* > /dev/null 2>&1 && return 0
  [ -f $BL/$t.$b.VERIFIED_84 ] || return 1
  if [ ! -f $BL/$t.$b.UPLOADED_84 ]; then
    py -m tmg.data.publish --repo-id Mayfull/$repo --resolution 84 --task $t --file $F --sidecar ${F%.hdf5}.DATASET.json \
      --card configs/publish/$card.yaml --env-file $B/.env --state-dir $state --sidecars never >> $log 2>&1 \
      || { fail $t $b upload_84 "publish rc=$? (see $log)"; return 0; }
    touch $BL/$t.$b.UPLOADED_84; say "$t $b 84x84 on Mayfull/$repo (size and sha256 read back equal)"; fi
  [ -f $BL/$t.$b.UPLOADED_224 ] && return 0
  [ "$(disk_gb)" -ge 150 ] || { say "DISK $(disk_gb) GB (< 150): $t $b 224 re-render waits"; return 1; }
  if [ ! -f $BL/$t.$b.CHECKED_224 ]; then local gg; gg=$(rr_gpu)
    ( cd $N && CUDA_VISIBLE_DEVICES=$gg make -s rerender $MG TASK=$t METHOD=$m GENERATION=$hg OBSERVATION=image_highres OVERRIDES="workers=16" ) >> $log 2>&1 < /dev/null \
      || { fail $t $b rerender "make rerender failed on GPU $gg (see $log)"; return 0; }
    local extra=""; [ $trace = union ] && extra="--union $U"
    py -m tmg.data.dataset_check curated --file $H --resolution 224 --demos 1000 --trace $trace $extra --source $F --renderer egl --out $BL/$t.$b.check_224.json >> $log 2>&1 \
      || { fail $t $b check_224 "dataset_check 224 failed ($BL/$t.$b.check_224.json)"; return 0; }
    touch $BL/$t.$b.CHECKED_224; say "$t $b 224x224 re-render checked (GPU $gg)"; fi
  py -m tmg.data.publish --repo-id Mayfull/$repo-highresolution --resolution 224 --task $t --file $H --sidecar ${H%.hdf5}.DATASET.json \
    --card configs/publish/$card.yaml --env-file $B/.env --state-dir $state --sidecars never >> $log 2>&1 \
    || { fail $t $b upload_224 "publish rc=$? (see $log)"; return 0; }
  touch $BL/$t.$b.UPLOADED_224; say "$t $b 224x224 on Mayfull/$repo-highresolution (size and sha256 read back equal)"
  local n; n=$(stat -c %s "$H"); echo "$(date -Is) DELETE $H ($n bytes) reason: $b 224x224 $t on Mayfull/$repo-highresolution, read-back size and sha256 equal (user OK)" >> $L/deletions.log
  rm -f -- "${H:?}"; say "$t $b local 224x224 copy deleted ($((n / 1000000000)) GB; 84x84 kept)"; return 0; }
say "started pid=$$ (checkout $(git -C $N rev-parse --short HEAD))"
while :; do pending=0
  for b in mininter deminf demo_score; do for t in $TASKS; do step $b $t || pending=1; done; done
  [ $pending = 0 ] && ! pgrep -u "$ME" -f "baseline_ops.sh|deminf_check.sh|demoscore" > /dev/null && break
  sleep 900; done
say "publish lane done"
