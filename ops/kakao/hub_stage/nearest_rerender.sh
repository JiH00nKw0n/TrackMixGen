#!/bin/bash
export TMG_HOME="${TMG_HOME:?set TMG_HOME to the work folder of this server, ops/README.md}"
# 2026-12-03 (user/coordinator, decided): the MimicGen SkillMix-nearest datasets of Square and Stack Three (Kakao 84x84,
# datasets/mimicgen/<task>/ours/nearest/skillmix_nearest/pool_robosuite_image/image/n1000_seed0.hdf5, made 11-30 with model_file
# and states for every demo) are rendered again at 224x224 with EGL by an exact state replay (`tmg rerender`, code 86ac635 of
# origin/baselines-publish: union-state check, threaded read), on node1 GPU 6 with WORKERS render processes. The re-render's
# own check (stored states rendered at 84x84 vs the stored frames, thresholds of configs/command/rerender.yaml, unchanged) must
# pass; any failure stops everything (no upload). The command names (selection ours, method skillmix, generation hub_highres)
# only pick the code's 224 settings; source and output are given as paths, so nothing is filed under another method's name.
# Then each file goes once to the PUBLIC dataset repo Mayfull/Mimicgen-skillmix_nearest-highresolution as <task>.hdf5 (secret
# scan, read-back sha256 check; token from $B/.env). The 84x84 sources stay. No ssh.
B="$TMG_HOME"; N=$B/TrackMixGen_rerender_86ac635; D=$B/tmg_data/datasets/mimicgen; ST=$B/tmg_data/hub_stage/nearest_hr
LOG=$ST/status.txt; GPU=6; WORKERS=${WORKERS:-12}; REPO=Mayfull/Mimicgen-skillmix_nearest-highresolution
mkdir -p $ST; say() { echo "$(date -Is) $*" >> $LOG; }
# the secret scanner of the TrackMixGen checkout this script runs from (ops/common/secret_scan.py, ops/README.md)
OPS_COMMON="$(cd "$(dirname "$0")/../../common" 2>/dev/null && pwd)"
[ -f "$OPS_COMMON/secret_scan.py" ] || { echo "secret scanner not found next to this script (ops/common/secret_scan.py); run it from a TrackMixGen checkout" >&2; exit 1; }
export OPS_COMMON
say "start pid $$ (GPU $GPU, workers $WORKERS, code $(cd $N && git rev-parse --short HEAD))"
declare -A SIZE=([square]=2139272150 [stack_three]=3962939778)
for t in square stack_three; do
  src=$D/$t/ours/nearest/skillmix_nearest/pool_robosuite_image/image/n1000_seed0.hdf5; out=$ST/$t/n1000_seed0.hdf5; mkdir -p $ST/$t
  [ "$(stat -c %s $src)" = "${SIZE[$t]}" ] || { say "$t: source size $(stat -c %s $src) != ${SIZE[$t]}; STOP"; exit 1; }
  say "$t: source $(sha256sum $src | cut -d' ' -f1) ($(stat -c %s $src) B); rerender start"
  if [ ! -f $out ]; then
    ( source $B/setup/env.sh "" > /dev/null 2>&1; export TMG_NATIVE_ROOT=$B TMG_REVISION=86ac635 CUDA_VISIBLE_DEVICES=$GPU EGL_DEVICE_ID=$GPU MUJOCO_EGL_DEVICE_ID=$GPU
      cd $N && make -s rerender GENERATOR=mimicgen TASK=$t SCENE=ours SELECTION=ours METHOD=skillmix GENERATION=hub_highres OBSERVATION=image_highres CLUSTER=kakao \
        OVERRIDES="source=$src output=$out workers=$WORKERS" ) > $ST/rerender_$t.log 2>&1 < /dev/null \
      || { say "$t: RERENDER FAILED or its check did not pass (rerender_$t.log): $(grep -iE 'error|exceed|mismatch|differ' $ST/rerender_$t.log | tail -2 | tr '\n' ' ' | cut -c1-300); STOP, nothing uploaded"; exit 1; }
  fi
  say "$t: rerender done: $(grep -E 'verify|mean abs|\[tmg\] rerender' $ST/rerender_$t.log | tail -4 | tr '\n' ' ' | cut -c1-400)"
  sha=$(sha256sum $out | cut -d' ' -f1); size=$(stat -c %s $out); say "$t: output $size B sha256 $sha"
  HF_HOME=$ST/hf_home HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_TOKEN_PATH=$ST/no_token HF_XET_CHUNK_CACHE_SIZE_BYTES=0 HF_HUB_DISABLE_PROGRESS_BARS=1 \
  $B/envs/train/bin/python -I - $REPO $t $out $sha <<'PY' >> $ST/upload_$t.log 2>&1 || { say "$t: UPLOAD FAILED or not verified (upload_$t.log); not retried"; exit 1; }
import os, sys
sys.path.insert(0, os.environ["OPS_COMMON"])
from secret_scan import scan
from huggingface_hub import HfApi
repo, task, path, sha = sys.argv[1:5]
hits = scan([path])
if hits: sys.exit(f"secret scan hits: {hits}")
print("secret scan: clean (the hdf5 is binary; nothing else is uploaded with it)")
tok = [l.split("=", 1)[1].strip().strip("\"'") for l in open(os.path.join(os.environ["TMG_HOME"], ".env")) if l.startswith("HF_TOKEN=")][0]
api = HfApi(token=tok)
api.create_repo(repo, repo_type="dataset", private=False, exist_ok=True)
if api.repo_info(repo, repo_type="dataset").private: sys.exit(f"{repo} is not public; nothing uploaded")
api.upload_file(path_or_fileobj=path, path_in_repo=f"{task}.hdf5", repo_id=repo, repo_type="dataset",
                commit_message=f"{task}: 224x224 EGL state-replay re-render of the SkillMix-nearest dataset (scene XML kept)")
i = api.get_paths_info(repo, [f"{task}.hdf5"], repo_type="dataset")[0]
if i.size != os.path.getsize(path) or i.lfs.sha256 != sha: sys.exit(f"read-back mismatch: {i.size} {i.lfs.sha256}")
print(f"uploaded and verified {repo}/{task}.hdf5 {i.size} B sha256 {i.lfs.sha256}")
PY
  say "$t: $(tail -1 $ST/upload_$t.log)"
done
say "all done"
