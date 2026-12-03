#!/bin/bash
export TMG_HOME="${TMG_HOME:?set TMG_HOME to the work folder of this server, ops/README.md}"
# 2026-12-03 (user: "응 교체해"; Three Piece Assembly once its file was on the Hub): the official 224x224 datasets of the tasks
# named on the command line, that the π0.5 baseline lanes read, are
# replaced by the regenerated files on the Hub (Mayfull/Mimicgen-official-highresolution, uploaded 2026-12-02 by the A100
# regeneration). Per task: download next to the target as .new (pinned commit, Mayfull token from $B/.env, own HF_HOME),
# check size and sha256 against the Hub LFS metadata and 1,000 demos; then wait (every 5 minutes, on this node) until no
# process here has the old file open and no π0.5 training of that task's baseline runs; then the old file and its sidecars
# go to *.olddata_20261203 (kept), .new goes into place, HUB.json records the source, and only then the held claim
# claims4/<task>_baseline_202603 is released (rmdir). Every action is logged to vla_queue.log. The Hub commit of a task is the
# newest one whose title starts with "<task>:" (the A100 lane's upload). Runs on node 0, where the π0.5 lanes run.
#   nohup vla_swap_tasks.sh <task> ... > $W/logs/vla_swap_<tasks>.out 2>&1 &
B="$TMG_HOME"; L=$B/logs/pi05_30k_hr; W=$B/regen_st3_1202; REPO=Mayfull/Mimicgen-official-highresolution
TAG=olddata_20261203; EVERY=300
log() { echo "$(date '+%F %T') [$(hostname) swap] $*" >> $L/vla_queue.log; }
py() { HF_HOME=$W/hf_home_vla HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_TOKEN_PATH=$W/hf_home_vla/no_token $B/envs/train/bin/python -I "$@"; }
holders() { local f=$1 p; for p in /proc/[0-9]*; do ls -l $p/fd 2>/dev/null | grep -qF -- "$f" && echo ${p#/proc/}; done; }
trainers() { pgrep -f "tmg train .*task=$1 .*selection=official .*generation=hub_baseline_highres" ; }
swap_one() { local t=$1 d f new info sha size full got n
  d=$B/tmg_data/datasets/mimicgen/$t/ours/official/none/hub_baseline_highres/image_highres; f=$d/n1000_seed0.hdf5; new=$f.new
  info=$(py - "$REPO" "$t.hdf5" <<'PY'
import os, sys
from huggingface_hub import HfApi
repo, name = sys.argv[1:3]; task = name[:-5]
tok = [l.split("=", 1)[1].strip().strip("\"'") for l in open(os.path.join(os.environ["TMG_HOME"], ".env")) if l.startswith("HF_TOKEN=")][0]
api = HfApi(token=tok)
full = [c.commit_id for c in api.list_repo_commits(repo, repo_type="dataset") if c.title.startswith(task + ":")][0]
i = api.get_paths_info(repo, [name], repo_type="dataset", revision=full)[0]
print(full, i.size, i.lfs.sha256)
PY
) || { log "$t: FAILED to read Hub metadata"; return 1; }
  read full size sha <<< "$info"; log "$t: Hub $REPO/$t.hdf5 commit $full, $size bytes, sha256 $sha"
  if [ ! -f $new ]; then
    mkdir -p $W/dl_$t; log "$t: downloading to $new"
    py - "$REPO" "$t.hdf5" "$full" "$W/dl_$t" <<'PY' >> $W/logs/vla_swap_download.log 2>&1 || { log "$t: FAILED download"; return 1; }
import os, sys
from huggingface_hub import hf_hub_download
repo, name, rev, out = sys.argv[1:5]
tok = [l.split("=", 1)[1].strip().strip("\"'") for l in open(os.path.join(os.environ["TMG_HOME"], ".env")) if l.startswith("HF_TOKEN=")][0]
print(hf_hub_download(repo, name, repo_type="dataset", revision=rev, token=tok, local_dir=out))
PY
    mv $W/dl_$t/$t.hdf5 $new && rm -rf $W/dl_$t
  fi
  got=$(stat -c %s $new); [ "$got" = "$size" ] || { log "$t: FAILED size $got != $size; nothing swapped"; return 1; }
  got=$(sha256sum $new | cut -d' ' -f1); [ "$got" = "$sha" ] || { log "$t: FAILED sha256 $got != $sha; nothing swapped"; return 1; }
  n=$(py -c "import h5py,sys; f=h5py.File(sys.argv[1],'r'); d=f['data']; k=[x for x in d if x.startswith('demo_')]; print(len(k), d[k[0]]['obs/agentview_image'].shape[1:])" $new 2>&1)
  log "$t: .new verified: size ok, sha256 ok, demos/image $n"
  case "$n" in "1000 (224, 224, 3)") ;; *) log "$t: FAILED demo/image check ($n); nothing swapped"; return 1 ;; esac
  while :; do h=$(holders $f); tr=$(trainers $t); [ -z "$h$tr" ] && break
    log "$t: waiting, old file open by pid(s) $(echo $h) / baseline training $(echo $tr)"; sleep $EVERY; done
  for x in $f ${f%.hdf5}.DATASET.json ${f%.hdf5}.resolved_config.yaml $d/provenance.json; do [ -f $x ] && mv $x $x.$TAG; done
  mv $new $f
  echo "{\"repo_id\": \"$REPO\", \"filename\": \"$t.hdf5\", \"revision\": \"$full\", \"bytes\": $size, \"sha256\": \"$sha\", \"demos\": 1000, \"image\": [224, 224, 3], \"replaces\": \"n1000_seed0.hdf5.$TAG (with its sidecars)\", \"placed\": \"$(date -Is)\"}" > ${f%.hdf5}.HUB.json
  log "$t: SWAPPED: old file and sidecars -> *.$TAG, regenerated file in place ($size bytes, sha256 ok, commit $full), HUB.json written"
  rmdir $L/claims4/${t}_baseline_202603 && log "$t: released claim claims4/${t}_baseline_202603" || log "$t: claim claims4/${t}_baseline_202603 NOT released (rmdir failed)"
}
log "swap start pid=$$ ($*)"
for t in "$@"; do swap_one $t; done
log "swap done"
