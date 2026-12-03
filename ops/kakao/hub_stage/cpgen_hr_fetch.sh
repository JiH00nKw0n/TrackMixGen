#!/bin/bash
export TMG_HOME="${TMG_HOME:?set TMG_HOME to the work folder of this server, ops/README.md}"
# 2026-12-03 (user: "응 그렇게 해", CP-Gen π0.5 on Kakao): the CP-Gen 224x224 datasets (Mayfull/CPGen-official-highresolution and
# Mayfull/CPGen-skillmix-highresolution; coffee, threading, three_piece_assembly, hammer_cleanup, mug_cleanup) are downloaded
# once each (Mayfull token from $B/.env inside python; own HF_HOME; no ~/.cache token) into a staging folder on the same
# disk, $STAGE/<repo>/<task>/n1000_seed0.{hdf5,DATASET.json}, and checked: size and sha256 against the Hub LFS metadata.
# They are moved into the dataset paths of the CP-Gen 224 generation configs once those exist (a code change). Order: the
# files of the first runs first. One attempt per file; results in $STAGE/fetch_status.txt.
B="$TMG_HOME"; STAGE=$B/tmg_data/hub_stage; ST=$STAGE/fetch_status.txt; mkdir -p $STAGE/hf_home
say() { echo "$(date -Is) $*" >> $ST; }
py() { HF_HOME=$STAGE/hf_home HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_TOKEN_PATH=$STAGE/hf_home/no_token HF_XET_CHUNK_CACHE_SIZE_BYTES=0 HF_HUB_DISABLE_PROGRESS_BARS=1 $B/envs/train/bin/python -I "$@"; }
say "fetch start pid $$"
for t in coffee threading three_piece_assembly hammer_cleanup mug_cleanup; do for k in official skillmix; do
  r=Mayfull/CPGen-$k-highresolution; d=$STAGE/CPGen-$k-highresolution/$t; f=$d/n1000_seed0.hdf5; mkdir -p $d
  [ "$(df -BG --output=avail $B | tail -1 | tr -dc 0-9)" -ge 300 ] || { say "$r $t: NOT fetched, disk under 300 GB"; continue; }
  meta=$(py - $r $t <<'PY'
import os, sys
from huggingface_hub import HfApi
r, t = sys.argv[1:3]
tok = [l.split("=", 1)[1].strip().strip("\"'") for l in open(os.path.join(os.environ["TMG_HOME"], ".env")) if l.startswith("HF_TOKEN=")][0]
api = HfApi(token=tok); c = next(iter(api.list_repo_commits(r, repo_type="dataset"))).commit_id
i = api.get_paths_info(r, [f"{t}/n1000_seed0.hdf5"], repo_type="dataset", revision=c)[0]
print(c, i.size, i.lfs.sha256)
PY
) || { say "$r $t: FAILED to read Hub metadata"; continue; }
  read commit size sha <<< "$meta"
  if [ -f $d/VERIFIED ]; then say "$r $t: already verified"; continue; fi
  py - $r $t $commit $STAGE/CPGen-$k-highresolution <<'PY' >> $STAGE/fetch.log 2>&1 || { say "$r $t: FAILED download (fetch.log)"; continue; }
import os, sys
from huggingface_hub import hf_hub_download
r, t, rev, out = sys.argv[1:5]
tok = [l.split("=", 1)[1].strip().strip("\"'") for l in open(os.path.join(os.environ["TMG_HOME"], ".env")) if l.startswith("HF_TOKEN=")][0]
for name in (f"{t}/n1000_seed0.DATASET.json", f"{t}/n1000_seed0.hdf5"):
    print(hf_hub_download(r, name, repo_type="dataset", revision=rev, token=tok, local_dir=out))
PY
  got=$(stat -c %s $f); gs=$(sha256sum $f | cut -d' ' -f1)
  if [ "$got" = "$size" ] && [ "$gs" = "$sha" ]; then echo "$r $commit $size $sha" > $d/VERIFIED; say "$r $t: OK $size bytes, sha256 $sha (commit ${commit:0:12})"
  else say "$r $t: FAILED check: size $got/$size sha256 $gs/$sha"; fi
done; done
rm -rf $STAGE/*/.cache; say "fetch done"
