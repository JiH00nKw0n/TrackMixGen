#!/bin/bash
export TMG_HOME="${TMG_HOME:?set TMG_HOME to the work folder of this server, ops/README.md}"
# 2026-12-03 (coordinator, option a): the CP-Gen evaluation scenes Kakao lacks, from the private Mayfull/tmg-eval-resets (copied
# by the Isaac agent from the A100 originals): coffee, threading and hammer_cleanup, fetched once each with the Mayfull token from $B/.env
# (own HF_HOME, never the default token file), md5 checked against the Isaac report, then put into tmg_data/resets/cpgen/<task>/ours/
# (an existing file is never overwritten). The local mug_cleanup and three_piece_assembly copies are only compared (md5). No ssh.
B="$TMG_HOME"; R=$B/tmg_data/resets/cpgen; W=$B/tmg_data/hub_stage/resets; ST=$B/tmg_data/hub_stage/fetch_status.txt
declare -A MD5=([coffee]=87a058874bee033203efaba047724d91 [threading]=091de8fa836dbf412f0d499a11f74cbd [hammer_cleanup]=49fb42efec7541112d87d8592d5f2e09 [mug_cleanup]=b05f2cdc0e9757882cdf8c1a761426a5 [three_piece_assembly]=dbab97673de8200c6a38c532f0c253df)
say() { echo "$(date -Is) resets: $*" >> $ST; }
mkdir -p $W/hf_home
for t in threading coffee hammer_cleanup; do dst=$R/$t/ours/val25_test300_seed202600.hdf5
  [ -f $dst ] && { say "$t: already present, md5 $(md5sum $dst | cut -d' ' -f1)"; continue; }
  HF_HOME=$W/hf_home HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_TOKEN_PATH=$W/hf_home/no_token $B/envs/train/bin/python -I - $t $W <<'PY' >> $W/fetch.log 2>&1 || { say "$t: FAILED download"; continue; }
import os, sys
from huggingface_hub import hf_hub_download
t, out = sys.argv[1:3]
tok = [l.split("=", 1)[1].strip().strip("\"'") for l in open(os.path.join(os.environ["TMG_HOME"], ".env")) if l.startswith("HF_TOKEN=")][0]
print(hf_hub_download("Mayfull/tmg-eval-resets", f"resets/cpgen/{t}/ours/val25_test300_seed202600.hdf5", repo_type="dataset", token=tok, local_dir=out))
PY
  f=$W/resets/cpgen/$t/ours/val25_test300_seed202600.hdf5; got=$(md5sum $f | cut -d' ' -f1)
  if [ "$got" = "${MD5[$t]}" ]; then mkdir -p $(dirname $dst); mv $f $dst; echo "{\"repo\": \"Mayfull/tmg-eval-resets\", \"md5\": \"$got\", \"source\": \"A100 original via Isaac\", \"placed\": \"$(date -Is)\"}" > ${dst%.hdf5}.HUB.json; say "$t: placed, md5 $got (matches)"
  else say "$t: md5 MISMATCH $got != ${MD5[$t]}; not placed"; fi
done
m=$(md5sum $R/mug_cleanup/ours/val25_test300_seed202600.hdf5 | cut -d' ' -f1); say "mug_cleanup local md5 $m ($([ $m = ${MD5[mug_cleanup]} ] && echo matches || echo MISMATCH) Isaac ${MD5[mug_cleanup]})"
m=$(md5sum $R/three_piece_assembly/ours/val25_test300_seed202600.hdf5 | cut -d' ' -f1); say "three_piece_assembly local md5 $m ($([ $m = ${MD5[three_piece_assembly]} ] && echo matches || echo MISMATCH) A100 ${MD5[three_piece_assembly]})"
rm -rf $W/resets $W/hf_home/xet 2>/dev/null; say "resets fetch done"
