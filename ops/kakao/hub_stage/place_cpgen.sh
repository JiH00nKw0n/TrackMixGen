#!/bin/bash
export TMG_HOME="${TMG_HOME:?set TMG_HOME to the work folder of this server, ops/README.md}"
# 2026-12-03: puts each verified CP-Gen 224 file of the staging folder (cpgen_hr_fetch.sh: size and sha256 equal to the Hub LFS
# record) into the dataset path of the code 03f9ea2 configs, so `tmg dataset` keeps it and downloads nothing:
#   official -> datasets/cpgen/<task>/ours/official/none/hub_rerender_baseline/image_highres/n1000_seed0.hdf5
#   skillmix -> datasets/cpgen/<task>/ours/ours/skillmix/hub_rerender/image_highres/n1000_seed0.hdf5
# Next to it: n1000_seed0.HUB.json (repo, commit, bytes, sha256) and the published record as n1000_seed0.PUBLISHED.DATASET.json.
# Same disk (mv). Every 5 minutes until the fetch has ended and nothing is left. No ssh.
B="$TMG_HOME"; ST=$B/tmg_data/hub_stage; D=$B/tmg_data/datasets/cpgen; LOG=$ST/fetch_status.txt
say() { echo "$(date -Is) place: $*" >> $LOG; }
say "placer start pid $$"
while :; do
  for v in $ST/CPGen-*-highresolution/*/VERIFIED; do [ -f "$v" ] || continue; s=$(dirname $v); t=$(basename $s)
    case $s in *official*) dst=$D/$t/ours/official/none/hub_rerender_baseline/image_highres ;; *) dst=$D/$t/ours/ours/skillmix/hub_rerender/image_highres ;; esac
    [ -f $dst/n1000_seed0.hdf5 ] && continue
    read repo commit size sha < $v; mkdir -p $dst
    mv $s/n1000_seed0.hdf5 $dst/n1000_seed0.hdf5 && cp -p $s/n1000_seed0.DATASET.json $dst/n1000_seed0.PUBLISHED.DATASET.json
    echo "{\"repo_id\": \"$repo\", \"filename\": \"$t/n1000_seed0.hdf5\", \"revision\": \"$commit\", \"bytes\": $size, \"sha256\": \"$sha\", \"placed\": \"$(date -Is)\"}" > $dst/n1000_seed0.HUB.json
    say "$repo $t -> $dst ($(stat -c %s $dst/n1000_seed0.hdf5) bytes)"
  done
  pgrep -f cpgen_hr_fetch.sh > /dev/null || { n=0; for v in $ST/CPGen-*-highresolution/*/VERIFIED; do [ -f $(dirname $v)/n1000_seed0.hdf5 ] && n=$((n + 1)); done
    [ $n = 0 ] && { say "placer done (fetch ended; every verified file placed)"; exit 0; }; }
  sleep 300
done
