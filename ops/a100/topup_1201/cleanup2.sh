#!/bin/bash
ME=$(id -un)                 # the user whose processes these checks count
export TMG_HOME="${TMG_HOME:?set TMG_HOME to the work folder of this server, ops/README.md}"
# cleanup2.sh (A100, 2026-12-03; user OK "두가지다"): bulky data files only (hdf5), every file checked and logged; no folder removal.
#  1. official 84 duplicate copies (official/none/pool_robosuite_image/image/n1000_seed0.hdf5) when the hub_baseline twin
#     exists with the same size and md5; sidecars kept
#  2. MinInter pools' hdf5 files, per task once its MinInter 84 dataset is verified and uploaded (UPLOADED_84 + upload record ok)
#  3. MimicGen top-up pools' hdf5 files, per task once its n500 dataset and n1500 union exist and the union passed the
#     DemInf check (<task>.deminf.VERIFIED_84, which checks every demo against the union file); no union process running
# Untouched: CP-Gen pools, factor pools, unions, datasets in use. Runs until every task is done (15 min between rounds).
B="$TMG_HOME"; D=$B/tmg_data; L=$D/scratch_calib/topup_1201; BL=$L/baselines; LOG=$L/deletions.log
TASKS="coffee threading stack_three three_piece_assembly square hammer_cleanup mug_cleanup"
say() { echo "$(date -Is) [cleanup2] $*" >> $L/status.txt; }
FREED=0
open_by_us() { ls -l /proc/[0-9]*/fd 2>/dev/null | grep -qF "$1"; }
del() { local f=$1 why=$2 n; open_by_us "$f" && { say "KEEP $f: open by a process"; return; }
  n=$(stat -c %s "$f"); echo "$(date -Is) DELETE $f ($n bytes) reason: $why" >> $LOG; rm -f -- "${f:?}" && FREED=$((FREED + n)); }
pool_files() { find "$1" -type f -name '*.hdf5' -size +1M -print0; }
before=$(df --output=avail -BG "$TMG_HOME" | tail -1 | tr -dc 0-9)
for t in coffee threading stack_three three_piece_assembly; do
  a=$D/datasets/mimicgen/$t/ours/official/none/pool_robosuite_image/image/n1000_seed0.hdf5; h=$D/datasets/mimicgen/$t/ours/official/none/hub_baseline/image/n1000_seed0.hdf5
  [ -f "$a" ] || continue
  if [ -f "$h" ] && [ "$(stat -c %s "$a")" = "$(stat -c %s "$h")" ] && [ "$(md5sum < "$a")" = "$(md5sum < "$h")" ]; then
    del "$a" "official 84 duplicate of $t: hub_baseline twin has the same size and md5 (user OK 12/3)"
  else say "KEEP $a: twin missing or different"; fi; done
done1=""; done3=""
while :; do
  for t in $TASKS; do
    case " $done1 " in *" $t "*) ;; *)
      P=$D/pools/mimicgen/$t/ours/official/mininter/pool_robosuite_image; r=$BL/publish_mininter/$t.upload_84.json
      if [ -f $BL/$t.mininter.UPLOADED_84 ] && [ -f $BL/$t.mininter.VERIFIED_84 ] && python3 -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('ok') else 1)" $r 2>/dev/null; then
        while IFS= read -r -d '' f; do del "$f" "MinInter pool of $t: 1,000-demo dataset verified and on Mayfull/Mimicgen-mininter (read-back equal) (user OK 12/3)"; done < <(pool_files $P)
        done1="$done1 $t"; say "$t MinInter pool hdf5 files deleted (logs, json kept)"; fi;; esac
    case " $done3 " in *" $t "*) ;; *)
      P=$D/pools/mimicgen/$t/ours/official/none/pool_topup; dir=$D/datasets/mimicgen/$t/ours/official/none
      if [ -f $dir/pool_topup/image/n500_seed0.hdf5 ] && [ -f $dir/union_topup/image/n1500_seed0.hdf5 ] && [ -f $BL/$t.deminf.VERIFIED_84 ] \
         && ! pgrep -u "$ME" -f "TASK=$t METHOD=none GENERATION=(union_topup|pool_topup)" > /dev/null; then
        while IFS= read -r -d '' f; do del "$f" "MimicGen top-up pool of $t: n500 dataset and n1500 union built, union checked (user OK 12/3)"; done < <(pool_files $P)
        done3="$done3 $t"; say "$t top-up pool hdf5 files deleted (logs, json kept)"; fi;; esac
  done
  after=$(df --output=avail -BG "$TMG_HOME" | tail -1 | tr -dc 0-9)
  say "round: freed $((FREED / 1000000000)) GB so far (disk $before -> $after GB); MinInter pools done:$done1; top-up pools done:$done3"
  [ $(echo $done1 | wc -w) = 7 ] && [ $(echo $done3 | wc -w) = 7 ] && break
  sleep 900; done
say "all done"
