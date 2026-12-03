#!/bin/bash
ME=$(id -un)                 # the user whose processes these checks count
export TMG_HOME="${TMG_HOME:?set TMG_HOME to the work folder of this server, ops/README.md}"
# ckpt_lane.sh v2 (A100, 2026-12-03; user: once a run is evaluated and its upload is verified, ALL its checkpoint data goes):
# every MimicGen run on the A100 (baselines, factor, nearest, ...) with a finished test (selected checkpoint, 300 test episodes)
# and no process using it: ckpt_upload.py uploads what the private Mayfull/mimicgen-policy-ckpts lacks (earlier uploads are
# reused) and reads back size and sha256 of every file of the selected checkpoint and its test; only when all match, the
# bulky files (> 1 MiB) of EVERY checkpoint folder (selected included) and every training_state file are deleted. Small run
# files stay (SELECTED.json, train_result.json, validation.jsonl, provenance.json, resolved_config.yaml, eval/, logs).
# Excluded: Demo-SCORE base runs (official/none/union_topup/image/<policy>/ without a curation tag), renamed folders.
# LIST=1: print the qualifying runs and their checkpoint sizes, change nothing. One run at a time, 15 min between rounds.
B="$TMG_HOME"; D=$B/tmg_data; L=$D/scratch_calib/topup_1201; BL=$L/baselines; SIF=$D/images/tmg_robosuite.sif; LOG=$L/deletions.log
say() { echo "$(date -Is) [ckpt_lane] $*" >> $L/status.txt; }
open_by_us() { ls -l /proc/[0-9]*/fd 2>/dev/null | grep -qF "$1"; }
runs() { ls -d $D/runs/mimicgen/*/*/*/*/*/*/*/seed* 2>/dev/null | grep -v -E '\.(stuck|hang|statevae)_' | grep -v -E '/official/none/union_topup/image/(diffusion_policy|bc_rnn)/seed'; }
finished() { local run=$1 sel n; [ -f "$run/SELECTED.json" ] || return 1
  sel=$(python3 -c "import json,sys,os; print(os.path.basename(json.load(open(sys.argv[1]))['checkpoint']))" $run/SELECTED.json 2>/dev/null) || return 1
  [ -d "$run/checkpoints/$sel" ] || return 1
  n=$(python3 -c "import json,sys,glob; f=sorted(glob.glob(sys.argv[1]+'/eval/test_h*/'+sys.argv[2]+'/eval_summary.json')); s=json.load(open(f[-1])) if f else {}; b=(s.get('by_split') or {}).get('test') or s.get('all') or {}; print(b.get('n',0))" $run $sel 2>/dev/null)
  [ "$n" = 300 ] && ! pgrep -u "$ME" -f "$run" > /dev/null; }
bulky() { { find "$1/checkpoints" -type f -size +1M -print0; find "$1" -path "$1/checkpoints" -prune -o -type f -name 'training_state*' -size +1M -print0; } 2>/dev/null; }
mkdir -p $BL/ckpt_state
if [ "${LIST:-0}" = 1 ]; then for run in $(runs); do finished $run || continue; s=$(du -sb $run/checkpoints 2>/dev/null | cut -f1)
  [ "${s:-0}" -gt 1048576 ] && echo "$((s / 1000000)) MB ${run#$D/runs/}"; done; exit 0; fi
say "v2 started pid=$$ (all checkpoint data of a verified run goes)"
while :; do
  for run in $(runs); do
    st=$BL/ckpt_state/$(echo ${run#$D/runs/} | tr '/' '_').json
    [ -f "$st" ] && python3 -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('pruned_all') else 1)" $st 2>/dev/null && continue
    finished $run || continue
    [ -n "$(bulky $run | tr -d '\0')" ] || continue
    singularity exec -B $B:$B $SIF python $L/ckpt_upload.py $run $st >> $BL/ckpt_lane.log 2>&1 \
      || { say "UPLOAD MISMATCH or error for ${run#$D/runs/} (nothing deleted; $st)"; continue; }
    freed=0
    while IFS= read -r -d '' f; do open_by_us "$f" && continue; b=$(stat -c %s "$f")
      echo "$(date -Is) DELETE $f ($b bytes) reason: checkpoint data of an evaluated run; selected checkpoint and test on Mayfull/mimicgen-policy-ckpts, size and sha256 read back equal (user 12/3)" >> $LOG
      rm -f -- "${f:?}" && freed=$((freed + b)); done < <(bulky $run)
    python3 -c "import json,sys; p=sys.argv[1]; j=json.load(open(p)); j['pruned_all']=True; j['freed_bytes']=int(sys.argv[2]); open(p,'w').write(json.dumps(j, indent=1))" $st $freed
    say "${run#$D/runs/mimicgen/}: verified on HF ($(python3 -c "import json,sys; j=json.load(open(sys.argv[1])); print(j['uploaded_now'], 'files uploaded now of', j['files'])" $st)); checkpoint data deleted ($((freed / 1000000)) MB)"
  done
  sleep 900; done
