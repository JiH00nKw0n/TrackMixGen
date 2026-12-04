export TMG_HOME="${TMG_HOME:?set TMG_HOME to the work folder of this server, ops/README.md}"
# Isaac outage 2026-12-03 (server move ~13:00 KST = 04:00 UTC). Shared paths. Sourced by the other scripts.
ME=$(id -un)                 # our processes are the ones of this user (the status grep below)
W="$TMG_HOME"; H=$W/rebuild_1130; D=$W/tmg_data; U=$H/hf_upload; O=$H/outage_20261203
SUP=$H/steps/superseded; mkdir -p $O $SUP
log() { echo "$(date -Is) outage: $*" >> $H/status.txt; echo "$(date -Is) $*" >> $O/outage.log; }
# our containers: tmg images with our data folder mounted
our_containers() { for id in $(docker ps -q); do docker inspect --format '{{range .Mounts}}{{.Source}} {{end}}' $id | grep -q "$W" && echo $id; done; }
snapshot() {   # $1 = file
  { date -u; echo "== processes"; ps -eo pid,ppid,etimes,args | grep -E "$ME|rebuild_1130" | grep -vE "grep|isaaclab.entrypoint" | cut -c1-260
    echo "== containers"; for id in $(our_containers); do echo "$id $(docker inspect --format '{{.Name}} {{.Config.Image}} {{.State.StartedAt}} {{.Config.Cmd}}' $id | cut -c1-300)"; done
    echo "== steps"; ls $H/steps | grep -v "^superseded$" | tr '\n' ' '; echo
    echo "== pools (attempts per chunk; 250 each)"; for q in $D/pools/dexmimicgen/*/ours/*/*/pool_isaac_twosize_devapi*; do [ -d $q/chunks ] || continue; echo "${q#$D/pools/}: $([ -f $q/DONE.json ] && echo DONE || for c in $q/chunks/*; do echo -n "$(basename $c) $(wc -l < $c/records/attempts.jsonl 2>/dev/null)$([ -f $c/CHUNK_DONE.json ] && echo D) "; done)"; done
    echo "== eval runs in progress"; for f in $H/steps/train_*.running; do [ -e $f ] || continue; id=$(basename $f .running); id=${id#train_}; echo "$id: $(ls -d $D/results_regen_*/$id 2>/dev/null)"; done
    for r in $D/runs/*mimicgen/*/ours/*/*/*/image/*/seed*; do [ -f $r/FETCHED.json ] || continue; echo "${r#$D/runs/}: val $(ls $r/eval/val_h*/*/eval_summary.json 2>/dev/null | wc -l)/10, test $(ls $r/eval/test_h*/*/eval_summary.json 2>/dev/null | wc -l), episode files $(find $r/eval -type f 2>/dev/null | wc -l)"; done
    echo "== upload"; tail -3 $U/upload_mw_first.log | cut -c1-200; ls $U/records | tr '\n' ' '; echo
    free -g | sed -n 1,2p; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader; } > $1 2>&1; }
