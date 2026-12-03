#!/bin/bash
# Outage: the policy-checkpoint HF upload (logs/hf_policy_ckpts_20261202) stops at a group boundary.
# readme_waiter.py is stopped first (it starts the 39th group and the READMEs as soon as the uploader is gone). Then the
# uploader is stopped right after its current group ends (a "GROUP ... DONE/FAILED", "SKIP" or "ALL_DONE" line), because a
# group stopped between its runs would refuse on restart ("remote path already has files"). Deadline 03:50 UTC: then it is
# stopped where it is and that group is named in stopped.txt. Local checks only, every 30 s.
. $(dirname $0)/common.sh; PL=$W/logs/hf_policy_ckpts_20261202; R=$O/stopped.txt; echo $$ > $O/policy_stop.pid
up=$(cat $PL/uploader.pid)
for p in $(ps -eo pid=,args= | grep "hf_policy_ckpts_20261202/readme_waiter.py" | grep -v grep | awk '{print $1}'); do
  echo "kill $p (readme_waiter, cwd $(readlink /proc/$p/cwd)): $(ps -o args= -p $p)" >> $R; kill $p; done
ps -o args= -p $up | grep -q hf_policy_uploader.py || { log "policy upload: uploader $up not running at the hold"; exit 0; }
n0=$(grep -cE "GROUP .* (DONE|FAILED)|SKIP |ALL_DONE" $PL/uploader.log); dl=$(date -u -d "2026-12-03T03:50:00Z" +%s)
log "policy upload: readme_waiter stopped; uploader $up stops after its current group ($(grep -E '^.{24}UPLOAD ' $PL/uploader.log | tail -1 | cut -c25-120))"
while ps -o pid= -p $up > /dev/null && [ "$(grep -cE "GROUP .* (DONE|FAILED)|SKIP |ALL_DONE" $PL/uploader.log)" -le "$n0" ] && [ $(date +%s) -lt $dl ]; do sleep 30; done
if ps -o pid= -p $up > /dev/null; then
  b=$([ $(date +%s) -ge $dl ] && echo "DEADLINE, mid-group: $(grep -E '^.{24}UPLOAD ' $PL/uploader.log | tail -1 | cut -c25-160)" || echo "group boundary: $(grep -E "GROUP|SKIP" $PL/uploader.log | tail -1 | cut -c25-160)")
  echo "kill $up (hf_policy_uploader, $b): $(ps -o args= -p $up)" >> $R; kill $up
  log "policy upload: uploader $up stopped ($b)"
fi
