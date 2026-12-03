#!/bin/bash
# Outage step 3 (about 12:50 KST = 03:50 UTC): stop what still runs, PID-only / by container id, ours only; record it.
# Order: drivers first (so no driver sees its child fail and writes a .failed marker), then their children, then containers.
. $(dirname $0)/common.sh; R=$O/stopped.txt
snapshot $O/before_stop.txt; echo "== stop $(date -u)" >> $R
k() { local p=$1 why=$2; ps -o pid= -p $p > /dev/null 2>&1 || return; echo "kill $p ($why): $(ps -o args= -p $p | cut -c1-200)" >> $R; kill -KILL $p; }
tree() { local p=$1; echo $p; for c in $(ps -o pid= --ppid $p); do tree $c; done; }
# 1. evaluation queue v6 and its run subshells (the drivers of the evaluation runs)
qp=$(cat $H/train_queue.pid); ps -o args= -p $qp | grep -q rebuild_1130/train_queue.sh && for p in $(tree $qp); do ps -o args= -p $p | grep -q "rebuild_1130/train_queue.sh" && k $p "evaluation queue / run subshell"; done
# 2. generation lanes and their subshells
for L in A B; do lp=$(cat $H/dev_lane_$L.pid); ps -o args= -p $lp | grep -q "dev_lane.sh $L" && for p in $(tree $lp); do ps -o args= -p $p | grep -q "rebuild_1130/dev_lane.sh" && k $p "lane $L"; done; done
# 3. checkpoint receiver (normally ended by hf_ckpt/stop already) and the upload stop waiter
rp=$(cat $H/hf_ckpt/ckpt_fetch.pid); ps -o args= -p $rp | grep -q hf_ckpt/ckpt_fetch.sh && k $rp "checkpoint receiver"
sp=$(cat $O/upload_stop.pid 2>/dev/null); [ -n "$sp" ] && ps -o args= -p $sp | grep -q upload_stop_at_boundary && k $sp "upload stop waiter"
# 3b. policy-checkpoint upload (normally stopped already by policy_upload_stop.sh): waiter first, then the uploader
pp=$(cat $O/policy_stop.pid 2>/dev/null); [ -n "$pp" ] && ps -o args= -p $pp | grep -q policy_upload_stop && k $pp "policy upload stop waiter"
for p in $(ps -eo pid=,args= | grep "hf_policy_ckpts_20261202/readme_waiter.py" | grep -v grep | awk '{print $1}') $(ps -eo pid=,args= | grep "hf_policy_ckpts_20261202/hf_policy_uploader.py" | grep -v grep | awk '{print $1}'); do k $p "policy-checkpoint upload ($(grep -E '^.{24}UPLOAD ' $W/logs/hf_policy_ckpts_20261202/uploader.log | tail -1 | cut -c25-140))"; done
# 4. evaluation pipelines (task_policy_pipeline.sh / evaluate_checkpoint.sh / make validate|eval|generate of our checkouts)
for p in $(ps -eo pid=,args= | grep -E "TrackMixGen_isaaclab_resetrender_[0-9a-f]+/scripts/(task_policy_pipeline|evaluate_checkpoint)\.sh|make -s (-C $W/TrackMixGen|generate)|flock -n -E 75 /tmp/tmg_isaacsim" | grep -v grep | awk '{print $1}'); do k $p "evaluation / generation driver"; done
# 5. containers: record then stop (eval, serve, generate: a pool runner ignores SIGTERM, so docker kill)
for id in $(our_containers); do n=$(docker inspect --format '{{.Name}} {{.Config.Image}} {{.Config.Cmd}}' $id | cut -c1-300); echo "container $id $n" >> $R
  case "$n" in *"generate "*) docker kill $id > /dev/null;; *jk_hf_upload_datasets*) docker stop -t 20 $id > /dev/null;; *) docker stop -t 10 $id > /dev/null;; esac; done
# 6. log followers
for p in $(ps -eo pid=,args= | grep "docker logs -f jk_hf_upload_datasets" | grep -v grep | awk '{print $1}'); do k $p "upload log follower"; done
sleep 10; echo "== left after stop" >> $R; ps -eo pid,args | grep -E "rebuild_1130|TrackMixGen_isaaclab" | grep -v grep | cut -c1-200 >> $R; echo "containers: $(our_containers | wc -l)" >> $R
log "STOPPED: see outage_20261203/stopped.txt and before_stop.txt"
cat $R
