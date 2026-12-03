#!/bin/bash
# Outage step 5 check (read-only).
. $(dirname ${BASH_SOURCE[0]})/common.sh
echo "queue $(cat $H/train_queue.pid): $(ps -o etime=,args= -p $(cat $H/train_queue.pid) | cut -c1-80)"
for L in A B; do echo "lane $L $(cat $H/dev_lane_$L.pid): $(ps -o etime=,args= -p $(cat $H/dev_lane_$L.pid) | cut -c1-90) gpu=$(cat $H/steps/lane_$L.gpu 2>/dev/null)"; done
echo "receiver $(cat $H/hf_ckpt/ckpt_fetch.pid): $(ps -o etime=,args= -p $(cat $H/hf_ckpt/ckpt_fetch.pid) | cut -c1-80)"
docker ps --format '{{.Names}} {{.Image}} {{.Status}}' | grep -E "jk_hf|tmg" | cut -c1-120
awk -v t=$(date -u -d '-15 min' +%Y-%m-%dT%H:%M) '$1 >= t' $H/status.txt | cut -c1-200 | tail -15
grep -v '^$' $U/upload_after_outage.log 2>/dev/null | tail -4 | cut -c1-160
ls $H/steps | grep -E "busy|lane|running|train_gpu" | tr '\n' ' '; echo; free -g | sed -n 2p; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tr '\n' ';'; echo
PL=$W/logs/hf_policy_ckpts_20261202; up=$(cat $PL/uploader.pid)
echo "policy uploader $up: $(ps -o etime=,args= -p $up | cut -c1-90)"; echo "readme_waiter: $(ps -eo pid=,etime=,args= | grep hf_policy_ckpts_20261202/readme_waiter.py | grep -v grep | cut -c1-90)"
s1=$(stat -c %s $PL/uploader.log); sleep 60; s2=$(stat -c %s $PL/uploader.log); echo "uploader.log $s1 -> $s2 bytes in 60 s; last: $(tail -1 $PL/uploader.log | cut -c1-140)"
