#!/bin/bash
# Outage step 2: lets the dataset upload container finish the file it is uploading, then stops it (docker stop) before it
# gets far into the next one. Local checks only (its log file), every 60 s.
. $(dirname $0)/common.sh; L=$U/upload_mw_first.log
ends() { grep -cE "VERIFIED in|MISMATCH|FAILED |finished:" $L; }
n0=$(ends); echo $$ > $O/upload_stop.pid
log "upload: waits for the current file to end ($(grep 'upload starts' $L | tail -1 | cut -c22-100)), then docker stop"
until [ "$(ends)" -gt "$n0" ]; do docker ps --format '{{.Names}}' | grep -q '^jk_hf_upload_datasets$' || break; sleep 60; done
docker stop -t 20 jk_hf_upload_datasets > /dev/null 2>&1
log "upload: container stopped at a file boundary; last line: $(grep -v '^$' $L | tail -1 | cut -c1-160)"
