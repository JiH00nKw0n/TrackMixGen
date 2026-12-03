#!/bin/bash
# Runs the outage steps on Isaac itself at fixed times (no ssh needed): hold.sh at 2026-12-03 03:00 UTC (12:00 KST),
# stop.sh then fixup.sh at 03:50 UTC (12:50 KST). Cancel: touch outage_20261203/cancel (checked every 60 s).
. $(dirname $0)/common.sh; echo $$ > $O/scheduler.pid
at_() { local t=$(date -u -d "$1" +%s); while [ $(date +%s) -lt $t ]; do [ -f $O/cancel ] && { log "scheduler cancelled"; exit 0; }; sleep 60; done; }
log "scheduler pid $$: hold.sh at 2026-12-03 03:00 UTC, stop.sh + fixup.sh at 03:50 UTC"
at_ "2026-12-03T03:00:00Z"; bash $O/hold.sh > $O/hold.out 2>&1
at_ "2026-12-03T03:50:00Z"; bash $O/stop.sh > $O/stop.out 2>&1; bash $O/fixup.sh > $O/fixup.out 2>&1
log "scheduler done (hold 03:00, stop + fixup 03:50 UTC); restart after the move: bash $O/restart.sh"
