#!/bin/bash
export TMG_HOME="${TMG_HOME:?set TMG_HOME to the work folder of this server, ops/README.md}"
# nas_delete.sh (A100, user 12/3 17:55 "전부 지워"): delete the CONTENTS of $NAS_OLD (old) and $NAS_NEW (new,
# partial copy): only the 15 named folders, one at a time, rm -rf --one-file-system per name; the two user folders stay.
# No retries; an rm error is logged and the next name follows. Low priority. Replaces the folder-move rsync (never rerun it).
LOG=$TMG_HOME/tmg_data/scratch_calib/topup_1201/nas_delete_20261203.log
NAMES="archived_experiments correction_content_audit_20261013 far_generation_diagnosis_20261013 four_condition_success_20261011 hypothesis_clipped_20261014 lag_aware_replay_20261013 lag_aware_stage3_20261013 lag_aware_stage3_horizon600_20261013 path_following_approach_ablation_20261013 path_following_approach_training_20261013 path_following_horizon800_20261013 path_following_labels_20261013 random_recovery_20261010 recovery_speed_followup_20261012 stack_grad_clip_20261014"
log() { echo "$(date -Is) $*" >> $LOG; }
log "start pid=$$"
for dir in "$NAS_OLD" "$NAS_NEW"; do
  log "$dir du before: $(du -sh "${dir:?}" 2>&1 | cut -f1), files: $(find "${dir:?}" -xdev -type f 2>/dev/null | wc -l)"
  for name in $NAMES; do
    p="${dir:?}/${name:?}"; [ -e "$p" ] || { log "$p: not present"; continue; }
    [ -L "$p" ] && { log "$p: is a symlink, skipped"; continue; }
    log "$p: rm -rf --one-file-system start"
    rm -rf --one-file-system -- "$p" >> $LOG 2>&1 && log "$p: deleted" || log "$p: rm exited with an error (logged above), next"
  done
  log "$dir du after: $(du -sh "${dir:?}" 2>&1 | cut -f1), files left: $(find "${dir:?}" -xdev -type f 2>/dev/null | wc -l), entries: $(ls -A "${dir:?}" | tr '\n' ' ')"
done
log "done"
