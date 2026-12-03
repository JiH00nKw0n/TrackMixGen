#!/usr/bin/env bash
# Build a task's SkillMix rule file from scratch when it is missing:
#   configs/experiment/generator/<GENERATOR>/coefficients/[<rule_folder>/]<TASK>.yaml  (read by method skillmix)
# The source-selection rule (SELECTION, configs/experiment/selection/<SELECTION>.yaml) names the file: `rule_folder` is the
# sub-folder of a rule with files of its own (nearest), and `fit_selection` the rule whose files and fit pools it shares
# (official reads the files of ours); without either, the rule's own pools and the folder itself (ours).
# A method whose mixing has rule files of its own (skillmix_nearest: `mixing.rule_folder`, `mixing.randmix_method`) gets
# them from pools of the given SELECTION: its randmix pool is made with that method config under its randmix method name.
# The file is fitted (tmg fit_coefficients) on two pools of the same code, settings and chunk seeds, both of that selection
# and generation pool_unmix (configs/experiment/generation/pool_unmix.yaml: 2,000 attempts, no images, the sizes of the
# pools the committed rule files were fitted on):
#   unmix        method none                                  (one source per subtask), folder none/pool_unmix
#   randmix  method skillmix, mixing.rule=randmix     (random Dirichlet weights), folder skillmix_randmix/pool_randmix
# A finished pool is reused; an unfinished one resumes its missing chunks. A rule file that exists is left as it is
# (delete it to refit).
#   GENERATOR=mimicgen TASK=threading SCENE=ours SELECTION=ours CLUSTER=a100 scripts/ensure_coefficients.sh
#   METHOD=<method config>: do nothing unless that method mixes with SkillMix's softmax rule (`make generate` uses this)
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
# method config $2 (or a method file it inherits through its defaults list) has a line matching $1
method_has() {
  local file="$REPO/configs/experiment/method/$2.yaml" base
  [ -f "$file" ] || return 1
  grep -qE "$1" "$file" && return 0
  for base in $(sed -nE 's/^  - ([A-Za-z0-9_]+)$/\1/p' "$file"); do
    method_has "$1" "$base" && return 0
  done
  return 1
}
# value of the two-space-indented key $1 in method config $2 or the first method file it inherits that has it (else empty)
method_value() {
  local file="$REPO/configs/experiment/method/$2.yaml" base value
  [ -f "$file" ] || return 0
  value=$(sed -nE "s/^  $1:[[:space:]]*([^#[:space:]]+).*/\\1/p" "$file" | head -1)
  [ -n "$value" ] && { echo "$value"; return 0; }
  for base in $(sed -nE 's/^  - ([A-Za-z0-9_]+)$/\1/p' "$file"); do
    value=$(method_value "$1" "$base"); [ -n "$value" ] && { echo "$value"; return 0; }
  done
  return 0
}
if [ -n "${METHOD:-}" ]; then
  method_has '^  type: skillmix' "$METHOD" || exit 0
  method_has '^  rule: softmax' "$METHOD" || exit 0
  case " ${OVERRIDES:-} " in *" method.mixing.rule=randmix "*) exit 0;; esac   # a randmix pool needs no rule file
fi
: "${GENERATOR:?}" "${TASK:?}"
SCENE=${SCENE:-ours}; CLUSTER=${CLUSTER:-local}; SELECTION=${SELECTION:-ours}
# plain top-level value $2 of selection config $1 (empty when the key is missing or null)
selection_value() {
  local file="$REPO/configs/experiment/selection/$1.yaml"
  [ -f "$file" ] || { echo "[ensure_coefficients] no selection config $file" >&2; exit 2; }
  sed -nE "s/^$2:[[:space:]]*([^#[:space:]]+).*/\\1/p" "$file" | grep -vx null || true
}
FOLDER=$(method_value rule_folder "${METHOD:-skillmix}")
if [ -n "$FOLDER" ]; then        # the method's own rule files: pools of the given selection, made with this method config
  FIT_SELECTION=$SELECTION; MIX_METHOD=$METHOD; RANDMIX=$(method_value randmix_method "$METHOD")
  : "${RANDMIX:?method $METHOD has mixing.rule_folder but no mixing.randmix_method}"
else                             # the selection rule's files (shared by every method without its own)
  FIT_SELECTION=$(selection_value "$SELECTION" fit_selection); FIT_SELECTION=${FIT_SELECTION:-$SELECTION}
  FOLDER=$(selection_value "$FIT_SELECTION" rule_folder); MIX_METHOD=skillmix; RANDMIX=skillmix_randmix
fi
RULE="$REPO/configs/experiment/generator/$GENERATOR/coefficients/${FOLDER:+$FOLDER/}$TASK.yaml"
[ -f "$RULE" ] && exit 0
# IMAGE is passed on only when the caller set it: the Makefile reads the generator's image from its config
ARGS=(GENERATOR="$GENERATOR" ${IMAGE:+IMAGE="$IMAGE"} TASK="$TASK" SCENE="$SCENE" SELECTION="$FIT_SELECTION" CLUSTER="$CLUSTER" GENERATION=pool_unmix)
echo "[ensure_coefficients] $GENERATOR/$TASK: unmix pool (method none)"
make -s -C "$REPO" generate "${ARGS[@]}" METHOD=none OVERRIDES="${POOL_OVERRIDES:-}"
echo "[ensure_coefficients] $GENERATOR/$TASK: randmix pool (method $MIX_METHOD as $RANDMIX, random weights)"
make -s -C "$REPO" generate "${ARGS[@]}" METHOD="$MIX_METHOD" \
  OVERRIDES="generation.name=pool_randmix method.mixing.rule=randmix method.name=$RANDMIX ${POOL_OVERRIDES:-}"
make -s -C "$REPO" fit-coefficients "${ARGS[@]}" OVERRIDES="rule=$GENERATOR/${FOLDER:+$FOLDER/}$TASK randmix_method=$RANDMIX"
