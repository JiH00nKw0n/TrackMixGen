#!/usr/bin/env bash
# Build a task's missing SkillMix rule files from scratch, one file per fitted rule:
#   configs/experiment/generator/<GENERATOR>/coefficients/[<rule_folder>/]<TASK>.yaml            (softmax: method skillmix)
#   configs/experiment/generator/<GENERATOR>/coefficients/[<rule_folder>/]sparsemax/<TASK>.yaml  (method skillmix_sparsemax)
# The source-selection rule (SELECTION, configs/experiment/selection/<SELECTION>.yaml) names the folder: `rule_folder` is
# the sub-folder of a rule with files of its own (nearest), and `fit_selection` the rule whose files and fit pools it shares
# (official reads the files of ours); without either, the rule's own pools and the folder itself (ours).
# A method whose mixing has rule files of its own (skillmix_nearest: `mixing.rule_folder`, `mixing.randmix_method`) gets
# them from pools of the given SELECTION: its randmix pool is made with that method config under its randmix method name.
# The files are fitted (tmg fit_coefficients, one run for all the missing rules) on two pools of the same code, settings
# and chunk seeds, both of that selection and generation pool_unmix (configs/experiment/generation/pool_unmix.yaml: 2,000
# attempts, no images, the sizes of the pools the committed rule files were fitted on):
#   unmix        method none                                  (one source per subtask), folder none/pool_unmix
#   randmix  method skillmix, mixing.rule=randmix     (random Dirichlet weights), folder skillmix_randmix/pool_randmix
# A finished pool is reused; an unfinished one resumes its missing chunks. Only the missing rule files are fitted: a rule
# file that exists is left as it is (delete it to refit).
#   GENERATOR=mimicgen TASK=threading SCENE=ours SELECTION=ours CLUSTER=a100 scripts/ensure_coefficients.sh  (every fitted rule)
#   METHOD=<method config> [OVERRIDES=<overrides of `make generate`>]: only the rule file that method reads; nothing for
#   a method that is not SkillMix, draws its weights (randmix) or names its rule file by a path (`make generate` uses this)
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
FITTED_RULES="softmax sparsemax"   # tmg.generation.method.skillmix.FITTED_RULES
# sub-folder of a fitted rule's files below the selection's folder (tmg.generation.method.skillmix.FITTED[rule].folder)
rule_subfolder() { case "$1" in softmax) echo "";; *) echo "$1/";; esac; }

# mixing.<key> ($1) of the method config $2: the file's own value (a key of its `mixing:` block, indented two spaces),
# else the value of the method files it inherits (its defaults list; the last one that has the key wins, as in Hydra)
file_value() {
  local key=$1 file="$REPO/configs/experiment/method/$2.yaml" value base inherited
  [ -f "$file" ] || return 0
  value=$(sed -nE "s/^  $key: *([^ #]+).*/\1/p" "$file" | head -1)
  if [ -z "$value" ]; then
    for base in $(sed -nE 's/^  - ([A-Za-z0-9_]+)$/\1/p' "$file"); do
      inherited=$(file_value "$key" "$base")
      value=${inherited:-$value}
    done
  fi
  echo "$value"
}

# mixing.<key> ($1) as `make generate METHOD=... OVERRIDES=...` composes it: the last override method.mixing.<key>=...,
# else the method config's value
mixing_value() {
  local key=$1 value words word
  value=$(file_value "$key" "$METHOD")
  read -ra words <<< "${OVERRIDES:-}"
  for word in ${words[@]+"${words[@]}"}; do
    case "$word" in "method.mixing.$key="*) value=${word#*=};; esac
  done
  echo "$value"
}

if [ -n "${METHOD:-}" ]; then
  [ "$(mixing_value type)" = skillmix ] || exit 0
  case "$(mixing_value coefficients)" in *.yaml) exit 0;; esac
  RULES=$(mixing_value rule)
else
  RULES=$FITTED_RULES
fi
: "${GENERATOR:?}" "${TASK:?}"
SCENE=${SCENE:-ours}; CLUSTER=${CLUSTER:-local}; SELECTION=${SELECTION:-ours}
# plain top-level value $2 of selection config $1 (empty when the key is missing or null)
selection_value() {
  local file="$REPO/configs/experiment/selection/$1.yaml"
  [ -f "$file" ] || { echo "[ensure_coefficients] no selection config $file" >&2; exit 2; }
  sed -nE "s/^$2:[[:space:]]*([^#[:space:]]+).*/\\1/p" "$file" | grep -vx null || true
}
FOLDER=""
[ -n "${METHOD:-}" ] && FOLDER=$(mixing_value rule_folder)
if [ -n "$FOLDER" ]; then        # the method's own rule files: pools of the given selection, made with this method config
  FIT_SELECTION=$SELECTION; MIX_METHOD=$METHOD; RANDMIX=$(mixing_value randmix_method)
  : "${RANDMIX:?method $METHOD has mixing.rule_folder but no mixing.randmix_method}"
else                             # the selection rule's files (shared by every method without its own)
  FIT_SELECTION=$(selection_value "$SELECTION" fit_selection); FIT_SELECTION=${FIT_SELECTION:-$SELECTION}
  FOLDER=$(selection_value "$FIT_SELECTION" rule_folder); MIX_METHOD=skillmix; RANDMIX=skillmix_randmix
fi
MISSING=()
for rule in $RULES; do
  case " $FITTED_RULES " in *" $rule "*) ;; *) continue;; esac          # randmix draws its weights: no rule file
  [ -f "$REPO/configs/experiment/generator/$GENERATOR/coefficients/${FOLDER:+$FOLDER/}$(rule_subfolder "$rule")$TASK.yaml" ] \
    || MISSING+=("$rule")
done
[ ${#MISSING[@]} -gt 0 ] || exit 0
# IMAGE is passed on only when the caller set it: the Makefile reads the generator's image from its config
ARGS=(GENERATOR="$GENERATOR" ${IMAGE:+IMAGE="$IMAGE"} TASK="$TASK" SCENE="$SCENE" SELECTION="$FIT_SELECTION" CLUSTER="$CLUSTER" GENERATION=pool_unmix)
echo "[ensure_coefficients] $GENERATOR/$TASK: unmix pool (method none)"
make -s -C "$REPO" generate "${ARGS[@]}" METHOD=none OVERRIDES="${POOL_OVERRIDES:-}"
echo "[ensure_coefficients] $GENERATOR/$TASK: randmix pool (method $MIX_METHOD as $RANDMIX, random weights)"
make -s -C "$REPO" generate "${ARGS[@]}" METHOD="$MIX_METHOD" \
  OVERRIDES="generation.name=pool_randmix method.mixing.rule=randmix method.name=$RANDMIX ${POOL_OVERRIDES:-}"
echo "[ensure_coefficients] $GENERATOR/$TASK: fit ${MISSING[*]}"
make -s -C "$REPO" fit-coefficients "${ARGS[@]}" \
  OVERRIDES="rule=$GENERATOR/${FOLDER:+$FOLDER/}$TASK randmix_method=$RANDMIX rules=[$(IFS=,; echo "${MISSING[*]}")]"
