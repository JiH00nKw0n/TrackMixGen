# `tmg/generation/method/`: SkillMix

This folder holds the one hook that every generator adapter calls (the segment mixer), its implementation, SkillMix,
and the pieces it shares. Nothing here imports a simulator, so every class is unit-tested with numpy arrays alone. The
methods (`configs/experiment/method/`): `none`, the generator as released, SkillMix with its two fitted rules, `skillmix`
(softmax; and `skillmix_sample`, `skillmix_nearest`) and `skillmix_sparsemax` (sparsemax), and the baseline `mininter`
(section 4).

```
interfaces.py    MixContext, MixedSegment, AttemptPlan, SegmentMixer, Method, build_method and the mixer registry _MIXERS
                 (MixerType, register_mixer); the value objects every runtime, the mixer, the records and the fit share:
                 Arms and SubtaskId (which end effectors number their own subtasks; the id of one subtask), SubtaskScene
                 (the scene of a subtask as SkillMix scores it), HeldRule / HeldTest (when a hand counts as holding the
                 carried object)
skillmix.py      SkillMixer (mixing.type: skillmix), the rule files (SkillMixRule, rule_path, load_rule), the fitted rules
                 (FITTED, fitted_weights), the options (effective_floor, DistanceCap / cap_weights),
                 RandmixDraws / randmix_weights (mixing.rule: randmix), symmetry alignment
success_model.py the per-source features of a SubtaskScene (scene, in-hand, hold mismatch), the same function for the mixer
                 and for the fit's rows (scene_of_record rebuilds the scene from a subtask record)
fit_layout.py    FitLayout: what a generator adapter declares about its records (arms, reached rule, where the source
                 poses come from, features, sanity limits); the one fit path of tmg fit_coefficients reads it
fit_records.py   the records as the fit reads them: record versions, checks, the reached rules (REACHED), the sanity report
soft_frame.py    the object frame of a deformable object from its nodes (SoftMimicGen rope, towel), for the features
event_mix.py     event-aligned blending of segments (mix_many; align_segments for CP-Gen)
source_select.py SourceSelectMixer (mixing.type: source_select): one source per attempt chosen by a rule, no blending;
                 the MinInter rule min_interpolation
grippers.py      gripper state and event rules: gripper_states / change_indices (scalar sign commands),
                 SignGripper and ClosureGripper detectors (scalar +/- commands, many-joint hands), build_detector
```

## SkillMix

Per subtask k of an attempt, every source j gets five features against the current scene, `phi_j` = (|dx|, |dy|, rotation
of the reference object; in-hand position and rotation distances from the second subtask on). A rule file
(`configs/experiment/generator/<generator>/coefficients/[<folder>/][sparsemax/]<task>.yaml`, written by `tmg fit_coefficients`) holds, per
subtask, the fitted mixed-effects logistic model of the task success given the mixing weights `w`:

    P(task succeeds | reached k, w) = sigmoid( c0 + sum_j w_j s_j + d spread(w) ),   s_j = a_j + g . phi_j

Two-armed generators (DexMimicGen's GR1) number the subtasks of every arm from 0, so their rule files key the blocks
`<eef>/<k>` (`SubtaskId.key`); single-arm files (MimicGen, CP-Gen, SoftMimicGen) keep the keys `0, 1, ...`. The arms come
from the generator's layout (the generator config's `eefs`): the runtime builds the mixer with them
(`build_method(..., arms=...)`) and the adapter's fit layout names the same ones, so the mixer and the fit cannot disagree.
A generator with a hold test (the Isaac Lab runtimes: is the previous subtask's reference object in the hand?) has a sixth
feature, `inhand_mismatch` (1 when exactly one of the two hands, now or source j, holds the object), so "source j does not
hold it" is not read as "source j holds it exactly as now"; its rule file lists its `features` and records the `held_rule`
(and, for a deformable object, the `object_frame`) its records were measured with, and the mixer refuses a scene measured
otherwise.
`a_j` is source j's own effect, `g` the feature slopes, `d` the effect of spreading the weight. The two fitted rules measure
the spread differently and are fitted on the same rows, one file each (`skillmix.rule_path`: the softmax file is the
selection folder's own `<task>.yaml`, the sparsemax file `sparsemax/<task>.yaml` beside it):

| rule (`mixing.rule`, method) | spread | weights when `d > 0` |
|---|---|---|
| `softmax` (`skillmix`) | entropy `H(w) = -sum w log w` | `softmax(s / d)`, weights below 1e-3 dropped |
| `sparsemax` (`skillmix_sparsemax`) | Gini `1 - sum w^2` | `sparsemax(s / (2 d))`: sources below a threshold get exactly 0 |

Over the sources compatible with the selected one (same gripper events). When `d <= 0` one source takes all the weight: the best-scored one (`mixing.single_source: best`, method `skillmix`) or one drawn with probability `softmax(s)` (`sample`, method `skillmix_sample`; with `best` every scene can get the same source). The retained segments are aligned
by the object and gripper symmetries and blended in their reference-object frames (`skillmix.py` module docstring). CP-Gen
blends its re-solved constraints itself (`tmg/generation/generators/cpgen/mixing.py`) and takes the weights and their record
from the same call, `SkillMixer.decide`, so both generators apply one rule.

**Rule files, from scratch.** `make coefficients GENERATOR=<g> TASK=<t>` (`scripts/ensure_coefficients.sh`) builds two
2,000-attempt pools of the same settings and chunk seeds (selection `ours`, generation `pool_unmix`; chunks of 50, CP-Gen
25 from its generator config, the sizes of the committed rules' pools): an unmix pool (method `none`, `none/pool_unmix`) and a randmix pool
(`skillmix_randmix/pool_randmix`, method `skillmix` with `mixing.rule=randmix` and `method.name=skillmix_randmix`: random
Dirichlet weights), then fits the model on both (`tmg fit_coefficients`) for the rule files that are missing; a rule file
that exists is never refitted (`make fit-coefficients` refits both, or the rules of `OVERRIDES="rules=[...]"`).
`make generate METHOD=skillmix` (or `skillmix_sparsemax`) does this by itself when its rule file is missing. The committed files of MimicGen (seven tasks) and CP-Gen (five) were fitted on 2026-11-20, each on 2,000 randmix and 2,000 unmix attempts (SoftMimicGen's Rope and Towel files came later, from pools of the same sizes);
each file's `basis` names its pools. Pools made on the servers before 2026-11-23 keep their folder names (`<method>/pool_calib`, `none/pool_ctrl`); to fit on them, name the folders: `make fit-coefficients GENERATOR=<g> TASK=<t> SCENE=ours SELECTION=ours GENERATION=pool_unmix OVERRIDES="randmix_pools=[/data/pools/<g>/<t>/ours/ours/mixup_only/pool_calib] unmix_pools=[/data/pools/<g>/<t>/ours/ours/none/pool_ctrl]"`.

The rows of the fit are the attempts that reached subtask k, labelled with the attempt's task success (not subtask k's own
success; `success_model.py` explains why). The fit standardizes the columns and picks an L2 penalty by chunk-grouped
cross-validation; each block of the rule file also keeps the cross-validated log-loss gain over the base rate.

## 1. The hook

A generator adapter (`tmg/generation/generators/<name>/runtime.py`) calls the mixer once per subtask: after the official
code has selected a source demonstration for the subtask and cut its segment (end-effector poses, target poses, gripper
commands) and before it transforms that segment to the current object pose, the adapter calls `mixer.mix(context)`. The
runtimes also call `mixer.begin_attempt()` when an attempt starts (the randmix rule draws new weights per attempt).

| `MixContext` field | Meaning |
|---|---|
| `subtask_ind` | index of the subtask |
| `primary` | index of the source the official code selected (A) |
| `primary_eef_start`, `primary_targets`, `primary_gripper` | A's segment: first end-effector pose (4x4), target poses (T, 4, 4), gripper commands (T, G) |
| `src_object_poses` | per source: the reference object's pose (4x4) at that source's segment start, so a mixer can express every segment in the object frame |
| `src_segments` | per source: (eef_start, targets, gripper) of its segment |
| `num_sources`, `has_reference_object` | how many sources exist; whether the subtask has a reference object (no object: no frame to mix in) |
| `scene` | the `SubtaskScene`: the reference object now and in every source, and from the second subtask on the end effector and the carried object (the previous subtask's reference object) now and in every source; with a hold test, its rule and distances. `None`: the mixer leaves the segment as it is |

The mixer returns a `MixedSegment`: the segment the generator should transform and execute (`eef_start`, `targets`,
`gripper`) and a `record` dict. Returning the inputs unchanged is the identity (the official behaviour). The record goes
into the attempt's `subtasks[i]["mix"]` entry of `attempts.jsonl`; SkillMix writes `call`, `subtask`, `source_a`, `rule`,
`mixed`, `weights`, `incompatible`, `scene_features` (and from the second subtask on `inhand_features`; with a hold test
`held`: who holds the carried object, now and per source), with a fitted rule `scores` and `d` (with
`min_effective_sources` also the raised `temperature`), with the randmix rule `dirichlet_c`, on a blend `symmetry` and
`alignment` (with `max_source_distance` also `distance_cap`), and when it did nothing `identity_reason`. The fit reads `weights`,
`scene_features`, `inhand_features` and `held` of the randmix pools.

## 1b. A new generator

Nothing in this folder or in `tmg/generation/fit_coefficients.py` names a generator. A new generator plugs in through its
adapter and config: its runtime fills a `SubtaskScene` per subtask and builds the method with its arms; its adapter
declares `fit_layout()`; and its generator config says what shared code asks about it (`simulator`, `byte_verify`,
`gpu_variable`, `default_max_workers`, and for a hold test `scene_reading` and `record_checks`). What it needs beyond the
existing pieces it registers from its own modules: a reached rule (`fit_records.register_reached_rule`), a feature group
(`success_model.register_features`: names, units, how to compute it from a scene and read it from a mix record), a mixer
(`interfaces.register_mixer`).

Who holds the carried object is asked in one place, `SubtaskScene.holds_now()` / `source_holds(j)`: the hold test's
verdict where the runtime makes one (rebuilt from the recorded distances and rule for a scene read back from a record),
else whether the pose is known. The in-hand features, the mismatch, the records and the sanity report all use it.

## 2. Current values

`configs/experiment/method/skillmix.yaml` holds every value (`skillmix_sparsemax.yaml` takes them all and sets the rule
and the name):

| Block | Key | Value | Meaning |
|---|---|---|---|
| `mixing` | `type` | `skillmix` | implementation (`SkillMixer`) |
| | `rule` | `softmax` | `softmax` or `sparsemax` (`skillmix_sparsemax.yaml`): the SkillMix weights; `randmix`: random Dirichlet weights for the randmix pools only |
| | `coefficients` | `<generator>/<task>` | which rule file to read |
| | `single_source` | `best` | the one source when the fit gives `d <= 0`: `best` or `sample` (method `skillmix_sample`) |
| | `candidates` | none (every compatible source) | `{type: nearest, k: K}` (method `skillmix_nearest`): weight only for K sources, the selected one and the K - 1 others nearest to the current scene, measured as the generator's own source selection measures it for the subtask (`SubtaskScene.source_distance` where the runtime names one: the Isaac Lab generators' official strategy, `nearest_neighbor_object` or `registration_cost`; else the reference-object pose distance of MimicGen's `nearest_neighbor_object`). K is the selection's `nn_k` (MimicGen, `selection=nearest`) or the generator's `selection_nn_k` (SoftMimicGen, DexMimicGen). With no more than K sources every source is a candidate. `ties: include` (the Isaac Lab generators) also keeps every source exactly as far as the last one kept, so a reference object at one pose in every source (Microwave, the refrigerator) leaves all sources candidates; the default `cut` keeps exactly K. Such a method has rule files (`rule_folder`) and a randmix method name (`randmix_method`) of its own |
| | `symmetries` | `task.mixing_symmetries` | object symmetries the sources may be aligned with before blending |
| | `gripper_events` | `{type: sign}` (default) | DexMimicGen: `{type: closure, columns: [0, 1, 2, 3]}` (`method_overrides` of its generator file) |
| `labels` | | `executed` | the dataset stores what the simulator received (CP-Gen: `pre_noise`, its saved actions are noise-free) |

A generator overrides values under `method_overrides: {<method name>: {...}}` in its own file; every rule has its own
method name (`skillmix`, `skillmix_sparsemax`, `skillmix_randmix` for the randmix pools), so a generator that overrides
`skillmix` lists all three. Those names run their own rule only; a variant of a fitted rule (another rule file) takes a
name of its own, and the randmix rule runs under `skillmix_randmix` alone.

## 3. Adding a mixer variant

1. Write the class next to `skillmix.py`: a `mix(context) -> MixedSegment` method, a class method `from_config(cfg, *,
   chunk_seed, method_name, arms)`, and `begin_attempt()` if it keeps per-attempt state. Seed every random draw from the chunk seed.
2. Register it under a name at the end of its module (`interfaces.register_mixer(name, cls)`); a mixer outside this
   package is found through the method config's `mixing.module`.
3. Add a method file that names it (`mixing: {type: <name>, ...}`) under its own `name`, so its pools, datasets and runs
   get their own folders.

Write its unit test next to `tests/unit/test_skillmix.py`. The identity check (`make verify-baseline`, `method=none`) does
not depend on the mixer.

## 4. Source selection through the hook: MinInter

`source_select.py` holds a second mixer, `SourceSelectMixer` (`mixing.type: source_select`). It does not blend: a rule
picks one source and the mixer returns that source's segment in the frame of the source the generator selected, so the
generator's own transform lands it in the current scene. A selection baseline therefore needs no change of a generator.

The rule `min_interpolation` (`configs/experiment/method/mininter.yaml`) is MinInter (Wang et al., arXiv 2606.24078):

    delta(E1, E2) = (1 - w) ||p1 - p2||_2 + w ||R1^-1 R2 - I||_F                      (Eq. 4, w = mixing.rotation_weight = 0.5)
    Inter(source) = delta(current eef, start of segment 0) + sum_k delta(end of segment k-1, start of segment k)   (Eq. 5)

with every segment moved to the sampled scene (`O_now inv(O_src) E_src`), and the source with the smallest `Inter` used
for every subtask of the attempt. The record of each subtask keeps `source` (the picked one), `source_a` (the generator's
own pick), `interpolation` (the total per source) and `junctions` (the picked source's junction distances). The attempt
record's `src_demo_inds` lists the source every subtask was replayed from, so the picked one; the generator's own picks
are kept in `selected_src_demo_inds`. Each subtask's `src_demo_ind`, `src_subtask_start`, `src_subtask_end` and
`src_obj_pose` describe the replayed source as well, with the generator's pick in `selected_src_demo_ind`.

A rule that decides once per attempt needs every subtask at the start. `MixContext.plan` (`AttemptPlan`) carries that: the
current end-effector pose and, per subtask, the reference object's pose now and in every source and the first and last
pose of every source's segment. A runtime fills it on the first subtask when the mixer class has `wants_plan = True`
(`MimicGenRuntime.attempt_plan`). The Isaac Lab and CP-Gen runtimes do not, and refuse the method when the chunk starts
(`check_plan_support`). MinInter is not run on CP-Gen, which plans the motion
between its constraint segments and inserts no interpolation.

| Subject | In this repository | In the paper |
|---|---|---|
| Object poses used for scoring | those at the start of the attempt | the same (a sampled initial state) |
| Sources per trajectory | one for all subtasks | the same |
| Generator's own selection | still runs (and draws), then replaced | replaced |
| Tie | the lowest source index | not stated |
