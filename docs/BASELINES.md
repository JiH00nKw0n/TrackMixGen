# Baselines from prior work: MinInter, DemInf, Demo-SCORE

This document describes the three baselines that are compared with SkillMix on the same generators, pools, policies and
evaluation scenes. It gives what each baseline does, where it enters the pipeline, how to run it, how it differs from the
authors' code, and what has been checked.

| Baseline | Where it acts | Config | Code |
|---|---|---|---|
| MinInter (Wang et al., arXiv 2606.24078, IEEE CASE 2026) | Generation: which source demonstration an attempt uses | `method=mininter` | `tmg/generation/method/source_select.py` |
| DemInf (Hejna et al., RSS 2025) | After generation: which successes the dataset keeps | `curation=deminf` | `tmg/data/curation/deminf.py` |
| Demo-SCORE (Chen et al., RSS 2025) | After generation: which successes the dataset keeps | `curation=demo_score` | `tmg/data/curation/demo_score.py` |

SkillMix and MinInter change the generation, so each has its own pool (`<method>` in the pool, dataset and run paths).
DemInf and Demo-SCORE change only which successes of a pool the dataset keeps, so they reuse a pool (normally the
`method=none` pool of the generator) and their datasets and runs carry the curation tag:

```
datasets/<generator>/<task>/<scene>/<selection>/<method>/<generation>/<observation>/n<size>_seed<seed>_<curation>_c<candidates>.hdf5
runs/<generator>/<task>/<scene>/<selection>/<method>/<generation>/<observation>/<policy>_<curation>_c<candidates>/seed<seed>/
```

Without curation (`curation=none`, the default) the tag is empty and every existing path is unchanged.

## 1. MinInter

For each attempt, every source demonstration is adapted to the sampled scene and the interpolation that the generator
would insert between segments is summed. The source with the smallest sum is used for all subtasks of the attempt.
`tmg/generation/method/README.md` section 4 gives the formulas and the record fields.

```bash
make generate TASK=square SCENE=ours SELECTION=official METHOD=mininter GENERATION=pool_robosuite_image
make dataset  TASK=square SCENE=ours SELECTION=official METHOD=mininter GENERATION=pool_robosuite_image
make train    TASK=square SCENE=ours SELECTION=official METHOD=mininter GENERATION=pool_robosuite_image POLICY=diffusion_policy SEED=202601
```

Generators: MimicGen only. The rule needs the whole attempt at its start (`AttemptPlan`), which the MimicGen runtime
provides. The SoftMimicGen, DexMimicGen and CP-Gen runtimes refuse `method=mininter` when the chunk starts, before any
attempt runs, with a message that names the missing plan (`check_plan_support`). MinInter is not used on CP-Gen
(decision of 2026-11-30): CP-Gen plans the motion between its constraint segments and inserts no interpolation, so the
paper's distance has nothing to measure there. The MinInter rows of the tables are MimicGen rows only.

Two points about what is scored and recorded:

- The object poses are those at the start of the attempt, as in the paper. The pose of an object that the robot carries
  in a later subtask is therefore the pose it had before it was picked up.
- The attempt record's `src_demo_inds`, and the dataset's `src_demo_inds`, list the source every subtask was replayed
  from, which is the source MinInter chose. Each subtask's record describes that source too (`src_demo_ind`,
  `src_subtask_start`, `src_subtask_end`, `src_obj_pose`). The generator's own picks are kept in
  `selected_src_demo_inds` (attempt) and `selected_src_demo_ind` (subtask).

## 2. Curation baselines: the common part

A curator scores a candidate set and the dataset keeps exactly `size` of the candidates.

- **Candidate set.** `curation.candidates` successes are drawn uniformly from the pool with the dataset seed. This is
  the same set as the uncurated dataset of `size=<candidates>` and the same seed. The value is required, must be larger
  than `size`, and must not exceed the number of successes in the pool.
- **Generation budget.** A curated dataset of 1,000 from 1,500 candidates needs a pool with 1,500 successes, 1.5 times
  the successes of the uncurated dataset it is compared with. Demo-SCORE needs, in addition, one policy trained on the
  1,500 candidates and rollouts of several of its checkpoints (the authors use 100 per checkpoint). The tables must
  state this extra budget next to the baseline's result.
- **State.** A curator reads, per step, the task's `robot_state` and `object_state` observation keys concatenated
  (`curation.state_groups`) and the action. Image policies are curated with the same low-dimensional states.
- **Keep rule.** The dataset always has `size` demonstrations. `curation.keep.rule=top` keeps the `size` highest
  scores. `threshold` draws `size` with the dataset seed among the candidates above the curator's threshold. When fewer
  than `size` candidates are above the threshold, the `size` highest scores are kept instead, the step prints a warning,
  and the record says so (`filled: true`, `above_threshold`, `below_threshold_kept`).
- **Record.** The dataset sidecar `<stem>.DATASET.json` holds `curation_record`: the curator's settings, the threshold,
  the three fields above and the score of every candidate.
- **No silent reuse.** An existing dataset file is kept only when its `resolved_config.yaml` sidecar holds the same
  `curation` block as the current command, ignoring `device` and `threads`. Otherwise the step stops and names the keys
  that differ. `tmg train` writes the dataset's curation settings into the run folder (`dataset.curation`) and refuses to
  resume a run whose dataset was rebuilt with other settings.
- **Published datasets.** A `generation` that downloads a published dataset file (`generation.hub`) has no pool to
  choose from, so it stops when a curation is selected. Section 2.1 gives the way to curate when the dataset exists
  and its pool does not.

Both curators need torch and run on the CPU. The dataset step runs in the simulator image: the robosuite image holds a
CPU build of torch (2.6.0), which the DemInf test on the A100 used. `curation.threads` (default 8) caps the CPU threads
torch uses; without the cap torch took about 150 cores of the shared A100 machine.

For the policy stage of a curated dataset, `scripts/task_policy_pipeline.sh` and `scripts/run_policies_multigpu.sh`
take `CURATION`, `CANDIDATES` and `CURATION_TAG` (the tag as it stands in the file names, for example `_deminf_c1500`),
and `scripts/collect_results.py` takes `--tag`.

### 2.1 Candidates from an existing dataset and a top-up pool (`generation=union_topup`)

The pools of the published official datasets are gone, so 1,500 candidates cannot be drawn from one pool. A union
generation (`tmg/data/union.py`, `configs/experiment/generation/union_topup.yaml`) takes the candidates from dataset
files instead: the existing official dataset of 1,000 demonstrations (`existing`) and 500 successes of a new pool made
under the same settings (`topup`, `GENERATION=pool_topup`, chunk seeds from 40001 so that no attempt of the existing
pool is generated again). The curated dataset still has exactly 1,000 demonstrations.

```bash
C="TASK=coffee SCENE=ours SELECTION=official METHOD=none OBSERVATION=image"      # CP-Gen: add GENERATOR=cpgen
make dataset  $C GENERATION=hub_baseline                                         # the existing part (CP-Gen: hub_cpgen_official)
make generate $C GENERATION=pool_topup OVERRIDES="generation.attempts=<n>"       # the top-up pool
make dataset  $C GENERATION=pool_topup OVERRIDES="size=500"                      # the top-up part
make dataset  $C GENERATION=union_topup OVERRIDES="size=1500"                    # the union: the candidate set
make dataset  $C GENERATION=union_topup CURATION=deminf OVERRIDES="curation.candidates=1500"
make train    $C GENERATION=union_topup CURATION=deminf OVERRIDES="curation.candidates=1500" POLICY=diffusion_policy SEED=202601
```

Demo-SCORE follows section 4 with `GENERATION=union_topup`: its base policy trains on the union file
(`OVERRIDES="dataset.size=1500"`), and its rollouts are checked against that file.

- **Paths.** Datasets and runs are filed under `union_topup` (`.../none/union_topup/image/n1000_seed0_deminf_c1500.hdf5`),
  so they never share a path with those of a single pool.
- **Record.** Every demonstration of the union file carries `part` and `part_demo` (its key in the part's file); a
  curated file adds `union_demo`. `curation_record` lists every candidate with its part and score (`scores`) and the
  candidates and kept demonstrations per part (`parts`). `data.attrs["union"]` holds the parts' files with their md5.
- **State columns.** An image dataset stores no object state. The union step restores every stored simulator state in
  the evaluation environment (the restore of `tmg rerender`) and stores the task's `robot_state` and `object_state`
  keys per demonstration (`curation_states`). The rollouts of Demo-SCORE come from the same environment's
  observation. Where a part stores a key itself (the robot state), the stored values must be reproduced within
  `union.states.max_diff`, or the step stops. A stored row is reproduced when it equals the observation at its state
  or the observation as it is read right after the simulator step that produced the state. The two differ: robosuite's
  `step` ends on the integration of the positions, so the end-effector position and quaternion a generator records
  next to a state are the kinematics of the simulator substep before (2 ms earlier), and the restore runs the forward
  pass. At 1.4 rad/s the quaternions differ by 1.4e-3 (Coffee and Threading, 2026-12-03). The second reading takes the
  positions back by one timestep along the stored velocities (`EnvStateRestorer.observe_after_step`). The stored
  `curation_states` are the observation at the state.
- **CP-Gen.** Each part is a finished dataset, so the noisy-state replay has run on every candidate and the scored
  states and actions are those the policies train on. (With a single pool, section 5, the pool's attempts are scored
  and the replay runs after the choice.)
- **Guards.** The step stops when a part is missing or holds another number of demonstrations; when a part's
  `data.attrs` name another task, generator, scene, method or observation; when the parts differ in cameras, robot
  state keys, environment class or camera size; when a setting listed in `union.same_settings` (scene, selection,
  noise, interpolation, the generator's pinned commit and its generation values) differs between the parts'
  `resolved_config.yaml` sidecars; and when two demonstrations start from the same simulator state. The uncurated
  union needs `size` equal to the sum of the parts, a curated one `curation.candidates` equal to it. An existing file
  made from other parts is not reused.
- **Not checked by the code.** The renderer of the parts. The sidecar of a downloaded file records the download, not
  the generation, so the renderer of a published dataset is known only from its documentation and a pixel check
  (`tmg rerender` verifies a file's frames against its states). The top-up pool must be generated with the renderer of
  the existing dataset.
- **Budget.** The baseline's data cost is the existing 1,000 plus the top-up pool, as with a single pool of 1,500
  successes. The top-up is not a uniform draw from the pool that made the existing 1,000: it comes from other chunk
  seeds of the same scene distribution.

## 3. DemInf

Two beta-VAEs embed the states and the actions. A k-nearest-neighbour (KSG) estimator gives every step a score that is
high when the state determines the action, and a demonstration's score is the mean over its steps. No policy is trained.
The values in `configs/experiment/curation/deminf.yaml` are those of the authors' robomimic state pipeline: hidden
layers 512 and 512, latent sizes 12 (state) and 6 (action), beta 0.05, 50,000 updates of batch 256, and an estimate
over 4 passes of batches of 1,024 with k = 5, 6, 7. The columns are normalized as in the authors' config
(`curation.normalization`): zero mean and unit variance, except the gripper opening of the state (left as it is) and
the gripper command of the action (its minimum and maximum scaled to -1 and 1). As in the authors' `estimate_quality`, every step is scored in every
pass (`discard_fraction: 0.0`), a last batch shorter than 1,024 is not scored, and the step scores are clipped to their
1st and 99th percentiles and standardized before they are averaged per demonstration.

```bash
make dataset TASK=square SCENE=ours METHOD=none GENERATION=pool_robosuite_image CURATION=deminf OVERRIDES="curation.candidates=1500"
make train   TASK=square SCENE=ours METHOD=none GENERATION=pool_robosuite_image CURATION=deminf OVERRIDES="curation.candidates=1500" POLICY=diffusion_policy SEED=202601
```

## 4. Demo-SCORE

A classifier learns, from the rollouts of a policy trained on the candidate set, whether a step belongs to a successful
episode. As in the authors' sweep, one classifier is trained per checkpoint of the base policy, each on that
checkpoint's rollouts, and the classifier with the lowest cross-validation loss on the last checkpoint's rollouts is
used. A demonstration's score is that classifier's mean output over its steps, and the threshold is the mean score of
the rollouts the classifier was trained on. The values in `configs/experiment/curation/demo_score.yaml` are those of
the authors' example.

Steps (each `make` line also takes the usual `TASK`, `SCENE`, `GENERATION`, `OBSERVATION` arguments):

1. The uncurated dataset of the candidate set: `make dataset OVERRIDES="size=1500"`.
2. A base policy on it: `make train POLICY=diffusion_policy SEED=202601 OVERRIDES="dataset.size=1500"`.
3. Rollouts of several of its checkpoints with per-step states. `rollouts.record=true` makes `tmg eval` write
   `<eval output>/rollouts/episode_<scene>.npz`:
   `make eval OVERRIDES="checkpoint=<run>/checkpoints/<update> split=val rollouts.record=true output=<folder>"`.
   The authors use 100 rollouts per checkpoint. The 25 validation scenes of the standard scene file are too few, so
   draw a separate scene file with another `evaluation.seed` and a larger `evaluation.val_scenes`.
4. The curated dataset. `rollouts.train` lists one evaluation folder per checkpoint (one classifier each) and
   `rollouts.cross_val` the folder of the last checkpoint:
   `make dataset CURATION=demo_score OVERRIDES="curation.candidates=1500 curation.rollouts.train=[<folder a>,<folder b>] curation.rollouts.cross_val=[<folder c>]"`.
5. The final policy: `make train CURATION=demo_score OVERRIDES="curation.candidates=1500" POLICY=diffusion_policy SEED=202601`.

Guards in the code, so that the test scenes of the final table stay unseen by the curation:

- Every recorded rollout stores its split, its scene file and the dataset its policy was trained on (read from the run
  folder's `resolved_config.yaml`).
- The curator stops when a rollout is of the `test` split, when a rollout has no split recorded, or when the policy of
  a rollout was trained on another file than the uncurated dataset of the candidate set (`curation.base_dataset`, by
  default the file of `size=<candidates>` and the same seed next to the output).
- `tmg eval` with `rollouts.record=true` stops when the folder's episode log holds finished episodes without a rollout
  file. This happens when the folder was evaluated before without recording, because finished scenes are not played
  again; the curator would then read only a part of the episodes.
- A checkpoint whose rollouts all succeeded or all failed trains no classifier. The record lists it as skipped.

One double use is not caught by the code. If the rollouts are played on the validation scenes of the standard scene
file, the same 25 scenes also select the final checkpoint. The curator does not know which scene file the final
evaluation uses, so the record lists the scene files of the rollouts (`scene_files`) and step 3 asks for a separate
scene file.

The record (`curation_record`) lists every classifier with its folder, its success count, the epoch it kept, its
cross-validation loss and its threshold, and names the chosen one.

Rollout recording is implemented for the robosuite generators (MimicGen, CP-Gen). The Isaac Lab evaluation stops with a
message when `rollouts.record=true`.

### Published names

The baseline datasets are published as `<generator>-<method>`, like `Mayfull/Mimicgen-skillmix` and
`Mayfull/CPGen-official`. The repository of each is a `generation` config, so uploads and downloads take the name from
one place. None is uploaded yet (2026-12-03).

| Dataset | Repository | Config |
|---|---|---|
| MimicGen MinInter | `Mayfull/Mimicgen-mininter` | `generation=hub_mininter` (`METHOD=mininter`) |
| MimicGen DemInf | `Mayfull/Mimicgen-deminf` | `generation=hub_deminf` |
| MimicGen Demo-SCORE | `Mayfull/Mimicgen-demoscore` | `generation=hub_demo_score` |
| CP-Gen DemInf | `Mayfull/CPGen-deminf` | `generation=hub_cpgen_deminf` |
| CP-Gen Demo-SCORE | `Mayfull/CPGen-demoscore` | `generation=hub_cpgen_demo_score` |

The MimicGen baseline datasets also have 224x224 copies (`OBSERVATION=image_highres`), rendered again by `tmg rerender`
from the stored states of the 84x84 file. `rerender_of` of the generation config names that file; for a curated dataset
it carries the curation tag of the file name (`tag`):

| Dataset | Repository | Config | Source of the re-render |
|---|---|---|---|
| MimicGen MinInter 224 | `Mayfull/Mimicgen-mininter-highresolution` | `generation=hub_mininter_highres` (`METHOD=mininter`) | `.../mininter/pool_robosuite_image/image/n1000_seed0.hdf5` |
| MimicGen DemInf 224 | `Mayfull/Mimicgen-deminf-highresolution` | `generation=hub_deminf_highres` | `.../none/union_topup/image/n1000_seed0_deminf_c1500.hdf5` |
| MimicGen Demo-SCORE 224 | `Mayfull/Mimicgen-demoscore-highresolution` | `generation=hub_demo_score_highres` | `.../none/union_topup/image/n1000_seed0_demo_score_c1500.hdf5` |

```bash
make rerender TASK=coffee SCENE=ours SELECTION=official METHOD=none GENERATION=hub_deminf_highres OBSERVATION=image_highres
```

### Checking and publishing a file

Both tools run in the simulator image (h5py, huggingface_hub) and take everything as arguments; `D` is a dataset folder
`.../datasets/mimicgen/<task>/ours/official/<method>`.

```bash
# the 84x84 file: 1,000 demos, each a candidate of the union (no candidate twice), model_file on every demo, 84x84 frames
python -m tmg.data.dataset_check curated --file $D/union_topup/image/n1000_seed0_deminf_c1500.hdf5 --resolution 84 --demos 1000 \
    --trace union --union $D/union_topup/image/n1500_seed0.hdf5 --out <report.json>
# the 224x224 file: the same, and equal to the 84x84 file except the images (with the rerender record checked)
python -m tmg.data.dataset_check curated --file $D/hub_deminf_highres/image_highres/n1000_seed0.hdf5 --resolution 224 --demos 1000 \
    --trace union --union $D/union_topup/image/n1500_seed0.hdf5 \
    --source $D/union_topup/image/n1000_seed0_deminf_c1500.hdf5 --renderer egl --out <report.json>
# MinInter comes from its own pool: --trace pool (chunk and attempt of every demo, no attempt twice)
python -m tmg.data.dataset_check curated --file $D/pool_robosuite_image/image/n1000_seed0.hdf5 --resolution 84 --demos 1000 --trace pool --out <report.json>

# one upload, then size and sha256 read back from the Hub; the repository is created public when it is missing
python -m tmg.data.publish --repo-id Mayfull/Mimicgen-deminf --resolution 84 --task coffee \
    --file $D/union_topup/image/n1000_seed0_deminf_c1500.hdf5 --sidecar $D/union_topup/image/n1000_seed0_deminf_c1500.DATASET.json \
    --card configs/publish/mimicgen_deminf.yaml --env-file <file with the HF_TOKEN line> --state-dir <folder>
```

`tmg.data.dataset_check` has two more modes, `pool` (a dataset against its pool) and `rerender` (a re-rendered file
against its source). The README of a repository is rendered from its card (`configs/publish/<name>.yaml`: the baseline
method and the source data); the uploader refuses a README or a sidecar that holds one of the card's
`forbidden_words`. A new baseline or generator needs a card file, not code.

## 5. Differences from the authors' code

| Baseline | Difference | Reason |
|---|---|---|
| MinInter | The generator's own source selection still runs and its segments are replaced one by one. | The mixer hook is the one place a method changes a generator. The executed trajectory is the one MinInter defines. |
| MinInter | The authors released no code; this is written from the paper (Eq. 3 to 7). A tie goes to the lowest source index. | The paper does not state a tie rule. |
| MinInter | Implemented for MimicGen only. | The paper's distance is defined on the interpolation between replayed segments, and the paper evaluates MimicGen only. CP-Gen has no such interpolation, so MinInter is not run on it (decision of 2026-11-30). |
| DemInf | PyTorch instead of JAX; uniform random batches instead of the authors' shuffle buffer. | The images have torch, not JAX. |
| DemInf | Low-dimensional states for every policy. The authors' image pipeline trains image VAEs. | One scoring input for all policies of a task. |
| DemInf | The state holds both gripper finger positions (the authors keep the first), and the normalization statistics are over every step (the authors leave out each episode's last step). | The task's `robot_state` keys as they are stored; the last step changes the statistics by a negligible amount. |
| DemInf | `keep.rule=top` with a fixed dataset size. The paper filters a chosen fraction. | The tables compare datasets of the same size. |
| Demo-SCORE | One classifier size ([8, 8]) and one classifier seed per checkpoint. The authors' example does the same; their sweep script can also vary sizes and seeds. | The example's values; more sizes or seeds would be further config values. |
| Demo-SCORE | The classifier input is the robot and object state keys. The authors' robomimic example feeds the action only. | The same state columns as DemInf and as the recorded rollouts; a state says where the policy is, which is what transfers from rollouts to demonstrations. |
| DemInf, Demo-SCORE | Every random choice of a curator (network initialization, batches, the draw above the threshold) is seeded by the dataset seed. | One seed defines a dataset; a curator seed of its own would be a further config value. |
| DemInf, Demo-SCORE on CP-Gen | With a single pool, the scored states and actions are those of the pool's attempts. CP-Gen's noisy-state replay, which re-renders the chosen attempts, runs after the choice. With `generation=union_topup` (section 2.1) every candidate has been replayed and the replayed states are scored. | The replay is run only for the attempts the dataset keeps; a union's parts are finished datasets. |
| Demo-SCORE | The dataset has exactly `size` demonstrations: a draw among the candidates above the threshold, filled by score when too few are above it. The authors keep all above the threshold. | The tables compare datasets of the same size. A filled dataset is marked in the record. |

## 6. What has been checked

- Unit tests (`tests/unit/test_source_select.py`, `tests/unit/test_curation.py`): the MinInter distance and choice, the
  segment the mixer returns, the MimicGen attempt plan on a stand-in generator, the keep rules, the dataset step with a
  curator, DemInf and Demo-SCORE on synthetic data where the right demonstrations are known, the rollout records, the
  evaluation loop's state log on a stand-in environment, and the composed paths.
- MinInter pilot (2026-11-30, Isaac, MimicGen Square, scene `ours`, selection `official`, `GENERATION=test/pilot20`, 20
  attempts, chunk seed 9001). In all 20 attempts one source was used for both subtasks and it was the source with the
  smallest recorded total. The distance at each junction computed from the executed poses in the attempt records
  (`junction_start_pose`, `junction_target_pose`) equals the predicted one to 1e-5 at both junctions. Mean executed
  distance: 0.33 and 0.41 at the first and second junction, against 0.51 and 0.58 in the `method=none` pilot of the same
  seed. Successes: 8 of 20 against 7 of 20; the two pools draw different scenes after the first attempt, so with 20
  attempts this does not show a difference in success rate.
- DemInf run (2026-11-30, A100, robosuite image, CPU, 8 threads; MimicGen Coffee, scene `ours`, selection `ours`,
  low-dimensional pool `rank_human_demos` with 1,435 successes; 1,400 candidates, 1,000 kept). The step read 307,208
  steps with 66 state columns and 7 action columns, trained both VAEs for 50,000 updates each, and wrote the dataset
  (1,000 demonstrations, 219,091 steps) in about 9 minutes. The run before the alignment with the authors' estimate
  (half of the steps left out of each pass, last short batch scored, no clipping) ranked the same 1,400 candidates
  almost identically: the rank correlation of the two score lists is 0.989, and 978 of the 1,000 kept demonstrations
  are the same. Whether the kept 1,000 train a better policy than a uniform 1,000 was not measured.
- Reuse check on the A100 (2026-11-30): the dataset step pointed at the file of the earlier run, which was built with
  `discard_fraction: 0.5`, stopped with the message that names the `ksg` block instead of reusing the file.
- Not checked: MinInter's predicted junction distances on a task whose later reference object has been moved by an
  earlier subtask (Three Piece Assembly). On Square, the pilot above, they match.
- Union candidate set (`tests/unit/test_union.py`): the union file and its origin attributes, the restored state
  columns on a stand-in simulator, every guard of section 2.1, a curated subset and its record, and the composed paths
  for MimicGen and CP-Gen. Not yet run on a server: the state restore of a real dataset and a union of real files.
- Not yet run: a full MinInter pool, a rollout recorded in robosuite, Demo-SCORE on real rollouts, and a policy trained
  on a curated dataset.
- Not yet confirmed in a real run: that the evaluation observation holds the `object` key that `rollouts.state_groups`
  asks for. The robosuite evaluation environments are built with object observations on (`ROBOSUITE_EVAL_KWARGS`). If
  the key is missing, the episode ends with an error that names it.
