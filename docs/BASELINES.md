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
provides. SoftMimicGen and DexMimicGen stop with a message that names the missing plan. CP-Gen plans the motion between
its constraint segments and inserts no interpolation, so the rule does not apply to it.

## 2. Curation baselines: the common part

A curator scores a candidate set and the dataset keeps `size` of the candidates.

- **Candidate set.** `curation.candidates` successes are drawn uniformly from the pool with the dataset seed. This is
  the same set as the uncurated dataset of `size=<candidates>` and the same seed. The pool must hold at least that many
  successes, so a curated dataset of 1,000 from 1,500 candidates needs a pool with 1,500 successes.
- **State.** A curator reads, per step, the task's `robot_state` and `object_state` observation keys concatenated
  (`curation.state_groups`) and the action. Image policies are curated with the same low-dimensional states.
- **Keep rule.** `curation.keep.rule=top` keeps the `size` highest scores. `threshold` drops the candidates at or below
  the curator's threshold and draws `size` of the rest with the dataset seed; it stops when fewer than `size` remain.
- **Record.** The dataset sidecar `<stem>.DATASET.json` holds `curation_record`: the curator's settings, the threshold
  and the score of every candidate.

Both curators need torch, so `tmg dataset` with a curation runs in the train image.

## 3. DemInf

Two beta-VAEs embed the states and the actions. A k-nearest-neighbour (KSG) estimator gives every step a score that is
high when the state determines the action, and a demonstration's score is the mean over its steps. No policy is trained.
The values in `configs/experiment/curation/deminf.yaml` are those of the authors' robomimic state pipeline.

```bash
make dataset TASK=square SCENE=ours METHOD=none GENERATION=pool_robosuite_image CURATION=deminf OVERRIDES="curation.candidates=1500"
make train   TASK=square SCENE=ours METHOD=none GENERATION=pool_robosuite_image CURATION=deminf OVERRIDES="curation.candidates=1500" POLICY=diffusion_policy SEED=202601
```

## 4. Demo-SCORE

A classifier learns, from the rollouts of a policy trained on the candidate set, whether a step belongs to a successful
episode. A demonstration's score is the classifier's mean output over its steps, and the threshold is the mean score of
the training rollouts. The values in `configs/experiment/curation/demo_score.yaml` are those of the authors' example.

Steps (each `make` line also takes the usual `TASK`, `SCENE`, `GENERATION`, `OBSERVATION` arguments):

1. The uncurated dataset of the candidate set: `make dataset OVERRIDES="size=1500"`.
2. A base policy on it: `make train POLICY=diffusion_policy SEED=202601 OVERRIDES="dataset.size=1500"`.
3. Rollouts of several of its checkpoints with per-step states. `rollouts.record=true` makes `tmg eval` write
   `<eval output>/rollouts/episode_<scene>.npz`:
   `make eval OVERRIDES="checkpoint=<run>/checkpoints/<update> split=val rollouts.record=true output=<folder>"`.
   The authors use 100 rollouts per checkpoint. Use scenes that are not the test scenes of the final table, for example
   a scene file drawn with another `evaluation.seed` and a larger `evaluation.val_scenes`.
4. The curated dataset. `rollouts.train` lists the evaluation folders of the earlier checkpoints and
   `rollouts.cross_val` those of the checkpoint that chooses the classifier's epoch:
   `make dataset CURATION=demo_score OVERRIDES="curation.candidates=1500 curation.rollouts.train=[<folder a>,<folder b>] curation.rollouts.cross_val=[<folder c>]"`.
5. The final policy: `make train CURATION=demo_score OVERRIDES="curation.candidates=1500" POLICY=diffusion_policy SEED=202601`.

Rollout recording is implemented for the robosuite generators (MimicGen, CP-Gen). The Isaac Lab evaluation stops with a
message when `rollouts.record=true`.

## 5. Differences from the authors' code

| Baseline | Difference | Reason |
|---|---|---|
| MinInter | The generator's own source selection still runs and its segments are replaced one by one. | The mixer hook is the one place a method changes a generator. The executed trajectory is the one MinInter defines. |
| MinInter | The authors released no code; this is written from the paper (Eq. 3 to 7). A tie goes to the lowest source index. | The paper does not state a tie rule. |
| DemInf | PyTorch instead of JAX; uniform random batches instead of the authors' shuffle buffer. | The train image has torch, not JAX. |
| DemInf | Low-dimensional states for every policy. The authors' image pipeline trains image VAEs. | One scoring input for all policies of a task. |
| DemInf | `keep.rule=top` with a fixed dataset size. The paper filters a chosen fraction. | The tables compare datasets of the same size. |
| Demo-SCORE | One classifier of one size. The authors sweep sizes and seeds and take the lowest cross-validation loss. | Fewer moving parts; the sweep can be added as config values later. |
| Demo-SCORE | The classifier input is the robot and object state keys. The authors' robomimic format feeds the action and the object observation. | The same state columns as DemInf and as the recorded rollouts. |
| Demo-SCORE | After the threshold, `size` demonstrations are drawn from the survivors. The authors keep all survivors. | The tables compare datasets of the same size. |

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
- Not yet run: a full MinInter pool, a rollout recorded in robosuite, and a policy trained on a curated dataset.
- Not yet confirmed in a real run: that the evaluation observation holds the `object` key that `rollouts.state_groups`
  asks for. The robosuite evaluation environments are built with object observations on (`ROBOSUITE_EVAL_KWARGS`). If
  the key is missing, the episode ends with an error that names it.
