# TrackMixGen

TrackMixGen runs synthetic demonstration generators with and without SkillMix and measures the effect on trained
policies. SkillMix blends the source demonstrations of every subtask with the weights that maximize the task
success predicted by a fitted mixed-effects logistic model of the mixing weights (two rules, softmax and sparsemax;
`tmg/generation/method/README.md`). The
official generator code is never copied or edited: at run time the code reads the source of the official functions,
checks their hashes and grafts one call per anchor into their syntax trees.

Generators: MimicGen (robosuite), SoftMimicGen (Isaac Lab fork), DexMimicGen (NVIDIA AutoData on Isaac Lab 3.0 with Arena. GR1 Pick Place, Microwave Opening, Bottle Placement and Door Closing), CP-Gen (robosuite with cuRobo). The Isaac Lab
baseline runs end to end on one GPU machine with `scripts/run_isaaclab_baseline.sh`, and `docs/ISAACLAB_BASELINE_RUNBOOK.md` is the hand-off guide.
The MimicGen baseline (seven tasks, Diffusion Policy and BC-RNN on images) runs with `scripts/run_mimicgen_baseline.sh`, and
`docs/MIMICGEN_BASELINE_RUNBOOK.md` is its hand-off guide (Korean).
The SkillMix factor experiment (one method config per condition, low-dim pools, Diffusion Policy) runs with
`scripts/run_factor_experiment.sh`; `docs/SKILLMIX_FACTOR_EXPERIMENT.md` describes the conditions and the commands (Korean).
Pipeline: source demonstrations, generation pools, SkillMix rule files, datasets, policies (BC-RNN, Diffusion
Policy, π0 and π0.5 through LeRobot 0.6.1), fixed-scene evaluation through a policy server. Every command composes one
config and writes one output folder with the resolved config and a provenance record.

This document is written to the rules of ASD-STE100 (Simplified Technical English). Four documents describe the
repository: this file (structure and how to run), `tmg/README.md` (the package, folder by folder and module by
module), `configs/README.md` (the configuration layers and groups) and `docs/GENERATORS.md` (how each official
generator is grafted. Korean). `docs/MIXUP_EXPLORATION.md` is the plan for exploring the mixing design (Korean). `docs/BASELINES.md` describes the baselines from
prior work (MinInter as `method=mininter`; DemInf and Demo-SCORE as `curation=deminf|demo_score` of the dataset step).

## 1. Code structure

`tmg/README.md` describes every folder and module of the package. In short:

The package is `tmg`. Each folder has one task. Each module, class and function has a docstring that gives its
logic, its inputs and its outputs.

| Path | What it does |
|---|---|
| `tmg/cli.py` | Command line entry point. `tmg <stage> key=value ...` composes the config of the stage and runs it. `tmg show <stage> ...` prints the composed config. |
| `tmg/config/` | Hydra composition. `compose(stage, overrides)` reads `configs/command/<stage>.yaml` and the groups it names from the `machine` and `experiment` layers, then resolves every interpolation. |
| `tmg/core/records.py` | The attempt recorder. For each attempt it writes one `attempt_%06d.npz` with the target poses, the measured poses, the commands before and after noise, the segment ids and the path-follower columns (kept for the format, empty since path following was removed) of every step, and 1 line in `attempts.jsonl`. |
| `tmg/core/chunks.py` | Chunk planning. A pool of N attempts is split into chunks of at most `chunk` attempts, each with its own seed, so that a pool can be resumed chunk by chunk. |
| `tmg/core/poses.py`, `actions.py`, `workers.py`, `provenance.py` | Pose arithmetic, action column grouping by joint name prefix, worker count selection, and the `provenance.json` writer (code revision, package versions, image, host). |
| `tmg/generation/base.py` | `SyntheticDataGenerator`, the abstract class every generator adapter implements. It defines `fetch_sources`, `prepare_chunk`, `chunk_result` and `demo_layout`, builds the chunk spec (`_spec`), and gives a default `chunk_command` that runs the adapter's `entrypoint_module`. |
| `tmg/generation/runner.py` | `run_pool`. It plans the chunks, skips the finished ones, runs the others in parallel processes, validates each result, and writes `DONE.json`. |
| `tmg/generation/verify.py` | `verify_baseline`. It runs one MimicGen chunk two times with the same `mg_config.json`. The first run has no grafts. The second run has the grafts and `method=none`. Then it compares the outputs byte for byte. This shows that the grafts change nothing when the method is off. It does not show that our generation settings are equal to the settings of the authors. |
| `tmg/generation/execution.py` | `TrajectoryExecution`. This is the step-by-step bookkeeping of the MimicGen adapter. It keeps the segment table and the action labels (executed or before noise) and feeds the recorder. `SegmentTable` is also used by the CP-Gen runtime. |
| `tmg/generation/method/` | SkillMix. `skillmix.py` is the source mixer and reads the rule file. `success_model.py` computes the per-source features and the rows of the fit. `grippers.py` finds the gripper events. `interfaces.py` defines the `SegmentMixer` and `Method` protocols and `build_method(cfg)`. |
| `tmg/generation/simulators/` | Scene handling. `scenes.py` reads a generator's scene files (`configs/experiment/generator/<generator>/scene/`) and their inheritance chain for every generator. `robosuite.py` validates the placement bounds and registers an environment class with the configured bounds and reach constraint. |
| `tmg/generation/generators/` | One folder per generator adapter (`mimicgen/`, `cpgen/`, `isaaclab/` for SoftMimicGen, `autodata/` for DexMimicGen). In each, `runtime.py` holds the callbacks the grafted code calls, `adapter.py` builds the chunk config, `entrypoint.py` is the chunk process and `sources.py` downloads and prepares the source demonstrations. Code the adapters share sits next to the folders: `robosuite_base.py` (the robosuite adapter base), `_sources.py` (download, md5, manifest), `_shared.py` (record summary, record-error file), `_entry.py` (chunk process start-up). `tmg/generation/graft.py` edits an official function's syntax tree. |
| `configs/` | All YAML config groups. See section 2. |
| `docker/robosuite.Dockerfile`, `requirements/` | The image for the MimicGen generator. All packages are pinned in `requirements/robosuite.lock`. |
| `tests/unit/` | Unit tests that run without a simulator. |
| `Makefile` | The commands of section 3. Each target runs inside the docker image. |

The method hook is the only place where the method changes the generator. The mixer changes the source
segment of a subtask before the generator moves it to the current scene. (The second hook, the path follower, was
removed on 2026-11-22.) When the method is off, the inserted calls draw no
random numbers. For MimicGen, `make verify-baseline` (section 3.4) shows that the run is then identical, byte for byte,
to a run of the same generator config without the grafts. CP-Gen and the Isaac Lab generators do not give the same
result from run to run on the GPU, so this check does not apply to them.

## 2. Configuration

`configs/README.md` describes every folder, group and command file in detail. In short, the config folder has three layers:

| Folder | Layer | Content |
|---|---|---|
| `configs/command/` | What command runs | One file per command (`generate`, `sources`, `verify_baseline`, `check_scene`, `fit_coefficients`, `check_pool`, `dataset`, `train`, `select_checkpoint`, `resets`, `serve`, `eval`). It names a default for each group and holds the values of that command only. |
| `configs/machine/` | Where it runs | `cluster/` (container runtime, worker count, data root per machine) and `paths/` (data layout). |
| `configs/experiment/` | What experiment | Generator-independent groups `method/`, `generation/`, `policy/`, `training/`, `evaluation/`, and one folder per generator. |

Everything that depends on the generator lives under it:

```
configs/experiment/generator/mimicgen.yaml        the generator package: pinned commit, graft hashes, source repo, method_overrides
configs/experiment/generator/mimicgen/task/        one file per task: environment class, subtasks, cameras, source file
configs/experiment/generator/mimicgen/scene/       placement ranges per task for each scene condition (official_d1, ours)
configs/experiment/generator/mimicgen/coefficients/ SkillMix rule files per task, written by `tmg fit_coefficients`: <task>.yaml (softmax), sparsemax/<task>.yaml, derived/<condition>/<task>.yaml (scripts/derive_coefficients.py); `nearest/` and `skillmix_nearest/` the same for selection=nearest and method skillmix_nearest
```

You select a file of a group on the command line with `group=name`. The generator's folder joins the search path,
so its groups keep short names:

```bash
tmg generate generator=mimicgen task=square scene=ours selection=ours method=skillmix generation=pool_robosuite_image cluster=isaac
```

| Group | Files | Meaning |
|---|---|---|
| `paths` | `local` | The data root. `TMG_DATA_ROOT` overrides it. Inside the images it is `/data`. |
| `cluster` | `local`, `isaac`, `a100`, `ada`, `aws`, `pod`, `kakao` | Container runtime, worker count, data root of one machine. `ada` is the single-GPU hand-off machine of the Isaac Lab baseline (`docs/ISAACLAB_BASELINE_RUNBOOK.md`), `aws` an AWS instance with four T4 GPUs, `pod` native Python environments inside a GPU Pod, `kakao` the Kakao Cloud B200 pods (native environments, EGL). |
| `generator` | `mimicgen`, `softmimicgen`, `dexmimicgen`, `cpgen` | The generator adapter, its pinned commit, and the source hashes of the grafted functions. |
| `task` | MimicGen: `square`, `coffee`, `threading`, `stack_three`, `hammer_cleanup`, `mug_cleanup`, `three_piece_assembly`. SoftMimicGen: `rope`, `towel`, `jenga`. DexMimicGen: `pick_place`, `microwave`, `bottle_door`. CP-Gen: `coffee`, `threading`, `three_piece_assembly`, `hammer_cleanup`, `mug_cleanup` | The task of the chosen generator. |
| `scene` | `official_d1`, `ours` (MimicGen; the other generators name their official scenes `official_d0`, `official_wide` or `official`) | Object placement. `official_d1` runs the generator's own distribution unchanged and lists its ranges. `ours` keeps each D1 centre, doubles the x and y widths, clips to 0.35 m of the table centre, pulls back where the 2026-10-26 scene check found robot contacts, and redraws until every object is within 0.85 m of the robot base. Hammer Cleanup, Mug Cleanup, Threading and Three Piece Assembly were narrowed again on 2026-11-04, about halfway towards D1 (the scene file gives the values). |
| `method` | `none`, `skillmix`, `skillmix_sample`, `skillmix_sparsemax`, `skillmix_nearest`, `mininter`, and the factor-experiment conditions (`skillmix_select`, `skillmix_top1`, `skillmix_uniform`, `skillmix_distcap`, `skillmix_neff3`, `skillmix_mix_grasp`, `skillmix_mix_place`; `docs/SKILLMIX_FACTOR_EXPERIMENT.md`) | `none` runs the official generator unchanged. `skillmix` blends the source demonstrations of every subtask with the softmax weights of the task's fitted rule file, `skillmix_sparsemax` with the sparsemax weights of its own rule file (`tmg/generation/method/README.md`). `skillmix_sample` is `skillmix` with the single source of a subtask drawn at random when the fit gives no blend (`mixing.single_source: sample`). A generator may override a few values through `method_overrides` in its own file. |
| `generation` | `pool_robosuite_image`, `pool_robosuite_lowdim`, `pool_isaac`, `pool_unmix`, `pool_robosuite_image_xml`, `imported_official`, `hub`, `hub_baseline`, `hub_highres`, `hub_baseline_highres`, and small configs under `test/` (`test/pilot20`, `test/pilot20_images`, `test/pilot50`, `test/smoke200`, `test/pool_robosuite_lowdim_onesrc`) | The attempt count, the chunk size, the seed offset and the generator protocol (noise, interpolation steps, whether cameras are rendered). `pool_robosuite_image` stores images, `pool_robosuite_lowdim` is the same pool without them. `pool_isaac` is the Isaac Lab pool (1,000 successes in 4 chunks). The Isaac Lab generators keep the official source selection, action noise and interpolation steps. From the protocol block they read only `guarantee` (true here, so the count is a count of successes, which is not the official setting of Microwave and Bottle Door) and, for DexMimicGen, `camera_names`. The adapters also apply the scene ranges, add the low-dim observation terms, prepare and reset the Arena success term, and run Pick Place in our camera environment when cameras are stored (`docs/GENERATORS.md` section 2.1). `pool_unmix` is the 2,000-attempt pool of the SkillMix fit (control and, under the name `pool_randmix`, randmix), `imported_official` the name under which an official dataset is imported. `pool_robosuite_image_xml` is `pool_robosuite_image` under its own folder for the CP-Gen pools made again with each demo's scene XML kept (`model_file`). `hub` and `hub_baseline` are no pools: they name published datasets that `make dataset` downloads (section 3.10); `hub_highres` and `hub_baseline_highres` are their 224x224 copies (section 3.11). The pool folder is named after the config's `name` (the `test/` folder is not part of the path). |
| `observation` | `image`, `image_highres`, `low_dim` | What the policy sees. `image`: the task's cameras (84x84) and the robot state, the paper setting. `image_highres`: the same at 224x224, π0.5's input size (datasets made by `make rerender`, `docs/HIGHRES_RERENDER.md`). `low_dim`: the robot state and the task's object state (`task.object_state`, no images), for method exploration. The name selects the dataset variant; its `kind` (`image` or `low_dim`) selects the policy's `by_observation` values and the training batch size. |
| `policy` | `bc_rnn`, `diffusion_policy`, `pi0`, `pi05` | Model values, with one override block per observation (`by_observation`). `pi0` and `pi05` have no low-dim form. |
| `training` | `default` | Batch size and update budget per policy and observation, epoch length, checkpoint interval, gradient clip, selection rule. |
| `evaluation` | `default` | Fixed scene counts (validation 25, test 300 per training seed), the training seeds 202601, 202602, 202603, the scene seed 202600 (robosuite: stored states. Isaac Lab: per-scene reset seeds), the policy server address. |

Every command writes exactly one output folder. For `generate`, `dataset` and `train` they are:

```
<paths.pools>/<generator>/<task>/<scene>/<selection>/<method>/<generation>/
<paths.datasets>/<generator>/<task>/<scene>/<selection>/<method>/<generation>/<observation>/n<size>_seed<seed>.hdf5
<paths.runs>/<generator>/<task>/<scene>/<selection>/<method>/<generation>/<observation>/<policy>/seed<seed>/
```

A low-dim dataset can be written from an image pool or from a `pool_robosuite_lowdim` pool. An image dataset needs a pool
that stored images. `make dataset`, `make train`, `make validate` and `make evaluate` take `OBSERVATION=image|low_dim`
(default `image`). Evaluation must use the observation the checkpoint was trained with, and the policy server
reports its inputs so a mismatch stops with an error.

The config is strict. A key that does not exist in the group file causes an error. Use `tmg show generate ...`
to see the composed config before you start a long run.

## 3. How to run an experiment

### 3.1 Requirements

- Docker 24 or later on a Linux machine with a GPU. The image contains Python 3.10, MuJoCo 2.3.2, robosuite
  1.4.1, robomimic, and MimicGen at commit `72bd767`.
- About 20 GB of free disk for the image and the source demonstrations.
- For the unit tests on your own machine, Python 3.10 or later and `pip install -e .[dev]`.

### 3.2 Build the image

Run this command once per machine. A code or config change does not need a rebuild, because the repository is
mounted at `/opt/tmg` inside the container.

```bash
make build IMAGE=robosuite
```

### 3.3 Get the source demonstrations

This command downloads the released MimicGen source file of the task and prepares it with MimicGen's
`prepare_src_dataset`. The result is `<paths.sources>/mimicgen/<task>/source.hdf5` and a manifest next to it.

```bash
make sources TASK=square
```

### 3.4 Check that the grafts change nothing when the method is off

Do this check after each change of the MimicGen adapter or of the pinned packages. The command runs one MimicGen
chunk two times with the same `mg_config.json`. The first run has no grafts. The second run has the grafts and
`method=none`. The command compares the two outputs byte for byte and writes `VERIFY.json`. The exit code is 0 only if the
outputs are identical.

The check has two limits. First, both runs use our config. Thus the check does not show that our generation settings
are equal to the settings of the authors. For example, it could not find the wrong Stack Three source selection that
was corrected on 2026-10-30. Second, the check is for MimicGen only. CP-Gen and the Isaac Lab generators do not give
the same result from run to run on the GPU. On 2026-10-30, a second run of the same commit with the same seeds
diverged in the first attempt.

```bash
make verify-baseline TASK=square
```

### 3.5 Run a pilot pool of 20 attempts

A pilot pool uses the same code path as a full pool. Run it before each full pool.

```bash
make generate TASK=square SCENE=official_d1 METHOD=none GENERATION=test/pilot20
```

To run SkillMix on the same 20 scenes, change the method (SkillMix draws a source for every subtask, so use
`SELECTION=ours`):

```bash
make generate TASK=square SCENE=official_d1 SELECTION=ours METHOD=skillmix GENERATION=test/pilot20
```

### 3.6 Run a full pool

A full pool makes chunks of 250 attempts. Set the attempt count on the command line through `OVERRIDES`.

```bash
make generate TASK=square SCENE=ours METHOD=none GENERATION=pool_robosuite_image OVERRIDES="generation.attempts=3000"
```

If the run stops, run the same command again. Finished chunks are kept. If a finished chunk was made under a
different config, the run stops with an error. Add `generation.on_config_change=rebuild` to `OVERRIDES` to
discard those chunks.

### 3.7 Read the results

The pool folder contains:

| File | Content |
|---|---|
| `resolved_config.yaml` | The composed config of the run. |
| `provenance.json` | The code revision, the package versions, the image and the host. |
| `plan.json` | The chunk plan: index, seed and attempt count of each chunk. |
| `logs/seed<N>.log` | The output of the chunk process. |
| `chunks/seed<N>/chunk_spec.json`, `mg_config.json` | The chunk spec of the adapter and the MimicGen config of the chunk. |
| `chunks/seed<N>/<experiment>/demo.hdf5`, `demo_failed.hdf5`, `important_stats.json` | The MimicGen outputs of the chunk. |
| `chunks/seed<N>/records/attempts.jsonl` | 1 line per attempt with the success, the source indices, the subtask metadata and the mix record. |
| `chunks/seed<N>/records/attempt_%06d.npz` | The per-step arrays of the attempt. |
| `chunks/seed<N>/CHUNK_DONE.json` | The chunk is complete. |
| `DONE.json` | The pool is complete. It lists the attempts, the successes and the result of each chunk. |

If a chunk fails, the run stops with an error that names the log file of each failed chunk, and `DONE.json` is
not written. If the failure was in the recorder, the chunk's `records/` folder also keeps `RECORD_ERROR.json`
with the attempt, the error, the traceback and the time (the same four keys for every generator since 2026-10-29.
CP-Gen files written before that have no `error` key).

### 3.8 Run a method variant

The method is the `METHOD` axis: `none` (the baseline), `skillmix` or `skillmix_sparsemax`. A variant gets a name of its own and runs the
same five commands with that name. The name is part of every output path, so nothing is overwritten.

1. Make the variant. For SkillMix with another rule file, add a file to `configs/experiment/method/` that inherits
   `skillmix` and changes the values (one config file per variant, so its folders are its own):

   ```yaml
   # configs/experiment/method/skillmix_refit.yaml
   defaults:
     - skillmix
     - _self_
   name: skillmix_refit
   mixing: {coefficients: /path/to/rule.yaml}
   ```

   For another algorithm, write a class in `tmg/generation/method/`, register its name in `interfaces.py` and
   name it in the method file with `mixing.type`. `tmg/generation/method/README.md` gives the interface and the
   record keys.

2. Check the composed config, then run the pool. SkillMix reads the task's rule file of its rule
   (`configs/experiment/generator/<generator>/coefficients/<task>.yaml` for the softmax rule, `METHOD=skillmix`, and
   `coefficients/sparsemax/<task>.yaml` for the sparsemax rule, `METHOD=skillmix_sparsemax`; the selection rule names the
   folder, and `selection=nearest` has its own files under `coefficients/nearest/`); `make generate` builds it first when it is
   missing (`make coefficients`: an unmix and a randmix pool, then `tmg fit_coefficients` for the missing rule files; a rule
   file named by its path, as in the variant above, is read as it is). Pools made on the servers before 2026-11-23 keep their folder names (`<method>/pool_calib`, `none/pool_ctrl`); to fit on them, name the folders: `make fit-coefficients GENERATOR=<g> TASK=<t> SCENE=ours SELECTION=ours GENERATION=pool_unmix OVERRIDES="randmix_pools=[/data/pools/<g>/<t>/ours/ours/mixup_only/pool_calib] unmix_pools=[/data/pools/<g>/<t>/ours/ours/none/pool_ctrl]"`.
   The commands:

   ```bash
   tmg show generate task=square scene=ours selection=ours method=skillmix generation=pool_robosuite_lowdim
   make generate TASK=square SCENE=ours SELECTION=ours METHOD=skillmix GENERATION=pool_robosuite_lowdim CLUSTER=a100 OVERRIDES="generation.attempts=5000"
   ```

3. Read the attempt records before you train anything. `chunks/seed<N>/records/attempts.jsonl` has the success
   of every attempt and the mix record of every subtask (`rule`, `scores`, `d`, `weights`, `mixed`,
   `identity_reason`). The generation success rate and these records already show whether the variant did what it
   should.

4. Train and evaluate with the same `METHOD`:

   ```bash
   make dataset  TASK=square SCENE=ours SELECTION=ours METHOD=skillmix GENERATION=pool_robosuite_lowdim OBSERVATION=low_dim CLUSTER=a100 OVERRIDES="size=300"
   make train    TASK=square SCENE=ours SELECTION=ours METHOD=skillmix GENERATION=pool_robosuite_lowdim OBSERVATION=low_dim POLICY=diffusion_policy SEED=1 CLUSTER=a100 OVERRIDES="dataset.size=300"
   make validate RUN=<data root>/runs/mimicgen/square/ours/ours/skillmix/pool_robosuite_lowdim/low_dim/diffusion_policy/seed1 TASK=square SCENE=ours OBSERVATION=low_dim CLUSTER=a100
   make evaluate RUN=<the same run> TASK=square SCENE=ours OBSERVATION=low_dim CLUSTER=a100
   ```

   `validate` plays the 25 validation scenes of every checkpoint and appends to the run's `validation.jsonl`.
   `tmg select_checkpoint` picks the checkpoint. `evaluate` plays the 300 test scenes of that checkpoint.

5. Compare with the baseline (`METHOD=none`) and with `skillmix` run through the same commands. Keep the
   generation config, the observation, the policy and the seeds equal. Only `METHOD` differs.

### 3.9 Run the tests

```bash
make test-local
```

This runs the unit tests without a simulator. `make test` runs them inside the image.

### 3.10 Train and evaluate on the published SkillMix datasets

The SkillMix training datasets of the MimicGen tasks (1,000 demonstrations per task) are published on the Hugging Face
Hub (`Mayfull/Mimicgen-skillmix`, dataset repository, one `<task>.hdf5` per task). `GENERATION=hub`
(`configs/experiment/generation/hub.yaml`) uses them: no sources and no pool are needed (`make generate` refuses it).
`make dataset` downloads the file into the usual dataset path when it is missing; train, validate and evaluate with the
same values. The values must be the ones below (`hub.made_with` in the config), since they name the dataset and run folders;
`make dataset` refuses any other scene, selection, method or observation instead of filing the download under it:

```bash
C="TASK=square SCENE=ours SELECTION=ours METHOD=skillmix GENERATION=hub OBSERVATION=image"
make dataset $C
make resets  TASK=square SCENE=ours                  # the fixed evaluation scenes are drawn here, as for every dataset
make train   $C POLICY=bc_rnn SEED=202601
```

The driver does the same for every task without generating: `GENERATION=hub SELECTION=ours METHOD=skillmix
scripts/run_mimicgen_baseline.sh`.

The MimicGen official (baseline) datasets are published the same way (`Mayfull/Mimicgen-official`, named
`Mayfull/Mimicgen-baseline` until 2026-11-30; a copy of `Ever2after/mimicgen-baseline-image-n1000`). Use
`GENERATION=hub_baseline` with `SELECTION=official METHOD=none` (`configs/experiment/generation/hub_baseline.yaml`).

Evaluate with the renderer the published images were made with (see the rendering note in
`docs/MIMICGEN_BASELINE_RUNBOOK.md`): a policy trained on EGL images is evaluated with EGL, the only renderer of main. The
official datasets are EGL renders too, although their pools are older than the EGL switch of this repository (pixel check
on the A100, 2026-11-27).

### 3.11 Train π0.5 on 224x224 images

`OBSERVATION=image_highres` with `GENERATION=hub_baseline_highres` (MimicGen baseline) or `GENERATION=hub_highres`
(SkillMix) uses the same demonstrations with the camera images rendered again at 224x224 from the stored simulator states.
`make rerender` makes such a file from the 84x84 dataset after checking that the stored frames are reproduced, `make
dataset` fetches the published copy, and evaluation renders its cameras at 224x224. Commands, the check, and how π0.5
resizes images: `docs/HIGHRES_RERENDER.md`.

## 4. Rules for changes

- Do not copy or modify the official generator code. Add a graft anchor in `runtime.py` and record it in
  `docs/GENERATORS.md`.
- When the pinned commit of a generator changes, update `graft_hashes` in `configs/experiment/generator/<name>.yaml` and run
  `make verify-baseline`.
- Keep the method hooks generator-independent. Put step-level logic in `tmg/generation/execution.py`, not in
  the adapter.
- Add a unit test for each rule that must not drift, for example the random draw count or the label kind.
