# Configuration layout

This folder has three layers. `machine/` says on which computer a command runs, `experiment/` says what the
experiment is, and `command/` says which command runs. One command reads one file of `command/` as its base.
The `defaults` list of that file picks one file from each group it needs in `machine/` and `experiment/`. A
command-line choice such as `task=square` replaces the default of that group.

Rule for where a value belongs:

- A value that changes when the computer changes goes to `machine/` (container runtime, worker count, data root).
- A value that defines or compares an experiment condition goes to the matching group of `experiment/` (placement
  ranges, mixing weight, policy size, update budget).
- A value that only describes how one command runs goes to that command's file in `command/` (output folder rule,
  number of resets to inspect, which checkpoint to serve).

Every group file is strict: a key that the group file does not define causes an error at composition. Use
`tmg show <command> ...` to print the composed config before a long run.

## 1. `machine/`: values that differ per computer

| Group | Files | Content |
|---|---|---|
| `paths/` | `local.yaml` | The data layout. The root is `TMG_DATA_ROOT`, or `~/tmg_data` when the variable is not set; inside the containers it is `/data`. Under the root: `sources` (human source demonstrations), `pools` (generation pools), `datasets` (training files), `resets` (fixed evaluation scenes), `runs` (training runs), `reports` (scene checks, coefficient fits). One file is enough because every machine uses the same relative layout. |
| `cluster/` | `local.yaml`, `isaac.yaml`, `a100.yaml`, `ada.yaml`, `aws.yaml`, `pod.yaml`, `kakao.yaml` | The execution environment of one machine (`ada`: the single-GPU hand-off machine of the Isaac Lab baseline, with `device`, the GPU Isaac Sim uses; `aws`: an AWS instance with four T4 GPUs; `pod`: native Python environments inside a GPU Pod; `kakao`: the Kakao Cloud B200 pods, native environments with EGL rendering): container runtime (`docker`, `singularity` or `native`), image name, Singularity image path, data root on that machine, the upper limit of parallel workers (`max_workers`: Isaac 16, A100 48), threads per worker, and the minimum free disk space. `make CLUSTER=<name>` reads the runtime and the data root from this file. |

## 2. `experiment/`: the axes of an experiment

Each group is one folder; each file in the folder is one choice. The groups that belong to a generator
(task, scene, coefficients) live in that generator's own folder, `experiment/generator/<generator>/`, which joins the
search path when that generator is chosen.

| Group | Files | Content |
|---|---|---|
| `generator/` | `mimicgen.yaml`, `softmimicgen.yaml`, `dexmimicgen.yaml` (AutoData stack: Pick Place, Microwave, Bottle Door), `cpgen.yaml` | Fixed facts of one generator: its simulator, container image, pinned commit of the official code, source hashes of the grafted official functions, the repository of the source demonstrations, and the few method values that must differ for this generator (`method_overrides`, for example DexMimicGen's hand-closure events and CP-Gen's pre-noise labels). |
| `generator/<g>/task/` | one file per task | One task: environment class prefix, subtask names, reference objects, source file location and count, step limit (`horizon`), camera names and image size, robot state keys, object state keys (`object_state`, for low-dim observations), and the language instruction for π0 and π0.5. |
| `generator/<g>/scene/` | `official_*.yaml`, `ours.yaml` | Object placement (CP-Gen: `official_wide` and `ours` derive from CP-Gen's Wide classes, which also draw object sizes per reset; `env_class` / `base_env_class` name such classes). `official_*` keeps the generator's own distribution and lists its ranges for reading. `ours` is our range (D1 centres, doubled widths, clipped to 0.35 m of the table centre, every object within 0.85 m of the robot base; for MimicGen, four tasks were narrowed again on 2026-11-04, see the scene file). The file also names the registered environment class suffix (`D1`, `OURS`). |
| `selection/` | `official.yaml`, `ours.yaml` | The source-demonstration selection rule, independent of the pool's size and recording. `official`: the generator's own rule. For MimicGen that is what its `scripts/generate_core_configs.py` writes on top of the templates: one source per attempt chosen at random, nearest-neighbour (`nn_k` 3) for Square, and for Stack Three nearest-neighbour picked again at every subtask. For CP-Gen it is source 0 only. `ours`: MimicGen picks a source at random for every subtask. CP-Gen uses every source, each with its own constraint windows written by `tmg sources`. Named in the pool, dataset and run folders after the scene. |
| `method/` | `none.yaml`, `skillmix.yaml`, `skillmix_sample.yaml`, `mininter.yaml` | `none`: the generator as released. `skillmix`: SkillMix source mixing (its rule, `softmax` or `randmix`; the rule file it reads; the object symmetries) and the label kind (`pre_noise` or `executed`). `skillmix_sample`: `skillmix` with `mixing.single_source: sample` (the one source of a subtask without a blend is drawn at random). `mininter`: the MinInter baseline, one source per attempt chosen by the least interpolation between segments (`mixing.type: source_select`, MimicGen only). |
| `curation/` | `none.yaml`, `deminf.yaml`, `demo_score.yaml` | Which successes of the pool a dataset keeps. `none`: a uniform draw (`tag` empty, paths unchanged). `deminf`, `demo_score`: the curation baselines; a curator scores `curation.candidates` uniformly drawn successes and the dataset keeps `size` of them (`keep.rule`: `top` or `threshold`). With `generation=union_topup` the candidates are the union of existing dataset files instead. `tag` (`_<name>_c<candidates>`) is appended to the dataset file name and to the run's policy folder. Read by `dataset`, `train` and `select_checkpoint`; see `docs/BASELINES.md`. |
| `generation/` | `pool_robosuite_image`, `pool_robosuite_lowdim`, `pool_isaac`, `pool_unmix`, `pool_robosuite_image_xml`, `pool_topup`, `union_topup`, `imported_official`, `hub`, `hub_baseline`, `hub_cpgen_official`, `hub_mininter`, `hub_deminf`, `hub_demo_score`, `hub_cpgen_deminf`, `hub_cpgen_demo_score`, `hub_highres`, `hub_baseline_highres`, `hub_mininter_highres`, `hub_deminf_highres`, `hub_demo_score_highres`, and `test/` (`pilot20`, `pilot20_images`, `pilot50`, `smoke200`, `pool_robosuite_lowdim_onesrc`) | Size and protocol of a pool (`pool_isaac`: the Isaac Lab generators' pool of 1,000 successes in 4 chunks. Their official source selection, noise and interpolation apply. From the protocol block they read only `guarantee` and, for DexMimicGen, `camera_names`): attempt count, chunk size, seed offset, noise 0.05, interpolation steps 5, and whether cameras are rendered. `pool_robosuite_image` is the full robosuite pool with images and holds the protocol block the others inherit, `pool_robosuite_lowdim` the same pool without images, `pool_unmix` the 2,000-attempt pools the SkillMix fit reads (control, and randmix as `pool_randmix`), `imported_official` the name an imported official dataset is stored under, `hub` and `hub_baseline` the published datasets `tmg dataset` downloads instead of reading a pool (`Mayfull/Mimicgen-skillmix`, `Mayfull/Mimicgen-official`; `tmg generate` refuses them), `hub_highres` and `hub_baseline_highres` their copies with 224x224 images (`Mayfull/Mimicgen-skillmix-highresolution`, `Mayfull/Mimicgen-official-highresolution`; made by `tmg rerender`, used with `observation=image_highres`), `pool_robosuite_image_xml` the same pool as `pool_robosuite_image` under its own folder (the CP-Gen pools made again with `model_file` kept). `hub_mininter_highres`, `hub_deminf_highres` and `hub_demo_score_highres` the 224x224 copies of the MimicGen baseline datasets (`rerender_of.tag`: the curation tag of the curated source file), `hub_cpgen_official` the published CP-Gen official datasets (`Mayfull/CPGen-official`), `hub_mininter`, `hub_deminf`, `hub_demo_score`, `hub_cpgen_deminf` and `hub_cpgen_demo_score` the repositories of the baseline datasets (`Mayfull/Mimicgen-mininter`, `Mayfull/Mimicgen-deminf`, `Mayfull/Mimicgen-demoscore`, `Mayfull/CPGen-deminf`, `Mayfull/CPGen-demoscore`; not uploaded yet), `pool_topup` a second pool of a condition with chunk seeds of its own (40001, ...), and `union_topup` the union of the existing official dataset and the top-up pool's successes, the candidate set of the curation baselines when the existing pool is gone (`generation.union`, `tmg/data/union.py`; `tmg generate` refuses it; `docs/BASELINES.md` section 2.1). `test/pilot20` (20 attempts, no images), `test/pilot20_images`, `test/pilot50`, `test/smoke200` (the end-to-end smoke test of `scripts/smoke_robosuite.sh`) and the diagnostic `test/pool_robosuite_lowdim_onesrc` are selected as `generation=test/<name>`; the pool folder is named after `name`, without `test/`. The source selection is not part of this group: it comes from `selection/` (`official` or `ours`), see `docs/GENERATORS.md` section 1.4. |
| `observation/` | `image.yaml`, `image_highres.yaml`, `low_dim.yaml` | What the policy sees. `image`: the task's cameras and the robot state. `image_highres`: the same with 224x224 cameras (π0.5's input size). `low_dim`: the robot state and the object state, no images. The name selects the dataset variant and the run folder; `kind` (`image` or `low_dim`) selects the policy's `by_observation` block and the training batch size. |
| `policy/` | `bc_rnn.yaml`, `diffusion_policy.yaml`, `pi0.yaml`, `pi05.yaml` | Model values: common `params`, one override block per observation (`by_observation`), and whether EMA weights are kept. Batch size and update budget are not here. |
| `training/` | `default.yaml` | The training budget and bookkeeping: batch size and update count per policy and observation, epoch length, checkpoint interval, gradient clip, which action label the policy learns, validation scene count, checkpoint selection rule. |
| `evaluation/` | `default.yaml` | The fixed evaluation scenes (25 validation, 300 test per training seed; 3 seeds per condition) and their seed, and the policy server address. One file, so every condition uses the same scenes. |

## 3. `command/`: one file per `tmg` command

Each file lists only the groups its command uses and holds the values that belong to that command alone.

| File | What the command does | Groups it uses | Values of its own |
|---|---|---|---|
| `sources.yaml` | downloads and prepares the source demonstrations | generator, task | none |
| `generate.yaml` | generates one pool | generator, task, scene, selection, method, generation | output `pools/<generator>/<task>/<scene>/<selection>/<method>/<generation>` |
| `verify_baseline.yaml` | compares one chunk run by the official generator and by the adapter with the method off, byte for byte | generator, task, selection, scene, generation | output under `pools/_verify_baseline/` |
| `check_scene.yaml` | resets a scene many times and reports contacts, overhang, falls and reach | generator, task, scene | 200 resets, 20 settle steps, fall and drift thresholds |
| `check_pool.yaml` | reads a finished pool as `dataset` would and reports chunk and record errors, record versions and the camera frames of a sample of successes; exit code 1 when a check fails | generator, task, scene, selection, method, generation, observation | 5 sampled successes, draw seed, required record version (none), reference config (none) and the camera settings compared with it, report `<pool>/POOL_CHECK.json` |
| `fit_coefficients.yaml` | fits the SkillMix model of one task on its finished randmix and unmix pools and writes the task's rule file | generator, task, scene, selection, generation | the pools to read, report folder `reports/fit_coefficients/...`, whether the rule file under `configs/` is written, minimum attempt count (100) |
| `dataset.yaml` | writes a training file from a finished pool | generator, task, scene, selection, method, generation, observation | 1,000 demonstrations, selection seed, output `datasets/.../<observation>/n1000_seed0.hdf5` |
| `rerender.yaml` | renders the camera images of an image dataset again from its stored states at the observation's image size, after checking that the stored frames are reproduced | generator, task, scene, selection, method, generation (the dataset to write; its `rerender_of` names the source), observation | source and output files, renderer, workers, demonstrations per chunk, verification sample and limits |
| `train.yaml` | trains one policy | the seven above plus policy, training | training seed, update override, output `runs/.../<observation>/<policy>/seed<k>` |
| `select_checkpoint.yaml` | chooses one checkpoint of a run | same as `train` | same output rule |
| `resets.yaml` | draws and stores the fixed evaluation scenes | generator, task, scene, evaluation | robot name |
| `serve.yaml` | serves one checkpoint over a websocket | evaluation | checkpoint path, device, server host and port |
| `eval.yaml` | plays the fixed scenes against the served policy and measures success | generator, task, scene, observation, evaluation | checkpoint, split (val or test), scene limit, output folder |

Output folders of the three main commands:

```
<paths.pools>/<generator>/<task>/<scene>/<selection>/<method>/<generation>/
<paths.datasets>/<generator>/<task>/<scene>/<selection>/<method>/<generation>/<observation>/n<size>_seed<seed><curation.tag>.hdf5
<paths.runs>/<generator>/<task>/<scene>/<selection>/<method>/<generation>/<observation>/<policy><curation.tag>/seed<seed>/
```

`publish/` is not a Hydra group: it holds the card files of the published dataset repositories (title, method, source data, image text per resolution, forbidden words), which `python -m tmg.data.publish --card` renders into the repository's README.
