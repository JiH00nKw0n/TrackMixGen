# The `tmg` package

`tmg` is one Python package that runs inside several container images. The images have different Python and
torch versions (the simulators pin old ones, the policies need new ones), so the package is split by what each
image needs. `tmg/core/` imports only light libraries and is used everywhere; `tmg/generation/` and
`tmg/evaluation/` run in the simulator images; `tmg/data/` runs in both; `tmg/policy/` runs in the train image.

```
tmg/
  cli.py            `tmg <command> key=value ...`: composes the config and calls the command's function from the table
  config/           Hydra composition over configs/ (strict keys, generator folder on the search path), the command table
  core/             shared, light: chunk plan, attempt records, poses, action layouts, provenance, wire format
  generation/       synthetic demonstration generation: runner, method hooks, grafting, one adapter per generator
  data/             the common training hdf5 written from a pool, and the in-memory loader the policies read
  policy/           the policies, the training loop, the policy server (train image)
  evaluation/       fixed evaluation scenes and the rollout that talks to the policy server (simulator image)
```

## `tmg/core/`: shared by every image

| Module | Content |
|---|---|
| `chunks.py` | The chunk plan of a pool (attempt count, chunk size, seeds) and the on-disk markers (`CHUNK_DONE.json`, `DONE.json`) that make a pool resumable. |
| `egl.py` | Offscreen rendering of the robosuite images: the renderer the launcher set (`TMG_RENDER`, EGL only) and the EGL device variables robosuite 1.5 needs (`apply`). |
| `io_json.py` | JSON and JSON-lines helpers (`write_json`, `read_json`, `read_jsonl`, `append_jsonl`); `chunks.py` re-exports the first two. |
| `layout.py` | Every result path and file name in one place: the pool, dataset, run and resets folders of a condition, the run-folder file names (`checkpoint.json`, `validation.jsonl`, `SELECTED.json`, ...), sidecar names, and `indexed_keys` for `demo_<i>`-style hdf5 keys. Standard library only. |
| `rollouts.py` | Per-step records of evaluation rollouts (`<eval output>/rollouts/episode_%06d.npz`: the low-dimensional state of every step and the episode's success), written by `tmg eval` with `rollouts.record=true` and read by the Demo-SCORE curator; `task_state_keys` turns a task's state groups into observation keys. |
| `records.py` | `AttemptRecorder`: the generator-independent record of one attempt (target and measured end-effector poses per step, pre-noise and executed actions, noise, segment table, success flags, source indices), written as `attempt_%06d.npz` and one line of `attempts.jsonl`; `validate_records` and `read_attempts`. |
| `poses.py` | Pose arithmetic on 4x4 matrices (numpy only). |
| `features.py` | The policy feature keys (`observation.images.<camera>`, `observation.state`, `observation.environment_state`, `action`). |
| `seeding.py` | `seed_all`: seeds the environment (when given), torch, numpy and `random` from one value. It imports torch, so only the train and simulator images call it. |
| `actions.py` | Action vector layouts of the adapters (arm blocks, gripper columns, hand joint prefixes). |
| `workers.py` | Worker count for chunk processes from the cluster config and the CPU count. |
| `provenance.py` | Writes what produced a result folder: code revision, installed packages, machine, image, time. |
| `wire.py` | msgpack encoding of messages with numpy arrays between the policy server and the evaluation client. |

## `tmg/generation/`: making demonstrations

| Module | Content |
|---|---|
| `base.py` | `SyntheticDataGenerator`, the contract every adapter implements: `fetch_sources`, `prepare_chunk`, `chunk_result`, `demo_layout`; a default `chunk_command` that runs the adapter's `entrypoint_module`; `_spec`, which builds the `ChunkSpec` the same way for every adapter; `apply_method_overrides` (the generator's `method_overrides` merged into the method config). |
| `runner.py` | `run_pool`: plans the chunks, skips finished ones, runs the others as parallel processes, validates each result, writes `DONE.json`. Generator-independent. |
| `verify.py` | `verify_baseline` (for a generator whose config declares `byte_verify: true`, MimicGen): one MimicGen chunk run two times with the same `mg_config.json`, without the grafts and with the grafts and `method=none`, compared byte for byte. It shows that the grafts change nothing when the method is off, not that our settings equal the authors' settings. MimicGen only (CP-Gen and the Isaac Lab generators are not deterministic from run to run on the GPU). |
| `graft.py` | `Graft`: reads an official function's source, checks its hash, inserts our calls at named anchors in the syntax tree, recompiles. The official source is never copied or edited on disk. |
| `execution.py` | `TrajectoryExecution`: the step bookkeeping of the MimicGen adapter (record segments, pre-noise labels, feeding the recorder), and `SegmentTable`, the waypoint-to-record-segment map that the CP-Gen runtime also uses. |
| `seeds.py` | The random streams we derive from a chunk seed (the source pick of CP-Gen, per attempt or per subtask), named once so every adapter derives them the same way. |
| `fit_coefficients.py` | `tmg fit_coefficients`: fits the SkillMix model of a task on its randmix and unmix pools and writes the rule file. |
| `scene_check.py` | `tmg check_scene`: resets a (task, scene) many times and reports contacts, overhang, falls, drift and reach. |
| `derive_coefficients.py` | Derived SkillMix rule files: a task's fitted rule file changed by the named transforms of a condition (`set_d`, `boost_a` on chosen subtasks), written under `coefficients/derived/<condition>/` with a header and a `derived` block that say how; `scripts/derive_coefficients.py` is its command line (docs/SKILLMIX_FACTOR_EXPERIMENT.md). |
| `method/` | SkillMix behind one hook interface. `interfaces.py` (`SegmentMixer`, `Method`, `build_method`), `skillmix.py` (SkillMix: the rule files, the softmax, sparsemax and randmix weights, the mixer), `success_model.py` (the per-source features and the rows of the fit), `event_mix.py` (event-aligned blending of segments), `grippers.py` (gripper event detectors: sign rule, hand closure), `source_select.py` (source selection through the same hook, no blending: the MinInter baseline's `min_interpolation` rule; `AttemptPlan` in `interfaces.py` is the whole attempt such a rule reads). No simulator imports. |
| `simulators/` | Simulator-level helpers shared by adapters on the same simulator. `robosuite.py` registers environment classes with the scene ranges and the reach constraint on MimicGen's classes; `isaaclab.py` applies scene ranges to Isaac Lab environment configs, reads hand layouts and measured link poses; `isaaclab_tasks/` registers a GR1 pick-and-place environment with two cameras. |
| `generators/` | One adapter per generator. `make_generator(cfg)` picks it from the `ADAPTERS` table by `generator.name` and imports only that adapter. Shared code: `robosuite_base.py` (base of the two robosuite adapters), `_sources.py` (download, md5, manifest), `_shared.py` (record summary, `RECORD_ERROR.json`), `_entry.py` (spec loading and graft installation in the chunk process). |

The adapter folders share four file roles (`autodata/` has only `adapter.py` and `runtime.py`: it runs the Isaac Lab
entrypoint and sources):

| File | Role |
|---|---|
| `adapter.py` | The `SyntheticDataGenerator`: builds the official generator's configuration for one chunk, names the chunk command, validates the chunk's outputs, tells `tmg dataset` where the demonstrations are (`demo_layout`). |
| `entrypoint.py` | The chunk process: registers the scene's environment, installs the grafts, runs the official generation script or function. |
| `runtime.py` | The `_tmg` object the grafted official code calls: begins and ends attempts, mixes segments, records steps. |
| `sources.py` | Downloads and prepares the official source demonstrations. |

`mimicgen/` also has `config_builder.py` (the official json config from the task template and our protocol). `cpgen/` also has
`windows.py` (per-demonstration constraint windows of the source demonstrations), `checkout.py` (puts CP-Gen's checkout on the path), `mixing.py` (SkillMix on the re-solved constraints) and `noisy_replay.py` (the noisy-state replay and re-rendering that `tmg dataset` runs).
`isaaclab/` is the Isaac Lab base (SoftMimicGen on its Isaac Lab fork; the chunk entrypoint and the mixing runtime, whose package-specific steps are hooks; `selection.py`: the distance of a subtask's official source selection, which the candidate rule of method `skillmix_nearest` ranks by), `autodata/` the DexMimicGen generator (NVIDIA AutoData's `autodata_core` on Isaac Lab 3.0 with Arena: Pick Place, Microwave, Bottle Door). `cpgen/` is CP-Gen.

### Adding a method variant

See `tmg/generation/method/README.md`: the hook interface, the current values, and the three steps of a new variant
(class, registry name, method file).

## `tmg/data/`: from pools to training files

| Module | Content |
|---|---|
| `dataset.py` | `tmg dataset`: selects successful attempts of a finished pool and writes one robomimic-compatible hdf5 with the observation chosen (`image`: cameras and robot state; `low_dim`: robot and object state), the pool's action label, the executed and pre-noise actions, states, segment indices and source indices. `DemoLayout` says where each generator keeps its outputs. |
| `curation/` | Dataset curation, the demonstration-selection baselines. `base.py`: the curator interface, the registry `CURATORS`, `build_curator`, the keep rules (`top`, `threshold`; always exactly `size` demonstrations) and `check_same_settings`, which refuses a dataset or a resumed run made with other curation settings. `deminf.py`: DemInf (mutual information of states and actions; two VAEs and a k-nearest-neighbour estimator). `demo_score.py`: Demo-SCORE (one classifier per base-policy checkpoint trained on its recorded rollouts, the one with the lowest cross-validation loss used; rollouts of the test split or of a policy trained on other data are refused). `dataset.py`'s `choose` calls them when `curation` is not `none`. The curators need torch. |
| `pool_check.py` | `tmg check_pool`: reads a finished pool (the pilot before a full pool) the way `tmg dataset` would and reports chunk and record errors, record versions and, for a sample of successes, every camera's frames. The frames are read through `dataset.py`'s `stored_camera_frames` with the generator's `demo_layout()`, so the check finds them in the demonstration file or in `records/images_%06d.npz` without naming a generator. |
| `union.py` | `generation.union`: a dataset that is the union of existing dataset files (the existing official dataset and the successes of a top-up pool) as the candidate set of a curation, and its curated subsets. Checks that the parts fit (same settings, no repeated attempt), restores the low-dimensional state columns the curators read from the stored simulator states, and records where every demonstration came from. |
| `rerender.py` | `tmg rerender`: renders the camera images of an image dataset again from its stored simulator states at another image size (224x224 for π0.5) in the evaluation environment; verifies first that rendering at the stored size reproduces the stored frames; worker processes, resumable chunk files, then a merge that changes nothing but the images, the camera size in `env_args` and a provenance record. |
| `scene_model.py` | the scene XML of a demonstration that stores no `model_file`, rebuilt from its stored states by the task's `scene_model` block (bodies placed at another body's position in a chosen step; Square: peg1 under the final nut); used by `tmg rerender`. |
| `h5read.py` | `read_datasets`: fills preallocated arrays from many hdf5 datasets, decompressing gzip chunks on a thread pool (HDF5 itself decompresses on one core). |
| `loader.py` | `TrajectoryStore` (the whole file in RAM, one uint8 array per camera with the demos back to back) and `FrameDataset` (one item per step with LeRobot delta indices for temporal stacking), `collate`, `to_device`, `compute_stats` (image statistics from uint8 value counts, `channel_stats`). |
| `images.py` | Camera frames: resizing, `to_uint8_frame`, and `camera_obs_key` (where a camera's frames sit in a pool or a dataset). |

## `tmg/policy/`: training and serving (train image)

| Module | Content |
|---|---|
| `lerobot_policies.py` | `POLICY_SPECS`: one `PolicySpec` per policy (stored config type, LeRobot config and policy classes, batch IO). Builds a LeRobot policy from our `policy` config and the dataset's features; `by_observation` blocks; `load_policy` from a checkpoint. |
| `bc_rnn.py`, `nets.py` | BC-RNN in LeRobot's `PreTrainedPolicy` format (robomimic `BC_RNN_GMM` port: image encoders, LSTM, Gaussian mixture head; low-dim form without encoders). |
| `normalize.py`, `io.py` | Per-key normalization outside the policies (`Normalizer`) and the `PolicyIO` that prepares batches and post-processes actions: our normalizer for BC-RNN and Diffusion Policy, LeRobot's processor pipelines for π0 and π0.5. |
| `ema.py` | Exponential moving average of the weights (Diffusion Policy evaluates the EMA copy). |
| `schedules.py` | Learning-rate schedules of our own, picked by a policy config's `schedule` (π0.5: `warmup_then_cosine`, openpi's schedule; `preset` is the LeRobot config's). |
| `trainer.py` | `tmg train`: the one loop for every policy (budget per policy and observation, gradient clip, checkpoints with resume, validation command hook) and `tmg select_checkpoint` (`select_checkpoint_cmd`). |
| `server.py` | `tmg serve`: websocket server around one checkpoint (`info`, `reset`, `act`). |

## `tmg/evaluation/`: measuring success (simulator image)

| Module | Content |
|---|---|
| `resets.py` | `tmg resets`: draws and stores the fixed validation and test scenes of a (task, scene) with their model xml. |
| `rollout.py` | `tmg eval` for robosuite: restores each stored scene, asks the policy server for an action every step, records success per episode; appends the validation row the checkpoint selection reads. |
| `isaaclab_rollout.py` | `tmg eval` for the Isaac Lab tasks, with the same session code and output files as `rollout.py`. An observation of another image size than the task stores (`image_highres`) sizes the cameras through `simulators/isaaclab.apply_camera_size`. |
| `isaaclab_replay.py` | Isaac Lab side of `tmg rerender`: a stored scene state (the recorder's nested `initial_state` / `states` groups) is written into the evaluation environment with its `reset_to`, no action and no physics step, and the cameras are read back; `generator.replay` (`isaaclab_common.yaml`) names the state layout. The verification of `rerender.py` decides whether a dataset is reproduced (docs/HIGHRES_RERENDER.md section 5). |
| `session.py` | What both rollouts share: checking that the policy server matches the evaluation (cameras, state size), the per-scene loop, episode seeds, the Wilson interval and the summary. |
| `stages.py` | The stage record of a robosuite evaluation episode: the first step at which each stage signal turned on (`term_first` in `episodes.jsonl`, reach rates in the summary). Signals are the MimicGen interface's termination signals, or the checks of the task's stages file (CP-Gen: object lifted). |
| `envs.py` | Environment construction details shared by resets and rollouts (robosuite evaluation keyword arguments, Isaac Lab task id). |
| `client.py` | Synchronous websocket client of the policy server. |

Rules kept across the package: official generator code is grafted at run time and never copied; everything an
experiment writes goes to exactly one output folder with a `resolved_config.yaml` and a provenance file; the
method hooks (`tmg/generation/method/`) never import a simulator, so they are unit-tested without one.
