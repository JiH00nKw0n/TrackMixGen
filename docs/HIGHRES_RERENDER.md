# 224x224 datasets for π0.5: re-rendering, training, evaluation

π0.5's vision encoder takes 224x224 images. The MimicGen image datasets store 84x84 frames, which the policy upsamples
(section 3). `OBSERVATION=image_highres` trains and evaluates on frames rendered at 224x224 instead. The frames are not
generated again: `tmg rerender` restores the simulator state stored for every step and renders the cameras at the new
size, so demonstrations, states, robot state and actions are those of the 84x84 dataset. (DiscoDemo renders at 480x640
and resizes with padding to 224x224; here the cameras render 224x224 directly.)

## 1. Names

| | 84x84 | 224x224 |
|---|---|---|
| observation | `image` | `image_highres` (`kind: image`, `image_size: [224, 224]`, same cameras and robot state) |
| MimicGen baseline | `GENERATION=hub_baseline` (`Mayfull/Mimicgen-baseline`) | `GENERATION=hub_baseline_highres` (`Mayfull/Mimicgen-baseline-highresolution`) |
| SkillMix | `GENERATION=hub` (`Mayfull/Mimicgen-skillmix`) | `GENERATION=hub_highres` (`Mayfull/Mimicgen-skillmix-highresolution`) |

Scene, selection, method, seeds, test scenes and horizon are unchanged. Datasets and runs of the 224x224 data live under
`.../<generation>_highres/image_highres/...`, apart from every 84x84 path. `observation.kind` (`image` | `low_dim`) picks
the policy's `by_observation` block and the `training.by_policy` budget, so `image_highres` uses the image values; the
observation's name only files the dataset and the run.

## 2. Commands

`C` names the dataset to write and to train on. Baseline shown; for SkillMix use
`SELECTION=ours METHOD=skillmix GENERATION=hub_highres` (source `GENERATION=hub`).

```bash
C="TASK=stack_three SCENE=ours SELECTION=official METHOD=none GENERATION=hub_baseline_highres OBSERVATION=image_highres"

# (a) re-render. The 84x84 source must be in its dataset path first:
make dataset TASK=stack_three SCENE=ours SELECTION=official METHOD=none GENERATION=hub_baseline OBSERVATION=image
CUDA_VISIBLE_DEVICES=<gpu> make rerender $C CLUSTER=<cluster> OVERRIDES="workers=16"

# upload (operator): the file goes up under the task's name, like the 84x84 repositories
huggingface-cli upload Mayfull/Mimicgen-baseline-highresolution \
  <data_root>/datasets/mimicgen/stack_three/ours/official/none/hub_baseline_highres/image_highres/n1000_seed0.hdf5 \
  stack_three.hdf5 --repo-type dataset

# on a machine without the file, the same C fetches the published copy
make dataset $C

# (b) train π0.5 for 30,000 updates (the cosine schedule must span the budget, see configs/experiment/policy/pi05.yaml)
make train $C CLUSTER=<cluster> POLICY=pi05 SEED=202601 OVERRIDES="updates=30000 policy.params.scheduler_decay_steps=30000"

# (c) evaluate with 224x224 cameras (the fixed scenes of `make resets TASK=stack_three SCENE=ours` are states: the same file as for 84x84)
RUN=<data_root>/runs/mimicgen/stack_three/ours/official/none/hub_baseline_highres/image_highres/pi05/seed202601
make evaluate CLUSTER=<cluster> RUN=$RUN CKPT=$RUN/checkpoints/0030000 TASK=stack_three SCENE=ours \
  OBSERVATION=image_highres SPLIT=test EXTRA="max_scenes=100"
```

What `make rerender` does (`tmg/data/rerender.py`, `configs/command/rerender.yaml`):

1. Reads the source named by the generation config (`rerender_of`) and hashes it.
2. Verifies, before writing anything: for 4 evenly spaced steps of every demonstration (`verify.demos`, `verify.frames`)
   the stored state is rendered at the source size (84x84) in the evaluation environment and compared with the stored
   frame. It prints the mean absolute pixel difference per camera and stops when a camera's mean over the checked
   demonstrations exceeds 3 (`verify.max_mean_abs_diff`; measured 2026-11-28 with EGL: about 0.5 agentview, 1.9 wrist)
   or a single demonstration exceeds 8 (`verify.max_demo_mean_abs_diff`). A demonstration restored without its fixtures
   or drawn with another camera differs by tens; the per-demonstration limit is there because one such demonstration
   among a thousand does not move the mean.
3. Renders every step at 224x224 in `workers` processes, 20 demonstrations per chunk file under
   `<output stem>.rerender/chunks/`. A rerun continues with the missing chunks.
4. Merges: the output equals the source in every group, dataset and attribute except the camera images, the camera size
   in `data.attrs["env_args"]`, and the new `data.attrs["rerender"]` (source file name, md5, bytes, image size, Hub
   repository; new size; renderer; cameras; verification numbers; code revision).

A demonstration with `model_file` loads that scene XML before its states. One without it loads the environment's own XML
rebuilt from its stored states when the task config has a `scene_model` block (`tmg/data/scene_model.py`), and otherwise
restores its states in a freshly reset environment (enough for tasks whose reset places nothing through the XML; the
verification decides). Square needs the rebuild: its reset places peg1 through the XML only and the Hub Square files store
no `model_file`, so peg1 is put under the nut's final position (`place_bodies: peg1 at SquareNut_main, last step, x and y`;
at success the nut rests on peg1). Measured 2026-11-29: on 645 A100 pool demos that store their XML the estimate is off by
4.1 mm mean (8.5 mm p99); without the rebuild the Hub Square files fail the verification (mean about 4, worst about 14).
Rendering needs the simulator image with EGL (`TMG_RENDER=egl`, set by the Makefile); the command refuses otherwise.

Sizes. A 224x224 frame is 7.1 times an 84x84 one: 150,528 bytes per camera and step uncompressed. `tmg train` holds the
whole dataset in RAM as uint8 (`TrajectoryStore`), i.e. about 0.3 GB per 1,000 steps with two cameras; check the
dataset's step count (`data.attrs["total"]`) against the machine's memory before training. During the merge the disk
holds the chunk files and the output at once.

## 3. How π0.5 resizes images (LeRobot 0.6.1)

Read from the source of `lerobot==0.6.1`:

- Our pipeline hands `PI05Policy` the dataset's frames as float32 in [0, 1] at their stored size; `tmg` does not resize
  images for any policy.
- `PI05Policy._preprocess_images` (`policies/pi05/modeling_pi05.py`) compares each image's height and width with
  `config.image_resolution` (224x224, `PI05Config` default) and calls `resize_with_pad_torch`
  (`policies/common/vla_utils.py`, openpi's function) only when they differ: bilinear interpolation
  (`align_corners=False`) to the largest size that fits with the aspect ratio kept, then centred black padding. Then
  it maps [0, 1] to [-1, 1] for SigLIP. The empty third camera slot is filled with -1 at the same size.
- 84x84 (`observation=image`): upsampled 2.67 times to 224x224 (square, so no padding). The encoder sees 84x84 worth of
  detail.
- 224x224 (`observation=image_highres`): the size check is false and the frames pass as rendered. If the check were to
  fire anyway, a 224 to 224 bilinear resize with `align_corners=False` samples exactly at the pixel centres and returns
  the input, so no loss either way.
- Other sizes are resized with padding to 224x224 by the same function; nothing in `tmg` needs to change.

`tmg train` prints which case applies (`tmg.policy.lerobot_policies.image_resize`), e.g.
`[tmg] pi05 images: 224x224 frames are the policy's input size and are not resized`. Evaluation sends the 224x224 frames
of its cameras through the same policy code.

## 4. Dataset card text

For `Mayfull/Mimicgen-baseline-highresolution` (for the SkillMix repository replace the repository names and the first
sentence's "MimicGen baseline" with "SkillMix"):

```markdown
# MimicGen baseline datasets, 224x224 images

The MimicGen baseline datasets of [Mayfull/Mimicgen-baseline](https://huggingface.co/datasets/Mayfull/Mimicgen-baseline)
with the camera images rendered again at 224x224 instead of 84x84. One `<task>.hdf5` per task, same file names.

- **Same demonstrations.** Nothing was generated again. Every file equals its source file in all groups, datasets and
  attributes (simulator `states`, per-demo `model_file`, robot state, `actions`, `actions_executed`,
  `actions_pre_noise`, `subtask_of_step`, `src_demo_inds`, `mask`) except the camera images.
- **Images.** `obs/agentview_image` and `obs/robot0_eye_in_hand_image`, (T, 224, 224, 3) uint8. Each frame was rendered
  by restoring the step's stored simulator state (with the demo's scene XML) in the same robosuite / MimicGen
  environment, with the same cameras and image orientation, at 224x224 directly (no resizing). Renderer: EGL (NVIDIA).
- **Check before rendering.** The stored states were first rendered at 84x84 and compared with the stored 84x84 frames
  (4 steps of every demonstration); the mean absolute pixel differences are in the provenance record below.
- **Provenance.** `data.attrs["rerender"]` (json): source file name, md5, size in bytes and Hub repository, the image
  sizes, the renderer, the cameras, the verification numbers and the code revision. `data.attrs["env_args"]` has the
  camera size 224x224.
- **Use.** For policies with a 224x224 vision encoder (π0.5). Evaluate with cameras rendered at 224x224 with EGL.
  With TrackMixGen: `GENERATION=hub_baseline_highres OBSERVATION=image_highres`.
```

## 5. Isaac Lab generators (SoftMimicGen, DexMimicGen)

`make rerender GENERATOR=softmimicgen|dexmimicgen ... GENERATION=pool_isaac_highres OBSERVATION=image_highres ISAAC_GPU=<gpu>`
runs the same command on the Isaac Lab datasets (`tmg/evaluation/isaaclab_replay.py`, `generator.replay` in
`configs/experiment/generator/isaaclab_common.yaml`). Differences from the robosuite path:

- **States.** The recorder's nested scene state, copied into the dataset by `tmg dataset`: `initial_state/...` (the state
  at reset) and `states/...` (after every action): `articulation/<asset>/{root_pose, root_velocity, joint_position,
  joint_velocity}`, `rigid_object/<asset>/{root_pose, root_velocity}`, `deformable_object/<asset>/{nodal_position,
  nodal_velocity, nodal_kinematic_target}` (Towel: `deformable/<asset>/{nodal_position, nodal_velocity}`). The observation
  of a step is recorded before its action, so frame `t` is drawn from the state step `t` started from: `initial_state` for
  frame 0, `states[t - 1]` after (`replay.states.frame_state: before_step`). A dataset file without these groups is
  refused (the files published before the groups were copied hold only observations and actions); nothing is replayed
  from actions.
- **Restore.** The state is written with the environment's `reset_to(state, env_ids, is_relative=True)` (Isaac Lab's own
  replay call). No action is applied and no physics step is taken.
- **Cameras** (`tmg.generation.simulators.isaaclab.apply_camera_size`, also used by `tmg eval` with
  `OBSERVATION=image_highres`). A camera whose sensor renders exactly the stored size (`task.image_size`) was stored as
  rendered and renders the new size directly (Rope's two cameras, Towel's wrist camera, Pick Place's two cameras:
  128x128). A camera whose sensor renders another size was stored resized and keeps its sensor; its frames are resized
  to the new size with the same function (Towel's agentview camera 300x300, Arena's head camera 512x512). The output's
  `data.attrs["rerender"]["render"]` says which case each camera is.
- **Check runs.** `OVERRIDES="chunk=5 max_chunks=1 verify.demos=5 verify.frames=null workers=1"` verifies 5 demonstrations
  on every frame, renders the first 5 and stops before the merge (no dataset is written; the per-demonstration numbers
  and seconds are in `<output stem>.rerender/verification.json`).

Measured on the Isaac server, 2026-11-30 (128x128, stored states drawn at the stored size against the stored frames):

| task | result | numbers |
|---|---|---|
| Rope (SkillMix dataset, demo 0, all 183 frames) | **not reproduced** | agentview mean abs diff 4.18 (35.6 % identical values), wrist 7.28 (18.1 %), worst frame 16.4; the same with two more renders (4.13 / 8.01). The written state reads back exactly (max error 0), robot and table are drawn right, but the rope is drawn in another shape from frame 0 on: the drawn mesh of a deformable object does not follow the written nodal state without a physics step. 2.3 s per frame. |
| Microwave (SkillMix dataset, demo 0, 16 frames) | **not reproduced** | head camera 40.2 (12 % identical). On the DexMimicGen stack (Isaac Lab 3.0) the RTX renderer draws the USD scene, which takes the simulator's state only at a physics step: after `reset_to` the written state reads back exactly (max error 0) but the camera returns the previous picture. `num_rerenders_on_reset` 1 and 3, `sim.render()` (0.06 ms, no visualizer) and resetting the render context's per-step scene-state marker all leave 40.2. 0.04 to 0.15 s per frame; the environment takes about 640 s to start. |

So the verification refuses these datasets and `tmg rerender` writes nothing for them.

Measured for reference only, never used to write data (2026-11-30, Microwave, 128x128):

| what was done after writing the state | mean abs diff | note |
|---|---|---|
| one physics substep of the environment (5 ms) | 5.4 to 5.9 | a robot joint moves up to 0.22 rad in that step: not the stored state |
| one PhysX call of 1 microsecond (no action, not an environment step) | 2.39 over all 97 frames of demo 0; 2.7 to 3.3 on every 2nd frame of demos 1 to 4 | frames 4 and later: 1.3 to 3.0 each, the level of the renderer's own noise (the same state drawn twice differs by 1.8; consecutive stored frames by 4.65). Joint positions move by at most 0.003 rad, the microwave door by 4e-6 rad. 0.2 s per frame. |
| frame 0 of every demo, same call | 45 to 66 | the STORED first frame does not show the demo's initial state (other microwave pose, door and hands): generation and evaluation read the camera at reset without a render (`num_rerenders_on_reset: 0`), so the first observation of an episode is the picture from before the reset (inferred from the pictures and the config; the same happens at evaluation). A state replay cannot reproduce that frame. |

Decision 2026-11-30 (user): the DexMimicGen datasets are rendered again with the 1 microsecond call
(`generator.replay.sync_physics_seconds: 1.0e-6` and one settle render, `dexmimicgen.yaml`); the 128x128 verification stays
the gate.

**Stored first frame of the Arena tasks** (Microwave, Bottle Door), checked 2026-11-30 on the files themselves. Frame 0 of a
stored demonstration is the last picture of the previous attempt of the same chunk process, because the environment reads
its camera at reset without rendering (`num_rerenders_on_reset: 0`). Microwave SkillMix dataset, 1,000 demos: frame 0
against frame 1 differs by 51.8 (median) where frame 1 against frame 2 differs by 7.2, in 998 demos; frame 0 against the
last stored frame of the previous attempt of the same chunk: 3.7 (670 pairs), against a random demo's last frame: 36.7;
the nearest last frame among all 1,000 demos is that previous attempt for 38 of 40 demos checked, a demo of another chunk
for 1 (so pictures are not mixed between the chunk processes). The published baseline files show the same (Microwave 50.9 /
7.1 / 2.1; Bottle Door 19.1 / 3.5 / 2.0). Rope, Towel (the SoftMimicGen environments render at reset) and Pick Place are
continuous from frame 0 (0.33, 0.17 and 1.16 against 0.36, 0.24 and 1.63 for the next pair). Only images are affected: the
recorded scene of subtask 0 (`cur_obj_pose`) equals the attempt's own `initial_state` to 1e-6 m in the unmix, randmix and
full pools of all three DexMimicGen tasks. `task.replay.stale_frames` (microwave.yaml, bottle_door.yaml) names frame 0:
`tmg rerender` leaves it out of the verification, draws it from the initial state like every other frame, and writes the
block into the output's record (`rerender.notes.stale_source_frames`), so the 224x224 frame 0 shows the demonstration's
real initial scene and differs from the 128x128 file's. The evaluation environment is built the same way, so a policy's
first observation of an episode is presumably also the previous episode's last picture (read from the code, not measured).

Rope and Towel (deformable objects) get their 224x224 datasets from a new generation that
records both image sizes instead (decision 2026-11-30). The dataset files published before `tmg dataset` copied the state
groups (the five `Mayfull/<task>` baselines) hold no states at all and are refused at once.

## First frame corrected and two image sizes from one generation (2026-11-30)

User decision 2026-11-30: the stale first frame is corrected at the source and every Soft/Dex image dataset (the official
baselines and SkillMix, five tasks) is generated anew, recording both image sizes in the same run; no stored state is
drawn again for them.

- **First observation after a reset** (`generator.reset_render`, `tmg/generation/simulators/isaaclab_render.py`). The
  generation (chunk entrypoint, runtimes) and the evaluation (`isaaclab_rollout.build_env`, `run_episode`) read one
  setting: `num_rerenders` is written into the environment's own reset (`num_rerenders_on_reset`; Isaac Lab 2.x:
  `rerender_on_reset`), and `sync_physics_seconds` / `settle_renders` make a PhysX call and render-and-read passes after
  the reset. DexMimicGen sets `num_rerenders: 1` (Arena's environments had 0; our Pick Place camera environment already
  asked for one render, so it is not changed); SoftMimicGen sets nothing (its environments render at their reset). The
  setting is part of the identity of a chunk that stores cameras, so an image pool made before is never continued by this
  code; a chunk without cameras (the unmix and randmix pools of the SkillMix fit) keeps its identity.
- **Two image sizes** (`GENERATION=pool_isaac_twosize`, `generation.protocol.extra_image_sizes: [[224, 224]]`). A camera
  that renders the task's size directly gets a twin sensor of the second size at the same pose and lens and a twin
  observation term outside the policy group (`simulators.isaaclab.add_sized_cameras`); a camera stored resized (Arena's
  512x512 head camera) has the same render resized to both sizes. The runtime writes the second size per successful
  attempt to `records/images_224x224_%06d.npz` (`generators/isaaclab/frames.py`), next to the stored size where it always
  was (the recorder's file for SoftMimicGen, `records/images_%06d.npz` for DexMimicGen). `make dataset` with
  `OBSERVATION=image` and with `OBSERVATION=image_highres` writes the two datasets of the same demonstrations
  (`.../pool_isaac_twosize/image/` and `.../pool_isaac_twosize/image_highres/`), each with the state groups.
- Policies trained or evaluated on Dex data from before this change saw the previous episode's last picture as their first
  observation; results on the new data are comparable only with policies trained on the new data.

Smoke on the Isaac server, 2026-11-30 (code 245abc8; official settings, chunk seed 30001, the fix on against off; mean
absolute difference of frame 0 against frame 1, in brackets frame 1 against frame 2, attempts after the first success):

| task | on | off | states on against off | 224x224 |
|---|---|---|---|---|
| Microwave (8 attempts, 6 successes) | 8.9 (5.3) | 54.2 (6.1) | identical: attempt records, `initial_state`, `states` differ by 0.0 | recorded; resized to 128 against the 128 frames 0.6 |
| Bottle Door (8, 6) | 2.4 (2.9) | 19.4 (4.6) | differ from attempt 0 on (0.04), like two runs of the identical off settings (0.33): the simulation is not reproducible between runs | recorded; 0.4 |
| Pick Place (6, 2) | 0.90 (1.30) | 0.89 (1.29) | identical (0.0) with the twin sensors | twin sensors; 2.3 to 4.6 |
| Rope (4, 3) | 1.02 (1.42) | 1.06 (1.44) | robot identical at reset, deformable nodes differ (0.05 to 2 mm), actions by 0.02 to 0.04 | twin sensors; 2.1 to 3.7 |
| Towel (4, 2) | 3.44 (3.67) | 3.44 (3.67) | as Rope (actions by 0.02 to 0.09) | wrist twin sensor, agentview (300x300) resized; 1.8 to 4.2 |

`num_rerenders: 1` alone corrects frame 0. `sync_physics_seconds: 1.0e-6` at a generation reset made no attempt in 27
minutes (the PhysX call from inside AutoData's reset loop does not return) and is not used for resets; it stays the
setting of `tmg rerender` (`generator.replay`).

**Demonstrations whose first frame still jumps** (2026-12-01). In the regenerated pools the remaining ones are attempt 0 of
each chunk process (Microwave official: 2 of 1,000, SkillMix: 4 of 1,000; frame 0 against frame 1 at 35 to 46 where the
other demonstrations have 9): the first observation of a freshly started simulator. User decision 2026-12-01: they are
replaced by newly generated normal demonstrations, so every dataset keeps 1,000.

- Rule (`tmg/data/dataset.py` `FirstFrameJump`, one rule for every dataset): per camera on the pool's stored frames,
  d01 = mean absolute uint8 difference of frame 0 against frame 1, d12 = of frame 1 against frame 2; a demonstration is
  left out when d01 > 15 and d01 > 3 x d12 for any camera.
- Replacements: `GENERATION=pool_isaac_twosize_topup` (12 successes, chunk seeds 31001..., otherwise the full pool's
  settings and rule file). The DexMimicGen top-ups are generated with `generator.reset_render.first_reset_renders`, which
  adds renders inside the environment's own reset until the first attempt is reset; a top-up success that jumps is passed
  over all the same. (A first version rendered from the runtime's callback after the first reset; at a SoftMimicGen
  reset that raised "Cannot enter into task ... while another task ... is being executed", 2026-12-01, so a generation
  renders only inside the environment's reset.)
- Dataset: `make dataset ... OVERRIDES="size=1000 exclude_first_frame_jump.threshold=15
  exclude_first_frame_jump.ratio=3 refill_from=[pool_isaac_twosize_topup]"`; a replacement takes the index of the demonstration it replaces, the decision
  is taken on the stored frames so `image` and `image_highres` hold the same demonstrations, and
  `<stem>.REPLACEMENTS.json` lists what was replaced by what with both measurements.

**Isaac Sim crashes of the Pick Place image pool** (2026-11-30/12-01; investigation ended without a confirmed cause, user
decision 2026-12-01). Three of the four chunk processes of the first Pick Place SkillMix pool (4 processes on one GPU,
cameras at 128 and 224) died with exit 139 after 4.0, 5.4 and 5.9 hours (attempts 203, 289, 327). What was measured:

- The same stack and offsets all three times: `libomni.syntheticdata.plugin.so` (+0x3171d, from +0x32d90), called from
  the action graph (`omni.graph.action_core`, `omni.graph.exec`) during the Kit application update, that is the camera
  annotators' post-render graph; no warning or error before it, no out-of-memory record, free memory 118 GB.
- No leak: resident memory (15.7 to 17.1 GB), GPU memory (7.2 to 7.5 GB per process), threads (471) and file descriptors
  (about 332) of Pick Place processes are the same after half an hour and after hours.
- Not at a fixed point of an attempt: 9 s and 50 s after the previous attempt's record (an attempt takes about 63 s).
- Where it did not happen: the regeneration of two chunks (2 processes, 4 h each), the Microwave and Bottle Door pools
  (one camera at 512, 71 process-hours), Rope and Towel (four cameras with the twins, the Isaac Lab 2.x stack, 65
  process-hours), the Pick Place pools without cameras (80 chunks) and 164 Pick Place evaluation logs.
- Open hypotheses, none tested: the four Camera sensors of the two-size recording on Isaac Lab 3.0 (the twins); four
  Isaac Sim processes on one GPU under a loaded machine; the three renders per reset of the Pick Place environment.

What the code does about it: a guaranteed chunk counts as finished only with its successes (a process that died after
that many attempts was recorded as done before), a crashed chunk runs again (`generation.chunk_retries`), and Pick Place
official is generated in small chunks (40 x 25 successes, `generation.chunk=25`, `generation.chunk_retries=3`) so that a
crash costs little.
