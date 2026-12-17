# ResiP Implementation Guide (current repo)

A guide to this repository as it stands on 2026-12-16. It starts from the authors' code for *From Imitation to Refinement – Residual RL for Precise Assembly* (Ankile et al.) and adds:
- our own sim demos and policies;
- a Franka Research 3 (FR3) real-robot stack on Polymetis;
- Isaac Lab re-rendering with an FR3 and calibrated cameras;
- a mid-task `one_leg_insert_screw` task;
- tools for inspecting data and rollouts.

[0_IMPLEMENTATION_GUIDE.md](0_IMPLEMENTATION_GUIDE.md) is the plan for reproducing the paper, written against the original code. This guide covers what the repo contains now: what each module does, the commands that were actually run, where their outputs are, and which doc has the details.

---

## 1. Where things stand

All five stages of the paper's pipeline (Fig. 3) have been run end to end on `one_leg` at med randomness. Every policy here was trained from our own data. The released checkpoints were used only for comparison.

| Stage | Paper | Here | Result |
|---|---|---|---|
| 1. D_sim → π_base | 50 teleop demos, diffusion BC | 51 sim teleop demos (`own51`) → BC `ol-med-own-51-bs1024` | ≈11% success (med, 1000 steps). The paper reports 26% at med. |
| 2. π_res | Residual PPO, sparse reward | `ol-med-own-51-resip-2048*`: runs R1–R8 and variants | R2/R3 reached 84% by **reward hacking** (forcing the leg in instead of screwing it). The twist-checked run R6 (`-tw075`) got 65.8% with no hacking. See [2b](2b_RESIDUAL_PPO_PROBLEM_ANALYSIS.md). |
| 3. D_synth → D'_synth | ≈400 rollouts, re-rendered in Isaac Sim | 488 successes of R7 checkpoint 375 (`-tw075-sm1`), re-rendered with an **FR3** and the real camera poses | 20 zarrs, 488 episodes, 77 GiB (`one_leg_render_fr3`) |
| 4. D_real | 10–40 Panda demos | 45 FR3 demos from `teleop_sm_fr3.py`; 34 have an insertion mark | 2 zarrs, 45 episodes, 17 GiB |
| 5. π_real | Co-trained RGB diffusion policy | `cotrain-real45-synth488-bf16` (BF16, 5000 epochs × 100 steps) | Sim with `--camera fr3`: at most 16% (epoch 4999). Real FR3 on 2026-12-10: **6/21 complete**. Failures were mostly the grasp (5) and the leg not staying in the hole (6). See [5c](5c_PI_REAL_ROLLOUTS_2026-12-10.md). |

**Second chain: `one_leg_insert_screw`.** This task covers only insert + screw: each episode starts with the leg already in the hand, above the hole. The same pipeline has been run for it:

1. 41 segmented sim demos → BC `ol-med-own41-insert-screw`.
2. Residual PPO → `olis-med-own41-resip-2048`, 84.3% success (sim).
3. 447 synthetic rollouts → rendered with the FR3 → 18 zarrs (`one_leg_insert_screw_render_fr3`).
4. The marked insert + screw segments of D_real.
5. Co-training → `cotrain-olis-real45-synth447-bf16` (2026-12-09).
6. Deployment with `minimal_fr3.py --start insert_screw`.

Its real-robot results don't have a summary doc yet.

**Open problems** (details in the linked docs):
- reward hacking and jerky motion in residual PPO ([2b](2b_RESIDUAL_PPO_PROBLEM_ANALYSIS.md));
- π_real releasing the leg too high and misaligned, never recovering after an empty grasp, and a visible gap between real and rendered appearance ([5b](5b_PI_REAL_SIM_EVAL_ANALYSIS_ZH.md), [5c](5c_PI_REAL_ROLLOUTS_2026-12-10.md));
- ideas for closing the real-world precision gap, none implemented yet ([RGB_RESIDUAL_IDEAS.md](RGB_RESIDUAL_IDEAS.md)).

---

## 2. How the codebase fits together

```
                  furniture-bench/ (submodule, unchanged: IsaacGym sim, tasks, rewards)
                               │  src/gym/__init__.py  get_env() / get_rl_env(task, camera=...)
                               │  + src/gym/insert_screw_env.py (task one_leg_insert_screw: mid-task reset)
                               │  + src/gym/fr3_camera.py       (sim cameras placed like the FR3 re-render)
                               ▼
 ① sim teleop / scripted ─► raw .pkl ─► process_pickles ─► .zarr ─► train/bc.py ─► π_base   (outputs/<date>/<time>/models/<run>/)
    data_collection/                 data_processing/  (segment_demos.py cuts phases)
                                                                              │
 ② train/residual_ppo.py  (frozen π_base + residual MLP, PPO, optional safety checks) ──► π_res   (models/<run>/)
                                                                              │
 ③ eval/evaluate_model.py --save-rollouts ─► D_synth .pkl (state only) ◄──────┘
        └─► scripts/rerender_batch.sh ─► sim2real/isaac_lab_rerender.py (isaaclab env, FR3, DR) ─► D'_synth .pkl ─► process_pickles ─► part_k.zarr
 ④ real/teleop_sm_fr3.py (FR3 + Polymetis + 2× RealSense, polymetis-local env) ─► D_real .pkl ─► process_pickles -d real ─► part_k.zarr
 ⑤ train/bc.py +experiment=image/real_ol_cotrain (D'_synth + D_real) ─► π_real
        ├─► eval/evaluate_model.py --observation-space image --camera fr3   (sim check, comparative only)
        └─► real/policy_server.py (resip env, GPU) ◄─zmq─► real/minimal_fr3.py (polymetis-local env, robot)
```

### Three conda environments

No single environment can hold all the stacks:

| Env | Python / torch | Used for |
|---|---|---|
| `resip` | 3.8, torch 2, CUDA, IsaacGym | Everything in `src/` except rendering and robot I/O: collection in sim, processing, training, evaluation, `policy_server.py`, all `scripts/*.py` |
| `isaaclab` | 3.10, Isaac Sim 4.x + Isaac Lab 1.x | `src/sim2real/isaac_lab_rerender.py` and `scripts/rerender_batch.sh`. Setup: [3 §5](3_EXPERT_ROLLOUT_SYNTH_GUIDE.md) |
| `polymetis-local` | torch 1.13, CPU; Polymetis built against libfranka 0.18, plus `rdt` | Polymetis servers, `teleop_sm_fr3.py`, `minimal_fr3.py`, `tune_camera_exposure.py`, `meshcat-server`. Setup: [4_FR3_ORIGINAL_CODE_TELEOP_TEST.md](4_FR3_ORIGINAL_CODE_TELEOP_TEST.md) |

### Conventions that connect the stages

1. **One pickle format.** Every collector, rollout and renderer writes the `Trajectory` format of `src/common/types.py`:
   - `observations[{robot_state, color_image1 (wrist), color_image2 (front), parts_poses}]`
   - `actions` (8-D deltas), `rewards`, `success`
   - real demos also store `skills` (the insertion mark)

   Fields and shapes: [DATA_AND_POLICY_IO.md](DATA_AND_POLICY_IO.md).
2. **Paths are the metadata.**
   - Raw: `$DATA_DIR_RAW/raw/<controller>/<domain>/<task>/<source>/<randomness>/[<suffix>/]<outcome>/*.pkl`
   - Processed: `$DATA_DIR_PROCESSED/processed/…/<outcome>.zarr`, or `…/<outcome>/<name>.zarr` when written with `--output-suffix`

   Here both variables point at `$PWD/data`. Path grammar: [DATA_GUIDE.md §2](DATA_GUIDE.md).
3. **Large datasets are split into `part_k.zarr`.** Training then lists them explicitly with `data.data_paths_override=[…]`, because the automatic lookup only finds `success.zarr`.
4. **Checkpoints carry their own config and normalizer.** BC and π_real checkpoints go to `outputs/<date>/<time>/models/<run>/`; residual PPO checkpoints go to `models/<run>/`. Only `actor_chkpt_best_success_rate.pt` is uploaded to WandB; everything else stays local. `policy_server.py` and `evaluate_model --wt-path` load local files.
5. **Each data, model and output folder has a `README.txt`** recording its source, the exact command, results and users. The indexes are `data/README.txt`, `models/README.txt` and `outputs/README.txt` (all gitignored).

### Data conventions

| Item | Format |
|---|---|
| Action (training) | 10-D **absolute** gripper-tip pose in the robot base frame: pos(3) + rot6d(6) + gripper(1, +1 close / −1 open) |
| Action (raw pkl) | 8-D **delta** (pos + quat xyzw + gripper). `process_pickles` rebuilds absolute targets and clips each step to ±2.5 cm per axis and 0.35 rad of rotation. The clip is **per step** since 2026-11-30; before that, it scaled a whole episode by one factor. |
| robot_state | 14-D in the env and in pickles (pos, quat, lin vel, ang vel, gripper width); 16-D with rot6d inside the actor |
| parts_poses | 42-D (6 objects × pos + quat), AprilTag frame. **Empty in real and re-rendered zarrs.** |
| Images | 240×320 in zarrs (wrist resized; front resized and center-cropped to 4:3), 224×224 at the policy input |
| Rate | 10 Hz everywhere: sim steps, teleop recording, real rollouts |

---

## 3. Module map

Entries marked **[new]** or **[changed]** differ from the authors' code; the rest is as released.

### Simulation
| Path | Role |
|---|---|
| `furniture-bench/` | Submodule, unchanged. `FurnitureSimEnv` (used for teleop) and `FurnitureRLSimEnv` (vectorized, used for everything else) |
| `src/gym/__init__.py` **[changed]** | `get_env()` / `get_rl_env()`. Accepts `task="one_leg_insert_screw"` and `camera="furniturebench"\|"fr3"` |
| `src/gym/insert_screw_env.py` **[new]** | `FurnitureRLSimEnvInsertScrew`: a `one_leg` env whose reset places the leg in the hand above the hole. Arm pose from IK; start ranges fitted to the 41 demos' first frames (`DEMO_RANGES`) and scaled by randomness level |
| `src/gym/fr3_camera.py` **[new]** | Moves the IsaacGym front and wrist cameras to the poses of the Isaac Lab FR3 re-render, so sim rollouts of π_real see the geometry it was trained on |
| `src/gym/env_rl_wrapper.py` **[changed]** | Reward normalization; torque, twist and base-motion diagnostics; optional safety checks for residual PPO |
| `src/common/tasks.py` **[changed]** | Per-task episode lengths (`task_max_steps`), including `one_leg_insert_screw` (700) |

### Stage 1: demos → π_base
| Path | Role |
|---|---|
| `src/data_collection/teleop.py`, `data_collector_sm.py` **[changed]** | SpaceMouse teleop in sim, tuned speed and deadzone, wrist-camera view. [DATA_GUIDE §10](DATA_GUIDE.md) |
| `src/data_collection/scripted.py`, `data_collector.py` | FurnitureBench's scripted expert in `FurnitureSimEnv` |
| `src/data_collection/data_collector_v2.py` **[new]** | Reworked scripted `one_leg` expert in `FurnitureRLSimEnv`: blended moves, 180° screw turns, gripper waits until the arm settles, nearest hole, motion smoothing. Not used for training so far |
| `src/data_processing/process_pickles.py` **[changed]** | Pickles → zarr. `--offset/--max-files/--output-suffix` (split into parts), `--chunk-size 1` (per-frame image chunks), `--suffix` (extra folder level). Write-loop fix for small chunks and empty arrays (2026-11-30) |
| `src/data_processing/utils.py` **[changed]** | `clip_quat_xyzw_magnitude` clips per step (2026-11-30) |
| `src/data_processing/segment_demos.py` **[new]** | Cuts `setup`/`transport`/`insert`/`screw` phases out of full `one_leg` demos (zarr or pickles). The insertion start comes from poses (sim) or recorded marks / a `--marks` CSV (real) |
| `src/dataset/zarr.py`, `dataloader.py` **[changed]** | Frame index stored as `int64` (was `uint8`, which read wrong frames from disk). Persistent dataloader workers |
| `src/behavior/diffusion.py`, `base.py` **[changed]** | Diffusion policy. `Actor.action()` can smooth across chunks (below) |
| `src/behavior/chunk_smoothing.py` **[new]** | Crossfade (`blend_steps`) and ACT-style temporal ensembling between action chunks. Used by `evaluate_model` and `policy_server` |
| `src/train/bc.py` **[changed]** | BC trainer (Hydra). `training.mixed_precision=true` (BF16 autocast); resume prefers local checkpoints; only `best_success_rate` goes to WandB |

### Stage 2: residual RL
| Path | Role |
|---|---|
| `src/train/residual_ppo.py` **[changed]** | PPO on a frozen π_base. Adds `wandb.name`, `checkpoint_interval`, warm start from residual weights (`actor.residual_policy.pretrained_wts`, `pretrained_load_optim`, `pretrained_logstd`), `residual_smooth`, and torque/twist/smoothness diagnostics |
| `src/config/base_residual_rl.yaml` **[changed]** | New keys: `env.stiffness/damping`, `residual_smooth`, and `safety.*`: `torque_penalty_coef`, `terminate_torque_ratio`, `min_insert_twist_turns`, `min_held_twist_turns`, `max_insert_base_move_mm`. All off by default, which is the paper setting |
| `src/behavior/residual_diffusion.py`, `src/models/residual.py` | Residual policy (state only), as released |

### Stage 3: expert rollouts → D'_synth
| Path | Role |
|---|---|
| `src/eval/evaluate_model.py` **[changed]** | Evaluation and rollout saving. New flags: `-f one_leg_insert_screw`, `--camera fr3`, `--inference-steps`, `--action-horizon`, `--blend-steps`, `--temporal-ensemble`, `--prefetch` |
| `src/eval/rollout.py` | Rollout loop and `save_raw_rollout` |
| `src/sim2real/isaac_lab_rerender.py` **[changed]** | Replays one pickle (`-i`) in Isaac Lab and renders wrist and front cameras. Calibrated FR3 camera poses, `--robot fr3\|panda` (default `fr3`), `--save-size full\|240x320`, `--robot-mask`. Fixed frames aliasing the camera buffer on the CPU sim |
| `scripts/rerender_batch.sh` **[new]** | Parallel, resumable re-rendering of a folder (retries, per-episode logs, `touch STOP` to finish gracefully) |
| `scripts/downsample_rendered.py` **[new]** | Shrinks `--save-size full` renders to 240×320 in place |

### Stages 4–5: FR3 real robot
| Path | Role |
|---|---|
| `src/real/teleop_sm_fr3.py` **[new]** | FR3 teleop over Polymetis + `rdt`. Adds `--server_ip`, `--no_cameras`, `--no_gripper`, `--show_cameras`, the `` ` `` insertion mark (`skills`), twist deadzone and speed, `--interp_hz`, fixed camera settings. `teleop_sm.py` is left unchanged |
| `src/real/policy_server.py` **[new]** | Loads π_real from a **local** checkpoint in the `resip` env and serves one action per request over zmq. Image and state handling as in `minimal.py`. Supports `--inference-steps`, `--action-horizon`, `--blend-steps`, `--temporal-ensemble`, `--prefetch` |
| `src/real/minimal_fr3.py` **[new]** | Robot side of the rollout (`polymetis-local` env). Strict 10 Hz, dry run unless `-ex`, target-jump and rotation guards (`--max_target_jump`, `--max_target_rot`, `--max_step_rot`), stops when Polymetis stops its controller, video and log per trial, `--start insert_screw`. `minimal.py` is left unchanged |
| `src/real/camera_settings.py`, `tune_camera_exposure.py` **[new]** | Fixed exposure, gain and white balance for both RealSenses (auto exposure clips the white parts), and the tuner to pick them |
| `src/real/serials.py` **[changed]** | Our camera serials |
| `src/config/experiment/image/real_ol_cotrain.yaml` | Co-training config (transformer diffusion, two R3M ResNet18 encoders) |

### Tools
| Path | Role |
|---|---|
| `scripts/visualize_data.py` | `info` / `video` / `plot` for a zarr, a pickle or a folder of pickles. Outputs go to `viz/<run>/[<checkpoint>/]` |
| `scripts/replay_in_sim.py` | Replays a recorded episode in IsaacGym (viewer or mp4) and checks whether the actions still assemble the parts |
| `scripts/analyze_one_leg_rollouts.py` | Per-episode `summary` / `phases` / `release` statistics of `one_leg` rollouts (how far the policy gets, where it lets go) |
| `scripts/check_joint_limits.py` | Checks whether recorded joint angles fit the FR3 (or another arm's) limits |
| `scripts/check_insert_screw_env.py` | Checks the start ranges and resets of `one_leg_insert_screw` against the demos |
| `scripts/download_data.py`, `download_checkpoints.py` | Released data and checkpoints from S3 |
| `scratch/camera_alignment_guide.ipynb` | Step-by-step real/sim camera alignment ([REAL_SCENE_SETUP_GUIDE_ZH.md](REAL_SCENE_SETUP_GUIDE_ZH.md) §7) |

**Safe to ignore:**
- `models/` and `outputs/` (except the runs referenced below), `reports/`, `references/`, `sweeps/`, `slurm/` (the authors' cluster scripts);
- `scripts/ant_local/` (partly stale), `src/features/`, `src/baseline/`, `src/codecs/`;
- `src/train/{ppo,dagger,vas,vas_eval,residual_ppo_w_bc}.py` (baselines).

---

## 4. The pipeline as run here

Run everything from the repo root in the `resip` env unless a step says otherwise. In every new terminal:

```bash
cd ~/ResiP && conda activate resip
export DATA_DIR_RAW=$PWD/data DATA_DIR_PROCESSED=$PWD/data
```

Shorthands: `$RAW` = `data/raw`, `$PROC` = `data/processed`. Training runs go in your own terminal, not in the background. The commands below are the ones recorded in the run READMEs and the Hydra `overrides.yaml` files. `<entity>` is your WandB entity.

### Stage 1: D_sim → π_base

**1a. Collect sim demos**
```bash
python -m src.data_collection.teleop --furniture one_leg --randomness med --ctrl-mode diffik --num-demos 50
```
- **What it does:** opens the IsaacGym viewer for SpaceMouse teleop. Controls and the episode flow are in [DATA_GUIDE §10](DATA_GUIDE.md).
- **Writes:** `$RAW/diffik/sim/one_leg/teleop/med/success/<timestamp>.pkl`. The 51 demos used here were later moved to `…/teleop/med/own51/success/`.

**1b. Process**
```bash
python -m src.data_processing.process_pickles -c diffik -d sim -f one_leg -s teleop -r med -o success
```
- **Reads:** the pickles in `…/teleop/med/success/`. Pass `--suffix own51` now that they live in `own51/`.
- **Writes:** `$PROC/diffik/sim/one_leg/teleop/med/success.zarr`.
- ⚠️ The existing zarr was processed **before** the per-step rotation clip, so its rotation actions are scaled down to about 0.1×. Re-process with `--overwrite` before training anything new on it, and don't mix it with zarrs processed after 2026-11-30.

**1c. Train π_base**
```bash
python -m src.train.bc +experiment=state/diff_unet task=one_leg randomness=med \
  training.batch_size=1024 training.num_epochs=100 lr_scheduler.warmup_steps=2000 \
  training.eval_every=5 rollout.every=5 actor.inference_steps=4 rollout.max_steps=1000 \
  wandb.entity=<entity> wandb.name=ol-med-own-51-bs1024 dryrun=false
```
- **What it does:** trains the state-based UNet diffusion policy. Every 5 epochs it runs sim rollouts and keeps the checkpoint with the best success rate.
- **Writes:** `outputs/2026-10-19/16-24-23.528744/models/ol-med-own-51-bs1024/actor_chkpt_best_success_rate.pt`. This is the π_base of every `one_leg` residual run, so don't move it.
- The paper-matching command and every parameter are in [1_BC_TRAINING_GUIDE.md](1_BC_TRAINING_GUIDE.md).

**1d. Evaluate any state policy**
```bash
python -m src.eval.evaluate_model --wt-path <ckpt.pt> -f one_leg --randomness med \
  --n-envs 1024 --n-rollouts 1024 --max-rollout-steps 1000 --action-type pos --observation-space state
```
Prints `Success rate: X% (n/N)`. `--visualize` opens the viewer. To save episodes with camera images for viewing, add `--observation-space image --save-rollouts --save-failures --save-rollouts-suffix <run>_eval_vid/<ckpt>` and keep `--n-rollouts` equal to `--n-envs` (one round). Details: [DATA_GUIDE §9.5](DATA_GUIDE.md).

### Stage 2: residual RL

**2a. Train π_res**
```bash
python -m src.train.residual_ppo \
  base_policy.wt_path=outputs/2026-10-19/16-24-23.528744/models/ol-med-own-51-bs1024/actor_chkpt_best_success_rate.pt \
  env.task=one_leg env.randomness=med num_env_steps=1000 num_envs=2048 num_minibatches=2 \
  total_timesteps=1000000000 checkpoint_interval=25 \
  safety.min_insert_twist_turns=0.75 \
  wandb.entity=<entity> wandb.name=ol-med-own-51-resip-2048-tw075
```
- **What it does:** freezes π_base and trains the residual MLP with PPO on the sparse success reward. `num_envs=2048 num_minibatches=2` is the fastest setting on the RTX 4090 that still keeps the paper's minibatch size ([2a](2a_RESIDUAL_PPO_4090_BENCHMARK.md)).
- **`safety.min_insert_twist_turns=0.75`** counts a success only if the leg was turned at least 0.75 turns while inserted. Without it, the policy learns to force the leg straight down (reward hacking, [2b §1](2b_RESIDUAL_PPO_PROBLEM_ANALYSIS.md)).
- **Optional extras:**
  - `residual_smooth=<w>`: smoothness loss on the residual mean;
  - `safety.min_held_twist_turns` and `safety.max_insert_base_move_mm`: further success checks;
  - `actor.residual_policy.pretrained_wts=<models/…pt> actor.residual_policy.pretrained_load_optim=false`: continue from another run's residual with a fresh optimizer.
- **Writes:** `models/<wandb.name>/actor_chkpt_<iter>.pt` every 25 iterations and `actor_chkpt_best_success_rate.pt`. The checkpoint holds π_base and π_res together.
- Every run so far, with its exact command and outcome: [2b §5](2b_RESIDUAL_PPO_PROBLEM_ANALYSIS.md) and `models/README.txt`. How to read a run: [2_RESIDUAL_PPO_TRAINING_GUIDE.md](2_RESIDUAL_PPO_TRAINING_GUIDE.md).

**2b. Evaluate:** the 1d command with `--wt-path models/<run>/actor_chkpt_best_success_rate.pt`.

### Stage 3: D_synth → D'_synth

**3a. Generate expert rollouts (D_synth)**
```bash
python -m src.eval.evaluate_model --wt-path models/ol-med-own-51-resip-2048-tw075-sm1/actor_chkpt_375.pt \
  -f one_leg --randomness med --n-envs 512 --n-rollouts 100000 --max-rollout-steps 1000 \
  --action-type pos --observation-space state \
  --save-rollouts --break-on-n-success --stop-after-n-success 400 \
  --save-rollouts-suffix ol-med-own-51-resip-2048-tw075-sm1_ckpt375_synth
```
- **What it does:** rolls out the residual policy in rounds of 512 envs until at least 400 successes, then saves every successful episode. It checks the count only between rounds, so you get more than 400 (here 488).
- **Writes:** `$RAW/diffik/sim/one_leg/rollout/med/<suffix>/success/*.pkl`. These are state only, with 2×2 placeholder images, and the episode is cut 30 steps after success. **Don't rename the files**: the re-render resumes by file name.
- The printed `Success rate` is wrong with `--break-on-n-success`, because it divides by `--n-rollouts`. The real success rate is successes / episodes run.

**3b. Re-render with the FR3 (`isaaclab` env)**
```bash
conda activate isaaclab
export PYTHONPATH=$PWD:$PWD/furniture-bench RARL_SOURCE_DIR=$PWD/src
scripts/rerender_batch.sh \
  data/raw/diffik/sim/one_leg/rollout/med/<run>/success \
  data/raw/diffik/sim/one_leg_render_fr3/rollout/med/<run>/success \
  4 --sub-steps 3 --furniture one_leg --num-parts 5 --robot fr3 --save-size 240x320 \
  -dr rand --part-random full --table-random base
```
- **What it does:** replays each trajectory kinematically in Isaac Lab, with an FR3 and the calibrated real camera poses, and renders wrist and front images with domain randomization. It runs 4 Isaac Sim workers in parallel; rerunning the same command resumes where it stopped.
- **Writes:** one pickle per episode, under the source file name, with 240×320 images. Logs go to `<save_dir>/../rerender_logs/`.
- **Workers:** at most 4–5 on a 61 GB machine. Each worker peaks at about 8 GB RAM; 8 workers triggered the OOM killer.
- Camera calibration and the FR3 asset: [3 §6](3_EXPERT_ROLLOUT_SYNTH_GUIDE.md), [REAL_SCENE_SETUP_GUIDE_ZH.md](REAL_SCENE_SETUP_GUIDE_ZH.md) §7, `scratch/camera_alignment_guide.ipynb`.
- Check a few outputs with `visualize_data.py video` before rendering everything.

**3c. Process D'_synth into parts**
```bash
for k in $(seq 0 19); do
  python -m src.data_processing.process_pickles -c diffik -d sim -f one_leg_render_fr3 -s rollout -r med -o success \
    --suffix ol-med-own-51-resip-2048-tw075-sm1_ckpt375_synth \
    --offset $((k*25)) --max-files 25 --output-suffix part_$k --chunk-size 1 --n-cpus 4
done
```
- **Writes:** `$PROC/diffik/sim/one_leg_render_fr3/rollout/med/success/part_{0..19}.zarr` (488 episodes, 77 GiB).
- **Why batches of 25:** `process_pickles` holds a whole batch in RAM, and Ubuntu's `systemd-oomd` kills the terminal above about 50% memory pressure.
- **Why `--chunk-size 1`:** it stores one frame per chunk, so training can read single frames from disk.
- The raw rendered pickles (145 GB) are no longer on disk; the zarrs are the only copy.
- Memory measurements and checks: [5 §5–6](5_REAL_POLICY_COTRAIN_GUIDE_ZH.md).

### Stage 4: D_real on the FR3

**Setup** (once): build Polymetis against libfranka for the FR3, install `rdt` and the SpaceMouse, add the cameras and set their exposure. Follow [4_FR3_ORIGINAL_CODE_TELEOP_TEST.md](4_FR3_ORIGINAL_CODE_TELEOP_TEST.md) phase by phase. Scene layout: [REAL_SCENE_SETUP_GUIDE_ZH.md](REAL_SCENE_SETUP_GUIDE_ZH.md).

> [4_REAL_ROBOT_FR3_GUIDE.md](4_REAL_ROBOT_FR3_GUIDE.md) §1–3 and §8 describe a plan to replace Polymetis (`src/real/fr3/`) that was **not built**. The working stack is Polymetis + `rdt` with the `*_fr3.py` scripts. That doc's §6 (recording protocol, insertion marks) and §7 still apply.

**4a. Each session** (`polymetis-local` env, one terminal each; the full list with latency settings and logging is in [4_FR3 §12.1](4_FR3_ORIGINAL_CODE_TELEOP_TEST.md)):
```bash
launch_robot.py robot_client=franka_hardware robot_client.executable_cfg.robot_ip=172.16.0.2 use_real_time=false   # T1
launch_gripper.py gripper=franka_hand gripper.executable_cfg.robot_ip=172.16.0.2                                  # T2
meshcat-server                                                                                                   # T3
python -u -m src.real.teleop_sm_fr3 -p 6000 --furniture one_leg \
  --save_dir $DATA_DIR_RAW/raw/diffik/real/one_leg/teleop/med/success \
  --max_pos_speed 0.25 --max_rot_speed 0.4 --show_cameras                                                        # T4
```
- **What it does:** SpaceMouse teleop at a strict 10 Hz, with both RealSenses at fixed exposure. ⚠️ The arm drives home as soon as T4 starts.
- **Episode keys:** `t` saves the episode, `n` discards it. Press `` ` `` about 5 cm above the hole to mark the insertion start.
- **Writes:** `<save_dir>/<timestamp>.pkl` with full-resolution images and a `skills` mark. Every saved demo is labeled `success=True`, so delete bad ones by hand.
- If a server says `Port unavailable` on restart, run `pkill -9 run_server` first.

**4b. Process**
```bash
for k in 0 1; do
  python -m src.data_processing.process_pickles -c diffik -d real -f one_leg -s teleop -r med -o success \
    --offset $((k*23)) --max-files 23 --output-suffix part_$k --chunk-size 1 --n-cpus 1
done
```
- **Writes:** `$PROC/diffik/real/one_leg/teleop/med/success/part_{0,1}.zarr` (45 episodes, 17 GiB).
- Real pickles need 8–10 GB of RAM each while loading, hence one CPU and small batches. For new data, use batches of about 15.

**4c. Optional: cut out insert + screw** (for the `one_leg_insert_screw` chain)
```bash
for k in 0 1; do
  python -m src.data_processing.segment_demos processed $PROC/diffik/real/one_leg/teleop/med/success/part_$k.zarr \
    --phase insert --through screw --output-suffix insert_screw [--marks fixes.csv]
done
```
- **Writes:** `part_{0,1}_insert_screw.zarr` next to the inputs.
- **Demos without a mark:** list `name,step` rows in a `--marks` CSV. `visualize_data.py video` shows the step numbers.
- Details: [DATA_GUIDE §5](DATA_GUIDE.md) ("Cutting phases out of `one_leg` demos").

### Stage 5: co-train π_real, check in sim, deploy

**5a. Co-train**
```bash
R=diffik/real/one_leg/teleop/med/success
S=diffik/sim/one_leg_render_fr3/rollout/med/success
PATHS="$R/part_0.zarr,$R/part_1.zarr$(for k in $(seq 0 19); do printf ",$S/part_$k.zarr"; done)"
python -m src.train.bc +experiment=image/real_ol_cotrain actor/diffusion_model=transformer task=one_leg \
  "data.data_paths_override=[$PATHS]" data.load_into_memory=false \
  training.batch_size=256 lr_scheduler.warmup_steps=1000 lr_scheduler.encoder_warmup_steps=5000 \
  training.clip_grad_norm=true training.mixed_precision=true \
  wandb.entity=<entity> wandb.project=one_leg-real-cotrain wandb.name=cotrain-real45-synth488-bf16 dryrun=false
```
- **What it does:** trains the RGB policy (two R3M ResNet18 encoders + transformer diffusion) on D_real and D'_synth mixed. `task=one_leg` is required, but only labels the run.
- **`data.load_into_memory=false`:** the images (about 100 GB) don't fit in RAM, so each sample reads one frame per camera from disk.
- **Speed:** BF16 is 1.39× faster than FP32 on the 4090, about 38 h for 500k steps.
- **Startup check:** `Using data from …` lists 22 zarrs, followed by `Loading dataset of 533 episodes`.
- **Writes:** `outputs/2026-11-30/13-52-38.141960/models/cotrain-real45-synth488-bf16/actor_chkpt_<epoch>.pt` every 250 epochs, plus `best_test_loss` and `last`. Nothing is uploaded to WandB, because image BC has no `best_success_rate`.
- **Real-only baseline:** the same command with only `$R/part_*.zarr` and another `wandb.name`.
- Full walkthrough: [5_REAL_POLICY_COTRAIN_GUIDE_ZH.md](5_REAL_POLICY_COTRAIN_GUIDE_ZH.md).

**5b. Check in sim (comparative only)**
```bash
python -m src.eval.evaluate_model --wt-path <π_real ckpt> -f one_leg --randomness med \
  --n-envs 50 --n-rollouts 50 --max-rollout-steps 1200 \
  --action-type pos --observation-space image --camera fr3
```
- `--camera fr3` is essential: with the stock cameras the images don't match what π_real was trained on.
- Absolute numbers don't predict real-robot success. Use them only to compare checkpoints and inference settings.
- Add `--save-rollouts --save-failures` and run `scripts/analyze_one_leg_rollouts.py release <dir>` to see where the leg is released, which is a more sensitive measure than the success rate.
- Results: [5b](5b_PI_REAL_SIM_EVAL_ANALYSIS_ZH.md).

**5c. Deploy on the FR3**
```bash
# T1, T2: Polymetis robot and gripper servers, as in 4a
# T3 (resip): policy server, stays up between trials
python -m src.real.policy_server \
  --wt-path outputs/2026-11-30/13-52-38.141960/models/cotrain-real45-synth488-bf16/actor_chkpt_4999.pt \
  --blend-steps 3 --prefetch
# T4 (polymetis-local): meshcat-server
# T5 (polymetis-local): one trial per run
python -m src.real.minimal_fr3 --save_dir data/eval/real/one_leg/4999 --max_step_rot 18        # dry run
python -m src.real.minimal_fr3 --save_dir data/eval/real/one_leg/4999 --max_step_rot 18 -ex    # moves the robot
```
- **What it does:** `minimal_fr3` homes the arm, sends the raw frames and the 14-D state to the server each step, and executes the returned target through diff-IK at 10 Hz.
- **Without `-ex`:** after homing, nothing is commanded.
- **Keys:** `t` success, `n` fail, `p` pause, Ctrl-C abort.
- **Writes:** `<save_dir>/<time>_<outcome>.pkl` (states, joints, actions, timings; no images) and a wrist | front `.mp4` per trial.
- **Recommended settings:** `--blend-steps 3 --prefetch` on the server, as used on 2026-12-10. Temporal ensembling overshoots on the real robot, so don't use it.
- **Protocol:** record success per stage (corner / grasp / insert / screw). All options: [5 §8](5_REAL_POLICY_COTRAIN_GUIDE_ZH.md). Results so far: [5c](5c_PI_REAL_ROLLOUTS_2026-12-10.md).

### Variant: the `one_leg_insert_screw` chain

The same stages for the insert + screw segment. Every episode starts with the leg in the hand above the hole, so the grasp and transport phases (a main failure source on the real robot) are taken out of the policy.

| Step | Command (abridged) | Output |
|---|---|---|
| Cut sim demos | `segment_demos raw $RAW/diffik/sim/one_leg/teleop/med/own51/success --phase insert --through screw`, then move the result to task `one_leg_insert_screw` ([DATA_GUIDE §5](DATA_GUIDE.md)) | `$RAW/…/one_leg_insert_screw/teleop/med/own51` (41 train) + `own51_eval` (10); `$PROC/…/one_leg_insert_screw/teleop/med/success/own51.zarr` |
| Check the env | `python scripts/check_insert_screw_env.py --randomness med` | Start ranges vs. demos, slip while settling |
| BC | `bc +experiment=state/diff_unet task=one_leg_insert_screw randomness=med data.suffix=own51 rollout.max_steps=700 …` | `ol-med-own41-insert-screw` (`outputs/2026-11-16/20-43-23.442639`). That run predates the task and used the reverted `rollout.reset_from` code; use `task=one_leg_insert_screw` now |
| Residual PPO | `residual_ppo base_policy.wt_path=<that ckpt> env.task=one_leg_insert_screw env.randomness=med num_envs=2048 num_env_steps=700 num_minibatches=2 total_timesteps=1000000000 checkpoint_interval=25` | `models/olis-med-own41-resip-2048`, 84.3% success. Run without the twist check, so it hasn't been checked for hacking |
| D_synth | 3a with `-f one_leg_insert_screw --max-rollout-steps 700 --save-rollouts-suffix olis-med-own41-resip-2048_best_synth` | 447 episodes |
| D'_synth | 3b into `one_leg_insert_screw_render_fr3/…/olis-med-own41-resip-2048_best_synth`, then 3c with `-f one_leg_insert_screw_render_fr3` | `part_{0..17}.zarr` |
| Co-train | 5a with `task=one_leg_insert_screw`, the real `part_{0,1}_insert_screw.zarr` + the 18 synth parts, `wandb.project=one_leg_insert_screw-real-cotrain` | `outputs/2026-12-09/15-58-21.976803/models/cotrain-olis-real45-synth447-bf16/` |
| Deploy | `minimal_fr3 --start insert_screw` (the operator puts the leg in the hand; the arm moves to `INSERT_SCREW_START` + noise) | [5 §8.3](5_REAL_POLICY_COTRAIN_GUIDE_ZH.md) |

---

## 5. Inspecting data and rollouts

| Question | Tool |
|---|---|
| What's in this zarr or pickle folder? Any NaNs, odd gripper values, large target leads? | `python scripts/visualize_data.py info <data>` |
| What did the cameras see? (wrist \| front, step number and gripper state on each frame) | `python scripts/visualize_data.py video <data> --episodes 0 1 --fps 10` |
| Trajectories and dataset coverage | `python scripts/visualize_data.py plot <data> --episodes 0` (per-episode time series + overview) |
| Does a recording still work in the sim? State-only rollouts have no images, so watch them this way | `python scripts/replay_in_sim.py <episode.pkl> --viewer` |
| How far do sim rollouts get; where is the leg released? | `python scripts/analyze_one_leg_rollouts.py {summary,phases,release} <dir>` |
| Can the FR3 reach these poses? | `python scripts/check_joint_limits.py <pkl or folder> --robot fr3` |
| Real vs. sim action coverage | `notebooks/07_real_vs_sim_state_action_space.ipynb` |
| A real trial | the `.mp4` and `.pkl` that `minimal_fr3` writes per trial |

`visualize_data.py` writes to `viz/<run>/[<checkpoint>/]`. Use different `--out-dir`s for real and synth `part_k.zarr`, because their names collide. Full options: [DATA_GUIDE §9](DATA_GUIDE.md).

---

## 6. Doc map

| Doc | Read it for |
|---|---|
| [0_IMPLEMENTATION_GUIDE.md](0_IMPLEMENTATION_GUIDE.md) | The paper's pipeline and how the original code maps to it; paper-matching overrides |
| [DATA_GUIDE.md](DATA_GUIDE.md) | Path grammar, the S3 bucket, pickle/zarr formats, processing, segmentation, visualization, sim teleop, pitfalls |
| [DATA_AND_POLICY_IO.md](DATA_AND_POLICY_IO.md) | Every vector's layout and frame; what each policy observes and outputs |
| [1_BC_TRAINING_GUIDE.md](1_BC_TRAINING_GUIDE.md) | Stage 1: what a BC run does, console output, metrics, all parameters |
| [2_RESIDUAL_PPO_TRAINING_GUIDE.md](2_RESIDUAL_PPO_TRAINING_GUIDE.md) | Stage 2: the same for residual PPO, including the safety diagnostics |
| [2a_RESIDUAL_PPO_4090_BENCHMARK.md](2a_RESIDUAL_PPO_4090_BENCHMARK.md) | Choosing `num_envs` on a 4090 |
| [2b_RESIDUAL_PPO_PROBLEM_ANALYSIS.md](2b_RESIDUAL_PPO_PROBLEM_ANALYSIS.md) | Reward hacking, force and jerky motion; log of every residual run |
| [3_EXPERT_ROLLOUT_SYNTH_GUIDE.md](3_EXPERT_ROLLOUT_SYNTH_GUIDE.md) | Stage 3: rollouts, Isaac Lab setup, camera matching, FR3 rendering, processing |
| [REAL_SCENE_SETUP_GUIDE_ZH.md](REAL_SCENE_SETUP_GUIDE_ZH.md) | Building the real scene and aligning the cameras with the sim (Chinese) |
| [4_FR3_ORIGINAL_CODE_TELEOP_TEST.md](4_FR3_ORIGINAL_CODE_TELEOP_TEST.md) | Getting Polymetis + `rdt` + teleop running on the FR3; per-session commands; troubleshooting |
| [4_REAL_ROBOT_FR3_GUIDE.md](4_REAL_ROBOT_FR3_GUIDE.md) | Original vs. FR3 stack, recording protocol and insertion marks (§6), rollout notes (§7). The replacement-layer plan wasn't built |
| [FR3_POLYMETIS_SAFETY_REVIEW.md](FR3_POLYMETIS_SAFETY_REVIEW.md) | What can make FR3 teleop move unexpectedly |
| [5_REAL_POLICY_COTRAIN_GUIDE_ZH.md](5_REAL_POLICY_COTRAIN_GUIDE_ZH.md) | Stage 5: processing D_real and D'_synth, co-training, deploying with `policy_server` + `minimal_fr3` (Chinese) |
| [5b_PI_REAL_SIM_EVAL_ANALYSIS_ZH.md](5b_PI_REAL_SIM_EVAL_ANALYSIS_ZH.md) | π_real in sim: camera alignment, early release, inference and smoothing settings (Chinese) |
| [5c_PI_REAL_ROLLOUTS_2026-12-10.md](5c_PI_REAL_ROLLOUTS_2026-12-10.md) | The 21 real-robot rollouts of epoch 4999 |
| [RGB_RESIDUAL_IDEAS.md](RGB_RESIDUAL_IDEAS.md) | Options for closing the real-world precision gap (not implemented) |

---

## 7. Known gotchas

1. **Rotation clipping changed on 2026-11-30.** Zarrs processed earlier, including `sim/one_leg/teleop/med/success.zarr` and the released zarrs, have their rotation actions scaled down by about 10×. Don't mix them with newer zarrs. Check with `grep -n "axis=-1, keepdims=True" src/data_processing/utils.py`.
2. **Reading images from disk was broken before 2026-11-30.** With `data.load_into_memory=false`, a `uint8` frame index wrapped every 256 frames, and training silently used the wrong images. It is fixed in `src/dataset/zarr.py`; retrain anything trained that way before the fix.
3. **`part_k.zarr` needs `data.data_paths_override`.** The automatic lookup only finds `success.zarr`, and for `task=one_leg` it would also pull in the state-only sim demos. Check the `Using data from …` line at startup.
4. **Zarrs with fewer than 4 episodes fail to load** for training ([DATA_GUIDE §11](DATA_GUIDE.md)).
5. **Processing runs out of memory easily.** `process_pickles` holds a whole batch in RAM, and `systemd-oomd` closes the whole terminal tab. Use batches of 25 synth or about 15 real pickles, and watch `free -g`.
6. **`furniture` → `task`.** `real_ol_cotrain.yaml` still uses the old key, so always pass `task=…`. Also pass `wandb.entity=<entity>`: the configs hard-code the authors' entity.
7. **Residual PPO without a twist check learns to force the leg in.** Use `safety.min_insert_twist_turns=0.75` for `one_leg`. `olis-med-own41-resip-2048` was trained without it.
8. **The printed success rate is wrong with `--break-on-n-success`**, because it divides by `--n-rollouts`.
9. **Sim success of π_real is comparative only.** Always use `--camera fr3`. Lighting, shadows and the Panda arm still differ from the training images.
10. **Use `minimal_fr3.py`, not `minimal.py`, on the FR3.** `minimal.py` runs at about 22 Hz instead of 10 Hz, opens the gripper to 0.08 m (outside the training range), uses auto exposure and loads from WandB only. Running at 22 Hz tripped the joint-7 velocity limit on 2026-12-02.
11. **Real teleop labels every saved demo a success.** Review demos and delete failures before processing. Demos without an insertion mark can be fixed with a `--marks` CSV.
12. **Polymetis quirks:**
    - `move_to_ee_pose` needs `float32` poses; `float64` gives silently wrong IK.
    - `grasp(blocking=True)` returns before the fingers stop, so wait before reading the width.
    - After a safety stop, the controller takes about 1.5 s to switch.
    - `Port unavailable` means an old server is still running: `pkill -9 run_server`.
13. **Re-rendering:**
    - Use at most 4–5 workers on 61 GB of RAM.
    - Don't rename D_synth files; the resume matches outputs by name.
    - The script needs the Isaac Lab **1.x** namespace on Isaac Sim 4.x, in its own Python 3.10 env.
14. **The start-state code was reverted.** `rollout.reset_from`, `env.reset_from`, `evaluate_model --reset-from` and `scripts/gen_start_states.py` no longer exist (commit `9212426`), and `data/start_states/*.npz` is unused. Use `task=one_leg_insert_screw` for mid-task starts.
15. **Hard-coded hardware values:**
    - camera serials: `src/real/serials.py`
    - exposure: `src/real/camera_settings.py`
    - render intrinsics and camera poses: `isaac_lab_rerender.py`
    - FR3 IP `172.16.0.2`
    - insert-screw start pose: `INSERT_SCREW_START` in `minimal_fr3.py` (valid only while the fixture stays where it was during recording)
