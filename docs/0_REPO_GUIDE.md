# ResiP Repo Guide

Start here if you're new to this repo. It shows how to collect demos, process data, train policies and run them, and how these steps make up the full pipeline. Each section gives the basic command and points to a detailed guide.

**What the repo does.** It teaches a Franka robot arm to assemble furniture. The main task, `one_leg`, has four steps: push a tabletop into a corner fixture, pick up a table leg, insert it into a hole, and screw it in. The method follows the paper *From Imitation to Refinement – Residual RL for Precise Assembly* (Ankile et al., PDF in `docs/`):
1. Learn the task from demos in simulation.
2. Make that policy precise with reinforcement learning.
3. Use the precise policy to generate lots of synthetic camera data.
4. Collect a few demos on the real robot (a Franka Research 3, "FR3").
5. Train a camera-based policy on both datasets and run it on the FR3.

---

## 0. The repo at a glance

### Directory layout

```
ResiP/
├── src/                    all Python code; run modules as `python -m src.<folder>.<module>`
│   ├── data_collection/    collect demos in simulation (SpaceMouse teleop, scripted expert)
│   ├── data_processing/    convert raw episodes (.pkl) into training datasets (.zarr)
│   ├── train/              training: bc.py (imitation learning), residual_ppo.py (reinforcement learning)
│   ├── eval/               evaluate_model.py: run a policy in simulation, measure success, save episodes
│   ├── real/               real robot (FR3): teleop, policy server, rollout client
│   ├── sim2real/           re-render simulated episodes with realistic camera images (Isaac Lab)
│   ├── gym/                build the simulation environments (IsaacGym)
│   ├── behavior/, models/  policy classes and networks
│   ├── dataset/            load zarr datasets for training
│   └── config/             training configs (Hydra)
├── furniture-bench/        git submodule: the IsaacGym simulator and the assembly tasks
├── scripts/                standalone tools: view data, replay episodes, batch re-rendering, analysis
├── docs/                   guides (this file, plus the detailed ones listed in §5.4)
├── notebooks/              analysis notebooks, mostly from the original authors
├── data/                   datasets (not in git): data/raw/… episodes, data/processed/… datasets
├── outputs/                one folder per training run; BC checkpoints are saved here (not in git)
├── models/                 reinforcement-learning checkpoints (not in git)
└── slurm/, sweeps/, …      the original authors' cluster scripts; not needed
```

### Names used in this guide

| Name | What it is |
|---|---|
| **D_sim** | Human demos recorded in simulation |
| **π_base** | Base policy, trained by imitation (behavior cloning, BC) on D_sim. It sees the robot state and the exact poses of the parts (a "state policy"), so it only works in simulation |
| **π_res** | A small correction network on top of the frozen π_base, trained by reinforcement learning (PPO) in simulation. π_base + π_res together is the **ResiP** policy |
| **D_synth** | Successful ResiP episodes in simulation: states and actions, no images |
| **D'_synth** | D_synth re-rendered with realistic camera images |
| **D_real** | Human demos recorded on the real FR3 with two cameras (wrist and front) |
| **π_real** | Camera-based policy trained on D_real + D'_synth; runs on the real robot |

### Data: two formats, one folder scheme

- A **`.pkl`** file holds one episode as it was recorded ("raw"). A **`.zarr`** dataset holds many episodes converted for training ("processed"). Training reads only zarr.
- Folders follow one fixed scheme, and the scripts find data by it, so keep it:
  ```
  data/raw/diffik/<sim|real>/<task>/<teleop|rollout|scripted>/<low|med|high>/success/*.pkl
  data/processed/diffik/<sim|real>/<task>/<teleop|rollout|scripted>/<low|med|high>/success.zarr
  ```
  `low/med/high` is how much the starting scene is randomized in simulation. Our work uses `med`, and real data is filed under `med` too.

### Three conda environments

| Env | Used for |
|---|---|
| `resip` | Almost everything: simulation, data processing, training, evaluation, the real-robot policy server. Setup: [README.md](../README.md) |
| `isaaclab` | Re-rendering images only. Setup: [3_EXPERT_ROLLOUT_SYNTH_GUIDE.md](3_EXPERT_ROLLOUT_SYNTH_GUIDE.md) §5 |
| `polymetis-local` | The real robot only: robot servers, teleop, rollout client. Setup: [4_FR3_ORIGINAL_CODE_TELEOP_TEST.md](4_FR3_ORIGINAL_CODE_TELEOP_TEST.md) |

### In every new terminal

```bash
cd ~/ResiP && conda activate resip
export DATA_DIR_RAW=$PWD/data DATA_DIR_PROCESSED=$PWD/data
```

Run every command from the repo root. Training logs to [WandB](https://wandb.ai): run `wandb login` once, and replace `<entity>` in the commands with your WandB user or team name.

---

## 1. Collect demos

### 1.1 In simulation

```bash
python -m src.data_collection.teleop --furniture one_leg --randomness med --ctrl-mode diffik --num-demos 50
```

- Opens the simulator window. You drive the arm with a 3Dconnexion SpaceMouse (the keyboard works too).
- **Each episode:**
  1. Press Enter in the terminal to start.
  2. Do the task until the terminal prints `Part assembled!`.
  3. Press `t` to save it. `n` ends it as a failure; `b` undoes the last 10 steps.
- The script exits after 50 saved demos.
- **Output:** `data/raw/diffik/sim/one_leg/teleop/med/success/<timestamp>.pkl`

No SpaceMouse? A scripted expert can collect demos without a human:

```bash
python -m src.data_collection.scripted -f one_leg -r med -n 50 --headless
```

This writes to `data/raw/diffik/sim/one_leg/scripted/med/success/`. All controls and tips: [DATA_GUIDE.md](DATA_GUIDE.md) §10.

### 1.2 On the real robot (FR3)

**One-time setup:** Polymetis for the FR3, the authors' `rdt` tools, the SpaceMouse and two RealSense cameras ([4_FR3_ORIGINAL_CODE_TELEOP_TEST.md](4_FR3_ORIGINAL_CODE_TELEOP_TEST.md)). Scene and camera placement: [REAL_SCENE_SETUP_GUIDE_ZH.md](REAL_SCENE_SETUP_GUIDE_ZH.md).

Each session uses four terminals, all in `conda activate polymetis-local`:

```bash
# T1: robot server. Wait until it prints "starting torque control"
launch_robot.py robot_client=franka_hardware robot_client.executable_cfg.robot_ip=172.16.0.2 use_real_time=false
# T2: gripper server
launch_gripper.py gripper=franka_hand gripper.executable_cfg.robot_ip=172.16.0.2
# T3: 3D visualizer
meshcat-server
# T4: teleop, from ~/ResiP. Records ONE demo per run
python -m src.real.teleop_sm_fr3 -p 6000 --furniture one_leg \
  --save_dir data/raw/diffik/real/one_leg/teleop/med/success --show_cameras
```

- ⚠️ **The arm moves to its home pose as soon as T4 starts.** Keep the stop button in reach. The default pose is for the Franka Hand: with the Robotiq gripper, add `--home_pose robotiq`, or `--no_home` to skip the move.
- **Keys:**
  - `t` saves the demo and `n` discards it.
  - Press `` ` `` once when the leg is about 5 cm above the hole. This marks where the insertion starts and is only needed if you later want to cut demos (§2.4).
- **Output:** `<timestamp>.pkl` with full-resolution wrist and front images. Every saved demo is labeled a success, so review the demos and delete bad ones.
- Run T4 again for the next demo.
- The full session checklist (latency settings, logs, speed limits) is in [4_FR3_ORIGINAL_CODE_TELEOP_TEST.md](4_FR3_ORIGINAL_CODE_TELEOP_TEST.md) §12.1.

---

## 2. Process data

### 2.1 Raw episodes → training dataset

```bash
python -m src.data_processing.process_pickles -c diffik -d sim -f one_leg -s teleop -r med -o success
```

- **The flags spell out the folder:** `-c` controller, `-d` sim/real, `-f` task, `-s` source, `-r` randomness, `-o` outcome.
- **Reads:** `data/raw/diffik/sim/one_leg/teleop/med/success/*.pkl`
- **Writes:** `data/processed/diffik/sim/one_leg/teleop/med/success.zarr`. Add `--overwrite` to replace an existing zarr.
- If the pickles sit one folder deeper (`…/med/<name>/success/`), add `--suffix <name>`.

**Large datasets** (real demos and rendered data, tens to hundreds of GB) don't fit in memory. Process them in parts:

```bash
... --offset 0  --max-files 25 --output-suffix part_0 --chunk-size 1    # → …/success/part_0.zarr
... --offset 25 --max-files 25 --output-suffix part_1 --chunk-size 1    # → …/success/part_1.zarr, and so on
```

`--chunk-size 1` lets training read single images from disk instead of loading everything into memory.

### 2.2 Real demos

Use the same command with `-d real`. Real episodes are large, so use small parts and one CPU:

```bash
for k in 0 1 2; do
  python -m src.data_processing.process_pickles -c diffik -d real -f one_leg -s teleop -r med -o success \
    --offset $((k*15)) --max-files 15 --output-suffix part_$k --chunk-size 1 --n-cpus 1
done
```

### 2.3 Make synthetic image data (D_synth → D'_synth)

This needs a trained ResiP policy (§3.2).

**Step 1. Generate D_synth:** run ResiP in simulation and keep about 400 successful episodes (states only).
```bash
python -m src.eval.evaluate_model --wt-path models/<ppo-run>/actor_chkpt_best_success_rate.pt \
  -f one_leg --randomness med --n-envs 512 --n-rollouts 100000 --max-rollout-steps 1000 \
  --action-type pos --observation-space state \
  --save-rollouts --break-on-n-success --stop-after-n-success 400 --save-rollouts-suffix <name>
```
Writes to `data/raw/diffik/sim/one_leg/rollout/med/<name>/success/`. Don't rename these files: step 2 resumes by file name.

**Step 2. Re-render with images (D'_synth):** replay every episode in Isaac Lab with an FR3 and our calibrated camera poses, and render the wrist and front cameras with randomized colors and lighting. The script finds the `isaaclab` environment itself.
```bash
scripts/rerender_batch.sh \
  data/raw/diffik/sim/one_leg/rollout/med/<name>/success \
  data/raw/diffik/sim/one_leg_render_fr3/rollout/med/<name>/success \
  4 --sub-steps 3 --furniture one_leg --num-parts 5 --robot fr3 --save-size 240x320 \
  -dr rand --part-random full --table-random base
```
- `4` is the number of parallel workers. Don't use more than 4–5 on a 64 GB machine.
- Each episode takes a few minutes. Running the same command again resumes where it stopped.

**Step 3. Process into parts:** the §2.1 command with `-f one_leg_render_fr3 -s rollout --suffix <name>` and the part flags.

Details, camera calibration and checks: [3_EXPERT_ROLLOUT_SYNTH_GUIDE.md](3_EXPERT_ROLLOUT_SYNTH_GUIDE.md).

### 2.4 Optional: keep only part of each demo

`src/data_processing/segment_demos.py` cuts phases out of full demos, for example only the insert + screw part. For real demos it uses the `` ` `` mark from §1.2. See [DATA_GUIDE.md](DATA_GUIDE.md) §5, "Cutting phases out of `one_leg` demos".

### 2.5 Look at the data

`<data>` can be a zarr, one `.pkl`, or a folder of pickles.

```bash
python scripts/visualize_data.py info  <data>                         # counts, lengths, sanity checks
python scripts/visualize_data.py video <data> --episodes 0 1 --fps 10  # wrist | front video → viz/…
python scripts/visualize_data.py plot  <data> --episodes 0             # trajectories and an overview
python scripts/replay_in_sim.py <episode.pkl> --viewer                 # replay in the simulator (for data without images)
```

---

## 3. Train

**Where checkpoints go:**
- BC runs: `outputs/<date>/<time>/models/<run-name>/actor_chkpt_*.pt`
- PPO runs: `models/<run-name>/`

A checkpoint holds the weights, the training config and the data normalizer, so it's all you need for evaluation.

### 3.1 BC: π_base (state policy, simulation)

```bash
python -m src.train.bc +experiment=state/diff_unet task=one_leg randomness=med \
  training.num_epochs=400 lr_scheduler.warmup_steps=500 actor.inference_steps=4 \
  wandb.entity=<entity> wandb.name=<run-name> dryrun=false
```

- Trains a diffusion policy on `data/processed/diffik/sim/one_leg/teleop/med/success.zarr`. The path is built from `task` and `randomness`.
- Every 10 epochs it runs episodes in simulation and keeps the best one as `actor_chkpt_best_success_rate.pt`.
- For a quick test, use `dryrun=true`: no WandB and little data.
- Every parameter and what the console output means: [1_BC_TRAINING_GUIDE.md](1_BC_TRAINING_GUIDE.md).

### 3.2 PPO: π_res (reinforcement learning on top of π_base)

```bash
python -m src.train.residual_ppo base_policy.wt_path=<π_base checkpoint> \
  env.task=one_leg env.randomness=med num_env_steps=1000 num_envs=2048 num_minibatches=2 \
  total_timesteps=1000000000 checkpoint_interval=25 \
  wandb.entity=<entity> wandb.name=<run-name>
```

- **What it does:** keeps π_base frozen and trains the small correction network with PPO. It runs 2048 simulations in parallel on one GPU and learns only from the task-success reward.
- **Saves:** it evaluates every 5 iterations and keeps the best as `models/<run-name>/actor_chkpt_best_success_rate.pt`, which contains π_base and π_res together.
- **Time:** runs take a day or more. Stop when the evaluation success rate levels off.
- **Quick test:** `debug=true` (no WandB).
- How to read a run: [2_RESIDUAL_PPO_TRAINING_GUIDE.md](2_RESIDUAL_PPO_TRAINING_GUIDE.md).

### 3.3 BC: π_real (camera policy, real + synthetic data)

```bash
R=diffik/real/one_leg/teleop/med/success
S=diffik/sim/one_leg_render_fr3/rollout/med/success
PATHS="$R/part_0.zarr,$R/part_1.zarr$(for k in $(seq 0 19); do printf ",$S/part_$k.zarr"; done)"   # every part

python -m src.train.bc +experiment=image/real_ol_cotrain actor/diffusion_model=transformer task=one_leg \
  "data.data_paths_override=[$PATHS]" data.load_into_memory=false \
  training.batch_size=256 lr_scheduler.warmup_steps=1000 lr_scheduler.encoder_warmup_steps=5000 \
  training.clip_grad_norm=true training.mixed_precision=true \
  wandb.entity=<entity> wandb.project=one_leg-real-cotrain wandb.name=<run-name> dryrun=false
```

- **Inputs:** the two camera images plus the robot state. No part poses.
- **`data.data_paths_override`** lists every zarr part, relative to `data/processed/`.
- **`data.load_into_memory=false`** reads images from disk, because they don't fit in memory.
- **Time:** about 38 h on an RTX 4090.
- **Checkpoints:** there's no simulation evaluation during training, so you get one every 250 epochs plus `best_test_loss` and `last`.
- **For comparison,** train a real-only policy with only the `$R` parts.
- Walkthrough (Chinese): [5_REAL_POLICY_COTRAIN_GUIDE_ZH.md](5_REAL_POLICY_COTRAIN_GUIDE_ZH.md).

---

## 4. Run and evaluate policies

### 4.1 In simulation

**State policies** (π_base, or ResiP = π_base + π_res):

```bash
python -m src.eval.evaluate_model --wt-path <checkpoint.pt> -f one_leg --randomness med \
  --n-envs 256 --n-rollouts 1024 --max-rollout-steps 1000 --action-type pos --observation-space state
```

- **Result:** prints `Success rate: X% (n/N)`.
- **Watch it live:** `--n-envs 4 --n-rollouts 4 --visualize`.
- **Save episodes with camera images:** add `--observation-space image --save-rollouts --save-failures --save-rollouts-suffix <name>`, and set `--n-rollouts` equal to `--n-envs`. They're saved under `data/raw/diffik/sim/one_leg/rollout/med/<name>/`. Make videos of them with §2.5.

**Camera policy** (π_real):

```bash
python -m src.eval.evaluate_model --wt-path <π_real checkpoint> -f one_leg --randomness med \
  --n-envs 50 --n-rollouts 50 --max-rollout-steps 1200 \
  --action-type pos --observation-space image --camera fr3
```

- **`--camera fr3`** moves the simulator's cameras to where the real ones are. Without it, the images look nothing like the training data.
- Simulated images still differ from real ones, so use this success rate only to compare checkpoints, not to predict real-robot results.

### 4.2 On the real robot

Start T1–T3 as in §1.2. Then:

```bash
# T4 (resip env): the policy, on the GPU. Keep it running between trials
python -m src.real.policy_server --wt-path <π_real checkpoint> --blend-steps 3 --prefetch

# T5 (polymetis-local env): the robot. One trial per run
python -m src.real.minimal_fr3 --save_dir data/eval/real/one_leg/<name>        # dry run: the arm stays still after homing
python -m src.real.minimal_fr3 --save_dir data/eval/real/one_leg/<name> -ex    # the arm executes the policy
```

- **Why two processes:** the policy needs the GPU environment and the robot needs the Polymetis environment.
- **Keys:** `t` success, `n` failure, `p` pause, Ctrl-C abort.
- **Saves:** each trial writes `<time>_<outcome>.pkl` (states, actions, timing) and an `.mp4` of both cameras.
- **Next trial:** reset the parts and run T5 again.
- All options: [5_REAL_POLICY_COTRAIN_GUIDE_ZH.md](5_REAL_POLICY_COTRAIN_GUIDE_ZH.md) §8. Results so far: [5c](5c_PI_REAL_ROLLOUTS_2026-12-10.md).

---

## 5. The five-stage pipeline

### 5.1 The idea

```
Stage 1   D_sim  ──BC──►  π_base                                    simulation, state input
Stage 2   π_base ──PPO──► π_base + π_res  (ResiP, precise)           simulation, state input
Stage 3   ResiP episodes ──► D_synth ──re-render──► D'_synth         images
Stage 4   real teleop ──► D_real                                    real robot, images
Stage 5   D_real + D'_synth ──BC──► π_real ──► runs on the FR3       images
```

**Why so many stages?** A policy trained on a few human demos isn't precise enough to insert and screw the leg reliably. Reinforcement learning fixes that, but it needs millions of attempts, so it can only run in simulation. There it uses exact part poses, which the real robot doesn't have; the real robot only has cameras. So stages 1–2 build a precise expert in simulation. Stage 3 turns that expert's behavior into hundreds of episodes with realistic images. Stages 4–5 train the camera policy on those episodes plus a few real demos.

### 5.2 Full run, in order

| Stage | Step | Section | Produces |
|---|---|---|---|
| 1 | Collect ~50 demos in simulation | 1.1 | raw `.pkl` |
| 1 | Process them | 2.1 | `success.zarr` |
| 1 | Train π_base, then evaluate it | 3.1, 4.1 | BC checkpoint |
| 2 | Train π_res, then evaluate it | 3.2, 4.1 | PPO checkpoint |
| 3 | Generate ~400 successful episodes (D_synth) | 2.3 step 1 | state-only `.pkl` |
| 3 | Re-render them with images (D'_synth) | 2.3 step 2 | `.pkl` with images |
| 3 | Process them into parts | 2.3 step 3 | `part_k.zarr` |
| 4 | Collect ~40 real demos | 1.2 | real `.pkl` |
| 4 | Process them into parts | 2.2 | `part_k.zarr` |
| 5 | Co-train π_real, plus a real-only baseline | 3.3 | image checkpoints |
| 5 | Compare checkpoints in simulation | 4.1 | success rates |
| 5 | Run the best one on the FR3 | 4.2 | trial logs and videos |

After every data step, look at a few episodes (§2.5) before moving on.

### 5.3 What already exists

You don't have to start from scratch. Each stage's output is on the lab machine, and every data and model folder has a `README.txt` with its source and the exact command. Start from the indexes `data/README.txt`, `models/README.txt` and `outputs/README.txt`.

| Stage | Output | Path |
|---|---|---|
| 1 | D_sim, 51 demos | `data/processed/diffik/sim/one_leg/teleop/med/success.zarr` |
| 1 | π_base | `outputs/2026-10-19/16-24-23.528744/models/ol-med-own-51-bs1024/actor_chkpt_best_success_rate.pt` |
| 2 | π_res (65.8% in sim) | `models/ol-med-own-51-resip-2048-tw075/actor_chkpt_best_success_rate.pt` |
| 3 | D_synth, 488 episodes | `data/raw/diffik/sim/one_leg/rollout/med/ol-med-own-51-resip-2048-tw075-sm1_ckpt375_synth/` |
| 3 | D'_synth | `data/processed/diffik/sim/one_leg_render_fr3/rollout/med/success/part_{0..19}.zarr` |
| 4 | D_real, 45 demos | `data/processed/diffik/real/one_leg/teleop/med/success/part_{0,1}.zarr` |
| 5 | π_real (6 of 21 real trials succeeded) | `outputs/2026-11-30/13-52-38.141960/models/cotrain-real45-synth488-bf16/actor_chkpt_4999.pt` |

The same pipeline has also been run for **`one_leg_insert_screw`**. That task covers only the insert + screw part: each episode starts with the leg already in the gripper. See [0_IMPLEMENTATION_GUIDE_NEW.md](0_IMPLEMENTATION_GUIDE_NEW.md) §4.

### 5.4 Where to go next

| Doc | When you need it |
|---|---|
| [0_IMPLEMENTATION_GUIDE_NEW.md](0_IMPLEMENTATION_GUIDE_NEW.md) | The full reference: every module, the exact commands of every run, known pitfalls |
| [DATA_GUIDE.md](DATA_GUIDE.md) | Data formats and folders, processing, visualization, collecting sim demos |
| [1_BC_TRAINING_GUIDE.md](1_BC_TRAINING_GUIDE.md) / [2_RESIDUAL_PPO_TRAINING_GUIDE.md](2_RESIDUAL_PPO_TRAINING_GUIDE.md) | Understanding a BC / PPO training run |
| [3_EXPERT_ROLLOUT_SYNTH_GUIDE.md](3_EXPERT_ROLLOUT_SYNTH_GUIDE.md) | Making synthetic image data |
| [4_FR3_ORIGINAL_CODE_TELEOP_TEST.md](4_FR3_ORIGINAL_CODE_TELEOP_TEST.md) | Setting up and running the real robot |
| [5_REAL_POLICY_COTRAIN_GUIDE_ZH.md](5_REAL_POLICY_COTRAIN_GUIDE_ZH.md) | Training π_real and deploying it on the FR3 (Chinese) |
| [0_IMPLEMENTATION_GUIDE.md](0_IMPLEMENTATION_GUIDE.md) | How the original paper's code maps to the pipeline |
