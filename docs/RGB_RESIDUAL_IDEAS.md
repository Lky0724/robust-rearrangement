# Closing the Real-World Precision Gap: Options (Ideas, Not Implemented)

Options for getting the precision of the state-based ResiP teacher (98% on one leg) onto the real robot, more cheaply than re-running the paper's full pipeline. Nothing here is implemented. The file started as ideas for an RGB residual on top of the distilled student, hence its name; it now collects every option considered so far.

Paper references (§, Fig., Tab., App.) are to `docs/2025 Ankile ResiP From Imitation to Refinement - Residual RL for Precise Assembly.pdf`. Code references say what could be reused. Time estimates marked "est." are back-of-the-envelope, not measured.

---

## 1. Background

### 1.1 Pipeline, names and the distillation gap

| Stage | Policy | Input | Training | Time on our setup |
|---|---|---|---|---|
| 1 | **π_base**: diffusion policy, UNet, chunked | State incl. part poses | BC on ~50 sim demos | ~10+ h |
| 2 | **π_res**: residual MLP, per step | State + base action | PPO on frozen π_base | ~20+ h |
| 3 | **π_real**: diffusion policy, transformer, chunked | Front + wrist RGB, proprio | BC on ~400 teacher rollouts re-rendered in Isaac Lab + 10–40 real demos | ~40+ h |

- **Teacher** = π_base + π_res. It only produces data, because it needs exact part poses.
- **π_real** is what the paper deploys (Table II "Real+Sim"). The paper calls it π_student. This doc says π_real for the co-trained policy and "sim-only student" for one trained on synthetic data only.

**The distillation gap.** The teacher reaches 98% on one leg. Distilled students plateau at ~73% (RGB, ~1k trajectories) and ~78–80% (state, 10k–100k trajectories) (App. IV-A, Fig. 1 right). The student is again a chunked, offline-trained diffusion policy, so it loses the per-step corrections and on-policy data that made the teacher precise. The paper rules out the image modality as the main cause and names online distillation as future work (App. VII-a).

### 1.2 Constraints found so far

| Finding | Consequence |
|---|---|
| Each stage takes 10–40 h on our setup (table above) | Prefer options that add a small step on top of trained models over options that retrain them |
| π_real's synthetic images were rendered offline in Isaac Lab ([isaac_lab_rerender.py](../src/sim2real/isaac_lab_rerender.py)), not by IsaacGym's cameras | IsaacGym camera images are out of distribution for π_real |
| **π_real gets 0% on one leg in IsaacGym with IsaacGym cameras** (measured 2026-12). Cause not yet isolated: render gap or a pipeline bug (§6) | Until fixed, no closed-loop sim training or evaluation of anything built on π_real in IsaacGym |
| A residual learns to fix the errors of one specific base, from that base's features | Train any residual on the **π_real that will be deployed**, not on a sim-only student |
| The teacher's state includes the poses of **all parts plus the obstacle**, in the AprilTag base frame by default ([furniture_rl_sim_env.py:1325-1332](../furniture-bench/furniture_bench/envs/furniture_rl_sim_env.py#L1325-L1332)) | A real-world pose estimator must supply all of them, in that frame |
| π_base needs part poses | Anything stacked on π_base can't run on the real robot without a pose estimator |

### 1.3 What the ResiP author suggested

On a GitHub issue about this exact gap, the author (Ankile, Dec 2025) agreed it is "a drawback with the current method for real-world deployment" and suggested two routes:

1. "use DAgger on the synthetic part of the dataset and train the residual with supervised learning". These are options A and B below.
2. "use the resulting distilled policy in this work as a stronger starting-point for real-world fine-tuning with a new residual", pointing to ResFiT ([arXiv:2509.19301](https://arxiv.org/abs/2509.19301), §8.1). This is option D below.

---

## 2. Options at a glance

| ID | Option | What gets trained | Where | Extra cost | Verdict |
|---|---|---|---|---|---|
| **A** | Offline residual distillation | Small residual MLP | Offline: IsaacGym state rollouts, Isaac Lab rendering, labeling | Rendering + minutes–hours of MLP training (est.) | **Do first** |
| **B** | Online DAgger residual | Small residual MLP | Sim, closed loop | Needs the §5 env; ~2–10 h of rollouts (est.) | After §5 env works |
| **C** | Asymmetric-critic PPO residual | Residual actor + privileged critic | Sim, closed loop | ~75M rendered steps, 200+ h (est.) | **Rejected**; use off-policy RL if RL in sim is wanted |
| **D** | ResFiT residual on π_real | Residual actor + critic | Real robot | Hours of robot time, operator for resets and labels, new code | If A isn't enough |
| **E** | State teacher + real-world pose estimation | Nothing, or a short noise fine-tune of π_res | Real robot | Pose estimator setup (FoundationPose or AprilTag) | **Quick check**, independent of π_real |
| **F** | Real-only vision BC + ResFiT | BC base + residual | Real robot only | Robot time; skips all sim stages | Fallback if dropping sim |
| **G** | Cut existing training budgets | (same models) | — | Saves time | Do now, applies to everything |

**Rejected outright: PPO-train a vision π_res directly on the state π_base, then deploy.**
- π_base needs part poses, so it can't run on the real robot.
- Replacing π_base with a vision BC policy turns this into option C (~75M rendered steps).
- IsaacGym images don't transfer, and there would be no real data in the loop.

---

## 3. Shared design for any residual (A–D, F)

### 3.1 Structure and architecture

```
a_t = a_base,t + α · π_res(o_t)        # α = 0.1, as in Tab. IX; a_base from frozen π_real
```

- **The residual is a small MLP, evaluated every step.** No transformer:
  - PPO and off-policy RL need a Gaussian policy with tractable log-probs.
  - A small parameter count keeps RL stable (§IV-B.1).
  - Given `a_base`, the correction is close to unimodal.
  - It runs every step, in many envs.
- **π_real keeps its own transformer backbone.** The paper chose it only empirically: "the transformer backbone in [19] worked better than the UNet for real-world experiments" (App. I-A.3). App. X-B shows the residual framework also works on MLP and ACT bases.
- **Occlusion needs memory, not capacity.** When the gripper hides the hole, the residual can't tell which way to correct. Add history only if failures show this: frame-stack 2–3 feature frames first, a small GRU second.
- **Default input:** `[π_real's frozen encoder features (2×128, front + wrist), proprio, a_base,t]`. This mirrors the current state residual's `[nobs, base_naction]` ([residual_ppo.py:424](../src/train/residual_ppo.py#L424)). Reusing π_real's encoder has three benefits:
  - It was co-trained on real images.
  - The residual doesn't have to learn vision.
  - Buffers can store ~1 KB of features per step instead of ~300 KB of images.

### 3.2 Input options

| Input | Pro | Con |
|---|---|---|
| π_real encoder features, both cameras (default) | No new model; encoder already saw real images | Trained for the base's job; may not encode mm-level alignment |
| Wrist camera + proprio only | Close-up of the contact; less background to randomize | Loses global context; wrist view can be blocked at contact |
| Depth (wrist and/or front) + proprio | Encodes local geometry; much smaller sim-to-real gap than RGB (VisualMimic uses depth only, §8.2) | Real depth is noisy and needs filtering; low resolution may miss mm offsets |
| Proprio + estimated part poses | Same format as the state residual, which could then be reused | Needs a pose estimator accurate to a few mm under occlusion (see option E) |
| Proprio + task keypoints (e.g. leg tip → hole vector) | Very low-dimensional; directly what the correction depends on | Task-specific; needs a detector per task |
| Proprio only | Useful ablation: if it helps, the residual mostly fixes chunk open-loop errors, not perception | Can't see the parts |

With pose, keypoint or depth inputs, add training noise that matches the real sensor's error. Otherwise the residual over-trusts its inputs.

### 3.3 Keep the output small, and deploy carefully

- **Keep α small, like the 0.1 of Tab. IX.** It is set at [residual.py:80](../src/models/residual.py#L80) and applied at [residual_ppo.py:435](../src/train/residual_ppo.py#L435). α acts in **normalized** action space; convert with the action normalizer to get metres.
  - The residual can only nudge the base, so the base's long-horizon behavior is kept.
  - A badly transferred residual can do only bounded harm.
  - The action stays near what π_real was trained on. VisualMimic's μ ± 1.64σ clip (§8.2) is the same idea.
- **Initialize near zero.** `action_head_std=0.01` ([residual.py:79](../src/models/residual.py#L79)) makes the initial policy equal the base.
- **On the real robot:**
  - Ramp α from 0 (base only) to 0.05, then 0.1, comparing success at each step.
  - Clip the residual norm per step.
  - Log |Δ| in sim and real. Much larger values on the real robot mean out-of-distribution inputs.
- **Evaluate on Table II's Part and Obs grids** (10 trials each), base alone vs. base + residual.

---

## 4. Options in detail

### A. Offline residual distillation (do first)

This is the author's "DAgger on the synthetic part of the dataset", done offline so π_real never has to run in IsaacGym.

1. **Collect states.** Run a policy in IsaacGym, state-only and fast, that strays the way a student would: the teacher with action noise, or π_base alone. Save rollouts as pkl; [rollout.py](../src/eval/rollout.py) stores `robot_states` and `parts_poses`. The goal is to cover off-nominal states, not just the teacher's clean trajectories.
2. **Render offline** with `isaac_lab_rerender.py` and `-dr`, using the same settings as π_real's training data. Setup is in [src/sim2real/readme.md](../src/sim2real/readme.md); Isaac Lab needs its own Python 3.10 conda env.
3. **Label (inference only).** Along each trajectory:
   - Query π_real every Ta steps on the rendered frame and take its chunk as `a_base,t` for each step.
   - Label = `teacher.correct_action(state, a_base,t) − a_base,t` ([residual_diffusion.py:232](../src/behavior/residual_diffusion.py#L232)).
   - Store π_real's encoder features.
4. **Train** the residual MLP with MSE ([`ResidualPolicy.bc_loss`](../src/models/residual.py#L164)). Minutes to hours (est.).
5. **Evaluate.** Check label error on held-out trajectories, then go to the real robot with the α ramp (§3.3). There's no closed-loop sim evaluation until the §5 env exists.

**Fastest variant:** skip steps 1–2 and label the already-rendered dataset π_real was trained on. That covers only the teacher's own states, so it does nothing for distribution shift.

**Labels:**

| | (a) Teacher's residual applied to the base action | (b) Full teacher action − base action |
|---|---|---|
| Label | `teacher.correct_action(obs, a_base) − a_base` | `teacher.action(obs) − a_base` |
| Pro | Always small and local, matches α = 0.1 | Uses the teacher's full behavior |
| Con | The teacher's residual was trained on π_base's actions, so `a_base` from π_real is off its training distribution | Large whenever π_real is in a different mode or chunk phase, so no longer a local correction |

Start with (a). Clip labels, or drop samples with large labels.

**Limits:**
- **Not true DAgger.** The states come from a proxy policy, not from π_real + residual. This is closer to DART (Laskey et al. 2017, noise injected into the expert; unrelated to the DART teleop system in the paper). The proxy's deviations may not match π_real's.
- **Capped at the teacher.**
- **Privileged-information gap.** When the hole is occluded, the teacher still knows the offset but the image doesn't show it, so the residual learns an averaged correction.

### B. Online DAgger residual

**Principle.** BC on the teacher's states compounds errors once the student drifts off them: roughly T² growth over horizon T, vs. roughly T for DAgger (Ross et al. 2011). DAgger fixes this by labeling the states the learner itself visits:

```
for iter:
    roll out N envs; at each step:
        a_base = π_real.action(images)            # chunked, every Ta steps
        Δ      = π_res(features, proprio, a_base)
        label  = teacher_correction(state, a_base)  # label (a) or (b) from option A
        execute the teacher action with prob. β, else a_base + α·Δ
        store (features, proprio, a_base, label)   # keep failed episodes too
    aggregate into D; train π_res with MSE; decay β
```

- **Prerequisite:** a sim where π_real works closed loop (§5, or a fix from §6).
- **Reusable from [dagger.py](../src/train/dagger.py):**
  - Image-mode env that still returns `parts_poses` ([dagger.py:102-121](../src/train/dagger.py#L102-L121)).
  - β mixing ([dagger.py:307-369](../src/train/dagger.py#L307-L369)). β is the probability the teacher drives. It drops by 0.1 when success exceeds 0.8× the first iteration's.
  - Teacher correction of a given action (`correct_student_action_only`, [dagger.py:352](../src/train/dagger.py#L352)).
- **Changes needed:**
  - dagger.py retrains the whole student diffusion policy (`student.compute_loss`, [dagger.py:574](../src/train/dagger.py#L574)); train only the residual MLP instead.
  - It keeps only successful episodes ([dagger.py:415](../src/train/dagger.py#L415)); keep failures, since pre-failure states matter most.
  - Default `beta_min: 0.5` ([base_dagger.yaml](../src/config/base_dagger.yaml)) never lets the learner drive alone; lower it.
- **Cost (est.):** the paper's DAgger beats BC after ~10–20k gradient steps and ~800–1.5k rollouts (App. IX-B). 1000 episodes × 700 steps ≈ 700k rendered frames: ~2 h at 100 fps, ~10 h at 20 fps.
- **Why a residual and not the paper's DP-DAgger:** the paper's DP-DAgger retrains the full chunked student and plateaus at 90% (one leg) and 71% (round table). The paper attributes this to open-loop chunks. A per-step residual targets exactly that.

### C. Asymmetric-critic PPO residual (rejected)

**Idea.** The actor sees image features and the critic sees privileged state (`robot_state, parts_poses, a_base`). The critic makes the sparse-reward value estimate easy, and the actor learns corrections from what the cameras show. It can go past the teacher and handle occlusion.

**Why rejected:**
- ResiP needed ~75M environment steps (App. X-A). With per-step rendering that is 200+ h at 100 fps (est.).
- IsaacGym images are unusable for π_real (§1.2).

**If RL in sim is wanted later** (after the §5 env exists), use an off-policy, ResFiT-style learner with the same privileged critic. ResFiT needed ~200× fewer env steps than a PPO residual on BoxCleanup (§8.1). That is unverified on 700-step tasks.

Implementation notes, if revived:
- [`ResidualPolicy`](../src/models/residual.py#L67) feeds the same `nobs` to actor and critic. Split it into `actor_obs` and `critic_obs`, and bootstrap GAE with `critic_obs` ([residual_ppo.py:811](../src/train/residual_ppo.py#L811)).
- Store features, not images: 1024 envs × 700 steps is ~216 GB of images vs. ~0.7 GB of features.
- Warm start:
  - Initialize the actor from A or B.
  - Reset exploration noise with `actor.residual_policy.pretrained_logstd`.
  - Warm up the critic with the actor frozen.

### D. ResFiT residual on π_real (real robot)

The author's second suggestion: freeze π_real and train a new residual directly on the robot with off-policy RL.

1. **Networks:**
   - Actor: `[features, proprio, a_base] → Δ`, every step. Initialize from option A.
   - Critic: scores the full action `a_base + Δ`. Use an ensemble with LayerNorm.
   - No privileged state on the real robot, so actor and critic see the same inputs.
2. **Buffers:** keep real demos in an offline buffer. Each batch is 50% demos, 50% online data.
3. **Warm-up:** roll out π_real with small noise to fill the buffer.
4. **Loop:**
   - The robot runs an episode.
   - The operator labels success or failure; reward 1 on the last step of a success.
   - The operator resets the scene.
   - A separate learner process updates continuously: UTD ≈ 4, 3-step returns, delayed actor updates, target smoothing.
5. **Safety:** small α, residual clip, force/torque and workspace limits.
6. **Evaluation:** A/B with matched initial conditions (Part/Obs grids).

**Cost:**
- **New code:** there is no off-policy learner or real-robot training loop in the repo.
- **Robot time (est.):** a one-leg episode is up to 700 steps (~70 s at 10 Hz), vs. ResFiT's ~7–13 s average per episode. 343 episodes ≈ 6–7 h of execution alone, plus resets.

### E. State teacher + real-world pose estimation

Skip the vision student entirely: feed real-world part poses to the existing teacher (π_base + π_res).

**Pose estimators:**
- **AprilTag:** FurnitureBench's original real setup, via [perception/apriltag.py](../furniture-bench/furniture_bench/perception/apriltag.py) and `Furniture.start_detection()` / `get_parts_poses()` ([furniture.py:179](../furniture-bench/furniture_bench/furniture/furniture.py#L179)). Needs tags on the parts and camera calibration ([calibration.py](../furniture-bench/furniture_bench/scripts/calibration.py)).
- **FoundationPose:** no tags. Uses the part meshes already in the repo (the `.obj`s converted to USD for rendering). Needs RGB-D, the mesh and a first-frame mask, e.g. from SAM, then tracks frame to frame. These requirements are from memory, not checked against the paper.

**Issues to handle:**
1. **Frame.** Supply poses of all parts plus the obstacle in the teacher's frame (§1.2). Calibration error becomes position error. The obstacle and unused legs don't move within an episode: measure once, or place them at fixed spots and feed constants.
2. **Accuracy.** Insertion needs mm-level precision. Measure the error on these white, textureless 3D-printed parts.
3. **Symmetry.** The leg is a cylinder, so rotation about its own axis is unobservable and the quaternion may jump. Canonicalize that angle, or randomize it in training so the teacher ignores it.
4. **Occlusion.** Once grasped, the leg is mostly hidden by the gripper. After a stable grasp, compute the leg pose as end-effector pose × the in-hand offset measured at grasp time.
5. **The teacher has only seen perfect poses.** Fine-tune π_res briefly in sim with pose noise matching the measured error, plus occasional lag or dropout.

**Remaining risk:** π_res was trained on IsaacGym contact physics and would run on the real robot directly. The paper never deploys an RL-trained policy without distillation.

**Validation:**
1. Measure accuracy. Hold the leg with the robot at a known pose (forward kinematics + grasp) and compare. Also check the static tabletop.
2. Run the teacher on the robot and log which stage fails: Corner, Grasp, Insert or Screw.
3. If failures are in insertion, do the noise fine-tune (issue 5).

### F. Real-only vision BC + ResFiT

Skip all sim stages: train a vision BC policy on real demos only, then train a ResFiT residual on the robot (option D's recipe).

- **Base level:** in Table II, 40 Real-Only completes 2/10 (Part) and 3/10 (Obs).
- **Reference gains:** ResFiT went from 14% to 64% and from 23% to 64% on its own tasks (§8.1).
- **Cost:** robot time and an operator; no sim compute.

### G. Cut existing training budgets

The budgets are caps, not requirements:

| Policy | Cap | Note |
|---|---|---|
| π_res | 500M env steps (Tab. VI) | The paper reaches ~85% on one leg at ~75M (App. X-A) |
| π_base | 400k gradient steps (Tab. III) | |
| π_real | 500k gradient steps (Tab. X) | |

Evaluate checkpoints along the way (wandb success curves) and stop at the plateau.

---

## 5. A closed-loop RGB sim environment (needed by B, and by C if revived)

π_real must see images like its Isaac Lab training renders. Two ways:

| | Full port to Isaac Lab | IsaacGym physics + Isaac Lab render server (recommended) |
|---|---|---|
| How | Rewrite [furniture_rl_sim_env.py](../furniture-bench/furniture_bench/envs/furniture_rl_sim_env.py) (~2000 lines: diffIK, force-based randomization, obstacle, reward) in Isaac Lab | Each step, IsaacGym steps physics and sends joint angles and part poses to an Isaac Lab process, which sets them and renders. This is `isaac_lab_rerender.py`'s pose-then-render, made online |
| Teacher | Physics changes; re-verify, maybe fine-tune π_res | Unchanged |
| Rendering | Must match π_real's training settings | Identical to π_real's training pipeline |
| Effort | Days to weeks (est.) | Inter-process glue (socket or shared memory) between two conda envs |
| Cost | GPU memory for Isaac Sim | GPU memory for both simulators |

**Gate:** π_real's closed-loop success in the new env should approach its real-world level, not 0%, before building B on it.

**Hardware note:** on an 8 GB laptop GPU, Isaac Sim is at its minimum spec, so expect only a few envs.

---

## 6. Diagnosing π_real's 0% under IsaacGym cameras

An exact 0% is suspicious for a pure appearance gap; rule out pipeline bugs first (about an hour):

1. **Same state, side by side.** Compare an IsaacGym frame, the Isaac Lab render and a real image. Check:
   - **Wrist camera flip.** The renderer has `--flipped-wrist-camera` ([isaac_lab_rerender.py:57](../src/sim2real/isaac_lab_rerender.py#L57)).
   - Crop and resolution: which of `resize` / `resize_crop` is applied to which camera.
   - RGB/BGR channel order.
2. **Failure stage.** If the robot doesn't even push the tabletop into the corner, suspect the interface (images, proprio format, controller). If it fails only at insertion, suspect appearance.
3. **Offline action check.** Feed π_real the Isaac Lab render and the IsaacGym frame of the same state and compare its actions. A large gap confirms the render gap.

If it turns out to be a bug, IsaacGym closed loop works and option B becomes cheap without §5.

---

## 7. Suggested order

1. **Now, in parallel:** G (stop runs at their plateau) and the §6 diagnostics. §6 decides whether §5 is needed.
2. **E as a quick check**, if a pose estimator is available. It's independent of π_real and needs little or no training.
3. **A**, then the real robot with the α ramp on the Part/Obs grids.
4. **If A isn't enough:**
   - D on the robot, with the actor initialized from A, or
   - the §5 env (or the §6 fix), then B.
5. **F** only if the sim pipeline is dropped.

---

## 8. Related work

### 8.1 ResFiT

Ankile, Jiang, Duan, Shi, Abbeel, Nagabandi, 2025, [arXiv:2509.19301](https://arxiv.org/abs/2509.19301). Read from the v2 HTML; parts were only summarized.

- **Setup:** frozen chunked BC base (ACT on the real robot; images + proprio), per-step residual, `a = a_base + a_res`.
- **Algorithm:** off-policy, DDPG/TD3-style.
  - Critic ensemble with LayerNorm.
  - n = 3 returns; UTD ≈ 4 captures most of the gain.
  - Delayed actor updates, target smoothing.
  - 50/50 demo/online batches.
  - Shallow ViT encoder with DrQ random-shift augmentation.
- **Reward:** sparse 0/1. In the real world, an operator labels success and resets the scene.
- **Real-world results** (Vega humanoid, dexterous hands):
  - WoollyBallPnP: 14% → 64% in 134 episodes (~15 min of execution).
  - PackageHandover: 23% → 64% in 343 episodes (~76 min).
  - Each base used ~900–1000 demos.
- **Sim:** ~200× fewer env steps than a PPO residual on BoxCleanup (~200k vs. ~40M).
- **Not reported in the parts read:** GPU type or training wall-clock.

### 8.2 VisualMimic

Yin, Ze, Yu, Liu, Wu, 2025, [arXiv:2509.20322](https://arxiv.org/abs/2509.20322). Visual humanoid loco-manipulation on a Unitree G1, trained in sim and transferred zero-shot.

- **Two levels:**
  - Low level: a keypoint tracker.
  - High level: a keypoint generator that takes depth images.
- Sec. III and the first half of Sec. IV of v2 were read in full; the rest only in summary.

**Same as options A/B.** Both levels use a privileged-state teacher trained with PPO, distilled with DAgger into a student that uses onboard sensing only:
- High level: object state → depth + proprio (Sec. III-B).
- Low level: future reference motion + contact forces → proprio + keypoint commands (Sec. III-A).

They avoid visual RL for the reasons in option C: *"Directly training such a keypoint generator with visual RL, however, is highly inefficient"*.

**Not in VisualMimic:** RL on the vision student, or an asymmetric actor-critic (option C).

| | VisualMimic | This doc |
|---|---|---|
| What the student learns | A full policy, distilled from scratch | A small residual on a frozen BC policy |
| How policies combine | Hierarchical (keypoint commands → tracker) | Additive (`a_base + α·Δ`) |
| Where the teacher comes from | Pure RL, no demos | BC on ~50 demos, then residual RL |
| Visual input | Depth only (~80×45); RGB rejected for its sim-to-real gap | RGB, front + wrist |
| Sim-to-real | Random masking, ±5° camera rotation, filtering of real depth | Visual randomization in rendering + co-training with real demos |
| Real data | None (zero-shot) | Yes |

**Same idea as §3.3.** VisualMimic clips the high-level output to μ ± 1.64σ of the tracker's input statistics, keeping commands inside what the low level was trained on. Without the clip, RL exploration leaves the feasible command range and training destabilizes (Sec. III-C).

**Worth borrowing:**
1. **Depth as a residual input** (row in §3.2).
2. **Random occlusion masks in training.**
   - With 20% probability, a fixed mask.
   - With 10% probability each, up to six rectangles (white/black/gray, up to 30×30 px).
   - They report unstable real-robot behavior without masking (Sec. III-D).
3. **Noise on the downstream module's input.** They scale tracker commands by U(0.5, 1.5). Our analog: perturb `a_base` while training the residual, so it sees the varied base errors it may meet on the real robot.

**Not stated in the parts read:** their DAgger details (β mixing, loss).
