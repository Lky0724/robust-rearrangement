# π_real real-robot rollouts (2026-12-10 and 2026-12-11)

Two policies, both co-trained on real and synthetic demos:

| Task | Checkpoint | Rollouts | Logs and videos |
|---|---|---|---|
| one_leg (full task) | `outputs/2026-11-30/13-52-38.141960/models/cotrain-real45-synth488-bf16/actor_chkpt_4999.pt` (45 real + 488 synthetic demos) | 21 on 2026-12-10, 10 on 2026-12-11 | `data/eval/real/one_leg/4999/` (its `old/` and `temporal_ensembling/` subdirectories are not counted) |
| one_leg_insert_screw (starts with the leg in the hand above the hole) | `outputs/2026-12-09/15-58-21.976803/models/cotrain-olis-real45-synth447-bf16/actor_chkpt_3749.pt` (45 real + 447 synthetic insert-and-screw segments) | 30 on 2026-12-11 | `data/eval/real/one_leg_insert_screw/3749/` |

- The failure stage is taken from the video file names (`_fail_corner` / `_fail_grasp` / `_fail_insert` / `_fail_screw`).
- Settings:
  - one_leg 2026-12-10 16:18:58: `--blend-steps 3` only.
  - All other rollouts: `--blend-steps 3 --prefetch --max_step_rot 18`.
  - one_leg_insert_screw: also `--start insert_screw` (fixed start pose plus ±2 cm, 5° noise; doc 5 §8.3).
- The fixture (the L-shaped frame the tabletop is pushed into) stayed in place on 2026-12-10. On 2026-12-11 it was moved, and in some rollouts rotated, between rollouts: for every one_leg rollout, and for one_leg_insert_screw from 15:57 on.

Doc 5d analyses why one_leg_insert_screw fails when the fixture moves.

## Success per stage

Each cell counts rollouts that completed that stage. Counts are cumulative: once a stage fails, the later stages count as failed.

**one_leg, checkpoint 4999**

| Rollouts | Corner | Grasp | Insert | Screw | Complete |
|---|:-:|:-:|:-:|:-:|:-:|
| 2026-12-10, fixture fixed (21) | 19/21 | 15/21 | 8/21 | 6/21 | 6/21 |
| 2026-12-10 without robot_error (20) | 19/20 | 15/20 | 8/20 | 6/20 | 6/20 |
| 2026-12-11, fixture moved (10) | 9/10 | 6/10 | 1/10 | 1/10 | 1/10 |
| All (31) | 28/31 | 21/31 | 9/31 | 7/31 | 7/31 |

Failures per stage:

| Failed at | Corner | Grasp | Insert | Screw | robot_error |
|---|:-:|:-:|:-:|:-:|:-:|
| 2026-12-10 | 2 | 4 | 7 | 1 | 1 |
| 2026-12-11 | 1 | 3 | 5 | 0 | 0 |

**one_leg_insert_screw, checkpoint 3749** (no Corner or Grasp stage: the leg starts in the hand)

| Rollouts | Insert | Screw | Complete |
|---|:-:|:-:|:-:|
| 15:22–15:29, fixture in place (7) | 0/7 | 0/7 | 0/7 |
| 15:35–15:56, fixture in place (14) | 8/14 | 8/14 | 8/14 |
| 15:57–16:04, fixture moved (8) | 0/8 | 0/8 | 0/8 |
| 16:32 (1) | 1/1 | 1/1 | 1/1 |
| All (30) | 9/30 | 9/30 | 9/30 |

All 21 failures are insertion failures (one of them ended as robot_error; its video is labelled insert).

**Insertion is the bottleneck for both policies**, and moving the fixture makes it worse:
- one_leg: of the rollouts that grasped the leg, 8 of 15 inserted it with the fixture fixed, but only 1 of 6 after it was moved.
- one_leg_insert_screw: 9 of 22 rollouts succeeded with the fixture in place, but none of the 8 after it was moved.

## Per-rollout log

- **Steps**: control steps at 10 Hz. The seconds in parentheses exclude the pauses during gripper actions.
- **Heights** are the gripper height above the table; positions are in the robot base frame.
- **Twists**: times the gripper held the leg over the hole (width about 3 cm) and turned it.
- **Empty grasp**: the gripper closed on nothing (width 0.0–0.1 cm).

### one_leg, 2026-12-10 (fixture fixed)

| Time | Result | Steps | Notes |
|---|---|---|---|
| 16:18:58 | ✅ success | 469 (47 s) | 2 twists. During the last turn back, joint 7 reached 2.53 rad/s, a Polymetis safety stop halted the robot (see doc 5b) |
| 17:05:38 | ❌ insert | 394 (39 s) | Released the leg over the hole at 10.3 cm. Empty grasp when it went back to twist: the leg was not standing in the hole |
| 17:06:51 | ❌ insert | 337 (34 s) | Released the leg over the hole at 8.9 cm; stopped by hand 4 s later |
| 17:08:44 | ✅ success | 656 (66 s) | 3 twists |
| 17:11:10 | ❌ grasp | 609 (61 s) | Empty grasp on the leg, but still lifted, moved over the hole and twisted nothing |
| 17:12:14 | ❌ corner | 377 (38 s) | Never closed the gripper; wandered around the tabletop |
| 17:15:32 | ❌ insert | 1506 (151 s) | Grasped the leg (2.9 cm) and released it over the hole at 7.9 cm, (63.7, 14.0) cm, as low as in the successful rollouts, but the leg did not go into the hole. Then 7 empty grasps over the hole, went back to where the leg had been, grasped nothing and twisted nothing again |
| 17:16:52 | ❌ grasp | 310 (31 s) | Partial grasp (1.8 cm; normally about 3 cm); released over the hole at 10.6 cm |
| 17:18:23 | ❌ grasp | 547 (55 s) | First grasp empty; second grasp got the leg (2.9 cm) and brought it to the hole. Went back for one twist; the leg ended up standing next to the hole, not in it |
| 17:20:43 | ❌ corner | 949 (95 s) | All 6 grasps on the tabletop were empty; the tabletop never reached the corner |
| 17:28:44 | ❌ insert | 393 (39 s) | Pushing the tabletop took 16 s (normally about 3 s). Released the leg over the hole at 10.5 cm, then stopped by hand |
| 17:30:52 | ✅ success | 779 (78 s) | 4 twists |
| 17:36:21 | ❌ insert | 2439 (244 s) | The leg went into the hole, but a finger knocked it over onto the tabletop during the first turn back (step 1348). Then 2 empty grasps and about 65 s hovering. It had also hovered about 65 s after pushing the tabletop |
| 17:38:15 | ❌ insert | 558 (56 s) | Released over the hole at 11 cm. Went back and held the leg once (2.7 cm), let go after 2.6 s, then 3 empty grasps |
| 17:49:41 | ✅ success | 440 (44 s) | 2 twists |
| 17:50:51 | ⚠️ robot_error | 313 (31 s) | After insertion, held the leg over the hole (2.9 cm). From step 305 all joint velocities are exactly 0: the connection to the robot dropped, not caused by the motion. Possibly the communication_constraints_violation seen earlier (non-real-time kernel) |
| 17:54:09 | ❌ screw | 1172 (117 s) | 2 twists; the second held the leg for 11 s before letting go. Then 3 empty grasps; screwing not finished |
| 17:55:46 | ✅ success | 501 (50 s) | 2 twists |
| 17:58:00 | ❌ grasp | 813 (81 s) | Grasped the leg (3.4 cm) but let go after lifting only to 5.8 cm. Empty grasp at another spot, then twisted nothing over the hole |
| 18:00:02 | ✅ success | 681 (68 s) | 4 twists |
| 18:02:00 | ❌ insert (recover) | 704 (70 s) | After release over the hole at 10 cm, the leg fell onto the tabletop. The policy went back to where the leg had been, grasped nothing, and twisted nothing over the hole |

### one_leg, 2026-12-11 (fixture moved between rollouts)

| Time | Result | Steps | Notes |
|---|---|---|---|
| 16:39:09 | ❌ insert | 250 (25 s) | Released the leg over the hole at 9.8 cm, (64.9, 13.8) cm; stopped by hand 2.5 s later |
| 16:40:19 | ❌ insert | 239 (24 s) | Released at 10.4 cm, (63.1, 11.2) cm |
| 16:41:45 | ❌ corner | 374 (37 s) | Never closed the gripper; wandered around the tabletop |
| 16:43:30 | ❌ grasp | 696 (70 s) | 5 empty grasps on the leg at about (33.7, 21.2) cm. After each one it lifted to about 8.5 cm, moved 7 cm away, opened and came back |
| 16:44:43 | ❌ grasp | 258 (26 s) | The log shows a 3.3 cm grasp (normally 2.9 cm) and the leg carried to the hole; released at 11.0 cm |
| 16:46:28 | ❌ insert | 238 (24 s) | Released at 9.5 cm, (62.6, 12.9) cm |
| 16:49:02 | ✅ success | 698 (70 s) | 4 twists; released the leg at 7.1 cm |
| 16:52:20 | ❌ grasp | 841 (84 s) | Empty grasp on the leg (0.0 cm), but still lifted it to 18 cm and went to the hole. Then 8 empty grasps over the hole |
| 16:53:32 | ❌ insert | 439 (44 s) | Grasped the leg (2.9 cm); 26 s from the grasp to the release (usually about 8 s); released at 10.7 cm |
| 16:54:40 | ❌ insert | 239 (24 s) | Released at 9.8 cm, (64.4, 12.4) cm |

### one_leg_insert_screw, 2026-12-11

**First release** is the step, gripper height and position where the policy first opened the gripper.

| Time | Result | Steps | First release | Notes |
|---|---|---|---|---|
| 15:22:47 | ⚠️ robot_error (insert) | 39 (4 s) | 38, 10.3 cm | Polymetis stopped the controller one step after the release |
| 15:24:08 | ❌ insert | 106 (11 s) | 43, 10.4 cm | |
| 15:25:13 | ❌ insert | 77 (8 s) | 31, 10.1 cm | At the release, the hole shows next to the leg in the wrist camera; the leg then falls onto the tabletop |
| 15:26:02 | ❌ insert | 78 (8 s) | 39, 11.1 cm | |
| 15:27:32 | ❌ insert | 96 (10 s) | 39, 10.5 cm | |
| 15:28:29 | ❌ insert | 161 (16 s) | 38, 10.5 cm | Then 1 empty grasp |
| 15:29:31 | ❌ insert | 82 (8 s) | 43, 10.4 cm | |
| 15:35:14 | ✅ success | 483 (48 s) | 32, 9.1 cm | 3 twists |
| 15:36:55 | ✅ success | 475 (48 s) | 40, 8.3 cm | 3 twists |
| 15:39:10 | ❌ insert | 229 (23 s) | 47, 9.4 cm | 1 twist, then stopped |
| 15:42:17 | ✅ success | 582 (58 s) | 43, 8.6 cm | 4 twists |
| 15:43:46 | ❌ insert | 188 (19 s) | 46, 8.8 cm | Then 1 grasp at 1.0 cm |
| 15:45:13 | ❌ insert | 76 (8 s) | 43, 9.3 cm | |
| 15:47:22 | ✅ success | 682 (68 s) | 37, 9.4 cm | 5 twists |
| 15:48:48 | ❌ insert | 210 (21 s) | 76, 9.2 cm | Then 1 grasp at 1.0 cm |
| 15:49:28 | ❌ insert | 89 (9 s) | 46, 9.1 cm | |
| 15:50:26 | ❌ insert | 71 (7 s) | 38, 9.3 cm | |
| 15:51:54 | ✅ success | 287 (29 s) | 39, 7.9 cm | 2 twists |
| 15:53:17 | ✅ success | 414 (41 s) | 46, 7.9 cm | 3 twists |
| 15:54:34 | ✅ success | 399 (40 s) | 51, 7.2 cm | 3 twists |
| 15:56:25 | ✅ success | 434 (43 s) | 40, 7.9 cm | 3 twists |
| 15:57:10 | ❌ insert | 80 (8 s) | 46, 9.4 cm | Fixture moved from here on |
| 15:57:46 | ❌ insert | 90 (9 s) | 39, 9.0 cm | |
| 15:58:50 | ❌ insert | 107 (11 s) | 43, 9.2 cm | Released at (65.9, 16.1) cm |
| 16:00:03 | ❌ insert | 217 (22 s) | 39, 9.5 cm | Released at (66.0, 18.2) cm; then 1 grasp at 1.1 cm |
| 16:00:47 | ❌ insert | 82 (8 s) | 44, 8.8 cm | Released at (65.0, 17.5) cm |
| 16:01:36 | ❌ insert | 102 (10 s) | 29, 8.9 cm | Released at (64.0, 10.0) cm |
| 16:03:49 | ❌ insert | 769 (77 s) | 46, 9.5 cm | Then 6 grasps at 0.6–1.2 cm over the hole |
| 16:04:36 | ❌ insert | 110 (11 s) | 55, 9.6 cm | |
| 16:32:42 | ✅ success | 354 (35 s) | 28, 7.8 cm | 3 twists |

## Common patterns

- **The policy releases the leg on a schedule, not once it is aligned.** one_leg_insert_screw opened the gripper 28–55 steps after the start in every rollout but one (15:48:48, step 76), successful or not. In the failures the leg was still beside the hole.
- **Failed insertions release the leg high.**
  - one_leg: 9.5–11.0 cm on 2026-12-11; 10–11 cm on 2026-12-10 (17:05:38, 17:16:52, 17:28:44, 17:38:15, 18:02:00).
  - one_leg_insert_screw: 8.8–11.1 cm.
  - Successful rollouts released at 7.1–8.4 cm for one_leg and 7.2–9.4 cm for one_leg_insert_screw.
  - Height alone does not decide it: 17:15:32 released at 7.9 cm, within the range of the successful rollouts, and still failed.
- **Moving the fixture breaks insertion.** For one_leg_insert_screw, the holes of all successful rollouts were within x 61.6–64.5 cm, y 12.1–14.0 cm (estimated from where the gripper re-grasped the leg to twist it). The offline tests in doc 5d show:
  - the wrist image sets the coarse target, but corrects little in the last centimetre;
  - the policy is also pulled about 30% toward a fixed robot-frame position.
- **The policy carries on after an empty grasp.** It sees only the current frame and has no memory, so after an empty grasp it still lifts, moves over the hole and twists: 17:11:10, 17:15:32, 17:58:00, 18:02:00 and 2026-12-11 16:52:20. On 2026-12-10 there were 35 empty grasps across the 21 rollouts, 6 of them on the tabletop in 17:20:43.
- **A fallen leg is never recovered.** The demos never show a fallen leg, so the policy does not pick it up again; it repeats the twisting motion or hovers (17:36:21, 18:02:00).
- **Successful rollouts used 2–5 twists.** They took 44–78 s for one_leg and 29–68 s for one_leg_insert_screw.
