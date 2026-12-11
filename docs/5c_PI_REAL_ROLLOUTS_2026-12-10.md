# π_real real-robot rollouts (2026-12-10, checkpoint 4999)

- Policy: `outputs/2026-11-30/13-52-38.141960/models/cotrain-real45-synth488-bf16/actor_chkpt_4999.pt` (Stage 5, co-trained on 45 real + 488 synthetic demos)
- Task: one_leg, 21 rollouts (the `.pkl` files and videos in `data/eval/real/one_leg/4999/`; its `old/` and `temporal_ensembling/` subdirectories are not counted)
- Failure stage taken from the video file names (`_fail_corner` / `_fail_grasp` / `_fail_insert` / `_fail_screw`)
- Settings:
  - 16:18:58: `--blend-steps 3` only
  - The other 20: `--blend-steps 3 --prefetch --max_step_rot 18`

## Success per stage

Each cell counts rollouts that completed that stage. Counts are cumulative: once a stage fails, the later stages count as failed.

| Rollouts | Corner | Grasp | Insert | Screw | Complete |
|---|:-:|:-:|:-:|:-:|:-:|
| All 21 | 19/21 | 14/21 | 8/21 | 6/21 | 6/21 |
| Without robot_error (20) | 19/20 | 14/20 | 8/20 | 6/20 | 6/20 |

Failures per stage:

| Failed at | Corner | Grasp | Insert | Screw | robot_error |
|---|:-:|:-:|:-:|:-:|:-:|
| Count | 2 | 5 | 6 | 1 | 1 |

The main bottlenecks are **grasping the leg (5)** and **the leg not staying in the hole after insertion (6)**.

## Per-rollout log

- **Steps**: control steps at 10 Hz. The seconds in parentheses exclude the pauses during gripper actions.
- **Heights** are the gripper height above the table.
- **Twists**: times the gripper held the leg over the hole (width about 3 cm) and turned it.
- **Empty grasp**: the gripper closed on nothing (width 0.1 cm).

| Time | Result | Steps | Notes |
|---|---|---|---|
| 16:18:58 | ✅ success | 469 (47 s) | 2 twists. During the last turn back, joint 7 reached 2.53 rad/s, a Polymetis safety stop halted the robot (see doc 5b) |
| 17:05:38 | ❌ insert | 394 (39 s) | Released the leg over the hole at 10.3 cm. Empty grasp when it went back to twist: the leg was not standing in the hole |
| 17:06:51 | ❌ insert | 337 (34 s) | Released the leg over the hole at 8.9 cm; stopped by hand 4 s later |
| 17:08:44 | ✅ success | 656 (66 s) | 3 twists |
| 17:11:10 | ❌ grasp | 609 (61 s) | Empty grasp on the leg, but still lifted, moved over the hole and twisted nothing |
| 17:12:14 | ❌ corner | 377 (38 s) | Never closed the gripper; wandered around the tabletop |
| 17:15:32 | ❌ grasp | 1506 (151 s) | Grasped the leg (2.9 cm) and released it over the hole. Then 7 empty grasps over the hole, went back to where the leg had been, grasped nothing and twisted nothing again |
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

## Common patterns

- **The policy carries on after an empty grasp.** It sees only the current frame and has no memory, so after an empty grasp it still lifts, moves over the hole and twists: 17:11:10, 17:15:32, 17:58:00 and 18:02:00. Across the 21 rollouts there were 35 empty grasps, 6 of them on the tabletop in 17:20:43.
- **Failed insertions mostly release the leg at 10–11 cm** (17:05:38, 17:16:52, 17:28:44, 17:38:15, 18:02:00). The successful rollouts released at 7.3–8.4 cm, so a high release usually leaves the leg not seated.
- **A fallen leg is never recovered.** The demos never show a fallen leg, so the policy does not pick it up again; it repeats the twisting motion or hovers (17:36:21, 18:02:00).
- **Successful rollouts used 2–4 twists** and took 44–78 s.
