"""Per-episode statistics of one_leg rollouts, to see how far a policy gets in the task.

Reads rollout pickles saved by `src.eval.evaluate_model --save-rollouts [--save-failures]` (or the state
rollouts that produced D_synth) and prints one line per episode. Used in
docs/5b_PI_REAL_SIM_EVAL_ANALYSIS_ZH.md.

    python scripts/analyze_one_leg_rollouts.py summary <dir> [<dir> ...]
    python scripts/analyze_one_leg_rollouts.py phases  <dir> [<dir> ...] [--reference <demo dir>]
    python scripts/analyze_one_leg_rollouts.py release <dir> [<dir> ...]

Every <dir> is searched recursively for .pkl files (success/ and failure/ alike).

summary  motion and part displacement: episode length, reward, end-effector travel and height range,
         gripper range, mean commanded step, max displacement of each part.
phases   tabletop push and leg pickup: when the tabletop stops moving and where it ends up, gripper
         closings, how high and far the target leg moved, and the step it was lifted.
release  the first gripper-open command after the leg is lifted: where the leg is relative to the
         nearest tabletop hole, its tilt, how many open commands follow, and whether it ever sits in a hole.

Conventions: parts_poses are in the AprilTag frame, whose z axis points DOWN (a lifted part has a smaller
z). Part 0 is the tabletop, part 4 the leg that one_leg assembles. The last action dim is the gripper
command (>= 0 close, < 0 open).
"""

import argparse
import glob
import gzip
import lzma
import pickle
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

TOP, LEG = 0, 4
LIFT_M = 0.03  # leg counts as lifted once it is this much above its start
TABLETOP_SETTLED_M = 0.005  # tabletop "done" once it stays within this of its final pose
# Leg minus tabletop (cm, xy) when a leg sits in one of the four corner holes, from the synth demos
HOLES_CM = np.array([[sx * 5.5, sy * 5.7] for sx in (1, -1) for sy in (1, -1)])
SEATED_XY_CM = 0.5  # within this of a hole ...
SEATED_Z_CM = -5.8  # ... and lower than this (leg minus tabletop z, z down): the leg is in the hole


def load(path: str) -> dict:
    opener = lzma.open if path.endswith(".xz") else gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as f:
        return pickle.load(f)


def episode_files(d: str, max_eps=None):
    files = sorted(glob.glob(f"{d}/**/*.pkl*", recursive=True))
    return files[:max_eps] if max_eps else files


def parts(ep) -> np.ndarray:
    obs = ep["observations"]
    return np.array([o["parts_poses"] for o in obs]).reshape(len(obs), -1, 7)


def lift_step(leg: np.ndarray):
    lifted = np.where(leg[0, 2] - leg[:, 2] > LIFT_M)[0]  # z points down
    return int(lifted[0]) if len(lifted) else None


def tabletop_yaw_dev(quat_xyzw) -> float:
    """Tabletop yaw (deg) relative to its nominal orientation, wrapped to [-180, 180)."""
    yaw = np.degrees(R.from_quat(quat_xyzw).as_euler("xyz")[..., 2])
    return float((yaw + 360) % 360 - 180)


# ---------------------------------------------------------------------------------------------- summary


def cmd_summary(args):
    for d in args.dirs:
        files = episode_files(d, args.max_eps)
        print(f"== {d}  ({len(files)} eps)")
        for f in files:
            ep = load(f)
            obs = ep["observations"]
            T = len(obs)
            rs = np.array([o["robot_state"]["ee_pos"] for o in obs])
            gw = np.array([o["robot_state"]["gripper_width"] for o in obs]).ravel()
            act = np.array(ep["actions"])
            disp = np.round(np.abs(parts(ep)[:, :, :3] - parts(ep)[0, :, :3]).max(axis=0).max(axis=1) * 100, 1)
            print(
                f"T={T} rew={np.sum(ep['rewards']):.0f} ee_travel={np.linalg.norm(np.diff(rs, axis=0), axis=1).sum():.2f}m "
                f"ee_z[min,max]=[{rs[:, 2].min():.3f},{rs[:, 2].max():.3f}] grip[min,max]=[{gw.min():.3f},{gw.max():.3f}] "
                f"|dpos|mean={np.linalg.norm(act[:, :3], axis=1).mean() * 100:.2f}cm "
                f"grip_act[min,max]=[{act[:, -1].min():.2f},{act[:, -1].max():.2f}] part_max_disp_cm={disp}"
            )


# ---------------------------------------------------------------------------------------------- phases


def phase_stats(path: str) -> dict:
    ep = load(path)
    P = parts(ep)
    gw = np.array([o["robot_state"]["gripper_width"] for o in ep["observations"]]).ravel()
    top, leg = P[:, TOP], P[:, LEG]
    t_lift = lift_step(leg)
    tref = t_lift if t_lift is not None else len(P) - 1
    # Tabletop done: first step after which it stays within TABLETOP_SETTLED_M of its pose at tref
    dist = np.linalg.norm(top[: tref + 1, :2] - top[tref, :2], axis=1)
    far = np.where(dist > TABLETOP_SETTLED_M)[0]
    t_top = int(far[-1] + 1) if len(far) else 0
    # Gripper closings: open (> 5.5 cm) -> closed (< 4 cm), including closings while pushing the tabletop
    state, n_close = "open", 0
    for g in gw:
        if state == "open" and g < 0.04:
            n_close, state = n_close + 1, "closed"
        elif state == "closed" and g > 0.055:
            state = "open"
    return dict(
        t_top=t_top,
        t_lift=t_lift,
        xy=top[tref, :2] * 100,
        yaw=tabletop_yaw_dev(top[tref, 3:]),
        n_close=n_close,
        leg_lift=(leg[0, 2] - leg[:, 2]).max() * 100,
        leg_xy=np.linalg.norm(leg[:, :2] - leg[0, :2], axis=1).max() * 100,
    )


def cmd_phases(args):
    if args.reference:
        S = [phase_stats(f) for f in episode_files(args.reference, args.reference_eps)]
        tt = np.array([s["t_top"] for s in S])
        tl = np.array([s["t_lift"] for s in S if s["t_lift"] is not None])
        xy = np.array([s["xy"] for s in S])
        yw = np.abs([s["yaw"] for s in S])
        nc = np.array([s["n_close"] for s in S])
        print(f"== reference {Path(args.reference).name}: {len(S)} eps")
        print(
            f"  tabletop done @ median {np.median(tt):.0f} (p90 {np.percentile(tt, 90):.0f}) | "
            f"leg lift @ median {np.median(tl):.0f} (p90 {np.percentile(tl, 90):.0f}), lifted in {len(tl)}/{len(S)}"
        )
        print(f"  tabletop xy at lift: mean {np.round(xy.mean(0), 1)} std {np.round(xy.std(0), 1)} | "
              f"|yaw| median {np.median(yw):.1f}, max {yw.max():.1f}")
        print(f"  grasp attempts before/incl. lift: median {np.median(nc):.0f}")
    for d in args.dirs:
        files = episode_files(d, args.max_eps)
        print(f"== {Path(d).name}: {len(files)} eps")
        for f in files:
            s = phase_stats(f)
            print(
                f"  tabletop done @ {s['t_top']:>4} -> xy {np.round(s['xy'], 1)} yaw {s['yaw']:6.1f} | "
                f"grasp attempts {s['n_close']:2d} | leg lifted {s['leg_lift']:4.1f}cm, slid {s['leg_xy']:4.1f}cm | "
                f"lift @ {s['t_lift']}"
            )


# ---------------------------------------------------------------------------------------------- release


def release_stats(path: str):
    ep = load(path)
    P = parts(ep)
    grip = np.array(ep["actions"])[:, -1]
    top, leg = P[:, TOP], P[:, LEG]
    t_lift = lift_step(leg)
    if t_lift is None:
        return None
    rel = (leg[:, :3] - top[:, :3]) * 100  # leg minus tabletop, cm
    to_hole = np.min(np.linalg.norm(rel[:, None, :2] - HOLES_CM[None], axis=2), axis=1)
    after = np.arange(len(P)) > t_lift
    seated = np.where(after & (to_hole < SEATED_XY_CM) & (rel[:, 2] > SEATED_Z_CM))[0]
    opens = [t for t in range(t_lift + 1, len(grip)) if grip[t] < 0 <= grip[t - 1]]
    s = dict(t_lift=t_lift, t_open=None, n_open=len(opens), seated=int(seated[0]) if len(seated) else None,
             success=bool(np.sum(ep["rewards"]) > 0), end_to_hole=to_hole[-1], end_z=rel[-1, 2])
    if opens:
        t = opens[0]
        axes = R.from_quat(leg[t, 3:]).as_matrix()
        # The leg's long axis is one of its local axes; take the one closest to vertical
        tilt = np.degrees(np.arccos(np.clip(np.max(np.abs(axes[2, :])), 0, 1)))
        s.update(t_open=t, to_hole=to_hole[t], z=rel[t, 2], tilt=tilt)
    return s


def cmd_release(args):
    for d in args.dirs:
        files = episode_files(d, args.max_eps)
        S = [s for s in (release_stats(f) for f in files) if s]
        n_seated = sum(s["seated"] is not None for s in S)
        print(f"== {Path(d).name}  ({len(files)} eps, {len(S)} lifted, {n_seated} seated in a hole)")
        for s in S[: args.show]:
            head = f"  lift@{s['t_lift']:4d} "
            if s["t_open"] is None:
                print(head + f"never opened | success {s['success']}")
                continue
            seat = f"seated@{s['seated']}" if s["seated"] is not None else \
                f"never seated (ends {s['end_to_hole']:.1f} cm from a hole, z {s['end_z']:.1f})"
            print(
                head + f"first open@{s['t_open']:4d} (+{s['t_open'] - s['t_lift']:3d}) | "
                f"leg xy to nearest hole {s['to_hole']:5.1f} cm, leg-top z {s['z']:5.1f} cm, tilt {s['tilt']:4.1f} deg | "
                f"opens after lift {s['n_open']:2d} | {seat} | success {s['success']}"
            )
        rel = [s for s in S if s["t_open"] is not None]
        if rel:
            a = np.array([[s["to_hole"], s["z"], s["tilt"], s["n_open"], s["t_open"] - s["t_lift"]] for s in rel])
            print(
                f"  -> median: xy to hole {np.median(a[:, 0]):.1f} cm, z {np.median(a[:, 1]):.1f} cm, "
                f"tilt {np.median(a[:, 2]):.1f} deg, opens {np.median(a[:, 3]):.0f}, lift->open {np.median(a[:, 4]):.0f} steps"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, fn in [("summary", cmd_summary), ("phases", cmd_phases), ("release", cmd_release)]:
        p = sub.add_parser(name)
        p.add_argument("dirs", nargs="+", help="Folders searched recursively for rollout .pkl files")
        p.add_argument("--max-eps", type=int, default=None, help="Read at most this many episodes per folder")
        p.set_defaults(fn=fn)
        if name == "phases":
            p.add_argument("--reference", default=None, help="Demo folder to print reference medians for")
            p.add_argument("--reference-eps", type=int, default=60)
        if name == "release":
            p.add_argument("--show", type=int, default=25, help="Episodes printed per folder")
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
