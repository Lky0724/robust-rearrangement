"""
FR3 version of minimal.py (the original is left unchanged): rolls out π_real on the real robot.

Two processes, because no env has both stacks:

    # terminal 1 (resip env): the policy, on the GPU, stays loaded between trials
    python -m src.real.policy_server --wt-path <actor_chkpt_*.pt>
    # terminal 2 (polymetis-local env): meshcat
    meshcat-server
    # terminal 3 (polymetis-local env): the robot, one trial per run
    python -m src.real.minimal_fr3 --save_dir <eval-log-dir>          # dry run: arm holds still
    python -m src.real.minimal_fr3 --save_dir <eval-log-dir> -ex      # moves the robot

Changes from minimal.py; everything that reaches the policy matches teleop_sm_fr3.py, which
recorded D_real:
- The policy runs in src/real/policy_server.py (resip env); this script sends it the raw frames and
  the 14-d robot state each step over zmq and gets one action back. The image resizing and the
  state layout are the same as in minimal.py.
- Polymetis server address is an option (--server_ip, default localhost), not the authors' IP.
- DiffIKWrapper is built with the arguments the rdt lars-dev constructor requires.
- The gripper opens to 0.065 m, as in teleop (minimal.py: 0.08 m). The checkpoint's gripper-width
  range is 0 to 0.0652 m, so 0.08 m would be far outside what the policy has seen.
- The cameras are opened one by one by serial (enable_single_realsense), so wrist and front can't
  swap, with the fixed exposure/gain/white balance of src/real/camera_settings.py (minimal.py:
  auto exposure). Only the color frame is read; depth alignment is skipped.
- Strict --frequency loop (10 Hz) like teleop, which recorded D_real at 10 Hz. minimal.py had its
  precise_wait calls commented out and only slept 0.025 s between the actions of a chunk; on this
  machine that ran at about 22-23 Hz (2026-12-02), playing the 10 Hz motions 2.3x too fast, and the
  wrist (joint 7) tripped Polymetis' 2.51 rad/s velocity limit. --no_precise_wait restores it.
- Dry run (no -ex): neither the arm nor the gripper gets commands after homing; gripper toggles are
  only printed. (minimal.py still moved the gripper in a dry run.)
- --max_target_jump / --max_target_rot: when executing, pauses if a target is this far from the
  current tip pose in position or in orientation.
- When executing, the trial ends (outcome "robot_error") as soon as Polymetis no longer runs the
  joint impedance controller, e.g. after a safety-limit stop, instead of sending more targets.
- One trial per run: t = success, n = fail (both end the run and save a log), p = pause/resume,
  Ctrl-C = abort (log saved as "aborted"). The policy's queues and warm start are reset at start.
- Rotation 6D -> matrix in numpy (same convention as pytorch3d, which this env lacks).
- No CollectInferHelper (--log-ci) and no state-observation mode.
"""

import argparse
import pickle
import time
from datetime import datetime
from pathlib import Path

import meshcat
import numpy as np
import pyrealsense2 as rs
import scipy.spatial.transform as st
import torch
import zmq
from polymetis import GripperInterface
from rdt.common import mc_util
from rdt.common.demo_util import CollectEnum
from rdt.common.keyboard_interface import KeyboardInterface
from rdt.config.default_multi_realsense_cfg import get_default_multi_realsense_cfg
from rdt.image.factory import enable_single_realsense
from rdt.polymetis_robot_utils.interfaces.diffik import DiffIKWrapper
from rdt.polymetis_robot_utils.polymetis_util import PolymetisHelper

from src.real.camera_settings import COLOR_SETTINGS, apply_color_settings
from src.real.serials import FRONT_CAMERA_SERIAL, WRIST_CAMERA_SERIAL

parser = argparse.ArgumentParser()
parser.add_argument("-p", "--port_vis", type=int, default=6000)
parser.add_argument("--frequency", type=int, default=10)
parser.add_argument("--command_latency", type=float, default=0.01)
parser.add_argument("--save_dir", required=True, help="Each trial saves <save_dir>/<time>_<outcome>.pkl")
parser.add_argument("--server_ip", type=str, default="localhost")  # Polymetis server
parser.add_argument("--policy_port", type=int, default=5555)  # src.real.policy_server
parser.add_argument("-ex", "--execute", action="store_true", help="Send commands to the arm and gripper")
parser.add_argument("--no_precise_wait", action="store_true",
                    help="minimal.py's timing (sleep 0.025 s within a chunk, ~23 Hz here) instead of a strict --frequency loop")
parser.add_argument("--max_steps", type=int, default=0, help="End the trial (as fail) after this many steps; 0 = off")
parser.add_argument("--max_target_jump", type=float, default=0.08,
                    help="Pause if a target tip position is this far (m) from the current one; 0 = off")
# Teleop commands at most ~18 deg per step (0.32 rad at full twist), re-anchored to the measured pose
parser.add_argument("--max_target_rot", type=float, default=30.0,
                    help="Pause if a target orientation is this far (deg) from the current one; 0 = off")
args = parser.parse_args()

poly_util = PolymetisHelper()

GRIPPER_OPEN_WIDTH = 0.065  # teleop_sm_fr3.py; the policy's gripper-width range ends at 0.0652
GRASP_MARGIN = 0.02 - 0.001  # minimal.py: |gripper action| must exceed this to toggle
MIN_STEPS_BETWEEN_TOGGLES = 20  # minimal.py
GRIPPER_TOGGLE_PAUSE_S = 1.5  # minimal.py: the loop waits this long after each toggle
ROBOT_HOME = torch.Tensor([-0.0931, 0.0382, 0.1488, -2.3811, -0.0090, 2.4947, 0.1204])
KQ = torch.Tensor([150.0, 120.0, 160.0, 100.0, 110.0, 100.0, 40.0])
KQD = torch.Tensor([20.0, 20.0, 20.0, 20.0, 12.0, 12.0, 8.0])


def precise_wait(t_end: float, slack_time: float = 0.001, time_func=time.monotonic):
    t_wait = t_end - time_func()
    if t_wait > 0:
        if t_wait - slack_time > 0:
            time.sleep(t_wait - slack_time)
        while time_func() < t_end:
            pass


def convert_reference_frame_mat(pose_source_mat, pose_frame_target_mat, pose_frame_source_mat):
    # transform that maps from target to source (S = XT)
    target2source_mat = np.matmul(pose_frame_source_mat, np.linalg.inv(pose_frame_target_mat))
    # obtain source pose in target frame
    return np.matmul(target2source_mat, pose_source_mat)


def convert_tip2wrist(tip_pose_mat):
    tip2wrist_tf_mat = np.eye(4)
    tip2wrist_tf_mat[:-1, -1] = np.array([0.0, 0.0, -0.1034])
    tip2wrist_tf_mat[:-1, :-1] = st.Rotation.from_quat(
        [0.0, 0.0, 0.3826834323650898, 0.9238795325112867]
    ).as_matrix()
    return convert_reference_frame_mat(tip2wrist_tf_mat, np.eye(4), tip_pose_mat)


def convert_wrist2tip(wrist_pose_mat):
    wrist2tip_tf_mat = np.eye(4)
    wrist2tip_tf_mat[:-1, -1] = np.array([0.0, 0.0, 0.1034])
    wrist2tip_tf_mat[:-1, :-1] = st.Rotation.from_quat(
        [0.0, 0.0, -0.3826834323650898, 0.9238795325112867]
    ).as_matrix()
    return convert_reference_frame_mat(wrist2tip_tf_mat, np.eye(4), wrist_pose_mat)


def rot6d_to_matrix(d6: np.ndarray) -> np.ndarray:
    """pytorch3d.transforms.rotation_6d_to_matrix for one 6-vector: Gram-Schmidt, rows b1, b2, b3."""
    a1, a2 = d6[:3], d6[3:6]
    b1 = a1 / np.linalg.norm(a1)
    b2 = a2 - np.dot(b1, a2) * b1
    b2 = b2 / np.linalg.norm(b2)
    return np.stack([b1, b2, np.cross(b1, b2)], axis=0)


def action2pose_mat(action: np.ndarray) -> np.ndarray:
    """Policy action [tip pos, rot 6d, gripper] -> 4x4 tip target pose."""
    mat = np.eye(4)
    mat[:3, :3] = rot6d_to_matrix(action[3:9])
    mat[:3, 3] = action[:3]
    return mat


def read_rgb(pipe) -> np.ndarray:
    frames = pipe.wait_for_frames(100)
    return np.asanyarray(frames.get_color_frame().get_data()).copy()


class PolicyClient:
    def __init__(self, port: int):
        self.sock = zmq.Context().socket(zmq.REQ)
        self.sock.setsockopt(zmq.RCVTIMEO, 10_000)  # ms; fail instead of hanging if the server is gone
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.connect(f"tcp://127.0.0.1:{port}")

    def call(self, **msg) -> dict:
        self.sock.send(pickle.dumps(msg, protocol=4))
        try:
            reply = pickle.loads(self.sock.recv())
        except zmq.Again:
            raise RuntimeError("No reply from src.real.policy_server (is it running in the resip env?)")
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply


def main():
    dt = 1 / args.frequency
    policy = PolicyClient(args.policy_port)
    info = policy.call(cmd="info")
    print(f"Policy: {info}")
    assert info["observation_type"] == "image" and info["control_mode"] == "pos", info
    assert info["robot_state_dim"] == 16, "this script sends pos, quat, ee velocities and gripper width"
    policy.call(cmd="reset")

    # Robot
    robot = DiffIKWrapper(robot_home=None, Kq=None, Kqd=None, ip_address=args.server_ip)
    gripper = GripperInterface(ip_address=args.server_ip)
    gripper.goto(GRIPPER_OPEN_WIDTH, 0.05, 0.1, blocking=False)
    home = ROBOT_HOME + (2 * torch.rand(7) - 1) * np.deg2rad(5)
    robot.move_to_joint_positions(home)
    robot.start_joint_impedance(Kq=KQ, Kqd=KQD, adaptive=True)

    mc_vis = meshcat.Visualizer(zmq_url=f"tcp://127.0.0.1:{args.port_vis}")
    mc_vis["scene"].delete()

    # Cameras: one by one, as in teleop_sm_fr3.py
    rs_cfg = get_default_multi_realsense_cfg()
    ctx = rs.context()
    print(f"Cameras: front {FRONT_CAMERA_SERIAL}, wrist {WRIST_CAMERA_SERIAL}, {rs_cfg.WIDTH}x{rs_cfg.HEIGHT}")
    front_pipe = enable_single_realsense(FRONT_CAMERA_SERIAL, ctx, rs_cfg.WIDTH, rs_cfg.HEIGHT, rs_cfg.FRAME_RATE)
    time.sleep(1.0)
    wrist_pipe = enable_single_realsense(WRIST_CAMERA_SERIAL, ctx, rs_cfg.WIDTH, rs_cfg.HEIGHT, rs_cfg.FRAME_RATE)
    camera_settings = dict(
        front=apply_color_settings(front_pipe, COLOR_SETTINGS["front"], "front"),
        wrist=apply_color_settings(wrist_pipe, COLOR_SETTINGS["wrist"], "wrist"),
    )
    time.sleep(1.0)
    if (rs_cfg.WIDTH, rs_cfg.HEIGHT) != (640, 480):
        print(f"WARNING: cameras at {rs_cfg.WIDTH}x{rs_cfg.HEIGHT}, D_real was recorded at 640x480")

    def get_obs():
        wrist_mat = poly_util.polypose2mat(robot.get_ee_pose())
        tip_mat = convert_wrist2tip(wrist_mat)
        tip_pose = torch.cat(poly_util.mat2polypose(tip_mat), dim=-1)  # pos, quat xyzw
        q = robot.get_joint_positions()
        ee_vel = robot.robot_model.compute_jacobian(q) @ robot.get_joint_velocities()
        width = gripper.get_state().width
        robot_state = np.concatenate([tip_pose.numpy(), ee_vel.numpy(), [width]]).astype(np.float32)
        return dict(wrist=read_rgb(wrist_pipe), front=read_rgb(front_pipe), robot_state=robot_state), tip_mat

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    log = dict(args=vars(args), policy=info, camera_settings=camera_settings, home=home.numpy(),
               t=[], robot_state=[], action=[], new_chunk=[], infer_ms=[], toggles=[], pauses=[])

    keyboard = KeyboardInterface()
    gripper_open, last_grasp, last_toggle_step = True, -1.0, 0
    running, prev_pause_key = True, False
    act_step, iter_idx, n_late = 0, 0, 0
    precise = not args.no_precise_wait
    outcome = "aborted"
    mode = "EXECUTING" if args.execute else "DRY RUN (arm and gripper get no commands)"
    timing = f"strict {args.frequency} Hz" if precise else "minimal.py timing (no precise wait, ~23 Hz)"
    print(f"\n{mode}, {timing}. Keys: t success, n fail, p pause/resume. Ctrl-C aborts.\n")
    time.sleep(1.0)

    obs, tip_mat = get_obs()
    t_start = time.monotonic()
    try:
        while True:
            _, key = keyboard.get_action()
            if key == CollectEnum.SUCCESS:
                outcome = "success"
                break
            if key == CollectEnum.FAIL:
                outcome = "fail"
                break
            pause_key = key == CollectEnum.PAUSE_HOLD
            if pause_key and not prev_pause_key:
                running = not running
                print("Paused (p to resume)" if not running else "Resumed")
                log["pauses"].append((iter_idx, running))
            prev_pause_key = pause_key
            if not running:
                time.sleep(0.1)
                obs, tip_mat = get_obs()
                t_start = time.monotonic() - iter_idx * dt  # resume on a fresh schedule
                continue
            if args.max_steps and iter_idx >= args.max_steps:
                print(f"--max_steps {args.max_steps} reached")
                outcome = "fail"
                break

            t_cycle_end = t_start + (iter_idx + 1) * dt
            reply = policy.call(cmd="act", **obs)
            action = reply["action"]
            target_tip = action2pose_mat(action)

            # Safety checks, only when executing: in a dry run the arm stays put while the targets move on
            jump = np.linalg.norm(target_tip[:3, 3] - tip_mat[:3, 3])
            rot = np.degrees(st.Rotation.from_matrix(target_tip[:3, :3] @ tip_mat[:3, :3].T).magnitude())
            too_far = []
            if args.max_target_jump and jump > args.max_target_jump:
                too_far.append(f"{100 * jump:.1f} cm")
            if args.max_target_rot and rot > args.max_target_rot:
                too_far.append(f"{rot:.0f} deg")
            if args.execute and too_far:
                print(f"Step {iter_idx}: target {' and '.join(too_far)} from the current tip pose, "
                      "pausing (p to resume)")
                running = False
                log["pauses"].append((iter_idx, False, " and ".join(too_far)))
                continue
            if args.execute and not robot.is_running_policy():
                print(f"Step {iter_idx}: Polymetis is no longer running the impedance controller "
                      "(see the robot server's log, e.g. a safety-limit stop). Ending the trial.")
                outcome = "robot_error"
                break

            # Gripper: toggle on a sign flip, as in minimal.py
            grasp = float(action[-1])
            last_toggle_step += 1
            toggled = (np.sign(grasp) != np.sign(last_grasp) and abs(grasp) > GRASP_MARGIN
                       and last_toggle_step > MIN_STEPS_BETWEEN_TOGGLES)
            if toggled:
                verb = "close" if gripper_open else "open"
                if args.execute:
                    if gripper_open:
                        gripper.grasp(0.07, 70, blocking=False)
                    else:
                        gripper.goto(GRIPPER_OPEN_WIDTH, 0.05, 0.1, blocking=False)
                print(f"Step {iter_idx}: gripper {verb}" + ("" if args.execute else " (dry run: not sent)"))
                log["toggles"].append((iter_idx, verb))
                gripper_open, last_toggle_step, last_grasp = not gripper_open, 0, grasp

            if args.execute:
                robot.update_desired_ee_pose(convert_tip2wrist(target_tip), dt=dt)

            mc_util.meshcat_frame_show(mc_vis, "scene/target_pose_wrist", convert_tip2wrist(target_tip))
            mc_util.meshcat_frame_show(mc_vis, "scene/target_pose_tip", target_tip)
            mc_util.meshcat_frame_show(mc_vis, "scene/current_pose_tip", tip_mat)

            log["t"].append(time.monotonic())
            log["robot_state"].append(obs["robot_state"])
            log["action"].append(action)
            log["new_chunk"].append(reply["new_chunk"])
            log["infer_ms"].append(reply["infer_ms"])

            if toggled and args.execute:
                time.sleep(GRIPPER_TOGGLE_PAUSE_S)  # minimal.py: let the gripper finish
                t_cycle_end = time.monotonic() + dt
                t_start = t_cycle_end - (iter_idx + 1) * dt

            act_step += 1
            if precise:
                if time.monotonic() > t_cycle_end:  # late (usually an inference step): re-anchor, no burst
                    n_late += 1
                    t_start = time.monotonic() - (iter_idx + 1) * dt
                else:
                    precise_wait(t_cycle_end - args.command_latency)
            elif act_step < info["action_horizon"]:
                time.sleep(0.025)  # minimal.py's timing
            if act_step >= info["action_horizon"]:
                act_step = 0

            iter_idx += 1
            obs, tip_mat = get_obs()
            if precise:
                precise_wait(t_cycle_end)
    except KeyboardInterrupt:
        print("Ctrl-C")
    finally:
        log["outcome"] = outcome
        n = len(log["t"])
        if n > 1:
            steps_dt = np.diff(log["t"])
            chunk_ms = [m for m, c in zip(log["infer_ms"], log["new_chunk"]) if c]
            print(
                f"{n} steps, {outcome}. Step period median {1000 * np.median(steps_dt):.0f} ms "
                f"(p90 {1000 * np.percentile(steps_dt, 90):.0f}), chunk inference median "
                f"{np.median(chunk_ms):.0f} ms, gripper toggles {len(log['toggles'])}"
                + (f", late steps {n_late}" if precise else "")
            )
        path = save_dir / f"{datetime.now().strftime('%Y-%m-%dT%H:%M:%S')}_{outcome}.pkl"
        with open(path, "wb") as f:
            pickle.dump(log, f)
        print(f"Saved {path}")
        try:
            policy.call(cmd="reset")
        except RuntimeError as e:
            print(f"Policy reset failed: {e}")


if __name__ == "__main__":
    main()
