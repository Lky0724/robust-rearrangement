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
  Polymetis takes ~1.5 s to switch controllers after a stop, so a target check may pause the trial
  first: it then says if a joint was near its velocity limit, and the log records
  controller_stopped=True if the controller was gone when the trial ended.
- --max_step_rot (18 deg): the target sent each step is at most this rotation from the current tip
  orientation, as in teleop. The policy's targets are absolute and can run ahead of a lagging wrist
  (2026-12-10 16:18: 28 deg lead after releasing the leg, joint 7 at 2.53 rad/s, safety stop).
- One trial per run: t = success, n = fail (both end the run and save a log), p = pause/resume,
  Ctrl-C = abort (log saved as "aborted"). The policy's queues and warm start are reset at start.
- Video: every trial also saves <save_dir>/<time>_<outcome>.mp4 next to its .pkl (--no_video turns
  it off): wrist | front at 640x480 each, the frames the policy got, with a status bar and the
  front camera's 224x224 policy crop in yellow. Encoded to H.264 in a background thread, so the
  10 Hz loop doesn't wait for it. The gripper wait and manual pauses are recorded too (one frame
  per --frequency step, no policy calls), so the video plays in real time at --frequency fps.
- Gripper wait: like minimal.py, the loop stops for 1.5 s after each gripper toggle (arm held,
  no policy calls). --no_gripper_pause keeps the loop running instead, as teleop (which recorded
  the 15 steps after a toggle) and the sim did.
- Chunk smoothing is set on policy_server (--blend-steps, --prefetch). After a gripper wait or a
  pause this script asks it to drop a chunk predicted ahead (--prefetch), since that chunk saw the
  arm before the wait.
- --start insert_screw, for one_leg_insert_screw policies: after homing, the operator puts the leg in
  the open hand and presses Enter; the gripper closes (retried until the width says the leg is held),
  then the arm moves (Polymetis move_to_ee_pose, --start_move_s) to INSERT_SCREW_START (the demos'
  typical insertion start) plus --start_pos_noise / --start_rot_noise. The policy starts with the
  gripper closed. This setup also runs in a dry run. A warning is printed if
  the checkpoint's task doesn't match --start.
- Rotation 6D -> matrix in numpy (same convention as pytorch3d, which this env lacks).
- No CollectInferHelper (--log-ci) and no state-observation mode.
"""

import argparse
import os
import pickle
import queue
import threading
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
parser.add_argument("--max_step_rot", type=float, default=18.0,
                    help="Send at most this rotation (deg) from the current tip orientation per step, about the "
                         "same axis (teleop's per-step limit; D_real never exceeds 18.8). 0 = off")
parser.add_argument("--no_video", action="store_true", help="Don't save the camera video of the trial")
parser.add_argument("--no_gripper_pause", action="store_true",
                    help="Keep the loop running after a gripper toggle instead of minimal.py's 1.5 s wait")
parser.add_argument("--start", choices=["full", "insert_screw"], default="full",
                    help="full: start from home with the gripper open (one_leg). insert_screw: after homing, the "
                         "operator puts the leg in the hand, then the arm moves to the insertion start "
                         "(one_leg_insert_screw policies)")
parser.add_argument("--start_pos_noise", type=float, default=0.02,
                    help="--start insert_screw: uniform noise (m) per axis added to the nominal start position")
parser.add_argument("--start_rot_noise", type=float, default=5.0,
                    help="--start insert_screw: rotation noise (deg, up to this angle about a random axis)")
parser.add_argument("--start_move_s", type=float, default=4.0,
                    help="--start insert_screw: duration (s) of the move from home to the start")
parser.add_argument("--seed", type=int, default=None, help="Seed for the home and start noise (default: random)")
args = parser.parse_args()

poly_util = PolymetisHelper()

GRIPPER_OPEN_WIDTH = 0.065  # teleop_sm_fr3.py; the policy's gripper-width range ends at 0.0652
GRASP_MARGIN = 0.02 - 0.001  # minimal.py: |gripper action| must exceed this to toggle
MIN_STEPS_BETWEEN_TOGGLES = 20  # minimal.py
GRIPPER_TOGGLE_PAUSE_S = 1.5  # minimal.py: the loop waits this long after each toggle
ROBOT_HOME = torch.Tensor([-0.0931, 0.0382, 0.1488, -2.3811, -0.0090, 2.4947, 0.1204])
KQ = torch.Tensor([150.0, 120.0, 160.0, 100.0, 110.0, 100.0, 40.0])
KQD = torch.Tensor([20.0, 20.0, 20.0, 20.0, 12.0, 12.0, 8.0])
# Polymetis' own safety limits for the FR3 (fairo/polymetis/conf/robot_client/franka_hardware.yaml):
# exceeding one stops our controller (the trial then ends as robot_error)
JOINT_POS_UPPER = np.array([2.64, 1.68, 2.80, -0.26, 2.70, 4.41, 2.91])
JOINT_POS_LOWER = np.array([-2.64, -1.68, -2.80, -2.94, -2.70, 0.65, -2.91])
JOINT_VEL_LIMIT = np.array([2.075, 2.075, 2.075, 2.075, 2.51, 2.51, 2.51])
LEG_HELD_WIDTH = (0.023, 0.036)  # --start insert_screw: gripper width (m) that counts as holding the leg
# --start insert_screw: nominal tip pose (robot base frame, quaternion xyzw). Median position and mean
# orientation of the tip at the insertion mark (first step with skills == 1) of the 34 marked raw D_real
# demos, where the insert_screw cut starts. Those starts span x 52-65, y 10-19, z 11.5-22 cm and are
# within 10 deg (median) / 20 deg (max) of this orientation, which is tilted 15 deg from straight down.
INSERT_SCREW_START_POS = np.array([0.5895, 0.1424, 0.1820])
INSERT_SCREW_START_QUAT = np.array([-0.9890, -0.0711, -0.1252, 0.0329])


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


def wait_gripper_closed(gripper, timeout: float = 3.0, period: float = 0.1, n_stable: int = 3) -> list:
    """Polls the gripper width until it has moved in from open and then changed by less than 0.5 mm over
    n_stable periods, or until timeout. Polymetis' blocking=True only waits for the server to take the
    command, not for the fingers to stop. Returns the widths read (m); the last one is the result."""
    widths = [float(gripper.get_state().width)]
    t_end = time.monotonic() + timeout
    while time.monotonic() < t_end:
        time.sleep(period)
        widths.append(float(gripper.get_state().width))
        recent = widths[-(n_stable + 1):]
        if (len(recent) == n_stable + 1 and recent[-1] < GRIPPER_OPEN_WIDTH - 0.005
                and max(recent) - min(recent) < 0.0005):
            break
    return widths


def hand_over_leg(gripper) -> float:
    """--start insert_screw: the operator puts the leg in the open hand, Enter closes it. Repeats until
    the width says the leg is held. Returns the width (m)."""
    while True:
        input("\nPut the leg between the fingers as in the demos: hanging straight down, threaded end down, "
              "fingers on the top block (the face with the number). Hold it there and press Enter to close.")
        gripper.grasp(0.07, 70, blocking=True)  # same speed and force as the policy's grasps
        widths = wait_gripper_closed(gripper)
        width = widths[-1]
        if LEG_HELD_WIDTH[0] <= width <= LEG_HELD_WIDTH[1]:
            print(f"Leg held, gripper {100 * width:.1f} cm ({0.1 * (len(widths) - 1):.1f} s to settle)")
            return width
        print(f"Gripper at {100 * width:.1f} cm, outside {100 * LEG_HELD_WIDTH[0]:.1f}-{100 * LEG_HELD_WIDTH[1]:.1f} cm "
              "(the demos hold the leg at 2.8-2.9 cm): opening, try again")
        print("  widths read every 0.1 s after the grasp command (cm): "
              + " ".join(f"{100 * w:.1f}" for w in widths))
        gripper.goto(GRIPPER_OPEN_WIDTH, 0.05, 0.1, blocking=True)
        time.sleep(1.0)  # let it open before the next try


def move_to_insert_screw_start(robot, rng: np.random.Generator) -> dict:
    """--start insert_screw: move the tip in a straight line (Polymetis move_to_ee_pose, min-jerk) to
    INSERT_SCREW_START plus --start_pos_noise and --start_rot_noise. Returns what was done, for the log."""
    nominal = np.eye(4)
    nominal[:3, :3] = st.Rotation.from_quat(INSERT_SCREW_START_QUAT).as_matrix()
    nominal[:3, 3] = INSERT_SCREW_START_POS
    for attempt in range(10):
        rotvec = rng.normal(size=3)
        rotvec *= np.deg2rad(rng.uniform(0, args.start_rot_noise)) / np.linalg.norm(rotvec)
        target = nominal.copy()
        target[:3, :3] = st.Rotation.from_rotvec(rotvec).as_matrix() @ nominal[:3, :3]
        target[:3, 3] += rng.uniform(-args.start_pos_noise, args.start_pos_noise, 3)
        print(f"Start: tip target {np.round(100 * target[:3, 3], 1)} cm, {np.degrees(np.linalg.norm(rotvec)):.1f} deg "
              f"from the nominal orientation. Moving there in {args.start_move_s:.0f} s...")
        wrist_pos, wrist_quat = poly_util.mat2polypose(convert_tip2wrist(target))
        # float32: the TorchScript IK misreads float64 tensors and returns a wrong solution
        if robot.move_to_ee_pose(wrist_pos.float(), wrist_quat.float(), time_to_go=args.start_move_s):
            break
        print("  no IK solution, drawing new noise")
    else:
        raise RuntimeError("no reachable insert_screw start in 10 draws")
    tip = convert_wrist2tip(poly_util.polypose2mat(robot.get_ee_pose()))
    pos_err = np.linalg.norm(tip[:3, 3] - target[:3, 3])
    rot_err = np.degrees(st.Rotation.from_matrix(tip[:3, :3] @ target[:3, :3].T).magnitude())
    print(f"Reached the start: {100 * pos_err:.1f} cm / {rot_err:.1f} deg from the target")
    if pos_err > 0.02 or rot_err > 5:
        print("WARNING: the arm stopped far from the start target")
    return dict(target_tip=target, reached_tip=tip, pos_err=float(pos_err), rot_err_deg=float(rot_err))


def read_rgb(pipe) -> np.ndarray:
    frames = pipe.wait_for_frames(100)
    return np.asanyarray(frames.get_color_frame().get_data()).copy()


class VideoRecorder:
    """wrist | front frames + a status bar -> H.264 mp4, encoded in a background thread.

    The main loop only puts frames on a queue. If the encoder falls behind and the queue is full,
    frames are dropped (and counted) rather than slowing the control loop down.
    """

    BAR_H = 32  # status bar height; 480 + 32 = 512 keeps both sides divisible by 16 for H.264
    # The 224x224 center crop of the 320x240 front image the policy sees, at 640x480 (x2)
    FRONT_CROP = ((96, 16), (543, 463))

    def __init__(self, path: Path, fps: int):
        import cv2
        import imageio

        self._find_ffmpeg()
        self.cv2, self.imageio = cv2, imageio
        self.path, self.fps = path, fps
        self.q = queue.Queue(maxsize=300)
        self.n_frames = self.n_dropped = 0
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    @staticmethod
    def _find_ffmpeg():
        """Make sure imageio gets a working ffmpeg, before the trial starts.

        The polymetis-local env has a conda ffmpeg that can't load libopenh264.so.5, and once the
        env is activated it comes first on PATH and hides the system one, so imageio finds none.
        """
        import subprocess

        import imageio_ffmpeg

        if os.environ.get("IMAGEIO_FFMPEG_EXE"):
            return
        try:
            imageio_ffmpeg.get_ffmpeg_exe()
            return
        except RuntimeError:
            pass
        for exe in ("/usr/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
            try:
                if subprocess.run([exe, "-version"], capture_output=True).returncode == 0:
                    os.environ["IMAGEIO_FFMPEG_EXE"] = exe
                    print(f"Video: using {exe}")
                    return
            except OSError:
                continue
        raise RuntimeError("no working ffmpeg (sudo apt install ffmpeg, or set IMAGEIO_FFMPEG_EXE)")

    def add(self, wrist: np.ndarray, front: np.ndarray, status: str, color=(255, 255, 255)):
        try:
            self.q.put_nowait((wrist, front, status, color))
        except queue.Full:
            self.n_dropped += 1

    def _frame(self, wrist, front, status, color):
        cv2 = self.cv2
        h = wrist.shape[0]
        frame = np.zeros((h + self.BAR_H, wrist.shape[1] + front.shape[1], 3), dtype=np.uint8)
        frame[:h, : wrist.shape[1]] = wrist
        frame[:h, wrist.shape[1] :] = front
        (x0, y0), (x1, y1) = self.FRONT_CROP
        cv2.rectangle(frame, (wrist.shape[1] + x0, y0), (wrist.shape[1] + x1, y1), (255, 255, 0), 1)
        cv2.putText(frame, status, (8, h + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)
        return frame  # RGB, as the cameras stream it

    def _run(self):
        writer = None
        while True:
            item = self.q.get()
            if item is None:
                break
            if self.error is not None:
                continue  # keep draining so add() never blocks
            try:
                frame = self._frame(*item)
                if writer is None:
                    writer = self.imageio.get_writer(
                        # quality 5: ~4 MB per minute of real camera frames (6: ~15 MB, 7: ~50 MB)
                        str(self.path), fps=self.fps, codec="libx264", quality=5,
                        macro_block_size=16, ffmpeg_log_level="error",
                    )
                writer.append_data(frame)
                self.n_frames += 1
            except Exception as e:  # never take the rollout down because of the video
                self.error = e
                print(f"Video: recording stopped ({e})")
        if writer is not None:
            writer.close()

    def close(self) -> bool:
        """Finish encoding. Returns True if a video file was written."""
        self.q.put(None)
        self.thread.join()
        return self.n_frames > 0 and self.path.exists()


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
    expected_start = {"one_leg": "full", "one_leg_insert_screw": "insert_screw"}.get(info.get("task"))
    if expected_start is not None and expected_start != args.start:
        print(f"\nWARNING: the checkpoint's task is {info['task']}, which starts with --start {expected_start}, "
              f"not --start {args.start}\n")
    policy.call(cmd="reset")
    rng = np.random.default_rng(args.seed)

    # Robot
    if FRONT_CAMERA_SERIAL is None or WRIST_CAMERA_SERIAL is None:
        raise SystemExit("The policy needs both cameras: set both serials in src/real/serials.py")
    robot = DiffIKWrapper(robot_home=None, Kq=None, Kqd=None, ip_address=args.server_ip)
    gripper = GripperInterface(ip_address=args.server_ip)
    gripper.goto(GRIPPER_OPEN_WIDTH, 0.05, 0.1, blocking=False)
    home = ROBOT_HOME + torch.from_numpy(rng.uniform(-1, 1, 7)).float() * np.deg2rad(5)
    robot.move_to_joint_positions(home)
    start = None
    if args.start == "insert_screw":
        # Setup, done the same in a dry run: the policy should see the scene it starts from
        held_width = hand_over_leg(gripper)
        start = move_to_insert_screw_start(robot, rng)
        start["held_width"] = held_width
        start["width_after_move"] = float(gripper.get_state().width)
        if not LEG_HELD_WIDTH[0] <= start["width_after_move"] <= LEG_HELD_WIDTH[1]:
            print(f"WARNING: gripper at {100 * start['width_after_move']:.1f} cm after the move: the leg may have "
                  "slipped")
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
        qd = robot.get_joint_velocities()
        ee_vel = robot.robot_model.compute_jacobian(q) @ qd
        width = gripper.get_state().width
        robot_state = np.concatenate([tip_pose.numpy(), ee_vel.numpy(), [width]]).astype(np.float32)
        obs = dict(wrist=read_rgb(wrist_pipe), front=read_rgb(front_pipe), robot_state=robot_state,
                   joint_pos=q.numpy().astype(np.float32), joint_vel=qd.numpy().astype(np.float32))
        return obs, tip_mat

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    log = dict(args=vars(args), policy=info, camera_settings=camera_settings, home=home.numpy(), start=start,
               t=[], robot_state=[], joint_pos=[], joint_vel=[], action=[], new_chunk=[], infer_ms=[], chunk_ms=[],
               toggles=[], pauses=[], rot_clamped=[])
    start_stamp = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    video = None
    if not args.no_video:
        try:
            video = VideoRecorder(save_dir / f"recording_{start_stamp}.mp4", args.frequency)
        except Exception as e:
            print(f"Video: can't start recording, continuing without it ({e})")
    run_tag = "" if args.execute else "DRY RUN  "

    def record(wrist, front, step_text, color=(255, 255, 255)):
        if video is not None:
            video.add(wrist, front, f"{run_tag}t {time.monotonic() - t_trial:5.1f}s  {step_text}", color)

    keyboard = KeyboardInterface()
    # --start insert_screw starts closed on the leg: only an open command toggles first
    gripper_open = args.start == "full"
    last_grasp, last_toggle_step = (-1.0 if gripper_open else 1.0), 0
    running, prev_pause_key = True, False
    act_step, iter_idx, n_late = 0, 0, 0
    precise = not args.no_precise_wait
    outcome = "aborted"
    mode = "EXECUTING" if args.execute else "DRY RUN (arm and gripper get no commands)"
    timing = f"strict {args.frequency} Hz" if precise else "minimal.py timing (no precise wait, ~23 Hz)"
    print(f"\n{mode}, {timing}. Keys: t success, n fail, p pause/resume. Ctrl-C aborts.\n")
    time.sleep(1.0)

    obs, tip_mat = get_obs()
    t_start = t_trial = time.monotonic()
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
                if running:
                    policy.call(cmd="drop_prefetch")  # a chunk predicted before the pause is stale
            prev_pause_key = pause_key
            if not running:
                time.sleep(dt)
                obs, tip_mat = get_obs()
                record(obs["wrist"], obs["front"], f"step {iter_idx}  PAUSED (p to resume)", (255, 80, 80))
                t_start = time.monotonic() - iter_idx * dt  # resume on a fresh schedule
                continue
            if args.max_steps and iter_idx >= args.max_steps:
                print(f"--max_steps {args.max_steps} reached")
                outcome = "fail"
                break

            t_cycle_end = t_start + (iter_idx + 1) * dt
            reply = policy.call(cmd="act", wrist=obs["wrist"], front=obs["front"], robot_state=obs["robot_state"])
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
                vel_ratio = np.abs(obs["joint_vel"]) / JOINT_VEL_LIMIT
                if vel_ratio.max() > 0.9:
                    # Polymetis needs ~1.5 s (stop, recovery) before is_running_policy() turns false
                    j = int(np.argmax(vel_ratio))
                    print(f"  Joint {j + 1} was at {100 * vel_ratio[j]:.0f}% of its velocity limit: probably a "
                          "Polymetis safety stop (see the robot server's log); the arm no longer follows")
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

            # Limit the rotation sent per step (the policy's target is absolute and can run ahead of a
            # lagging wrist; a lead over ~26 deg drives joint 7 past its 2.51 rad/s limit)
            if args.max_step_rot and rot > args.max_step_rot:
                rotvec = st.Rotation.from_matrix(target_tip[:3, :3] @ tip_mat[:3, :3].T).as_rotvec()
                target_tip = target_tip.copy()
                target_tip[:3, :3] = (st.Rotation.from_rotvec(rotvec * args.max_step_rot / rot).as_matrix()
                                      @ tip_mat[:3, :3])
                log["rot_clamped"].append((iter_idx, float(rot)))

            if args.execute:
                robot.update_desired_ee_pose(convert_tip2wrist(target_tip), dt=dt)

            mc_util.meshcat_frame_show(mc_vis, "scene/target_pose_wrist", convert_tip2wrist(target_tip))
            mc_util.meshcat_frame_show(mc_vis, "scene/target_pose_tip", target_tip)
            mc_util.meshcat_frame_show(mc_vis, "scene/current_pose_tip", tip_mat)

            log["t"].append(time.monotonic())
            log["robot_state"].append(obs["robot_state"])
            log["joint_pos"].append(obs["joint_pos"])  # rad, read together with robot_state
            log["joint_vel"].append(obs["joint_vel"])  # rad/s
            log["action"].append(action)
            log["new_chunk"].append(reply["new_chunk"])
            log["infer_ms"].append(reply["infer_ms"])
            log["chunk_ms"].append(reply.get("chunk_ms"))

            width_cm = 100 * float(obs["robot_state"][-1])
            step_text = (f"step {iter_idx}  gripper {width_cm:.1f}cm"
                         + (f"  -> {verb.upper()}" if toggled else "")
                         + ("  new chunk" if reply["new_chunk"] else ""))
            record(obs["wrist"], obs["front"], step_text, (255, 200, 0) if toggled else (255, 255, 255))

            if toggled and args.execute and not args.no_gripper_pause:
                # minimal.py: let the gripper finish. No policy calls and no new targets (the arm holds
                # its last one); the cameras are still read once per step for the video.
                t_wait = time.monotonic()
                for k in range(round(GRIPPER_TOGGLE_PAUSE_S / dt)):
                    if video is not None:
                        width_cm = 100 * gripper.get_state().width
                        record(read_rgb(wrist_pipe), read_rgb(front_pipe),
                               f"step {iter_idx}  gripper {verb} wait {k + 1}  {width_cm:.1f}cm", (255, 200, 0))
                    precise_wait(t_wait + (k + 1) * dt)
                policy.call(cmd="drop_prefetch")  # policy_server --prefetch: that chunk saw the arm before the wait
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
            chunk_ms = [m for m in log["chunk_ms"] if m is not None]
            print(
                f"{n} steps, {outcome}. Step period median {1000 * np.median(steps_dt):.0f} ms "
                f"(p90 {1000 * np.percentile(steps_dt, 90):.0f}), chunk inference median "
                f"{np.median(chunk_ms):.0f} ms, gripper toggles {len(log['toggles'])}"
                + (f", late steps {n_late}" if precise else "")
                + (f", rotation clamped to {args.max_step_rot:.0f} deg on {len(log['rot_clamped'])} steps"
                   if log["rot_clamped"] else "")
            )
            # Closest approach to the Polymetis safety limits (franka_hardware.yaml), per joint
            q, qd = np.array(log["joint_pos"]), np.array(log["joint_vel"])
            pos_margin = np.minimum(JOINT_POS_UPPER - q.max(0), q.min(0) - JOINT_POS_LOWER)
            print("Joint limits, closest approach per joint 1-7: position margin (deg) "
                  + " ".join(f"{m:.0f}" for m in np.degrees(pos_margin))
                  + " | peak |velocity| / limit "
                  + " ".join(f"{v:.2f}" for v in np.abs(qd).max(0) / JOINT_VEL_LIMIT))
        if args.execute and outcome != "robot_error":
            try:
                log["controller_stopped"] = not robot.is_running_policy()
            except Exception as e:
                log["controller_stopped"] = None
                print(f"Can't query the Polymetis controller: {e}")
            if log["controller_stopped"]:
                print("WARNING: Polymetis was no longer running the impedance controller at the end of the trial "
                      "(e.g. a safety-limit stop, see the robot server's log); outcome kept as "
                      f"'{outcome}', controller_stopped=True in the log")
        stem = f"{datetime.now().strftime('%Y-%m-%dT%H:%M:%S')}_{outcome}"
        if video is not None:
            print("Video: finishing the encoding...")
            if video.close():
                os.replace(video.path, save_dir / f"{stem}.mp4")
                log["video"] = f"{stem}.mp4"
                print(f"Saved {save_dir / f'{stem}.mp4'} ({video.n_frames} frames"
                      + (f", {video.n_dropped} dropped" if video.n_dropped else "") + ")")
            else:
                print(f"Video: NOT saved ({video.error if video.error is not None else 'no frames'})")
                if video.path.exists():
                    video.path.unlink()
        path = save_dir / f"{stem}.pkl"
        with open(path, "wb") as f:
            pickle.dump(log, f)
        print(f"Saved {path}")
        try:
            policy.call(cmd="reset")
        except RuntimeError as e:
            print(f"Policy reset failed: {e}")


if __name__ == "__main__":
    main()
