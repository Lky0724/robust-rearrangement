"""IsaacGym cameras placed like the Isaac Lab FR3 re-render (src/sim2real/isaac_lab_rerender.py).

The image policy pi_real is trained on real FR3 images and on D'_synth, which Isaac Lab renders with the
cameras aligned to the real ones. The stock FurnitureBench cameras in FurnitureRLSimEnv sit elsewhere:
the front camera is 16 cm lower, 11 cm further back and pitched 10 deg instead of 26 deg down, and the
wrist camera renders 1280x720 at 69.4 deg HFOV, which rollout.py squashes to 320x240. This mixin swaps
in the re-render's cameras so that sim rollouts of pi_real see the same geometry as its training images.

Both simulators share the world frame (robot base at (-0.3, 0, 0.415), base AprilTag at (0.0015, 0, 0.415)),
so the re-render's camera poses are used as they are. What is NOT matched: the robot looks like a Panda,
not an FR3, and lighting, materials and the obstacle size differ.

Use it through get_rl_env(..., camera="fr3") or `evaluate_model --camera fr3`.
"""

import numpy as np
from isaacgym import gymapi, gymtorch
from scipy.spatial.transform import Rotation as R

# Render size (width, height). rollout.py resizes the wrist image and resize_crops the front image to
# 320x240; at 4:3 both are plain downscales, like the re-render's 480x640 -> 240x320.
IMG_SIZE = (640, 480)

# RealSense D435 intrinsics used by the re-render (build_camera_params); it ignores the principal
# point offset, so it is ignored here too
FRONT_FX = (603.70898438 + 603.42315674) / 2
WRIST_FX = (607.46057129 + 606.96691895) / 2

# Front camera world pose in the re-render: position and intrinsic XYZ Euler angles (deg) of the USD camera
FRONT_POS = (0.787, 0.0, 0.809)
FRONT_EULER_XYZ_DEG = (-0.145, 64.17, 90.161)

# Wrist camera pose in the hand frame in the re-render ({panda,fr3}_hand). IsaacGym attaches the camera
# to k_ee_link, which is the hand frame moved 0.1034 m along its z (franka_panda.urdf, joint k_ee).
WRIST_POS_IN_HAND = (-0.05, 0.005, 0.04)
WRIST_EULER_XYZ_DEG = (0.0, 197.0, -90.0)
HAND_TO_K_EE_Z = 0.103399

# A USD camera looks along its -z with +y up and +x to the image right; an IsaacGym camera looks along its
# +x with +z up (so +y is image left). Columns: the IsaacGym camera axes written in the USD camera frame.
USD_FROM_GYM_CAM = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], dtype=float)


def hfov_deg(fx: float, width: int = IMG_SIZE[0]) -> float:
    return float(np.degrees(2 * np.arctan(width / 2 / fx)))


def gym_cam_quat(euler_xyz_deg) -> gymapi.Quat:
    """Orientation of an IsaacGym camera that sees what a USD camera with these Euler angles sees."""
    rot = R.from_euler("XYZ", np.radians(euler_xyz_deg)).as_matrix() @ USD_FROM_GYM_CAM
    x, y, z, w = R.from_matrix(rot).as_quat()
    return gymapi.Quat(x, y, z, w)


class FR3CameraMixin:
    """Put before a FurnitureRLSimEnv class in the bases; replaces its set_camera()."""

    def set_camera(self):
        self.img_size = IMG_SIZE
        self.camera_handles = {}
        self.camera_obs = {}

        def create_camera(name, i):
            env = self.envs[i]
            camera_cfg = gymapi.CameraProperties()
            camera_cfg.enable_tensors = True
            camera_cfg.width, camera_cfg.height = IMG_SIZE
            camera_cfg.near_plane = 0.001
            camera_cfg.far_plane = 2.0

            if name == "wrist":
                camera_cfg.horizontal_fov = hfov_deg(WRIST_FX)
                camera = self.isaac_gym.create_camera_sensor(env, camera_cfg)
                transform = gymapi.Transform()
                px, py, pz = WRIST_POS_IN_HAND
                transform.p = gymapi.Vec3(px, py, pz - HAND_TO_K_EE_Z)
                transform.r = gym_cam_quat(WRIST_EULER_XYZ_DEG)
                self.isaac_gym.attach_camera_to_body(
                    camera, env, self.ee_handles[i], transform, gymapi.FOLLOW_TRANSFORM
                )
            elif name == "front":
                camera_cfg.horizontal_fov = hfov_deg(FRONT_FX)
                camera = self.isaac_gym.create_camera_sensor(env, camera_cfg)
                transform = gymapi.Transform()
                transform.p = gymapi.Vec3(*FRONT_POS)
                transform.r = gym_cam_quat(FRONT_EULER_XYZ_DEG)
                self.isaac_gym.set_camera_transform(camera, env, transform)
                # Used by get_front_projection_view_matrix()
                forward = R.from_euler("XYZ", np.radians(FRONT_EULER_XYZ_DEG)).apply([0, 0, -1])
                self.front_cam_pos = np.array(FRONT_POS)
                self.front_cam_target = self.front_cam_pos + forward
                self.camera_cfg = camera_cfg
            else:
                raise ValueError(f"camera='fr3' has no {name} camera")
            return camera

        # Same loop as FurnitureRLSimEnv.set_camera()
        camera_names = {"1": "wrist", "2": "front"}
        for env_idx, env in enumerate(self.envs):
            for k in self.obs_keys:
                if k.startswith("color"):
                    camera_name = camera_names[k[-1]]
                    render_type = gymapi.IMAGE_COLOR
                elif k.startswith("depth"):
                    camera_name = camera_names[k[-1]]
                    render_type = gymapi.IMAGE_DEPTH
                else:
                    continue
                if camera_name not in self.camera_handles:
                    self.camera_handles[camera_name] = []
                if len(self.camera_handles[camera_name]) <= env_idx:
                    self.camera_handles[camera_name].append(create_camera(camera_name, env_idx))
                handle = self.camera_handles[camera_name][env_idx]
                tensor = gymtorch.wrap_tensor(
                    self.isaac_gym.get_camera_image_gpu_tensor(self.sim, env, handle, render_type)
                )
                if k not in self.camera_obs:
                    self.camera_obs[k] = []
                self.camera_obs[k].append(tensor)


def with_fr3_cameras(env_class):
    return type(f"{env_class.__name__}FR3Camera", (FR3CameraMixin, env_class), {})
