"""
Runs π_real on the GPU and serves actions to src/real/minimal_fr3.py over zmq.

minimal.py needs Polymetis/rdt (only in the polymetis-local env: torch 1.13, CPU) and the policy
code (only in the resip env: torch 2, CUDA, pytorch3d, diffusers). This process holds the policy in
the resip env; minimal_fr3.py drives the robot from polymetis-local and asks it for one action per
step. The policy stays loaded between trials.

    conda activate resip
    python -m src.real.policy_server --wt-path <actor_chkpt_*.pt>

The observation is processed exactly as in minimal.py: the raw 640x480 RGB frames are resized to
320x240 here (wrist frame whole with resize, front frame center 4:3 part with resize_crop), and the
robot state is the 14-d [tip pos, tip quat xyzw, ee lin vel, ee ang vel, gripper width], which the
actor turns into the 16-d state it was trained on.

Requests (pickled dicts on a REQ/REP socket):
    {"cmd": "info"}   -> checkpoint path, epoch, task, observation/state/control settings, inference and
                         chunk smoothing settings
    {"cmd": "reset"}  -> clears the observation and action queues and the warm-start chunk
    {"cmd": "drop_prefetch"} -> forgets a chunk predicted ahead with --prefetch (its observation is stale
                         after a pause); the next step predicts from its own observation
    {"cmd": "act", "wrist": uint8 (H, W, 3), "front": uint8 (H, W, 3), "robot_state": float32 (14,)}
                      -> {"action": float32 (10,) [tip pos, rot 6d, gripper], "new_chunk": bool,
                          "infer_ms": float, "chunk_ms": inference time of the chunk this step started
                          (with --prefetch, measured when it was predicted ahead), else None}
"""

import argparse
import pickle
import time

import numpy as np
import torch
import zmq
from omegaconf import DictConfig, OmegaConf

from src.behavior import get_actor
from src.behavior.base import Actor
from src.data_processing.utils import resize, resize_crop

parser = argparse.ArgumentParser()
parser.add_argument("--wt-path", required=True, help="Local actor_chkpt_*.pt (it holds its own config)")
parser.add_argument("--port", type=int, default=5555)
parser.add_argument("--gpu", type=int, default=0)
# minimal.py's values; the sim experiments (docs/5b §6.1) found no better setting
parser.add_argument("--inference-steps", type=int, default=8, help="DDIM denoising steps per chunk")
parser.add_argument("--action-horizon", type=int, default=8, help="Actions executed per chunk")
# Smoothing across chunks (src/behavior/chunk_smoothing.py), off by default
parser.add_argument("--blend-steps", type=int, default=0,
                    help="Crossfade the first N actions of each new chunk with the previous chunk's plan (0 = off)")
parser.add_argument("--temporal-ensemble", action="store_true",
                    help="Predict a chunk every step and average the overlapping chunks (ACT style)")
parser.add_argument("--te-horizon", type=int, default=8, help="Chunks averaged with --temporal-ensemble")
parser.add_argument("--te-decay", type=float, default=0.01, help="Weight exp(-decay*i), i=0 oldest chunk")
parser.add_argument("--prefetch", action="store_true",
                    help="At the last step of a chunk, reply first and then predict the next chunk from that "
                         "step's observation, so the next chunk's first command is not delayed by inference")
args = parser.parse_args()


def load_actor(path: str, device: torch.device) -> Actor:
    ckpt = torch.load(path, map_location="cpu")
    config: DictConfig = OmegaConf.create(ckpt["config"])
    config.actor.inference_steps = args.inference_steps
    config.actor.action_horizon = args.action_horizon

    actor = get_actor(cfg=config, device=device)
    state_dict = ckpt["model_state_dict"]
    state_dict.pop("model._dummy_variable", None)
    actor.load_state_dict(state_dict)
    actor.to(device)
    actor.eval()

    assert actor.inference_steps == args.inference_steps
    assert 1 <= args.action_horizon <= actor.pred_horizon
    actor.action_horizon = args.action_horizon
    actor.set_chunk_smoothing(
        blend_steps=args.blend_steps,
        temporal_ensemble=args.temporal_ensemble,
        te_horizon=args.te_horizon,
        te_decay=args.te_decay,
        prefetch=args.prefetch,
    )
    actor.defer_prefetch = True  # main() runs it after sending the reply
    print(
        f"Loaded {path} (epoch {ckpt.get('epoch')}, task {config.get('task')}): observation {config.observation_type}, "
        f"robot_state_dim {config.robot_state_dim}, control {config.control.control_mode}, "
        f"obs_horizon {actor.obs_horizon}, pred_horizon {actor.pred_horizon}"
    )
    print(f"Denoising steps: {actor.inference_steps}, actions executed per chunk: {actor.action_horizon}, "
          f"chunk smoothing: {actor.chunk_smoothing_info()}")
    return actor, ckpt.get("epoch"), config


def reset(actor: Actor):
    actor.reset()
    # reset() keeps the leftover chunk used to warm-start the next one; a new trial starts cold
    if hasattr(actor, "prev_naction"):
        actor.prev_naction = None


def warm_up(actor: Actor, device: torch.device):
    """Run a few dummy steps so the first trial's first chunk and first crossfade aren't slow (CUDA warm-up)."""
    t0 = time.perf_counter()
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    state = np.zeros(14, dtype=np.float32)
    state[6] = 1.0  # identity quaternion (xyzw)
    reset(actor)
    for _ in range(2 * actor.action_horizon + 1):
        actor.action(to_obs(dict(wrist=blank, front=blank, robot_state=state), device))
        actor.run_prefetch()
    torch.cuda.synchronize(device)
    print(f"Warm-up done ({time.perf_counter() - t0:.1f} s)")


def to_obs(msg: dict, device: torch.device) -> dict:
    # Same steps as minimal.py: (1, H, W, 3) uint8 on the GPU, then resize / resize_crop
    wrist = torch.from_numpy(np.ascontiguousarray(msg["wrist"])).unsqueeze(0).to(device)
    front = torch.from_numpy(np.ascontiguousarray(msg["front"])).unsqueeze(0).to(device)
    robot_state = torch.from_numpy(np.asarray(msg["robot_state"], dtype=np.float32)).reshape(1, -1)
    return dict(
        color_image1=resize(wrist),
        color_image2=resize_crop(front),
        robot_state=robot_state.to(device),
    )


def main():
    device = torch.device(f"cuda:{args.gpu}")
    actor, epoch, config = load_actor(args.wt_path, device)
    warm_up(actor, device)
    reset(actor)

    sock = zmq.Context().socket(zmq.REP)
    sock.bind(f"tcp://127.0.0.1:{args.port}")
    print(f"Serving on tcp://127.0.0.1:{args.port}. Ctrl-C to stop.")

    n_steps, chunk_ms, prefetch_ms = 0, [], None
    while True:
        msg = pickle.loads(sock.recv())
        cmd = msg.get("cmd")
        if cmd == "info":
            reply = dict(
                wt_path=args.wt_path,
                epoch=epoch,
                task=config.get("task"),
                observation_type=config.observation_type,
                robot_state_dim=config.robot_state_dim,
                control_mode=config.control.control_mode,
                inference_steps=actor.inference_steps,
                action_horizon=actor.action_horizon,
                chunk_smoothing=actor.chunk_smoothing_info(),
            )
        elif cmd == "reset":
            if chunk_ms:
                print(f"Trial done: {n_steps} steps, chunk inference median {np.median(chunk_ms):.0f} ms, "
                      f"max {np.max(chunk_ms):.0f} ms")
            reset(actor)
            n_steps, chunk_ms = 0, []
            print("Reset: new trial")
            reply = dict(ok=True)
        elif cmd == "drop_prefetch":
            actor.drop_prefetch()
            prefetch_ms = None
            reply = dict(ok=True)
        elif cmd == "act":
            # With temporal ensembling every step predicts a chunk
            new_chunk = actor.ensembler is not None or len(actor.actions) == 0
            prefetched = new_chunk and actor._next_chunk is not None
            t0 = time.perf_counter()
            action = actor.action(to_obs(msg, device))
            torch.cuda.synchronize(device)
            infer_ms = 1000 * (time.perf_counter() - t0)
            this_chunk_ms = (prefetch_ms if prefetched else infer_ms) if new_chunk else None
            if this_chunk_ms is not None:
                chunk_ms.append(this_chunk_ms)
            n_steps += 1
            reply = dict(
                action=action[0].float().cpu().numpy(),
                new_chunk=new_chunk,
                infer_ms=infer_ms,
                chunk_ms=this_chunk_ms,
            )
        else:
            reply = dict(error=f"unknown cmd {cmd!r}")
        sock.send(pickle.dumps(reply, protocol=4))  # the client env is Python 3.8

        # --prefetch: predict the next chunk now, while the client executes this step
        if cmd == "act":
            t0 = time.perf_counter()
            if actor.run_prefetch():
                torch.cuda.synchronize(device)
                prefetch_ms = 1000 * (time.perf_counter() - t0)


if __name__ == "__main__":
    main()
