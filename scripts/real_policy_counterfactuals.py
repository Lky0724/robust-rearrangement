"""
Offline counterfactual tests of an image policy on recorded real rollouts (docs/5d_OLIS_REAL_VISION_ANALYSIS_ZH.md §5).

Takes observations from the videos and logs that src/real/minimal_fr3.py saved, changes one input, and
measures how the predicted target moves: the mean tip x, y of actions 8-15 of the chunk (cm). Every
condition uses the same diffusion seeds, so differences between conditions are not sampling noise; each
prediction starts from an empty warm start, like the first step of a trial.

  perturb: shift the proprio position by 2 cm in x / y; shift the wrist (40 px) or front (20 px) image;
           replace an image with flat gray. Also prints the first chunk step that opens the gripper.
  swap:    give trial A's robot state trial B's wrist / front / both images. "needed" is B's target
           relative to its gripper minus A's; the printed fraction is how much of it the swap reproduces
           (1 = the image alone decides the relative target). Pairs needing under 1 cm are skipped.

    python scripts/real_policy_counterfactuals.py \
        --wt-path outputs/2026-12-09/15-58-21.976803/models/cotrain-olis-real45-synth447-bf16/actor_chkpt_3749.pt \
        --dir data/eval/real/one_leg_insert_screw/3749 \
        --trials 2026-12-11T15:36:55_success 2026-12-11T15:51:54_success 2026-12-11T15:56:25_success \
                 2026-12-11T16:00:47_fail 2026-12-11T16:01:36_fail \
        --steps 0 10 20 --test perturb swap

Frames come from <stem>.mp4, or <time>_*.mp4 with the same time prefix if the video was renamed
(e.g. *_fail_insert.mp4).
The video frame of step s is s + 15 per gripper toggle before s (the gripper wait is recorded); the 1 px
crop box drawn on the front image is painted over. Videos are H.264, so frames differ slightly from what
the policy got.
"""

import argparse
import glob
import itertools
import os
import pickle

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf

from src.behavior import get_actor
from src.data_processing.utils import resize, resize_crop

FRONT_CROP = (96, 16, 543, 463)  # minimal_fr3.py VideoRecorder.FRONT_CROP, x0 y0 x1 y1
GRIPPER_WAIT_FRAMES = 15  # minimal_fr3.py records 1.5 s at 10 Hz after each toggle


def load_actor(path, device, inference_steps):
    ckpt = torch.load(path, map_location="cpu")
    cfg = OmegaConf.create(ckpt["config"])
    cfg.actor.inference_steps = inference_steps
    actor = get_actor(cfg=cfg, device=device)
    state_dict = ckpt["model_state_dict"]
    state_dict.pop("model._dummy_variable", None)
    actor.load_state_dict(state_dict)
    actor.to(device).eval()
    return actor


def load_trial(run_dir, stem):
    with open(os.path.join(run_dir, stem + ".pkl"), "rb") as f:
        log = pickle.load(f)
    video = os.path.join(run_dir, stem + ".mp4")
    if not os.path.exists(video):
        renamed = sorted(glob.glob(os.path.join(run_dir, stem.split("_")[0] + "_*.mp4")))
        assert renamed, f"no video for {stem}"
        video = renamed[0]
    cap = cv2.VideoCapture(video)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    toggles = [i for i, _ in log["toggles"]]

    def obs(step):
        frame = frames[step + GRIPPER_WAIT_FRAMES * sum(t < step for t in toggles)]
        wrist, front = frame[:480, :640].copy(), frame[:480, 640:].copy()
        x0, y0, x1, y1 = FRONT_CROP
        front[y0, x0:x1 + 1] = front[y0 + 1, x0:x1 + 1]
        front[y1, x0:x1 + 1] = front[y1 - 1, x0:x1 + 1]
        front[y0:y1 + 1, x0] = front[y0:y1 + 1, x0 + 1]
        front[y0:y1 + 1, x1] = front[y0:y1 + 1, x1 - 1]
        return wrist, front, np.asarray(log["robot_state"][step], np.float32)

    return obs


def shift_image(img, dx, dy):
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)


class Predictor:
    def __init__(self, actor, device, seeds):
        self.actor, self.device, self.seeds = actor, device, seeds

    @torch.no_grad()
    def chunks(self, wrist, front, robot_state):
        """(seeds, pred_horizon, action_dim), absolute actions, as policy_server would predict."""
        t = lambda img: torch.from_numpy(np.ascontiguousarray(img)).unsqueeze(0).to(self.device)  # noqa: E731
        obs = dict(color_image1=resize(t(wrist)), color_image2=resize_crop(t(front)),
                   robot_state=torch.from_numpy(robot_state).reshape(1, -1).to(self.device))
        out = []
        for seed in range(self.seeds):
            torch.manual_seed(seed)
            self.actor.reset()
            self.actor.prev_naction = None  # cold warm start, as at the first step of a trial
            self.actor.observations.append(obs)
            nobs = self.actor._normalized_obs(self.actor.observations, flatten=self.actor.flatten_obs)
            out.append(self.actor._predict_action_chunk(nobs)[0].float().cpu().numpy())
        return np.stack(out)

    def target(self, wrist, front, robot_state):
        """Mean target x, y (cm) of actions 8-15, its std over seeds, and the median first opening step."""
        c = self.chunks(wrist, front, robot_state)
        xy = c[:, 8:16, :2].mean(1) * 100
        opens = [int(np.argmax(g < 0)) if (g < 0).any() else -1 for g in c[:, :, -1]]
        return xy.mean(0), xy.std(0), np.median(opens)


def perturb(pred, trials, steps):
    def state_shift(axis):
        def f(w, fr, r):
            r = r.copy()
            r[axis] += 0.02
            return w, fr, r
        return f

    conds = {
        "base": lambda w, fr, r: (w, fr, r),
        "state x +2 cm": state_shift(0),
        "state y +2 cm": state_shift(1),
        "wrist image right 40 px": lambda w, fr, r: (shift_image(w, 40, 0), fr, r),
        "wrist image down 40 px": lambda w, fr, r: (shift_image(w, 0, 40), fr, r),
        "front image right 20 px": lambda w, fr, r: (w, shift_image(fr, 20, 0), r),
        "front image down 20 px": lambda w, fr, r: (w, shift_image(fr, 0, 20), r),
        "wrist gray": lambda w, fr, r: (np.full_like(w, int(w.mean())), fr, r),
        "front gray": lambda w, fr, r: (w, np.full_like(fr, int(fr.mean())), r),
    }
    print("\n=== perturb: target change (cm) vs the unchanged observation; open = first chunk step that "
          "opens the gripper (-1: none in the chunk)")
    for stem, obs in trials.items():
        for step in steps:
            w, fr, r = obs(step)
            base = None
            for name, fn in conds.items():
                m, s, opens = pred.target(*fn(w, fr, r))
                base = m if base is None else base
                print(f"{stem}  step {step:3d}  {name:24s} target {np.round(m, 1)}  change {np.round(m - base, 2)}  "
                      f"seed std {np.round(s, 2)}  open {opens:.0f}", flush=True)


def swap(pred, trials, steps):
    kinds = {"wrist": lambda a, b: (b[0], a[1]), "front": lambda a, b: (a[0], b[1]), "both": lambda a, b: (b[0], b[1])}
    rows = []
    print("\n=== swap: state of A, images of B. fraction = (change . needed) / |needed|^2")
    for step in steps:
        obs = {stem: get(step) for stem, get in trials.items()}
        rel = {stem: pred.target(*o)[0] - 100 * o[2][:2] for stem, o in obs.items()}  # target - gripper, cm
        for a, b in itertools.permutations(obs, 2):
            needed = rel[b] - rel[a]
            if np.linalg.norm(needed) < 1.0:
                continue
            base_a = rel[a] + 100 * obs[a][2][:2]
            for kind, pick in kinds.items():
                w, fr = pick(obs[a], obs[b])
                change = pred.target(w, fr, obs[a][2])[0] - base_a
                frac = float(change @ needed / (needed @ needed))
                rows.append((step, kind, frac, float(np.linalg.norm(needed))))
                print(f"step {step:3d}  {a} <- {b}  {kind:5s}  needed {np.round(needed, 1)}  change "
                      f"{np.round(change, 1)}  fraction {frac:+.2f}", flush=True)
    print("\n=== swap summary: fraction of the needed change, median (p25, p75)")
    for step in steps:
        for kind in kinds:
            r = np.array([(f, n) for s, k, f, n in rows if s == step and k == kind])
            if len(r) == 0:
                continue
            p25, p50, p75 = np.percentile(r[:, 0], [25, 50, 75])
            print(f"step {step:3d}  {kind:5s}  {p50:+.2f} ({p25:+.2f}, {p75:+.2f})  n={len(r)}  "
                  f"needed |d| median {np.median(r[:, 1]):.1f} cm")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--wt-path", required=True)
    parser.add_argument("--dir", required=True, help="Directory with the trials' .pkl and .mp4 files")
    parser.add_argument("--trials", nargs="+", required=True, help="Log stems, e.g. 2026-12-11T15:36:55_success")
    parser.add_argument("--steps", nargs="+", type=int, default=[0, 10, 20])
    parser.add_argument("--test", nargs="+", choices=["perturb", "swap"], default=["perturb", "swap"])
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--inference-steps", type=int, default=8, help="As deployed (policy_server default)")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    pred = Predictor(load_actor(args.wt_path, device, args.inference_steps), device, args.seeds)
    trials = {stem: load_trial(args.dir, stem) for stem in args.trials}
    if "perturb" in args.test:
        perturb(pred, trials, args.steps)
    if "swap" in args.test:
        swap(pred, trials, args.steps)


if __name__ == "__main__":
    main()
