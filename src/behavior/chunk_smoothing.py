"""Smoothing across predicted action chunks, used by Actor.action() when switched on.

Actions are absolute poses [x, y, z, rot_6d (6), gripper]. Two modes:

- Crossfade (blend_steps=N): when a new chunk arrives, its first N actions are blended
  with what the previous chunk had planned for the same steps (the part of the 32-step
  prediction that was not executed). The weight on the new chunk rises
  1/(N+1), ..., N/(N+1). The gripper always comes from the new chunk.

- Temporal ensembling (as in ACT, Zhao et al. 2023): predict a chunk every step and
  execute the weighted mean of every recent chunk's action for the current step.
  Weight exp(-decay * i), i = 0 for the oldest chunk. The gripper is averaged too.
"""

from collections import deque
from typing import List

import torch

import src.common.geometry as C


def weighted_pose_mean(actions: List[torch.Tensor], weights: torch.Tensor) -> torch.Tensor:
    """Weighted mean of K absolute-pose actions, each (B, 10); weights (K,) or (K, B).

    Position and gripper are averaged linearly. Rotations are averaged as quaternions after
    flipping each onto the same hemisphere as the first, then normalized; for the few degrees
    that separate overlapping chunks this matches slerp.
    """
    a = torch.stack(actions)  # (K, B, 10)
    w = weights.to(a)
    if w.dim() == 1:
        w = w[:, None].expand(a.shape[0], a.shape[1])
    w = (w / w.sum(dim=0, keepdim=True))[..., None]  # (K, B, 1)

    q = C.rot_6d_to_quat_xyzw(a[..., 3:9])  # (K, B, 4)
    sign = torch.sign((q * q[:1]).sum(dim=-1, keepdim=True))
    sign[sign == 0] = 1
    q_mean = (w * sign * q).sum(dim=0)
    q_mean = q_mean / q_mean.norm(dim=-1, keepdim=True)

    out = (w * a).sum(dim=0)
    out[..., 3:9] = C.quat_xyzw_to_rot_6d(q_mean)
    return out


def crossfade_chunk(old_rest: torch.Tensor, new: torch.Tensor, n: int) -> torch.Tensor:
    """Blend the first n steps of `new` (B, T, 10) with the old chunk's plan `old_rest` (B, T', 10)."""
    out = new.clone()
    n = min(n, old_rest.shape[1], new.shape[1])
    for i in range(n):
        alpha = (i + 1) / (n + 1)
        w = torch.tensor([1 - alpha, alpha])
        out[:, i] = weighted_pose_mean([old_rest[:, i], new[:, i]], w)
        out[:, i, 9] = new[:, i, 9]
    return out


class TemporalEnsembler:
    """Keeps the last `horizon` chunks and returns the ensembled action for the current step."""

    def __init__(self, horizon: int, decay: float):
        self.horizon = horizon
        self.decay = decay
        self.chunks = deque(maxlen=horizon)  # oldest first; chunks[j][:, age] is for now

    def reset(self):
        self.chunks.clear()

    def step(self, chunk: torch.Tensor) -> torch.Tensor:
        """chunk: (B, T, 10), predicted from this step's observation, chunk[:, 0] is for now."""
        self.chunks.append(chunk)
        n = len(self.chunks)
        # The chunk appended j steps ago has age j; it can contribute only if it is long enough
        candidates = [c[:, n - 1 - j] for j, c in enumerate(self.chunks) if n - 1 - j < c.shape[1]]
        w = torch.exp(-self.decay * torch.arange(len(candidates), dtype=torch.float32))
        return weighted_pose_mean(candidates, w)
