"""Exact Left-Right Mirror Symmetry transform for DHAV-Hy (600-dim term-major H=10 obs, 16-dim action).

Verified against scene_flat.xml joint axes:
  - hip  : axis [1, 0, 0] -> swap FL<->FR, RL<->RR and NEGATE (-1)
  - thigh: axis [0, 1, 0] -> swap FL<->FR, RL<->RR and KEEP   (+1)
  - calf : axis [0, 1, 0] -> swap FL<->FR, RL<->RR and KEEP   (+1)
  - wheel: axis [0, 1, 0] -> swap FL<->FR, RL<->RR and KEEP   (+1)

Observation layout (term-major, H=10 oldest-first, 600 dims):
  [0:30]    velocity_commands (vx, vy, wz)       -> signs [+1, -1, -1]
  [30:60]   base_ang_vel      (wx, wy, wz)       -> signs [-1, +1, -1]
  [60:90]   projected_gravity (gx, gy, gz)       -> signs [+1, -1, +1]
  [90:250]  joint_pos_rel     (16 joints x 10)   -> LR swap + hip negate
  [250:410] joint_vel_rel     (16 joints x 10)   -> LR swap + hip negate
  [410:570] last_action       (16 joints x 10)   -> LR swap + hip negate
  [570:600] pose_commands     (h, pitch, roll)   -> signs [+1, +1, -1] (masked to 0)
"""
from __future__ import annotations

import torch

_LR_PERM_16 = [4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11]
_LR_SIGN_16 = [-1.0, 1.0, 1.0, 1.0] * 4


def _build_obs_mirror(h: int = 10) -> tuple[list[int], list[float]]:
    perm: list[int] = []
    sign: list[float] = []

    # 1. velocity_commands: [vx, vy, wz] * H
    base = 0
    for k in range(h):
        o = base + 3 * k
        perm += [o, o + 1, o + 2]
        sign += [1.0, -1.0, -1.0]

    # 2. base_ang_vel: [wx, wy, wz] * H
    base = 3 * h
    for k in range(h):
        o = base + 3 * k
        perm += [o, o + 1, o + 2]
        sign += [-1.0, 1.0, -1.0]

    # 3. projected_gravity: [gx, gy, gz] * H
    base = 6 * h
    for k in range(h):
        o = base + 3 * k
        perm += [o, o + 1, o + 2]
        sign += [1.0, -1.0, 1.0]

    # 4-6. joint_pos_rel, joint_vel_rel, last_action: 16 * H each
    for block in range(3):
        base = 9 * h + block * 16 * h
        for k in range(h):
            o = base + 16 * k
            perm += [o + p for p in _LR_PERM_16]
            sign += _LR_SIGN_16

    # 7. pose_commands: [h, pitch, roll] * H
    base = 57 * h
    for k in range(h):
        o = base + 3 * k
        perm += [o, o + 1, o + 2]
        sign += [1.0, 1.0, -1.0]

    assert len(perm) == 60 * h and len(sign) == 60 * h
    return perm, sign


OBS_PERM_LIST, OBS_SIGN_LIST = _build_obs_mirror(10)
ACT_PERM_LIST = list(_LR_PERM_16)
ACT_SIGN_LIST = list(_LR_SIGN_16)


class MirrorTransform:
    """Fast GPU/CPU left-right mirror operator for (obs, act) batches."""

    def __init__(self, device: torch.device | str = "cpu"):
        dev = torch.device(device)
        self.obs_perm = torch.tensor(OBS_PERM_LIST, dtype=torch.long, device=dev)
        self.obs_sign = torch.tensor(OBS_SIGN_LIST, dtype=torch.float32, device=dev)
        self.act_perm = torch.tensor(ACT_PERM_LIST, dtype=torch.long, device=dev)
        self.act_sign = torch.tensor(ACT_SIGN_LIST, dtype=torch.float32, device=dev)

    def mirror_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return obs.index_select(-1, self.obs_perm) * self.obs_sign

    def mirror_act(self, act: torch.Tensor) -> torch.Tensor:
        return act.index_select(-1, self.act_perm) * self.act_sign
