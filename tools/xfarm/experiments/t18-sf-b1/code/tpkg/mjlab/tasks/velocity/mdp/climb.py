"""Climbing terms (C1, 15 Nov). Training-time rewards only.

wheel_stumble: share of wheels pushing INTO something rather than resting on it: net contact force with
|F_xy| > ratio * |F_z| and |F| > f_min N (the open-source wheeled / parkour repos' feet_stumble, per wheel). Rolling
traction stays below mu * F_z <= 1.2 F_z, so ratio 2.5 leaves normal driving alone; a wheel pressed against a riser
(the wall-crawl seen on HS, 15 Nov) trips it.
"""
from __future__ import annotations

import torch


def wheel_stumble(env, sensor_name: str, ratio: float = 2.5, f_min: float = 20.0) -> torch.Tensor:
    f = env.scene[sensor_name].data.force                       # [B, 4, 3] net force per wheel
    fxy = torch.norm(f[..., :2], dim=-1)
    fz = f[..., 2].abs()
    hit = (fxy > ratio * fz) & (torch.norm(f, dim=-1) > f_min)
    return hit.float().mean(dim=1)
