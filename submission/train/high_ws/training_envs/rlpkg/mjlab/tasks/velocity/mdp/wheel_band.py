"""Wheel-speed band term (T16H arm H7, plan file 12 lever L2). Training-time reward only.

Above a forward command of `v_on` the wheels are asked to stay below `w_max` rad/s. Near 38-40 rad/s the wheel motor has
no thrust left (file 12 section 2), and rolling at that speed is the "roll" mode that fills the 3.25-3.5 m/s hole; held
at 33-35 rad/s the wheels keep 20-30 N of thrust each and the legs carry the rest of the speed.

    r = 1(cmd_x > v_on) * mean_wheels( max(0, |w| - w_max) / scale )^2
"""

from __future__ import annotations

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg


def wheel_rim_band(
    env,
    w_max: float = 35.0,
    v_on: float = 3.0,
    scale: float = 5.0,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=(".*_wheel_joint",)),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    w = asset.data.joint_vel[:, asset_cfg.joint_ids].abs()
    cmd = env.command_manager.get_command(command_name)[:, 0]
    excess = ((w - w_max).clamp(min=0.0) / scale).square().mean(dim=1)
    return (cmd > v_on).float() * excess
