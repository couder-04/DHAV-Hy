"""RMA4 stability and phase-aware reward terms."""
from __future__ import annotations
import math
from typing import TYPE_CHECKING
import torch
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from . import rewards as xr

if TYPE_CHECKING:
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv

_DEFAULT = SceneEntityCfg("robot")


def _gate(env, command_name, v_start=2.5, v_end=3.5):
    cmd = env.command_manager.get_command(command_name)
    return torch.clamp((cmd[:, 0].abs() - v_start) / max(v_end - v_start, 1e-6), 0.0, 1.0)


def lateral_velocity_penalty(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT,
    v_start: float = 2.5,
    v_end: float = 3.5,
) -> torch.Tensor:
    """Penalize lateral velocity error relative to the command at high speed."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    err = asset.data.root_link_lin_vel_b[:, 1] - cmd[:, 1]
    return _gate(env, command_name, v_start, v_end) * torch.square(err)


def heading_drift_penalty(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT,
    v_start: float = 2.5,
    v_end: float = 3.5,
) -> torch.Tensor:
    """Penalize unwanted heading when the command is nearly straight."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    straight = (cmd[:, 1].abs() < 0.2) & (cmd[:, 2].abs() < 0.2)
    return _gate(env, command_name, v_start, v_end) * straight.float() * torch.square(
        torch.sin(asset.data.heading_w)
    )


def slip_excess(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str = "twist",
    wheel_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=(".*_wheel_joint",)),
    v_start: float = 3.0,
    v_end: float = 3.6,
    deadband: float = 0.35,
) -> torch.Tensor:
    """Penalize excessive wheel slip above a controlled-slip deadband."""
    asset: Entity = env.scene[wheel_cfg.name]
    sensor = env.scene[sensor_name]
    force = sensor.data.force
    wheel_ids = [i for i, n in enumerate(asset.joint_names) if n.endswith("_wheel_joint")]
    active = torch.norm(force, dim=-1) > 1.0 if force is not None else torch.ones(
        (env.num_envs, len(wheel_ids)), dtype=torch.bool, device=env.device)
    vx = asset.data.root_link_lin_vel_b[:, 0]
    surf = asset.data.joint_vel[:, wheel_ids] * 0.086
    excess = torch.abs(surf - vx.unsqueeze(1)) - deadband
    excess = torch.clamp(excess, min=0.0)
    return _gate(env, command_name, v_start, v_end) * torch.sum(
        torch.square(excess) * active.float(), dim=1)


def high_speed_com(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str = "twist",
    site_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    v_start: float = 3.0,
    v_end: float = 3.6,
    alpha: float = 0.05,
    safety_margin: float = 0.02,
) -> torch.Tensor:
    pen = xr.com_outside_support_polygon(
        env, sensor_name, site_cfg, alpha=alpha,
        safety_margin=safety_margin, min_contacts=3)
    return _gate(env, command_name, v_start, v_end) * pen


def phase_contact(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str = "twist",
    v_start: float = 3.0,
    v_end: float = 3.6,
    duty: float = 0.5,
) -> torch.Tensor:
    """Reward contact during the CPG's desired stance half-cycle."""
    cmd = env.command_manager.get_command(command_name)
    v = cmd[:, 0]
    gate = _gate(env, command_name, v_start, v_end)
    f = torch.clamp(1.5 + 0.4 * (v - 3.0), 1.5, 4.0)
    t = env.episode_length_buf.to(v.dtype) * float(env.step_dt)
    base = 2.0 * math.pi * f * t
    sensor = env.scene[sensor_name]
    force = sensor.data.force
    if force is None:
        return torch.zeros(env.num_envs, device=env.device)
    contact = torch.norm(force, dim=-1) > 1.0
    offsets = torch.tensor([0.0, math.pi, math.pi, 0.0], device=env.device)
    phase = (base.unsqueeze(1) + offsets.unsqueeze(0)) % (2.0 * math.pi)
    u = phase / (2.0 * math.pi)
    desired = ((u >= 0.5) & (u < 0.5 + duty)).float()
    out = torch.mean((1.0 - torch.abs(contact.float() - desired)), dim=1)
    return gate * out
