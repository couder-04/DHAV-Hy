"""RMA3 high-speed wheel-leg rewards.

The terms in this module implement the rolling-to-gallop transition:

* below the realistic rolling ceiling the wheels do the work;
* above it, the legs must add forward force while the wheels roll, brake, or
  leave the ground;
* diagonal pairs (FL+RR, FR+RL) are rewarded for trot synchronization;
* actuator, joint-limit, wheel-speed, CoM, and drift shoulders keep the
  behaviour inside the hardware envelope.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

from . import rewards as xr

if TYPE_CHECKING:
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def speed_gate(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    v_start: float = 3.0,
    v_end: float = 3.6,
) -> torch.Tensor:
    """0 below the rolling ceiling, 1 once the leg-sweep lane is active."""
    cmd = env.command_manager.get_command(command_name)
    return torch.clamp((cmd[:, 0] - v_start) / max(v_end - v_start, 1e-6), 0.0, 1.0)


def _upright(asset: Entity) -> torch.Tensor:
    return torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 1.0)


def leg_sweep_reward(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    v_start: float = 3.0,
    v_end: float = 3.6,
    a_ref: float = 3.0,
    ema: float = 0.25,
) -> torch.Tensor:
    """Forward body acceleration not explained by gravity, at wheel saturation.

    The gate turns on only above the realistic rolling ceiling, so the term
    cannot substitute for ordinary wheel acceleration at low speed. The
    gravity subtraction makes downhill rolling free rather than paid as
    "leg thrust".
    """
    asset: Entity = env.scene[asset_cfg.name]
    vx = asset.data.root_link_lin_vel_b[:, 0]
    prev = getattr(env, "_xt_rma3_prev_vx", None)
    if prev is None or prev.shape[0] != vx.shape[0]:
        env._xt_rma3_prev_vx = vx.clone()
        env._xt_rma3_accel_ema = torch.zeros_like(vx)
        return torch.zeros_like(vx)
    dt = float(env.step_dt)
    a = (vx - prev) / dt
    env._xt_rma3_prev_vx = vx.clone()
    a_prop = a - 9.81 * asset.data.projected_gravity_b[:, 0]
    a_prop = torch.where(env.episode_length_buf <= 1, torch.zeros_like(a_prop), a_prop)
    old = getattr(env, "_xt_rma3_accel_ema", torch.zeros_like(a_prop))
    filt = ema * a_prop + (1.0 - ema) * old
    env._xt_rma3_accel_ema = filt
    gate = speed_gate(env, command_name, v_start, v_end)
    return gate * _upright(asset) * torch.clamp(filt / a_ref, 0.0, 1.0)


def diagonal_trot_reward(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str = "twist",
    std: float = 0.10,
    max_err: float = 0.35,
    v_start: float = 3.0,
    v_end: float = 3.6,
) -> torch.Tensor:
    """Synchronize FL+RR and FR+RL, and anti-phase the two diagonals."""
    sensor = env.scene[sensor_name]
    air = sensor.data.current_air_time
    con = sensor.data.current_contact_time
    if air is None or con is None:
        return torch.zeros(env.num_envs, device=env.device)

    def _sync(a: int, b: int) -> torch.Tensor:
        sq_air = torch.clamp(torch.square(air[:, a] - air[:, b]), max=max_err ** 2)
        sq_con = torch.clamp(torch.square(con[:, a] - con[:, b]), max=max_err ** 2)
        return torch.exp(-(sq_air + sq_con) / std)

    def _async(a: int, b: int) -> torch.Tensor:
        sq_a = torch.clamp(torch.square(air[:, a] - con[:, b]), max=max_err ** 2)
        sq_b = torch.clamp(torch.square(con[:, a] - air[:, b]), max=max_err ** 2)
        return torch.exp(-(sq_a + sq_b) / std)

    sync = _sync(0, 3) * _sync(1, 2)
    asyncr = _async(0, 1) * _async(0, 2) * _async(3, 1) * _async(3, 2)
    gate = speed_gate(env, command_name, v_start, v_end)
    return gate * sync * asyncr


def diagonal_flight_reward(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str = "twist",
    grace: float = 0.02,
    v_start: float = 3.0,
    v_end: float = 3.6,
) -> torch.Tensor:
    """Reward a diagonal pair leaving the ground together."""
    sensor = env.scene[sensor_name]
    air = sensor.data.current_air_time
    if air is None:
        return torch.zeros(env.num_envs, device=env.device)
    a = (air[:, 0] > grace) & (air[:, 3] > grace)
    b = (air[:, 1] > grace) & (air[:, 2] > grace)
    gate = speed_gate(env, command_name, v_start, v_end)
    return gate * 0.5 * (a.float() + b.float())


def wheel_speed_reserve(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", joint_names=(".*_wheel_joint",)
    ),
    soft: float = 34.5,
    hard: float = 36.0,
    contact_threshold: float = 1.0,
) -> torch.Tensor:
    """Penalize wheel speed above the realistic asphalt rolling envelope.

    Only load-bearing wheels are charged; a wheel in flight may spin freely.
    """
    asset: Entity = env.scene[asset_cfg.name]
    sensor = env.scene[sensor_name]
    w = asset.data.joint_vel[:, asset_cfg.joint_ids].abs()
    force = sensor.data.force
    if force is None:
        active = torch.ones_like(w, dtype=torch.bool)
    else:
        active = torch.norm(force, dim=-1) > contact_threshold
    excess = torch.clamp((w - soft) / max(hard - soft, 1e-6), 0.0, 1.0)
    return torch.sum(torch.square(excess) * active.float(), dim=1)


def joint_limit_margin(
    env: "ManagerBasedRlEnv",
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", joint_names=(".*_calf_joint",)
    ),
    margin: float = 0.05,
) -> torch.Tensor:
    """Quadratic soft barrier inside the hard joint range."""
    asset: Entity = env.scene[asset_cfg.name]
    local = asset_cfg.joint_ids
    if isinstance(local, slice):
        local_ids = list(range(asset.num_joints))
    else:
        local_ids = [int(i) for i in local]
    key = tuple(local_ids)
    cache = getattr(env, "_xt_rma3_joint_limits", None)
    if cache is None or cache[0] != key:
        gids = asset.indexing.joint_ids[torch.tensor(local_ids, device=asset.indexing.joint_ids.device)]
        rng = env.sim.mj_model.jnt_range[gids.detach().cpu().numpy()]
        lo = torch.tensor(rng[:, 0], dtype=torch.float32, device=env.device)
        hi = torch.tensor(rng[:, 1], dtype=torch.float32, device=env.device)
        env._xt_rma3_joint_limits = (key, lo, hi)
    _, lo, hi = env._xt_rma3_joint_limits
    q = asset.data.joint_pos[:, local_ids]
    upper = torch.clamp(q - (hi - margin), min=0.0)
    lower = torch.clamp((lo + margin) - q, min=0.0)
    return torch.sum(torch.square(upper) + torch.square(lower), dim=1)


def wheel_air_dwell_speed(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str = "twist",
    grace: float = 0.01,
    ramp: float = 0.04,
    speed_relax: float = 0.9,
    v_start: float = 3.0,
    v_end: float = 3.6,
) -> torch.Tensor:
    """Wheel-air penalty that fades out in the gallop lane."""
    dwell = xr.wheel_air_dwell(env, sensor_name, grace=grace, ramp=ramp)
    return dwell * (1.0 - speed_relax * speed_gate(env, command_name, v_start, v_end))


def joint_pos_penalty_speed(
    env: "ManagerBasedRlEnv",
    command_name: str,
    asset_cfg: SceneEntityCfg,
    stand_still_scale: float,
    velocity_threshold: float,
    command_threshold: float,
    speed_relax: float = 0.7,
    v_start: float = 3.0,
    v_end: float = 3.6,
) -> torch.Tensor:
    """Pose penalty that fades out in the gallop lane."""
    pen = xr.joint_pos_penalty(
        env, command_name, asset_cfg, stand_still_scale,
        velocity_threshold, command_threshold,
    )
    return pen * (1.0 - speed_relax * speed_gate(env, command_name, v_start, v_end))


def com_margin_low_speed(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    asset_cfg: SceneEntityCfg,
    command_name: str = "twist",
    alpha: float = 0.10,
    safety_margin: float = 0.03,
    min_contacts: int = 3,
    v_start: float = 3.0,
    v_end: float = 3.6,
) -> torch.Tensor:
    """Static CoM support penalty, disabled during high-speed flight phases."""
    pen = xr.com_outside_support_polygon(
        env, sensor_name, asset_cfg,
        alpha=alpha, safety_margin=safety_margin, min_contacts=min_contacts,
    )
    return pen * (1.0 - speed_gate(env, command_name, v_start, v_end))
