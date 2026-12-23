"""Drift fixes for a teacher trained without the heading controller (D7; plan files 06 and 09).

track_heading_rate_percmd_exp   F3 / D3: the yaw-tracking kernel of `rewards.track_ang_vel_z_percmd_exp`, but on the
                                true heading rate (from the body rates and gravity, `cpg.heading_rate`) instead of
                                the body z gyro. In a gallop the body pitches and rolls, the z gyro is not the
                                heading rate (30 s at 5 m/s: -18.1 deg true vs -1.2 deg integrated z gyro), so the
                                stock kernel paid a robot for a heading drift it could not see.
LaneState                       F6: privileged critic input (never the actor's): cross-track error from the line the
                                robot was on when the straight command began, and the heading error against that
                                line, the same quantities `xgate.LaneKeep` penalises. A critic blind to what a
                                penalty depends on sees it as noise (file 09). Reference resets at episode start and
                                whenever the command turns, strafes or slows below v_on, as in LaneKeep.
"""
from __future__ import annotations

import math

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

from __PKG__.mjlab.gait import cpg
from __PKG__.mjlab.tasks.velocity.mdp.rewards import _axis_band_k

_ROBOT = SceneEntityCfg("robot")


def true_heading_rate(asset) -> torch.Tensor:
    w, g = asset.data.root_link_ang_vel_b, asset.data.projected_gravity_b
    return cpg.heading_rate(w[:, 1], w[:, 2], g[:, 1], g[:, 2])


def track_heading_rate_percmd_exp(env, command_name: str, k: float = 0.4, std_min: float = 0.25,
                                  std_max: float = 2.0, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """exp(-(cmd_yaw - psi_dot)^2 / std^2), std = clip(k |cmd_yaw|, min, max); psi_dot the true heading rate."""
    asset = env.scene[asset_cfg.name]
    cmd_yaw = env.command_manager.get_command(command_name)[:, 2]
    err2 = torch.square(cmd_yaw - true_heading_rate(asset))
    k_eff = k if getattr(env, "_xt_speed_stdk_yaw", None) is None else _axis_band_k(env, "yaw", cmd_yaw.abs())
    std = torch.clamp(k_eff * cmd_yaw.abs(), std_min, std_max)
    return torch.exp(-err2 / (std * std))


def track_heading_rate_lin(env, command_name: str, scale: float = 1.5,
                           asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """clamp(1 - |cmd_yaw - psi_dot| / scale, 0, 1) on TURN commands only (|cmd_yaw| >= 0.05): a constant pull when the
    turn is far from the command, where the exponential kernel is flat. Zero on straight commands."""
    asset = env.scene[asset_cfg.name]
    cmd_yaw = env.command_manager.get_command(command_name)[:, 2]
    err = torch.abs(cmd_yaw - true_heading_rate(asset))
    return (cmd_yaw.abs() >= 0.05).float() * torch.clamp(1.0 - err / scale, min=0.0, max=1.0)


def _straight_gate(env, command_name: str = "twist", vx_min: float = 0.1, settle_s: float = 0.5) -> torch.Tensor:
    """Bool [B]: forward straight command (vx >= vx_min, |vy| and |wz| < 0.05), off for settle_s after the command
    BECOMES straight, so the end of a turn is not punished. Computed once per step and shared by the terms below."""
    cmd = env.command_manager.get_command(command_name)
    straight = (cmd[:, 0] >= vx_min) & (cmd[:, 1].abs() < 0.05) & (cmd[:, 2].abs() < 0.05)
    if settle_s <= 0.0:
        return straight
    step = int(env.common_step_counter)
    st = getattr(env, "_xt_straight_settle", None)
    if st is not None and st["step"] == step and st["gate"].shape == straight.shape:
        return st["gate"]
    if st is None or st["timer"].shape != straight.shape:
        st = {"step": -1, "prev": straight.clone(), "timer": torch.zeros_like(cmd[:, 0]), "gate": straight.clone()}
    fresh = env.episode_length_buf <= 1
    timer = torch.where(fresh, torch.zeros_like(st["timer"]), (st["timer"] - float(env.step_dt)).clamp(min=0.0))
    prev = torch.where(fresh, straight, st["prev"])
    entered = straight & ~prev
    timer = torch.where(entered, torch.full_like(timer, settle_s), timer)
    timer = torch.where(straight, timer, torch.zeros_like(timer))
    gate = straight & (timer <= 0.0)
    env._xt_straight_settle = {"step": step, "prev": straight, "timer": timer, "gate": gate}
    return gate


def wheel_lr_eq(env, command_name: str = "twist", vx_min: float = 0.1, settle_s: float = 0.5,
                terms: tuple = ("Vel_FL", "Vel_FR", "Vel_RL", "Vel_RR")) -> torch.Tensor:
    """0.5 ((w_FL - w_FR)^2 + (w_RL - w_RR)^2) of the wheel speed targets (rad/s) on straight commands: a direct
    left-right prior on the wheels. Front-rear differences are left free (the bound loads the axles in turn)."""
    gate = _straight_gate(env, command_name, vx_min, settle_s).float()
    am = env.action_manager
    fl, fr, rl, rr = (am.get_term(n)._processed_actions[:, 0] for n in terms)
    return gate * 0.5 * (torch.square(fl - fr) + torch.square(rl - rr))


def straight_yaw_l2(env, command_name: str = "twist", vx_min: float = 0.1, settle_s: float = 0.5,
                    asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Squared true heading rate on straight commands (after the settling window)."""
    gate = _straight_gate(env, command_name, vx_min, settle_s).float()
    return gate * torch.square(true_heading_rate(env.scene[asset_cfg.name]))


class LaneState:
    """Observation term (critic only): [cross-track error / e0, heading error / h0], both clipped to +-3."""

    def __init__(self, cfg, env):
        n, dev = env.num_envs, env.device
        self.p0 = torch.zeros(n, 2, device=dev)
        self.h0 = torch.zeros(n, device=dev)
        self.init = torch.zeros(n, dtype=torch.bool, device=dev)

    def reset(self, env_ids=None):
        if env_ids is None:
            self.init[:] = False
        else:
            self.init[env_ids] = False

    def __call__(self, env, command_name: str = "twist", e0: float = 1.0, h0: float = 0.2,
                 v_on: float = 1.0) -> torch.Tensor:
        data = env.scene["robot"].data
        cmd = env.command_manager.get_command(command_name)
        straight = (cmd[:, 0] > v_on) & (cmd[:, 1].abs() < 0.05) & (cmd[:, 2].abs() < 0.05)
        p = data.root_link_pos_w[:, :2]
        fresh = ~self.init | ~straight
        self.p0 = torch.where(fresh[:, None], p, self.p0)
        self.h0 = torch.where(fresh, data.heading_w, self.h0)
        self.init |= True
        d = p - self.p0
        e = -torch.sin(self.h0) * d[:, 0] + torch.cos(self.h0) * d[:, 1]
        dh = torch.remainder(data.heading_w - self.h0 + math.pi, 2 * math.pi) - math.pi
        out = torch.stack([e / e0, dh / h0], dim=1).clamp(-3.0, 3.0)
        return out * straight.float().unsqueeze(1)
