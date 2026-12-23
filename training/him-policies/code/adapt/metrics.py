"""Physical per-episode metrics, logged as ``Episode_Metrics/<name>``.

Metrics have no weight and never touch the reward: mjlab's MetricsManager
averages each term over the episode (or takes its max) and the runner logs it
next to the reward terms. They are what the robot will be judged on, measured
in sim on every training episode:

  speed       vx (body forward), vx_peak, vx_err / vy_err / wz_err (|cmd - actual|)
  energy      power_w = sum |tau * qdot| over all 16 joints, power_peak_w,
              cot = power / (m g max(|v_xy|, 0.5))   (speed floored so standing
              does not divide by ~0; m includes the randomized payload)
  stability   tilt_deg_peak (roll/pitch from gravity; the hardware trips at 70),
              base_height
  limits      wheel_speed_peak (rad/s; rolling tops out at 40),
              torque_sat (share of joints at >= 95% of their torque limit),
              leg_limit_frac (share of leg joints within 5% of a joint limit)

Joint order is the deploy order (FL, FR, RL, RR x hip, thigh, calf, wheel).
"""

from __future__ import annotations

import torch

from mjlab.managers.metrics_manager import MetricsTermCfg

WHEEL_IDS = (3, 7, 11, 15)
LEG_IDS = tuple(i for i in range(16) if i not in WHEEL_IDS)
# hip, thigh, calf, wheel torque limits (N m), repeated per leg (deploy.yaml effort_limit)
EFFORT = (40.0, 40.0, 80.0, 14.0) * 4
GRAVITY = 9.81


def _robot(env):
    return env.scene["robot"]


def _cmd(env) -> torch.Tensor:
    return env.command_manager.get_command("twist")


# --- SPEED ---
def vx(env) -> torch.Tensor:
    return _robot(env).data.root_link_lin_vel_b[:, 0]


def vx_err(env) -> torch.Tensor:
    return (_cmd(env)[:, 0] - vx(env)).abs()


def vy_err(env) -> torch.Tensor:
    return (_cmd(env)[:, 1] - _robot(env).data.root_link_lin_vel_b[:, 1]).abs()


def wz_err(env) -> torch.Tensor:
    return (_cmd(env)[:, 2] - _robot(env).data.root_link_ang_vel_b[:, 2]).abs()


# --- ENERGY ---
def power_w(env) -> torch.Tensor:
    data = _robot(env).data
    return (data.qfrc_actuator * data.joint_vel).abs().sum(-1)


def cot(env) -> torch.Tensor:
    data = _robot(env).data
    mass = data.model.body_mass[:, data.indexing.body_ids].sum(-1)
    speed = data.root_link_lin_vel_b[:, :2].norm(dim=-1).clamp(min=0.5)
    return power_w(env) / (mass * GRAVITY * speed)


# --- STABILITY ---
def tilt_deg(env) -> torch.Tensor:
    g_z = _robot(env).data.projected_gravity_b[:, 2]
    return torch.rad2deg(torch.acos((-g_z).clamp(-1.0, 1.0)))


def base_height(env) -> torch.Tensor:
    return _robot(env).data.root_link_pos_w[:, 2]


# --- LIMITS ---
def wheel_speed(env) -> torch.Tensor:
    return _robot(env).data.joint_vel[:, list(WHEEL_IDS)].abs().max(-1).values


def torque_sat(env) -> torch.Tensor:
    tau = _robot(env).data.qfrc_actuator.abs()
    effort = torch.tensor(EFFORT, device=tau.device)
    return (tau >= 0.95 * effort).float().mean(-1)


def leg_limit_frac(env) -> torch.Tensor:
    data = _robot(env).data
    ids = list(LEG_IDS)
    q = data.joint_pos[:, ids]
    lo, hi = data.joint_pos_limits[:, ids, 0], data.joint_pos_limits[:, ids, 1]
    margin = 0.05 * (hi - lo)
    return ((q < lo + margin) | (q > hi - margin)).float().mean(-1)


METRICS = {
    "vx": (vx, "mean"),
    "vx_peak": (vx, "max"),
    "vx_err": (vx_err, "mean"),
    "vy_err": (vy_err, "mean"),
    "wz_err": (wz_err, "mean"),
    "power_w": (power_w, "mean"),
    "power_peak_w": (power_w, "max"),
    "cot": (cot, "mean"),
    "tilt_deg_peak": (tilt_deg, "max"),
    "base_height": (base_height, "mean"),
    "wheel_speed_peak": (wheel_speed, "max"),
    "torque_sat": (torque_sat, "mean"),
    "leg_limit_frac": (leg_limit_frac, "mean"),
}


def add_metrics(env_cfg) -> None:
    """Add every metric above to an env cfg in place (rewards are untouched)."""
    env_cfg.metrics = dict(env_cfg.metrics or {})
    for name, (func, reduce) in METRICS.items():
        env_cfg.metrics[name] = MetricsTermCfg(func=func, reduce=reduce)
