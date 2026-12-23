"""Reference definitions of the benchmark's section-6 reward terms.

One table (``REWARD_TERMS``) shared by the evaluator (per-step reward traces in
the v1.2 step logs) and by xfarm (training reward defaults / override layer).
Each term is computed per policy step from logged quantities and multiplied by
its weight; no ``dt`` factor is applied (the trainer's own scaling may differ).
These are reference implementations from logged data, so terms that need
training-only state (e.g. the stumble candidate) are not part of the table.
"""

from __future__ import annotations

import numpy as np

# name: (group, weight, description)
REWARD_TERMS: dict[str, tuple[str, float, str]] = {
    "track_lin_vel_x_exp": ("tracking", 1.0, "exp(-(vx - cx)^2 / s(c)^2), s(c) = 0.25 + 0.15 |c|"),
    "track_lin_vel_x_lin": ("tracking", 0.3, "1 - min(|vx - cx| / max(|cx|, 0.5), 1)"),
    "track_lin_vel_y_exp": ("tracking", 1.0, "exp(-(vy - cy)^2 / s(c)^2)"),
    "track_lin_vel_y_lin": ("tracking", 0.3, "1 - min(|vy - cy| / max(|cy|, 0.5), 1)"),
    "track_planar_vel_1s": ("tracking", 0.5, "exp(-|mean_1s(v_xy) - c_xy|^2 / s(|c|)^2)"),
    "track_yaw_rate": ("tracking", 1.0, "exp(-(wz - cwz)^2 / 0.25)"),
    "progress": ("tracking", 1.0, "clip(v_xy . c_xy / max(|c_xy|, 0.1)^2, -1, 1); 0 without a command"),
    "lin_vel_z_l2": ("body_stability", -2.0, "vz^2"),
    "ang_vel_xy_l2": ("body_stability", -0.05, "wx^2 + wy^2"),
    "orientation_l2": ("body_stability", -2.5, "gx^2 + gy^2 (projected gravity)"),
    "base_height_l2": ("body_stability", -5.0, "(h - h_nominal)^2"),
    "leg_torque_l2": ("effort", -2e-5, "sum leg tau^2"),
    "leg_action_rate_l2": ("effort", -0.08, "sum leg (a_t - a_t-1)^2"),
    "leg_action_acc_l2": ("effort", -0.04, "sum leg (a_t - 2 a_t-1 + a_t-2)^2"),
    "wheel_action_rate_l2": ("effort", -0.01, "sum wheel (a_t - a_t-1)^2"),
    "wheel_action_acc_l2": ("effort", -0.005, "sum wheel (a_t - 2 a_t-1 + a_t-2)^2"),
    "mech_power": ("effort", -5e-5, "sum |tau * qdot|"),
    "contact_force_moving": ("effort", -2e-5, "sum wheel normal force^2 while |c| > 0.1"),
    "wheel_air_time": ("contact", -1.0, "number of wheels off the ground x dt"),
    "touchdown_count": ("contact", -0.005, "wheels touching down this step"),
    "soft_landing": ("contact", -2e-3, "normal force at touchdown"),
    "hip_deviation": ("posture", -0.1, "sum |q_hip - q_hip_default|"),
    "joint_position": ("posture", -0.5, "sum (q_leg - q_default)^2"),
    "stand_still": ("posture", -0.5, "sum |q_leg - q_default| when |c| < 0.1"),
    "motion_without_command": ("posture", -5e-3, "sum qdot_leg^2 when |c| < 0.1"),
    "off_direction_motion": ("posture", -0.5, "speed perpendicular to the commanded direction, squared"),
    "joint_limits": ("posture", -1.0, "sum leg max(0, -distance to limit)"),
    "self_collision": ("posture", -1.0, "1 on a self-contact step"),
}
TERMINATION_TILT_DEG = 70.0
"""Episode ends at |roll| or |pitch| >= 70 deg (training default and evaluation)."""


def _sig(c):
    return 0.25 + 0.15 * np.abs(c)


def reward_terms(s: dict, c, dt: float = 0.02) -> dict[str, np.ndarray]:
    """Weighted per-step values of every term from a StepRecorder output ``s``."""
    from .contract import WHEEL_MASK
    cmd = s["cmd"][:, :3]
    v = s["true_lin_vel_b"]
    w = s["true_ang_vel_b"]
    g = s["true_proj_grav"]
    n = len(cmd)
    leg = ~WHEEL_MASK
    a = s["action_raw"]
    da = np.diff(a, axis=0, prepend=a[:1])
    dda = np.diff(da, axis=0, prepend=da[:1])
    q, dq, tau = s["true_q"], s["true_dq"], s["tau"]
    q0 = np.asarray(c.default_joint_pos)
    cn = np.linalg.norm(cmd[:, :2], axis=1)
    idle = (cn < 0.1) & (np.abs(cmd[:, 2]) < 0.1)
    k = max(1, round(1.0 / dt))
    cs = np.cumsum(np.vstack([np.zeros((1, 2)), v[:, :2]]), axis=0)
    idx = np.arange(1, n + 1)
    lo = np.maximum(idx - k, 0)
    v1s = (cs[idx] - cs[lo]) / (idx - lo)[:, None]
    contact = s["wheel_contact"].astype(bool)
    prev = np.vstack([contact[:1], contact[:-1]])
    td = contact & ~prev
    fz = s["wheel_contact_force"][:, :, 0]
    hip = np.array([i % 4 == 0 for i in range(16)])
    unit = np.where(cn[:, None] > 1e-6, cmd[:, :2] / np.maximum(cn, 1e-6)[:, None], 0.0)
    perp = v[:, :2] - np.sum(v[:, :2] * unit, axis=1)[:, None] * unit
    raw = {
        "track_lin_vel_x_exp": np.exp(-(v[:, 0] - cmd[:, 0]) ** 2 / _sig(cmd[:, 0]) ** 2),
        "track_lin_vel_x_lin": 1 - np.minimum(np.abs(v[:, 0] - cmd[:, 0]) / np.maximum(np.abs(cmd[:, 0]), 0.5), 1),
        "track_lin_vel_y_exp": np.exp(-(v[:, 1] - cmd[:, 1]) ** 2 / _sig(cmd[:, 1]) ** 2),
        "track_lin_vel_y_lin": 1 - np.minimum(np.abs(v[:, 1] - cmd[:, 1]) / np.maximum(np.abs(cmd[:, 1]), 0.5), 1),
        "track_planar_vel_1s": np.exp(-np.sum((v1s - cmd[:, :2]) ** 2, axis=1) / _sig(cn) ** 2),
        "track_yaw_rate": np.exp(-(w[:, 2] - cmd[:, 2]) ** 2 / 0.25),
        "progress": np.where(cn > 0.1, np.clip(np.sum(v[:, :2] * cmd[:, :2], axis=1)
                                               / np.maximum(cn, 0.1) ** 2, -1, 1), 0.0),
        "lin_vel_z_l2": v[:, 2] ** 2,
        "ang_vel_xy_l2": w[:, 0] ** 2 + w[:, 1] ** 2,
        "orientation_l2": g[:, 0] ** 2 + g[:, 1] ** 2,
        "base_height_l2": (s["height_above_ground"] - c.nominal_height) ** 2,
        "leg_torque_l2": np.sum(tau[:, leg] ** 2, axis=1),
        "leg_action_rate_l2": np.sum(da[:, leg] ** 2, axis=1),
        "leg_action_acc_l2": np.sum(dda[:, leg] ** 2, axis=1),
        "wheel_action_rate_l2": np.sum(da[:, ~leg] ** 2, axis=1),
        "wheel_action_acc_l2": np.sum(dda[:, ~leg] ** 2, axis=1),
        "mech_power": np.sum(np.abs(tau * dq), axis=1),
        "contact_force_moving": np.where(cn > 0.1, np.sum(fz ** 2, axis=1), 0.0),
        "wheel_air_time": np.sum(~contact, axis=1) * dt,
        "touchdown_count": np.sum(td, axis=1).astype(float),
        "soft_landing": np.sum(np.where(td, fz, 0.0), axis=1),
        "hip_deviation": np.sum(np.abs(q[:, hip] - q0[hip]), axis=1),
        "joint_position": np.sum((q[:, leg] - q0[leg]) ** 2, axis=1),
        "stand_still": np.where(idle, np.sum(np.abs(q[:, leg] - q0[leg]), axis=1), 0.0),
        "motion_without_command": np.where(idle, np.sum(dq[:, leg] ** 2, axis=1), 0.0),
        "off_direction_motion": np.where(cn > 0.1, np.sum(perp ** 2, axis=1), 0.0),
        "joint_limits": np.nansum(np.maximum(0.0, -s["joint_limit_dist"]), axis=1),
        "self_collision": s["self_collision"].astype(float),
    }
    return {k: raw[k] * REWARD_TERMS[k][1] for k in REWARD_TERMS}


def table_markdown() -> str:
    lines = ["| term | group | weight | definition |", "|---|---|---|---|"]
    for k, (grp, wt, desc) in REWARD_TERMS.items():
        lines.append(f"| `{k}` | {grp} | {wt:g} | {desc} |")
    return "\n".join(lines)
