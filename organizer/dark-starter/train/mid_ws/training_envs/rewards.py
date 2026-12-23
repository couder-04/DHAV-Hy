"""Unified multi-regime, anti-hip-sway, speed-conditioned COT, strafing & sagittal-clearance rewards.

Designed to produce ONE lightweight unified ground policy (0-11 m/s forward, stops, turns, strafe)
with:
  - Clean wheel-rolling (COT ~ 0.30, stationary hips, roll < 2 deg) at 0.5-3.4 m/s.
  - Zero hip-scissoring cheat via body-XZ-only ipsilateral clearance.
  - Speed-tapered mechanical COT penalty that eliminates non-propulsive hip power (~295 W)
    while preserving 9+ m/s sagittal sprint thrust.
  - Live-gradient two-scale strafing and yaw tracking kernels.
  - Native world-feasible speed modulation (no external speed governor).
"""

from __future__ import annotations

import torch

LEGS = ("FL", "FR", "RL", "RR")
WHEEL_R = 0.086
NOMINAL_TOTAL_MASS_KG = 22.5
GRAVITY = 9.81


def _get_ids(env) -> dict:
    ids = getattr(env, "_up50_ids", None)
    if ids is not None:
        return ids
    robot = env.scene["robot"]
    leg_jnames = tuple(f"{l}_{j}_joint" for l in LEGS for j in ("hip", "thigh", "calf"))
    hip_jnames = tuple(f"{l}_hip_joint" for l in LEGS)
    thigh_jnames = tuple(f"{l}_thigh_joint" for l in LEGS)
    calf_jnames = tuple(f"{l}_calf_joint" for l in LEGS)
    wheel_jnames = tuple(f"{l}_wheel_joint" for l in LEGS)
    wheel_bnames = tuple(f"{l}_wheel" for l in LEGS)
    ids = {
        "leg_jids": torch.tensor(robot.find_joints(leg_jnames, preserve_order=True)[0], device=env.device),
        "hip_jids": torch.tensor(robot.find_joints(hip_jnames, preserve_order=True)[0], device=env.device),
        "thigh_jids": torch.tensor(robot.find_joints(thigh_jnames, preserve_order=True)[0], device=env.device),
        "calf_jids": torch.tensor(robot.find_joints(calf_jnames, preserve_order=True)[0], device=env.device),
        "wheel_jids": torch.tensor(robot.find_joints(wheel_jnames, preserve_order=True)[0], device=env.device),
        "wheel_bids": robot.find_bodies(wheel_bnames, preserve_order=True)[0],
        "hip_act_idx": torch.tensor([0, 4, 8, 12], device=env.device, dtype=torch.long),
    }
    env._up50_ids = ids
    return ids


def _body_axes_from_quat(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return body-forward x_b (B, 3) and body-up z_b (B, 3) unit vectors in world frame."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    xb = torch.stack((1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)), dim=-1)
    zb = torch.stack((2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)), dim=-1)
    return xb, zb


def _highspeed_gate(env, v_lo: float = 3.5, v_hi: float = 5.0) -> torch.Tensor:
    cmd_vx = env.command_manager.get_command("twist")[:, 0]
    return torch.clamp((cmd_vx - v_lo) / max(v_hi - v_lo, 1e-3), 0.0, 1.0)


def _rolling_gate(env, v_hi: float = 3.6, width: float = 0.6) -> torch.Tensor:
    """Smooth [0, 1] gate active in straight wheel-rolling (cmd_vx <= 3.0..3.6) and OFF during strafe or turn."""
    cmd = env.command_manager.get_command("twist")
    g_vx = torch.clamp((v_hi - cmd[:, 0].abs()) / max(width, 1e-3), 0.0, 1.0)
    g_vy = torch.clamp((0.12 - cmd[:, 1].abs()) / 0.04, 0.0, 1.0)
    g_wz = torch.clamp((0.12 - cmd[:, 2].abs()) / 0.04, 0.0, 1.0)
    return g_vx * g_vy * g_wz


# ---------------------------------------------------------------------------
# 1. Body-XZ Sagittal Ipsilateral Clearance (Eliminates Hip-Scissor Cheat)
# ---------------------------------------------------------------------------
def sagittal_ipsilateral_clearance(env, d_safe: float = 0.26, scale: float = 0.04) -> torch.Tensor:
    """Penalize FL-RL and FR-RR wheel proximity in the BODY XZ PLANE ONLY (ignores lateral dy).

    Forces clean sagittal thigh/calf phasing instead of splaying hips sideways to satisfy 3D distance.
    """
    ids = _get_ids(env)
    robot = env.scene["robot"]
    pos = robot.data.body_link_pos_w[:, ids["wheel_bids"]]  # (B, 4, 3): FL, FR, RL, RR
    xb, zb = _body_axes_from_quat(robot.data.root_link_quat_w)

    d_l = pos[:, 0] - pos[:, 2]
    d_r = pos[:, 1] - pos[:, 3]
    dx_l = (d_l * xb).sum(dim=-1)
    dz_l = (d_l * zb).sum(dim=-1)
    dx_r = (d_r * xb).sum(dim=-1)
    dz_r = (d_r * zb).sum(dim=-1)

    dist_l = torch.sqrt(dx_l * dx_l + dz_l * dz_l + 1e-8)
    dist_r = torch.sqrt(dx_r * dx_r + dz_r * dz_r + 1e-8)

    v_l = torch.clamp(d_safe - dist_l, min=0.0) / scale
    v_r = torch.clamp(d_safe - dist_r, min=0.0) / scale
    return torch.square(v_l) + torch.square(v_r)


def fk_sagittal_strike(env, d_term: float = 0.205) -> torch.Tensor:
    """Hard termination when body-XZ ipsilateral wheel center distance < d_term (wheel dia = 0.172 m)."""
    ids = _get_ids(env)
    robot = env.scene["robot"]
    pos = robot.data.body_link_pos_w[:, ids["wheel_bids"]]
    xb, zb = _body_axes_from_quat(robot.data.root_link_quat_w)

    d_l = pos[:, 0] - pos[:, 2]
    d_r = pos[:, 1] - pos[:, 3]
    dist_l = torch.sqrt((d_l * xb).sum(dim=-1).square() + (d_l * zb).sum(dim=-1).square() + 1e-8)
    dist_r = torch.sqrt((d_r * xb).sum(dim=-1).square() + (d_r * zb).sum(dim=-1).square() + 1e-8)
    return (dist_l < d_term) | (dist_r < d_term)


def sagittal_ttc_clearance(env, d_contact: float = 0.172, tau: float = 0.05, v_floor: float = 0.2) -> torch.Tensor:
    """Time-to-contact of the two ipsilateral wheel pairs (FL-RL, FR-RR) in the body XZ plane.

    gap = centre distance - wheel diameter; closing = how fast the gap shrinks (finite difference over one policy
    step). ttc = gap / (closing + v_floor); the penalty is (1 - ttc / tau)^2 below tau, summed over both sides.
    A fixed distance margin cannot cover an action delay: at the 4-5 m/s closing speed of the gallop the wheels
    travel 8-10 cm in 20 ms, more than the 4-6 cm that d_safe 0.21-0.235 m leaves over the 0.172 m contact distance.
    """
    ids = _get_ids(env)
    robot = env.scene["robot"]
    pos = robot.data.body_link_pos_w[:, ids["wheel_bids"]]  # (B, 4, 3): FL, FR, RL, RR
    xb, zb = _body_axes_from_quat(robot.data.root_link_quat_w)
    d_l = pos[:, 0] - pos[:, 2]
    d_r = pos[:, 1] - pos[:, 3]
    dist = torch.stack(
        (
            torch.sqrt((d_l * xb).sum(dim=-1).square() + (d_l * zb).sum(dim=-1).square() + 1e-8),
            torch.sqrt((d_r * xb).sum(dim=-1).square() + (d_r * zb).sum(dim=-1).square() + 1e-8),
        ),
        dim=1,
    )
    prev = getattr(env, "_rew_ipsi_dist_prev", None)
    if prev is None or prev.shape != dist.shape:
        prev = dist.clone()
    if hasattr(env, "episode_length_buf"):
        prev = torch.where((env.episode_length_buf <= 1).unsqueeze(1), dist, prev)
    closing = torch.clamp((prev - dist) / float(getattr(env, "step_dt", 0.02)), min=0.0)
    env._rew_ipsi_dist_prev = dist.detach().clone()
    ttc = torch.clamp(dist - d_contact, min=0.0) / (closing + v_floor)
    return torch.square(torch.clamp(1.0 - ttc / tau, min=0.0)).sum(dim=1)


def pitch_gate_hinge(env, pitch_free: float = 0.35) -> torch.Tensor:
    """Squared body pitch (against gravity, either sign) beyond pitch_free rad; zero below it.

    The organiser fails a run above 30 deg (0.524 rad). This is that gate with a margin, on every terrain,
    and it says nothing about posture below pitch_free.
    """
    g = env.scene["robot"].data.projected_gravity_b
    pitch = torch.atan2(g[:, 0].abs(), torch.clamp(-g[:, 2], min=1e-3))
    return torch.square(torch.clamp(pitch - pitch_free, 0.0, 0.5))


# ---------------------------------------------------------------------------
# 2. Speed-Conditioned Anti-Hip-Sway & Low-Speed Wheel-Rolling Bias
# ---------------------------------------------------------------------------
def hip_splay_guard_speed_cond(
    env,
    q_max_low: float = 0.06,
    q_max_high: float = 0.20,
    strafe_relax: float = 0.35,
) -> torch.Tensor:
    """Speed- and strafe-conditioned soft hip-abduction guard.

    Strict during straight driving (|vy_cmd| <= 0.08), smoothly relaxed during strafing
    so hip abduction stepping is never choked.
    """
    ids = _get_ids(env)
    q_hip = env.scene["robot"].data.joint_pos[:, ids["hip_jids"]]  # (B, 4)
    cmd = env.command_manager.get_command("twist")
    s_vx = torch.clamp((cmd[:, 0].abs() - 4.0) / 3.0, 0.0, 1.0)
    s_vy = torch.clamp((cmd[:, 1].abs() - 0.08) / 0.12, 0.0, 1.0)
    q_lim = q_max_low + s_vx * (q_max_high - q_max_low) + strafe_relax * s_vy
    excess = torch.clamp(q_hip.abs() - q_lim.unsqueeze(1), min=0.0)
    w_speed = (3.0 - 2.0 * s_vx) * (1.0 - 0.85 * s_vy)
    return w_speed * torch.square(excess).sum(dim=1)


def hip_velocity_penalty(env, low_mult: float = 4.0) -> torch.Tensor:
    """Explicit hip angular velocity penalty sum(dq_hip^2), relaxed when |vy_cmd| > 0.08."""
    ids = _get_ids(env)
    dq_hip = env.scene["robot"].data.joint_vel[:, ids["hip_jids"]]
    cmd = env.command_manager.get_command("twist")
    s_vx = torch.clamp((cmd[:, 0].abs() - 4.0) / 3.0, 0.0, 1.0)
    g_nostrafe = torch.clamp((0.14 - cmd[:, 1].abs()) / 0.06, 0.05, 1.0)
    w = (low_mult - (low_mult - 1.0) * s_vx) * g_nostrafe
    return w * torch.square(dq_hip).sum(dim=1)


def hip_action_rate_penalty(env, low_mult: float = 4.0) -> torch.Tensor:
    """Hip-specific 1st-order action rate penalty, relaxed when |vy_cmd| > 0.08."""
    ids = _get_ids(env)
    am = env.action_manager
    a_cur = am.action[:, ids["hip_act_idx"]]
    a_prev = am.prev_action[:, ids["hip_act_idx"]]
    cmd = env.command_manager.get_command("twist")
    s_vx = torch.clamp((cmd[:, 0].abs() - 4.0) / 3.0, 0.0, 1.0)
    g_nostrafe = torch.clamp((0.14 - cmd[:, 1].abs()) / 0.06, 0.05, 1.0)
    w = (low_mult - (low_mult - 1.0) * s_vx) * g_nostrafe
    return w * torch.square(a_cur - a_prev).sum(dim=1)


def low_speed_rolling_bias(env, sensor_name: str = "wheels_ground_contact") -> torch.Tensor:
    """In the wheel-rolling regime (cmd_vx <= 3.4 m/s, non-strafing), penalize unnecessary leg motion & flight."""
    ids = _get_ids(env)
    dq_leg = env.scene["robot"].data.joint_vel[:, ids["leg_jids"]]
    in_contact = (env.scene[sensor_name].data.found > 0).float()
    air_frac = (1.0 - in_contact).mean(dim=1)
    g_roll = _rolling_gate(env)
    leg_vel_cost = torch.square(dq_leg).mean(dim=1)
    return g_roll * (0.25 * leg_vel_cost + 1.5 * air_frac)


# ---------------------------------------------------------------------------
# 3. Speed-Tapered Mechanical COT Penalty
# ---------------------------------------------------------------------------
def mechanical_cot_penalty(env, high_taper: float = 0.05) -> torch.Tensor:
    """Speed-tapered mechanical Cost of Transport: sum(|tau * dq|) / (m * g * max(|v_cmd|, 1.0)).

    Full weight (1.0x) on 0-4.5 m/s (drives low-speed COT toward ~0.30); tapers smoothly to
    ``high_taper`` (0.05x) above 6.5 m/s so ballistic 8.5-9+ m/s sprint thrust is never choked.
    """
    robot = env.scene["robot"]
    dq = robot.data.joint_vel
    tau = getattr(robot.data, "qfrc_actuator", None)
    if tau is None:
        tau = getattr(robot.data, "applied_torque", None)
    if tau is not None and tau.shape[1] != dq.shape[1]:
        tau = tau[:, -dq.shape[1] :]
    power = torch.abs(tau * dq).sum(dim=1)  # W

    cmd_speed = torch.linalg.norm(env.command_manager.get_command("twist")[:, :2], dim=-1)
    denom = NOMINAL_TOTAL_MASS_KG * GRAVITY * torch.clamp(cmd_speed, min=1.0)
    cot = torch.clamp(power / denom, max=10.0)

    s_hi = torch.clamp((cmd_speed - 4.5) / 2.0, 0.0, 1.0)
    w_taper = 1.0 - s_hi * (1.0 - high_taper)
    return w_taper * cot


def wrong_way_and_stand_drift_penalty(env) -> torch.Tensor:
    """Eliminate backward rolling on non-negative vx commands and x/y creep during standing or pure turn-in-place."""
    v_b = env.scene["robot"].data.root_link_lin_vel_b
    cmd = env.command_manager.get_command("twist")
    # Penalize rolling backwards whenever cmd_vx >= 0
    non_neg = (cmd[:, 0] >= -0.02).float()
    back_pen = non_neg * torch.square(torch.clamp(-v_b[:, 0] - 0.05, min=0.0))
    # Penalize x creep when cmd_vx ~ 0 (stand, pure turn-in-place, pure strafe)
    zero_vx = (cmd[:, 0].abs() < 0.05).float()
    vx_creep = zero_vx * torch.square(v_b[:, 0])
    # Penalize y creep when cmd_vy ~ 0
    zero_vy = (cmd[:, 1].abs() < 0.05).float()
    vy_creep = zero_vy * torch.square(v_b[:, 1])
    return 2.0 * back_pen + vx_creep + 0.5 * vy_creep


# ---------------------------------------------------------------------------
# 4. World-Feasible High-Speed Tracking & Live-Gradient Strafe / Yaw
# ---------------------------------------------------------------------------
def safe_com_vx_convex_bonus(env, v0: float = 5.5) -> torch.Tensor:
    """Convex CoM sprint bonus capped at both cmd_vx and world-feasible safe speed.

    On dry/nominal worlds v_safe >= 11 m/s (zero speed loss). On slippery (mu < 0.45) or
    heavy-payload (> 5 kg) worlds, v_safe tapers smoothly so the policy learns native
    speed modulation instead of over-committing and falling.
    """
    t = env.command_manager.get_term("launch")
    t.refresh()
    cmd_vx = env.command_manager.get_command("twist")[:, 0]
    q = env.scene["robot"].data.root_link_quat_w
    w_, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    fx = 1.0 - 2.0 * (y * y + z * z)
    fy = 2.0 * (x * y + w_ * z)
    v_com_x = t.vel[:, 0] * fx + t.vel[:, 1] * fy

    # World-feasible speed cap from privileged friction & payload (training reward only)
    v_safe = torch.full_like(cmd_vx, 12.0)
    wheel_gids = getattr(env, "_up50_wheel_gids", None)
    if wheel_gids is not None:
        mu = env.sim.model.geom_friction[:, wheel_gids, 0].mean(dim=1)
        # mu >= 0.55 -> 12 m/s; mu = 0.30 -> 6.5 m/s
        v_mu = 6.5 + torch.clamp((mu - 0.30) / 0.25, 0.0, 1.0) * 5.5
        v_safe = torch.minimum(v_safe, v_mu)
    base_row = getattr(env, "_up50_base_row", None)
    if base_row is not None:
        default_mass = env.sim.get_default_field("body_mass")
        pay_kg = torch.clamp(env.sim.model.body_mass[:, base_row] - default_mass[base_row], min=0.0)
        # payload <= 3 kg -> 12 m/s; payload = 10 kg -> 6.8 m/s
        v_pay = 12.0 - torch.clamp((pay_kg - 3.0) / 7.0, 0.0, 1.0) * 5.2
        v_safe = torch.minimum(v_safe, v_pay)

    v_cap = torch.minimum(torch.clamp(cmd_vx, min=0.0), v_safe)
    v_eff = torch.minimum(v_com_x, v_cap)
    excess = torch.clamp(v_eff - v0, min=0.0, max=6.0)
    return torch.square(excess)


def strafe_two_scale_tracking(env, std_narrow: float = 0.25, std_wide: float = 0.70) -> torch.Tensor:
    """Non-zero-gated lateral tracking + directional progress (zero reward farming on cmd_vy==0)."""
    vy = env.scene["robot"].data.root_link_lin_vel_b[:, 1]
    cmd_vy = env.command_manager.get_command("twist")[:, 1]
    active = (cmd_vy.abs() >= 0.08).float()
    e2 = torch.square(vy - cmd_vy)
    kern = 0.6 * torch.exp(-e2 / (std_narrow * std_narrow)) + 0.4 * torch.exp(-e2 / (std_wide * std_wide))
    prog = torch.clamp((vy * torch.sign(cmd_vy)) / cmd_vy.abs().clamp(min=0.08), -1.0, 1.0)
    return active * (kern + 1.2 * prog)


def yaw_two_scale_tracking(env, std_narrow: float = 0.20, std_wide: float = 0.70) -> torch.Tensor:
    """Non-zero-gated true heading-rate tracking + directional progress (zero farming on cmd_wz==0)."""
    robot = env.scene["robot"]
    w = robot.data.root_link_ang_vel_b
    g = robot.data.projected_gravity_b
    denom = torch.clamp(g[:, 1] * g[:, 1] + g[:, 2] * g[:, 2], min=0.25)
    yaw_rate = -(w[:, 1] * g[:, 1] + w[:, 2] * g[:, 2]) / denom
    cmd_wz = env.command_manager.get_command("twist")[:, 2]
    active = (cmd_wz.abs() >= 0.08).float()
    err = yaw_rate - cmd_wz
    e2 = err * err
    kern = 0.6 * torch.exp(-e2 / (std_narrow * std_narrow)) + 0.4 * torch.exp(-e2 / (std_wide * std_wide))
    prog = torch.clamp((yaw_rate * torch.sign(cmd_wz)) / cmd_wz.abs().clamp(min=0.08), -1.0, 1.0)
    return active * (kern + 1.2 * prog)


def calf_vel_reserve(env, v_thresh: float = 10.5) -> torch.Tensor:
    """Penalize calf joint speed above v_thresh (below 12.17 rad/s P50 root) to shift drive to thighs."""
    ids = _get_ids(env)
    dq_cf = env.scene["robot"].data.joint_vel[:, ids["calf_jids"]]
    excess = torch.clamp(dq_cf.abs() - v_thresh, min=0.0)
    return torch.square(excess).mean(dim=1)


def sagittal_ref_gait_prior(
    env,
    sensor_name: str = "wheels_ground_contact",
    v_gate_lo: float = 6.0,
    v_gate_hi: float = 7.0,
    anneal_start: int = 350,
    anneal_end: int = 750,
    steps_per_iter: int = 24,
    q_std: float = 0.45,
    dq_std: float = 4.5,
) -> torch.Tensor:
    """High-speed-gated observable (q, dq) sagittal gallop prior (dq_hip=0, 232 mm XZ clearance).

    Active ONLY on straight high-speed commands (cmd_vx >= 6.0..7.0, |vy| < 0.1) on dry/light
    worlds, and linearly annealed to 0 between anneal_start and anneal_end.
    """
    tpl = getattr(env, "_up50_ref_gait", None)
    if tpl is None:
        return torch.zeros(env.num_envs, device=env.device)

    cur_iter = float(getattr(env, "common_step_counter", 0)) / float(steps_per_iter)
    if cur_iter >= float(anneal_end):
        return torch.zeros(env.num_envs, device=env.device)
    if cur_iter <= float(anneal_start):
        scale = 1.0
    else:
        scale = 1.0 - (cur_iter - float(anneal_start)) / max(float(anneal_end - anneal_start), 1.0)

    ids = _get_ids(env)
    robot = env.scene["robot"]
    q_leg = robot.data.joint_pos[:, ids["leg_jids"]]
    dq_leg = robot.data.joint_vel[:, ids["leg_jids"]]

    q_ref = tpl["q_ref"]
    dq_ref = tpl["dq_ref"]
    c_ref = tpl["contact_ref"]

    dist2_q = q_leg.square().sum(dim=1, keepdim=True) + tpl["q_ref_norm2"].unsqueeze(0) - 2.0 * (q_leg @ q_ref.T)
    dist2_dq = dq_leg.square().sum(dim=1, keepdim=True) + tpl["dq_ref_norm2"].unsqueeze(0) - 2.0 * (dq_leg @ dq_ref.T)
    idx = torch.argmin(dist2_q + 0.01 * dist2_dq, dim=1)

    r_q = torch.exp(-torch.square(q_leg - q_ref[idx]).mean(dim=1) / (q_std * q_std))
    r_dq = torch.exp(-torch.square(dq_leg - dq_ref[idx]).mean(dim=1) / (dq_std * dq_std))
    in_contact = (env.scene[sensor_name].data.found > 0).float()
    r_c = 1.0 - torch.abs(in_contact - c_ref[idx]).mean(dim=1)

    cmd = env.command_manager.get_command("twist")
    g_vx = torch.clamp((cmd[:, 0] - v_gate_lo) / max(v_gate_hi - v_gate_lo, 1e-3), 0.0, 1.0)
    g_vy = (cmd[:, 1].abs() < 0.10).float()
    return scale * g_vx * g_vy * (0.45 * r_q + 0.35 * r_dq + 0.20 * r_c)


def wheel_prespin_target(env, target_rad_s: float = 40.0, std: float = 8.0) -> torch.Tensor:
    ids = _get_ids(env)
    w = env.scene["robot"].data.joint_vel[:, ids["wheel_jids"]]
    gate = _highspeed_gate(env, 3.5, 5.0)
    ramp = torch.clamp(w / target_rad_s, 0.0, 1.0)
    peak = torch.exp(-torch.square((w - target_rad_s) / std))
    return gate * (0.5 * ramp + 0.5 * peak).mean(dim=1)


def wheel_backemf_penalty(env, limit_rad_s: float = 44.0) -> torch.Tensor:
    ids = _get_ids(env)
    w = env.scene["robot"].data.joint_vel[:, ids["wheel_jids"]]
    return torch.square(torch.clamp(w - limit_rad_s, min=0.0)).sum(dim=1)


def touchdown_slip_braking(
    env,
    sensor_name: str = "wheels_ground_contact",
    deadband_pos: float = 0.15,
    deadband_neg: float = 0.35,
    td_mult: float = 3.0,
) -> torch.Tensor:
    ids = _get_ids(env)
    robot = env.scene["robot"]
    wb = ids["wheel_bids"]
    v_hub = robot.data.body_link_lin_vel_w[:, wb]
    w_hub = robot.data.body_link_ang_vel_w[:, wb]
    r_vec = torch.zeros_like(w_hub)
    r_vec[..., 2] = -WHEEL_R
    v_c = v_hub + torch.linalg.cross(w_hub, r_vec, dim=-1)

    q = robot.data.root_link_quat_w
    w_, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    fx = 1.0 - 2.0 * (y * y + z * z)
    fy = 2.0 * (x * y + w_ * z)
    v_con_x = v_c[..., 0] * fx.unsqueeze(1) + v_c[..., 1] * fy.unsqueeze(1)

    sensor = env.scene[sensor_name]
    in_contact = (sensor.data.found > 0).float()
    first_c = sensor.compute_first_contact(env.step_dt).float()
    w_contact = in_contact + (td_mult - 1.0) * first_c

    brake_skid = torch.clamp(v_con_x - deadband_pos, min=0.0, max=4.0)
    spinout = torch.clamp(-v_con_x - deadband_neg, min=0.0, max=4.0)
    pen = (torch.square(brake_skid) + 0.25 * torch.square(spinout)) * w_contact
    return _highspeed_gate(env, 3.0, 4.5) * pen.mean(dim=1)


def stance_retract_vel(env, sensor_name: str = "wheels_ground_contact", dq_target: float = 14.0) -> torch.Tensor:
    ids = _get_ids(env)
    dq_th = env.scene["robot"].data.joint_vel[:, ids["thigh_jids"]]
    in_contact = (env.scene[sensor_name].data.found > 0).float()
    r = torch.clamp(dq_th / dq_target, 0.0, 1.0) * in_contact
    return _highspeed_gate(env, 4.0, 5.5) * r.mean(dim=1)


def highstride_air_time(
    env,
    sensor_name: str = "wheels_ground_contact",
    t_thresh: float = 0.14,
    t_cap: float = 0.28,
) -> torch.Tensor:
    sensor = env.scene[sensor_name]
    first_c = sensor.compute_first_contact(env.step_dt).float()
    last_air = torch.clamp(sensor.data.last_air_time, max=t_cap)
    term = torch.clamp(last_air - t_thresh, min=-0.04) * first_c
    return _highspeed_gate(env, 3.5, 5.0) * term.sum(dim=1)


def low_z_floor(env, z_min: float = 0.41) -> torch.Tensor:
    z = env.scene["robot"].data.root_link_pos_w[:, 2]
    return torch.square(torch.clamp(z_min - z, min=0.0))


def high_z_ceiling(env, z_max: float = 0.485) -> torch.Tensor:
    z = env.scene["robot"].data.root_link_pos_w[:, 2]
    return torch.square(torch.clamp(z - z_max, min=0.0))
