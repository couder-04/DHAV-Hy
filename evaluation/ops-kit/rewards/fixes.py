"""Reward-conflict fixes for the xTerra DHAV-Hy stacks (see REWARD_ANALYSIS.md, conflicts C1-C6).

Drop-in mjlab reward functions (signature `fn(env, **params) -> Tensor[num_envs]`), written against the same
helpers and data fields as `dark/sf28_full/training/unified_p50/rewards.py` (`_get_ids`, `_body_axes_from_quat`,
`env.scene["robot"].data.*`, contact sensors via `env.scene[sensor_name].data.found/force`).

Wire-up example for train_unified.py / train_sprint_p50.py (weights from REWARD_ANALYSIS.md section 5):

    import fixes as FX
    r.pop("self_collisions", None)
    r["self_contact_vs_bonus"] = RewardTermCfg(func=FX.self_contact_vs_bonus, weight=-1.0,
        params={"sensor_name": "self_collision", "v0": BONUS_V0, "bonus_w": BONUS_W, "base": 5.0})
    r["calf_hip_barrier"] = RewardTermCfg(func=FX.calf_hip_barrier, weight=-20.0, params={"margin": 0.25})
    r["rt_overspeed"] = RewardTermCfg(func=FX.overspeed_all, weight=-2.0, params={"slack": 0.3})
    r["track_lin_vel_x_safe"] = RewardTermCfg(func=FX.track_lin_vel_x_safe, weight=6.0, params={"std": 0.6})
    r["flat_orientation"] = RewardTermCfg(func=FX.orientation_slope_relative, weight=-3.0, params={"keep": 0.6})
    r["hip_splay_guard_speed_cond"] = RewardTermCfg(func=FX.hip_splay_yaw_relaxed, weight=-30.0,
        params={"q_max_low": 0.06, "q_max_high": 0.12, "strafe_relax": 0.30, "yaw_relax": 0.15})   # sf_L23 values
    env_cfg.terminations["self_contact_hard"] = TerminationTermCfg(func=FX.self_contact_force_over,
        params={"sensor_name": "self_collision", "force_n": 30.0, "v_min": 4.0})      # sprint stages only

Use the same `v_safe` everywhere: `v_safe(env)` below is the formula of `safe_com_vx_convex_bonus` (friction and
payload taper), so every speed term asks for the same, feasible speed.
"""
from __future__ import annotations

import torch

try:                                   # the team's helpers (unified_p50/rewards.py)
    from rewards import _body_axes_from_quat, _get_ids  # type: ignore
except Exception:                      # pragma: no cover - keeps the module importable for review
    _get_ids = None
    _body_axes_from_quat = None

CALF_Q_LO = -2.80                      # rad, most-flexed calf limit (dhav1w.xml: range="-2.80 -0.86")


# ----------------------------------------------------------------------------- helpers
def _vx_cmd(env):
    vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    cmd = env.command_manager.get_command("twist")
    return vx, cmd


def v_safe(env) -> torch.Tensor:
    """World-feasible speed from privileged friction and payload (same law as safe_com_vx_convex_bonus)."""
    cmd = env.command_manager.get_command("twist")[:, 0]
    vs = torch.full_like(cmd, 12.0)
    gids = getattr(env, "_up50_wheel_gids", None)
    if gids is not None:
        mu = env.sim.model.geom_friction[:, gids, 0].mean(dim=1)
        vs = torch.minimum(vs, 6.5 + torch.clamp((mu - 0.30) / 0.25, 0.0, 1.0) * 5.5)
    row = getattr(env, "_up50_base_row", None)
    if row is not None:
        m0 = env.sim.get_default_field("body_mass")[row]
        pay = torch.clamp(env.sim.model.body_mass[:, row] - m0, min=0.0)
        vs = torch.minimum(vs, 12.0 - torch.clamp((pay - 3.0) / 7.0, 0.0, 1.0) * 5.2)
    return vs


def payload_kg(env) -> torch.Tensor:
    row = getattr(env, "_up50_base_row", None)
    n = env.num_envs
    if row is None:
        return torch.zeros(n, device=env.device)
    m0 = env.sim.get_default_field("body_mass")[row]
    return torch.clamp(env.sim.model.body_mass[:, row] - m0, min=0.0)


# ----------------------------------------------------------------------------- C1: contact must never pay
def self_contact_vs_bonus(env, sensor_name: str = "self_collision", v0: float = 4.0, bonus_w: float = 2.5,
                          base: float = 5.0) -> torch.Tensor:
    """Self-contact cost that grows with the convex speed bonus the policy is earning at this speed.

    cost = any_contact * (base + bonus_w * relu(v - v0)^2)    -> contact is always worth more than the speed it buys.
    """
    found = env.scene[sensor_name].data.found
    hit = (found.reshape(found.shape[0], -1) > 0).any(dim=1).float()
    vx, _ = _vx_cmd(env)
    return hit * (base + bonus_w * torch.square(torch.clamp(vx - v0, min=0.0, max=6.0)))


def self_contact_force_over(env, sensor_name: str = "self_collision", force_n: float = 30.0,
                            v_min: float = 4.0) -> torch.Tensor:
    """Termination: self-contact normal force above force_n while faster than v_min (sprint training)."""
    f = env.scene[sensor_name].data.force
    fmag = torch.linalg.norm(f.reshape(f.shape[0], -1, 3), dim=-1).amax(dim=1)
    vx, _ = _vx_cmd(env)
    return (fmag > force_n) & (vx > v_min)


# ----------------------------------------------------------------------------- C2: the pair that touches
def calf_hip_barrier(env, margin: float = 0.25, q_lo: float = CALF_Q_LO) -> torch.Tensor:
    """Squared barrier on the calf approaching its most-flexed limit (calf folding into its own hip/thigh).
    Zero when every calf is more than `margin` rad from the limit; 1.0 per calf at the limit."""
    ids = _get_ids(env)
    q = env.scene["robot"].data.joint_pos[:, ids["calf_jids"]]
    return torch.square(torch.clamp((q_lo + margin) - q, min=0.0) / margin).sum(dim=1)


# ----------------------------------------------------------------------------- C3: overspeed at every command
def overspeed_all(env, slack: float = 0.3) -> torch.Tensor:
    vx, cmd = _vx_cmd(env)
    fwd = (cmd[:, 0] > 0.2).float()
    return fwd * torch.square(torch.clamp(vx - cmd[:, 0] - slack, 0.0, 4.0))


# ----------------------------------------------------------------------------- C4: one feasible speed target
def track_lin_vel_x_safe(env, std: float = 0.6, lo: float = 2.0) -> torch.Tensor:
    """Narrow forward tracker toward v_ref = min(cmd, v_safe): the same target as the convex bonus, all commands >= lo."""
    vx, cmd = _vx_cmd(env)
    v_ref = torch.minimum(cmd[:, 0], v_safe(env))
    g = (cmd[:, 0] >= lo).float()
    return g * torch.exp(-torch.square((vx - v_ref) / std))


def low_z_floor_payload(env, z_min: float = 0.41, relax: float = 0.03, pay_kg: float = 5.0) -> torch.Tensor:
    """low_z_floor with the floor lowered by `relax` m when carrying more than `pay_kg` (keeps the loaded CoM low).
    World-z version as in unified_p50; use the terrain-relative height instead if your config sets z_rel."""
    z = env.scene["robot"].data.root_link_pos_w[:, 2]
    zm = z_min - relax * (payload_kg(env) > pay_kg).float()
    return torch.square(torch.clamp(zm - z, min=0.0))


# ----------------------------------------------------------------------------- C5: slopes
def _terrain_normal_from_wheels(env) -> torch.Tensor:
    """Privileged ground normal under the robot from the 4 wheel centres (fine for standing / rolling; reward only)."""
    ids = _get_ids(env)
    p = env.scene["robot"].data.body_link_pos_w[:, ids["wheel_bids"]]          # (B, 4, 3) FL FR RL RR
    fwd = 0.5 * ((p[:, 0] - p[:, 2]) + (p[:, 1] - p[:, 3]))
    left = 0.5 * ((p[:, 0] - p[:, 1]) + (p[:, 2] - p[:, 3]))
    n = torch.cross(fwd, left, dim=-1)
    n = n / torch.linalg.norm(n, dim=-1, keepdim=True).clamp(min=1e-6)
    return torch.where(n[:, 2:3] < 0, -n, n)


def orientation_slope_relative(env, keep: float = 0.6, max_slope_deg: float = 30.0) -> torch.Tensor:
    """Tilt penalty against a target 'up' between world up and the ground normal: on a 25 deg ramp the body may
    pitch keep*25 deg without cost, so the legs are not forced to their limits to keep a world-level body.
    Reduces to the usual flat_orientation on flat ground."""
    _, zb = _body_axes_from_quat(env.scene["robot"].data.root_link_quat_w)        # body up in world (B, 3)
    up = torch.zeros_like(zb)
    up[:, 2] = 1.0
    n = _terrain_normal_from_wheels(env)
    cos_max = torch.cos(torch.deg2rad(torch.tensor(max_slope_deg, device=zb.device)))
    n = torch.where(n[:, 2:3] < cos_max, up, n)                                    # implausible normal: fall back
    tgt = (1.0 - keep) * up + keep * n
    tgt = tgt / torch.linalg.norm(tgt, dim=-1, keepdim=True)
    return 1.0 - torch.square((zb * tgt).sum(dim=-1))                              # = sin^2(angle to target)


# ----------------------------------------------------------------------------- C6: hips may steer when asked to
def hip_splay_yaw_relaxed(env, q_max_low: float = 0.06, q_max_high: float = 0.20, strafe_relax: float = 0.35,
                          yaw_relax: float = 0.15) -> torch.Tensor:
    """REW.hip_splay_guard_speed_cond (unified_p50/rewards.py) line for line, plus a yaw allowance: the original
    relaxes the hip limit for strafing only, so a yaw command at speed has to be produced by skid-steering alone.
    Here q_lim also grows by yaw_relax*|wz_cmd| (rad per rad/s) and the weight eases like it does for strafing."""
    ids = _get_ids(env)
    q_hip = env.scene["robot"].data.joint_pos[:, ids["hip_jids"]]
    cmd = env.command_manager.get_command("twist")
    s_vx = torch.clamp((cmd[:, 0].abs() - 4.0) / 3.0, 0.0, 1.0)
    s_vy = torch.clamp((cmd[:, 1].abs() - 0.08) / 0.12, 0.0, 1.0)
    s_wz = torch.clamp((cmd[:, 2].abs() - 0.05) / 0.45, 0.0, 1.0)
    q_lim = q_max_low + s_vx * (q_max_high - q_max_low) + strafe_relax * s_vy + yaw_relax * cmd[:, 2].abs()
    excess = torch.clamp(q_hip.abs() - q_lim.unsqueeze(1), min=0.0)
    w_speed = (3.0 - 2.0 * s_vx) * (1.0 - 0.85 * torch.maximum(s_vy, 0.5 * s_wz))
    return w_speed * torch.square(excess).sum(dim=1)
