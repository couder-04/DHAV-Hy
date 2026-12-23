"""Custom reward functions for xTerra velocity tracking."""

from __future__ import annotations

from typing import TYPE_CHECKING

import math

import torch

from mjlab.entity import Entity
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def energy_consumption(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize energy consumption: sum(|torque * joint_vel|).

    Mechanical power must pair JOINT-space torque with joint velocity:
    ``qfrc_actuator`` is actuator force mapped through the transmission into
    joint space (gear ratios included), indexed by the same resolved joint ids
    as ``joint_vel``. An ``actuator_force[:, :num_joints]`` slice instead mixes
    actuator-space rows with joint-space columns.
    """
    asset: Entity = env.scene[asset_cfg.name]
    jnt_ids = asset_cfg.joint_ids
    joint_vel = asset.data.joint_vel[:, jnt_ids]
    torques = asset.data.qfrc_actuator[:, jnt_ids]
    return torch.sum(torch.abs(torques * joint_vel), dim=1)


def joint_displacement_l1(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize joint positions deviating from default (L1 norm)."""
    asset: Entity = env.scene[asset_cfg.name]
    return torch.sum(torch.abs(asset.data.joint_pos - asset.data.default_joint_pos), dim=1)


def stand_still_penalty(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    command_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize joint motion when no velocity command is given."""
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None
    cmd_norm = torch.norm(command[:, :3], dim=1)
    no_command = (cmd_norm < command_threshold).float()
    joint_deviation = torch.sum(
        torch.abs(asset.data.joint_pos - asset.data.default_joint_pos), dim=1
    )
    return no_command * joint_deviation


def no_command_base_velocity(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    command_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    wheel_asset_cfg: SceneEntityCfg | None = None,
    max_lin_vel: float | None = None,
    max_ang_vel: float | None = None,
    max_wheel_vel: float | None = None,
) -> torch.Tensor:
    """Penalise residual base motion when commanded to stand still.

    The exp tracking kernels saturate — a slow creep at zero command still
    scores near-max reward — so on a WHEELED robot nothing pins the wheels to a
    dead stop. This is the missing linear penalty: ``||v_xy||^2 + w_z^2`` in the
    base frame, masked to the no-command envelope, giving a gradient all the way
    to zero that the saturating exp reward does not.

    If ``wheel_asset_cfg`` is given, the wheel joints' velocity magnitude is
    added under the same gate — wheel velocity is well-defined even though a
    wheel's *position* drifts unbounded (why the pose-based ``stand_still``
    excludes the wheels).

    THE CLAMPS bound the spikiest term in the set: an unbounded sum of squared
    velocities dominated by the wheel slice (a free-spinning wheel reaches
    ~59 rad/s = 5.1 m/s at the 0.086 m radius, so four give ``4 * 59^2 = 13924``,
    i.e. -139 in a single step at the -1e-2 weight). Measured mean -0.0008
    against a -0.3238 worst, a 403x ratio. Beyond a modest creep the extra
    magnitude carries no usable gradient. Each component is clamped
    independently before squaring; ``None`` leaves that component unbounded.
    """
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None
    cmd_norm = torch.norm(command[:, :3], dim=1)
    no_command = (cmd_norm < command_threshold).float()

    v_xy = asset.data.root_link_lin_vel_b[:, :2]
    w_z = asset.data.root_link_ang_vel_b[:, 2]
    if max_lin_vel is not None:
        v_xy = torch.clamp(v_xy, -max_lin_vel, max_lin_vel)
    if max_ang_vel is not None:
        w_z = torch.clamp(w_z, -max_ang_vel, max_ang_vel)

    penalty = torch.sum(torch.square(v_xy), dim=1) + torch.square(w_z)

    if wheel_asset_cfg is not None:
        wheel_asset: Entity = env.scene[wheel_asset_cfg.name]
        wheel_vel = wheel_asset.data.joint_vel[:, wheel_asset_cfg.joint_ids]
        if max_wheel_vel is not None:
            wheel_vel = torch.clamp(wheel_vel, -max_wheel_vel, max_wheel_vel)
        penalty = penalty + torch.sum(torch.square(wheel_vel), dim=1)

    return no_command * penalty


def feet_air_time_variance(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    max_air_time: float = 0.4,
) -> torch.Tensor:
    """Penalize variance in SWING DURATION across feet (gait symmetry).

    ``max_air_time`` CLAMPS each foot's air time before the variance, and is NOT
    optional: ``current_air_time`` grows without bound while a foot stays
    airborne, so the raw variance grows QUADRATICALLY with time-since-liftoff
    (one foot up for T seconds gives ``var = 3T^2/16`` — 0.75 at T=2 s but 169
    at T=30 s, against a total tracking budget of +2.0; at weight -0.5 that is
    -84/step). That tail punished surviving longer and collapsed a StairRough
    run; it is ~0 for a trained trot (T~0.2 s -> var 0.008) and explodes
    precisely in the tripod/fall regime it was meant to police.

    The default 0.4 s sits just above the p99 swing of a healthy policy (flat
    p90 0.175 s; stair p90 0.215 s, p99 0.345 s), so a normal gait is never
    differentially penalised. Bounded contribution: max ``3*0.4^2/16 = 0.03``.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    data = sensor.data
    current_air_time = data.current_air_time
    assert current_air_time is not None
    air = torch.clamp(current_air_time, max=max_air_time)
    return torch.var(air, dim=1)


# --------------------------------------------------------------------------- #
# Attitude / uprightness                                                       #
# --------------------------------------------------------------------------- #
def orientation_command(
    env: ManagerBasedRlEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize attitude error against the COMMANDED base pitch/roll.

    The commanded attitude ``(pitch, roll)`` (``command[:, 1:3]`` of a
    ``UniformBasePoseCommand``) implies a target projected-gravity vector in
    the base frame (ZYX convention, yaw-free)::

        g_target = [sin(pitch), −sin(roll)·cos(pitch), −cos(roll)·cos(pitch)]

    and the penalty is the squared xy error ``‖g_proj,xy − g_target,xy‖²`` —
    smooth, quaternion-free, and EXACTLY ``flat_orientation_l2`` when the
    command is (0, 0). Positive pitch tips the base +x axis downward; positive
    roll tips +y downward.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    pitch_cmd, roll_cmd = cmd[:, 1], cmd[:, 2]
    g_target_x = torch.sin(pitch_cmd)
    g_target_y = -torch.sin(roll_cmd) * torch.cos(pitch_cmd)
    g = asset.data.projected_gravity_b
    return torch.square(g[:, 0] - g_target_x) + torch.square(g[:, 1] - g_target_y)


# --- Per-command tracking std ---------------------------------------------
# A SINGLE global tracking std cannot serve slow and fast commands at once: the
# exp kernel exp(-e^2/std^2) is FLAT once e >> std, so a std wide enough to give
# gradient on a fast (high-error) command is far too loose on a slow one (0.3 m/s
# off a 0.5 m/s command still scores exp(-0.09/1.04)=0.92 -- no precision
# incentive; the sweep showed cmd 0.5 -> achieved 0.20). Coupling std PER ENV to
# that env's commanded magnitude fixes both ends at once:
#   std_i = clip(k * ||cmd_i||, std_min, std_max)
# At cmd 0.5, std=0.25 -> the 0.3 error scores exp(-0.09/0.0625)=0.24 with a ~4x
# stronger gradient; at high commands std grows so the fast-command gradient
# survives. Stateless and per-env: no EMA, no curriculum coupling. Standing envs
# (||cmd||=0) get std_min, the tightest, so they must actually hold still.
def _band_std_k_lin(env, cmd_xy: torch.Tensor, k_default: float):
    """Band-adaptive std coefficient for the 2-D linear kernel.

    ``mdp.curriculums.speed_levels`` publishes a per-axis coefficient
    ``k_a = kappa * rel_err_a``. The linear kernel scores ``||cmd_xy - v_xy||``
    and is NOT separable into x and y, so it takes ONE std, blended per env by
    that env's own command composition (a forward command judged by the x band's
    difficulty, a lateral one by the y band's). The blend is continuous in
    ``cmd``: a piecewise-constant std would hand near-identical commands
    different rewards for identical tracking quality.

    Falls back to the static ``k_default`` when no speed curriculum is running
    or before its first call.
    """
    if getattr(env, "_xt_speed_stdk_x", None) is None:
        return k_default
    ax, ay = cmd_xy[:, 0].abs(), cmd_xy[:, 1].abs()
    kx = _axis_band_k(env, "x", ax)
    ky = _axis_band_k(env, "y", ay)
    return (ax * kx + ay * ky) / (ax + ay + 1e-6)


def _axis_band_k(env, axis: str, mag: torch.Tensor):
    """Blend an axis's LOW- and HIGH-band std coefficients by command magnitude.

    Each band learns its own coefficient from its own tracking error; this
    interpolates linearly between the two band centres so std stays CONTINUOUS
    in ``||cmd||`` (a hard switch would reward identical tracking differently
    for two near-identical commands).
    """
    k_lo = float(getattr(env, f"_xt_speed_stdk_lo_{axis}", 0.4))
    k_hi = float(getattr(env, f"_xt_speed_stdk_{axis}", 0.4))
    c_lo = float(getattr(env, f"_xt_speed_c_lo_{axis}", 0.35))
    c_hi = float(getattr(env, f"_xt_speed_c_hi_{axis}", 1.0))
    u = ((mag - c_lo) / max(c_hi - c_lo, 1e-6)).clamp(0.0, 1.0)
    return (1.0 - u) * k_lo + u * k_hi


def _percmd_err2(
    env: "ManagerBasedRlEnv",
    cmd: torch.Tensor,
    v: torch.Tensor,
    k: float,
    std_min: float,
    std_max: float,
    anisotropic: bool,
    std_min_y: float | None,
) -> torch.Tensor:
    """Normalised squared tracking error for the per-command-std kernels.

    ISOTROPIC (default): one std from ``||cmd_xy||`` applied to the 2-D error,
    ``||e||^2 / std^2``, with ``std = clip(k*|cmd|, std_min, std_max)``. A
    too-small ``std_max`` makes the gradient VANISH at high command.

    ANISOTROPIC: per-axis std, ``(e_x/std_x)^2 + (e_y/std_y)^2``, with
    ``std_i = clip(k|cmd_i|, min_i, max)``. Still ONE reward term, so the exp of
    this sum is the PRODUCT of two per-axis kernels -- conjunctive, and it does
    NOT change the number of terms. (SPLITTING tracking into two separately
    weighted reward terms instead raised the standing-still payout
    1.04 -> 2.40/step, an alive bonus that stalled traversal. A product has no
    such effect.)

    Why it matters for DRIFT: isotropically std comes from ``||cmd_xy||``, so a
    fast STRAIGHT run (cmd_y = 0) makes the y kernel as wide as the x one and
    lateral drift becomes nearly free. Measured at cmd_x 3.6: drift |v_y| p50
    0.10 / p90 0.33 m/s costs only 0.5% of the tracking reward at std 1.44; with
    std_y floored at 0.30 the same drift costs 11% (~22x the pressure) while the
    x kernel is untouched.
    """
    e = cmd - v
    if not anisotropic:
        k_eff = _band_std_k_lin(env, cmd, k)
        std = torch.clamp(k_eff * torch.norm(cmd, dim=1), std_min, std_max)
        return torch.sum(torch.square(e), dim=1) / (std * std)
    # Per-axis std: the curriculum publishes an x and a y coefficient separately,
    # so each axis is scaled by how well the fleet currently tracks THAT axis --
    # no blending across axes. Falls back to the static k with no speed
    # curriculum running, matching _band_std_k_lin.
    ax, ay = cmd[:, 0].abs(), cmd[:, 1].abs()
    if getattr(env, "_xt_speed_stdk_x", None) is None:
        kx = ky = torch.full_like(ax, float(k))
    else:
        kx = _axis_band_k(env, "x", ax)
        ky = _axis_band_k(env, "y", ay)
    std_x = torch.clamp(kx * ax, std_min, std_max)
    std_y = torch.clamp(
        ky * ay, std_min if std_min_y is None else std_min_y, std_max
    )
    return torch.square(e[:, 0] / std_x) + torch.square(e[:, 1] / std_y)


def track_lin_vel_xy_percmd_exp(
    env: "ManagerBasedRlEnv",
    command_name: str,
    k: float = 0.4,
    std_min: float = 0.25,
    std_max: float = 1.5,
    anisotropic: bool = False,
    std_min_y: float | None = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """exp(-||cmd_xy - v_xy||^2 / std_i^2), std_i = clip(k||cmd_xy||, min, max).

    ``k`` is the FALLBACK coefficient: when a speed curriculum is running it is
    replaced per env by the band-adaptive coefficient (see
    :func:`_band_std_k_lin`).

    ``anisotropic=True`` switches to a per-axis std (see :func:`_percmd_err2`),
    which is what actually charges for lateral drift during a straight run.
    Default False keeps the isotropic behaviour bit-for-bit.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, :2]
    err2 = _percmd_err2(
        env, cmd, asset.data.root_link_lin_vel_b[:, :2],
        k, std_min, std_max, anisotropic, std_min_y,
    )
    return torch.exp(-err2)


def track_avg_lin_vel_xy_percmd_exp(
    env: "ManagerBasedRlEnv",
    command_name: str,
    k: float = 0.4,
    std_min: float = 0.25,
    std_max: float = 1.5,
    window_s: float = 1.0,
    anisotropic: bool = False,
    std_min_y: float | None = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Per-command-std variant of the averaged-velocity tracking term.

    Same 1 s-EMA-of-velocity logic as go2_parity_rewards.track_avg_lin_vel_xy_exp
    (state on ``env._xt_avgvel_{ema,cmd}``, shared with it), but std is coupled
    per env to ``||cmd_xy||`` exactly as :func:`track_lin_vel_xy_percmd_exp`.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, :2]
    v = asset.data.root_link_lin_vel_b[:, :2]
    alpha = min(float(env.step_dt) / max(float(window_s), 1e-3), 1.0)
    ema = getattr(env, "_xt_avgvel_ema", None)
    prev_cmd = getattr(env, "_xt_avgvel_cmd", None)
    if ema is None or ema.shape != v.shape or prev_cmd is None:
        ema = v.clone()
    else:
        just_reset = env.episode_length_buf <= 1
        new_leg = torch.any(cmd != prev_cmd, dim=1) | just_reset
        smoothed = (1.0 - alpha) * ema + alpha * v
        ema = torch.where(new_leg.unsqueeze(1), v, smoothed)
    env._xt_avgvel_ema = ema.detach()
    env._xt_avgvel_cmd = cmd.clone()
    return torch.exp(
        -_percmd_err2(env, cmd, ema, k, std_min, std_max, anisotropic, std_min_y)
    )


def track_ang_vel_z_percmd_exp(
    env: "ManagerBasedRlEnv",
    command_name: str,
    k: float = 0.4,
    std_min: float = 0.25,
    std_max: float = 2.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """exp(-(cmd_yaw - w_z)^2 / std_i^2), std_i = clip(k|cmd_yaw|, min, max).

    Yaw is in rad/s, so it runs its OWN per-command std on the yaw command
    (feeding a linear m/s std into the angular kernel is a units bug), with its
    own band-adaptive coefficient ``_xt_speed_stdk_yaw``.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd_yaw = env.command_manager.get_command(command_name)[:, 2]
    err2 = torch.square(cmd_yaw - asset.data.root_link_ang_vel_b[:, 2])
    k_eff = (
        k
        if getattr(env, "_xt_speed_stdk_yaw", None) is None
        else _axis_band_k(env, "yaw", cmd_yaw.abs())
    )
    std = torch.clamp(k_eff * cmd_yaw.abs(), std_min, std_max)
    return torch.exp(-err2 / (std * std))


def _percmd_axis_err2(
    env: "ManagerBasedRlEnv",
    axis: str,
    cmd_a: torch.Tensor,
    v_a: torch.Tensor,
    k: float,
    std_min: float,
    std_max: float,
) -> torch.Tensor:
    """``((cmd_a − v_a) / std_a)²`` with ``std_a = clip(k_a·|cmd_a|, min, max)``.

    Single-axis counterpart of :func:`_percmd_err2`: each split kernel takes its
    std from its OWN command component and its OWN band coefficient, with no
    blending across axes. ``k`` is the fallback used when no speed curriculum is
    running.
    """
    mag = cmd_a.abs()
    if getattr(env, f"_xt_speed_stdk_{axis}", None) is None:
        k_eff = torch.full_like(mag, float(k))
    else:
        k_eff = _axis_band_k(env, axis, mag)
    std = torch.clamp(k_eff * mag, std_min, std_max)
    return torch.square((cmd_a - v_a) / std)


def track_lin_vel_x_percmd_exp(
    env: "ManagerBasedRlEnv",
    command_name: str,
    k: float = 0.4,
    std_min: float = 0.25,
    std_max: float = 1.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Per-command-std variant of :func:`track_lin_vel_x_exp` (forward axis).

    ``exp(−(cmd_x − v_x_b)² / std_x²)`` with ``std_x = clip(k|cmd_x|, min, max)``.

    Required when a :func:`~..curriculums.speed_levels` curriculum ramps the x
    cap: a fixed-``std`` kernel is FLAT once the error exceeds ``std``, so a 0.25
    std that is correct at cap 1 m/s underflows to exactly zero gradient at cap
    5. ``k`` is replaced per env by the x band's adaptive coefficient once the
    curriculum publishes one.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    return torch.exp(
        -_percmd_axis_err2(
            env, "x", cmd_x, asset.data.root_link_lin_vel_b[:, 0],
            k, std_min, std_max,
        )
    )


def track_lin_vel_y_percmd_exp(
    env: "ManagerBasedRlEnv",
    command_name: str,
    k: float = 0.4,
    std_min: float = 0.25,
    std_max: float = 1.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Per-command-std variant of :func:`track_lin_vel_y_exp` (lateral axis).

    Same construction as :func:`track_lin_vel_x_percmd_exp` on the y axis, with
    its own band coefficient (``_xt_speed_stdk_y``). ``std_max`` defaults TIGHTER
    than the x kernel's: the lateral envelope is much narrower, and a y std
    allowed to grow to 1.5 makes lateral drift during a fast straight run
    essentially free.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd_y = env.command_manager.get_command(command_name)[:, 1]
    return torch.exp(
        -_percmd_axis_err2(
            env, "y", cmd_y, asset.data.root_link_lin_vel_b[:, 1],
            k, std_min, std_max,
        )
    )


# --- Effort / power terms --------------------------------------------------
# Three SEPARATE physical objectives, kept distinct (do not merge):
#   joint_torques        = sum(tau^2), resistive / I^2R (defined elsewhere)
#   mechanical_power_pos = sum(max(0, tau*w)), battery drain. Non-regen: braking
#       is free, its heat is already in the tau^2 term. Signed tau*w assumes
#       regen and is gameable; |tau*w| double-counts braking.
#   torque_reserve       = bounded per-joint DIRECTIONAL utilization SHOULDER,
#       keeping a capability/thermal margin below the actuator's torque-speed
#       clip. NOT a log barrier: that blows up near u=1, and post-clip torque
#       sits AT the limit constantly, where the reward manager's zeroing of
#       non-finite values would make u=1 free.
def mechanical_power_pos(
    env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """sum(max(0, tau * joint_vel)) over joints -- positive mechanical work."""
    asset: Entity = env.scene[asset_cfg.name]
    tau = asset.data.qfrc_actuator[:, asset_cfg.joint_ids]
    w = asset.data.joint_vel[:, asset_cfg.joint_ids]
    return torch.clamp(tau * w, min=0.0).sum(dim=1)


def cost_of_transport(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    command_threshold: float = 0.1,
    v_floor: float = 0.3,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Gated mechanical cost of transport: sum(max(0, tau*w)) / (m g max(v, floor)).

    Counts positive mechanical work only (non-regenerative), normalised by the
    robot's current randomised total mass and horizontal speed. The speed floor
    keeps the term finite at standstill; the moving gate means it only shapes
    locomotion, not the zero-command posture. Deliberately low weight in the
    task config: speed remains the primary objective.
    """
    asset: Entity = env.scene[asset_cfg.name]
    tau = asset.data.qfrc_actuator[:, asset_cfg.joint_ids]
    w = asset.data.joint_vel[:, asset_cfg.joint_ids]
    power = torch.clamp(tau * w, min=0.0).sum(dim=1)
    v = torch.norm(asset.data.root_link_lin_vel_b[:, :2], dim=1)
    cmd = env.command_manager.get_command(command_name)
    moving = (torch.norm(cmd[:, :2], dim=1) > command_threshold).float()
    bm = asset.data.model.body_mass
    if bm.ndim == 1:
        mass = bm.sum().expand_as(power)
    else:
        mass = bm.sum(dim=-1)
        if mass.ndim == 0:
            mass = mass.expand_as(power)
        elif mass.shape[0] == 1 and power.shape[0] != 1:
            mass = mass.expand_as(power)
    denom = mass * 9.81 * torch.clamp(v, min=v_floor)
    cot = power / torch.clamp(denom, min=1e-6)
    cot = torch.nan_to_num(cot, nan=0.0, posinf=0.0, neginf=0.0)
    return moving * cot


def _reserve_bounds(env, asset, joint_ids):
    """Per-joint (velocity_limit, effort_limit) [static, cached] for the DcMotor
    torque-speed curve, mapped to ``joint_ids`` order. Returns (v_nl[J], eff[J])."""
    cache = getattr(env, "_xt_reserve_bounds", None)
    key = tuple(joint_ids) if not isinstance(joint_ids, slice) else "all"
    if cache is not None and cache[0] == key:
        return cache[1], cache[2]
    n = asset.data.qfrc_actuator.shape[1]
    vnl = torch.zeros(n, device=env.device)
    eff = torch.ones(n, device=env.device)
    for a in asset.actuators:  # each DcMotorActuator group
        for jid in a.target_ids:
            vnl[jid] = float(a.cfg.velocity_limit)
            eff[jid] = float(a.cfg.effort_limit)
    idx = torch.arange(n, device=env.device) if key == "all" else torch.tensor(
        joint_ids, device=env.device
    )
    vnl, eff = vnl[idx], eff[idx]
    env._xt_reserve_bounds = (key, vnl, eff)
    return vnl, eff


def torque_reserve(
    env: "ManagerBasedRlEnv",
    u0: float = 0.90,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Bounded per-joint directional torque-utilization shoulder.

    u_i = clip(|tau_i| / B_i, 0, 1) with the DIRECTIONAL bound matching mjlab's
    ``dc_motor_clip``: MOTORING (tau,w same sign) -> B = sat*(1-|w|/w_nl) capped
    at effort_limit; BRAKING (opposite sign) -> B = effort_limit (the clip lets
    braking torque reach the full limit). Shoulder b_i = (max(u_i-u0,0)/(1-u0))^2
    summed over joints -> 0 below u0, 1 at saturation. Bounded (not a barrier) so
    legitimate high-effort bursts (u~0.95-1.0, e.g. an 18 cm step) stay available.
    Reads runtime (DR'd) saturation from the actuators.
    """
    asset: Entity = env.scene[asset_cfg.name]
    jids = asset_cfg.joint_ids
    tau = asset.data.qfrc_actuator[:, jids]
    w = asset.data.joint_vel[:, jids]
    vnl, eff = _reserve_bounds(env, asset, jids)
    # runtime saturation per joint (DR'd), mapped to jids order
    n = asset.data.qfrc_actuator.shape[1]
    sat = torch.empty(tau.shape[0], n, device=env.device)
    for a in asset.actuators:
        sat[:, list(a.target_ids)] = a.saturation_effort
    sat = sat if (isinstance(jids, slice)) else sat[:, jids]
    motoring = (tau * w) > 0
    b_motor = torch.minimum(sat * (1.0 - w.abs() / vnl), eff).clamp(min=1e-3)
    bound = torch.where(motoring, b_motor, eff)
    u = (tau.abs() / (bound + 1e-6)).clamp(0.0, 1.0)
    shoulder = ((u - u0).clamp(min=0.0) / (1.0 - u0)) ** 2
    return shoulder.sum(dim=1)


def joint_velocity_reserve(
    env: "ManagerBasedRlEnv",
    u0: float = 0.85,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    max_excess: float | None = None,
) -> torch.Tensor:
    """Soft per-joint speed-limit shoulder against each actuator's OWN no-load
    speed. The velocity twin of :func:`torque_reserve`, sharing its
    ``_reserve_bounds`` cache and its shoulder shape.

    ``u_i = |w_i| / w_nl,i`` then ``s_i = (max(0, u_i - u0) / (1 - u0))^2``,
    summed over joints: exactly 0 below ``u0``, exactly 1 at the no-load speed.

    PER-JOINT, not a scalar bar. dhav1w's three actuator groups span 11.195
    (calf), 22.39 (hip/thigh) and 73.0 rad/s (wheel), so a single ``vel_limit``
    would be wrong by up to 6.5x. The limits come from ``a.cfg.velocity_limit``
    on each ``DcMotorActuatorCfg``, so the term follows an actuator retune
    without a config edit.

    NORMALISED on purpose: ``u`` is dimensionless, so every joint enters the sum
    on the same scale. A raw-rad/s form would let the wheel dominate by unit
    magnitude alone and never reach the CALF -- the tightest joint, at half motor
    speed through its 2:1 reduction.

    ``u0`` is where the ACTUATOR runs out, not a style knob: under the DcMotor
    law ``tau_max(w) = sat * (1 - |w| / w_nl)``, at ``u = 0.85`` only 15% of
    stall torque is still deliverable. The priced quantity is torque AUTHORITY
    headroom, not speed for its own sake.

    Quadratic in the excess, so the gradient is zero AT the knee and grows
    smoothly past it (a term whose gradient jumps to a constant at its threshold
    chatters there).

    ``max_excess`` clamps the normalised excess before squaring (the same
    excess-before-squaring shape as ``max_error``/``max_excess`` elsewhere, so it
    is wired through ``_clamp_unbounded_penalties`` rather than set here).
    Required in practice: ``|w|`` is NOT bounded by ``w_nl`` -- a back-driven
    joint can be pushed past it -- so the raw shoulder is an unbounded square.
    """
    asset: Entity = env.scene[asset_cfg.name]
    jids = asset_cfg.joint_ids
    w = asset.data.joint_vel[:, jids]
    vnl, _ = _reserve_bounds(env, asset, jids)
    u = w.abs() / vnl.clamp(min=1e-6)
    excess = ((u - u0) / (1.0 - u0)).clamp(min=0.0)
    if max_excess is not None:
        excess = excess.clamp(max=max_excess)
    return torch.square(excess).sum(dim=1)


def _stand_scale(env, twist_command_name, threshold, scale):
    """Multiplier that raises a posture penalty when the robot is commanded to
    STAND. 1.0 while moving, ``scale`` at standstill.

    Posture terms are deliberately weak on stairs (climbing needs vertical
    excursion and body pitch), but that only holds WHILE MOVING: at zero command
    there is nothing to climb and the weak weight reopens the crouch a stronger
    weight was derived to close. Measured at zero command on flat: the robot
    stands at 0.283 m against a 0.3987 m nominal with mean |q - q_default| =
    0.307 rad, while base_height charges only -0.014 against
    joint_pos_penalty's -0.376.
    """
    if scale == 1.0 or twist_command_name is None:
        return 1.0
    cmd = torch.norm(env.command_manager.get_command(twist_command_name), dim=1)
    return torch.where(
        cmd <= threshold,
        torch.full_like(cmd, float(scale)),
        torch.ones_like(cmd),
    )


def base_height_command(
    env: ManagerBasedRlEnv,
    command_name: str,
    height_sensor_name: str | None = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    twist_command_name: str | None = None,
    stand_scale: float = 1.0,
    stand_threshold: float = 0.1,
    max_error: float | None = None,
    over_height_gain: float = 0.0,
) -> torch.Tensor:
    """Penalize height error against the COMMANDED base height, upright-gated.

    The per-env target is ``command[:, 0]`` of a ``UniformBasePoseCommand``.
    Terrain-relative clearance comes from a ``TerrainHeightSensor`` framed on the
    base (``frame_z − hit_z``, mean over rays); ``height_sensor_name=None`` uses
    absolute world z, exact on flat ground.

    ``max_error`` clamps |height - target| before squaring, bounding the term at
    ``max_error^2``. Unclamped this is an unbounded square and was the
    second-worst tail in the set: mean -0.0245 against a -6.3765 worst single
    step, a 260x ratio. A -6.38 step implies a 1.13 m height error -- the base in
    a pit or inverted, not a tracking error the policy can act on. Below the cap
    the gradient is untouched, the same shape as ``lin_vel_z_l2(max_vel=...)``.

    ``over_height_gain`` adds a ONE-SIDED LINEAR term on positive error --
    ``err^2 + gain * max(0, err)`` -- so riding ABOVE the commanded height has a
    non-vanishing gradient at zero. A pure quadratic at weight -5.0 makes the
    first few centimetres of upward drift nearly free (7 cm costs -0.025/step,
    which IS this term's measured mean), and that dead zone is what lets
    ``foot_clearance`` (-10.0, moving-gated) buy ride height: it reads SWING axle
    height above terrain in world, so raising the trunk lifts every swing axle
    one-for-one and permanently.

    ONE-SIDED on purpose: a symmetric linear term would tax the DOWNWARD
    excursions this term was deliberately loosened for. Crouching and climbing
    dips keep their price exactly; only standing tall gets more expensive.
    Default 0.0 reproduces the previous shape bit-for-bit.
    """
    asset: Entity = env.scene[asset_cfg.name]
    # The base-pose command is a DEVIATION from the nominal height: target =
    # nominal + command, with the nominal on the command term's cfg
    # (default_height). A 0-centered deviation command is robot-agnostic and
    # deploy-intuitive.
    nominal = env.command_manager.get_term(command_name).cfg.default_height
    target_height = nominal + env.command_manager.get_command(command_name)[:, 0]
    if height_sensor_name is not None:
        sensor = env.scene[height_sensor_name]
        height = sensor.data.heights.mean(dim=1)
    else:
        height = asset.data.root_link_pos_w[:, 2]
    err = height - target_height
    if max_error is not None:
        err = torch.clamp(err, -max_error, max_error)
    reward = torch.square(err)
    if over_height_gain > 0.0:
        # err is already clamped, so this is bounded by gain * max_error.
        reward = reward + over_height_gain * err.clamp(min=0.0)
    reward = reward * (
        torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    )
    return (reward) * _stand_scale(
        env, twist_command_name, stand_threshold, stand_scale
    )


def track_lin_vel_x_exp(
    env: ManagerBasedRlEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """exp(-(cmd_x - v_x_b)^2 / std^2). Forward (base-x) axis only.

    Per-axis split of :func:`go2_parity_rewards.track_lin_vel_xy_exp`: the
    combined xy kernel ``exp(-(e_x^2 + e_y^2)/std^2)`` couples the axes, so a
    large error on one suppresses the gradient on the other. Pair each half with
    half the original combined weight to keep the max reward.
    """
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    err = torch.square(command[:, 0] - asset.data.root_link_lin_vel_b[:, 0])
    return torch.exp(-err / std**2)


def track_lin_vel_x_lin(
    env: ManagerBasedRlEnv,
    scale: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """``clamp(1 − |cmd_x − v_x_b| / scale, 0, 1)``. Forward (base-x) axis only.

    Linear-kernel alternative to :func:`track_lin_vel_x_exp` for when the exp
    kernel's vanishing tail is the problem (at std 0.25 an error of 3 m/s
    underflows fp32 to EXACTLY zero, so a command far outside the policy's
    current ability teaches nothing). Constant gradient ``1/scale`` everywhere
    inside its support, so a 4 m/s error pulls exactly as hard as a 0.4 m/s one.
    Output is ``[0, 1]``, matching the exp kernel's range — weights transfer.

    ``scale`` sets the support, not the sharpness: pick it >= the widest
    commanded ``|v_x|`` (e.g. 5.0 for a ``lin_vel_x`` envelope of (−2, 5)) for
    gradient across the WHOLE envelope with no dead zone. The tradeoff is no
    extra pull toward precision as the error shrinks, so this tracks a command
    band uniformly; pair it with a tight exp term to get both.
    """
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    err = torch.abs(command[:, 0] - asset.data.root_link_lin_vel_b[:, 0])
    return torch.clamp(1.0 - err / scale, min=0.0, max=1.0)


def track_lin_vel_y_exp(
    env: ManagerBasedRlEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """exp(-(cmd_y - v_y_b)^2 / std^2). Lateral (base-y) axis only.

    See :func:`track_lin_vel_x_exp` for the rationale behind the per-axis split.
    """
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    err = torch.square(command[:, 1] - asset.data.root_link_lin_vel_b[:, 1])
    return torch.exp(-err / std**2)


def track_lin_vel_y_lin(
    env: ManagerBasedRlEnv,
    scale: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """``clamp(1 − |cmd_y − v_y_b| / scale, 0, 1)``. Lateral (base-y) axis only.

    Lateral counterpart of :func:`track_lin_vel_x_lin` — see it for the full
    rationale.

    ``scale`` must be sized to the LATERAL envelope, typically a third of the
    forward one. Reusing x's scale makes the term nearly flat over the entire y
    range (at scale 5.0 the worst reachable y error costs a fraction of the
    reward and lateral drift becomes almost free) — the same defect an over-wide
    ``std_max`` produces in the exp kernels.
    """
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    err = torch.abs(command[:, 1] - asset.data.root_link_lin_vel_b[:, 1])
    return torch.clamp(1.0 - err / scale, min=0.0, max=1.0)


def joint_mirror(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    mirror_joints: list[list[str]],
    relative_to_default: bool = False,
) -> torch.Tensor:
    """Penalise asymmetry between paired joints, gated by uprightness.

    Mean over pairs of the L2 difference of matched joint positions, scaled by
    ``clamp(−proj_grav_z, 0, 0.7)/0.7``.

    ``relative_to_default=True`` compares DEVIATIONS from the default joint
    positions instead of raw positions. Required when the default pose is itself
    asymmetric across the mirrored pairs (e.g. front thighs resting at 0.65 rad
    against 1.0 rad rear): the deviation form scores the rest pose as perfectly
    symmetric and penalises only asymmetric MOTION about it.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cache = getattr(env, "_xt_min_joint_mirror_cache", None)
    if cache is None:
        cache = [
            [asset.find_joints(name)[0] for name in pair] for pair in mirror_joints
        ]
        env._xt_min_joint_mirror_cache = cache

    if relative_to_default:
        joint_pos = asset.data.joint_pos - asset.data.default_joint_pos
    else:
        joint_pos = asset.data.joint_pos

    reward = torch.zeros(env.num_envs, device=env.device)
    for pair in cache:
        diff = torch.sum(
            torch.square(joint_pos[:, pair[0]] - joint_pos[:, pair[1]]),
            dim=-1,
        )
        reward = reward + diff
    if len(mirror_joints) > 0:
        reward = reward / float(len(mirror_joints))
    reward = reward * (
        torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    )
    return reward


def orientation_command_terrain_relative(
    env: ManagerBasedRlEnv,
    command_name: str,
    sensor_names: tuple[str, ...] = ("terrain_scan",),
    max_slope_deg: float = 40.0,
    pitch_up_scale: float = 1.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    twist_command_name: str | None = None,
    stand_scale: float = 1.0,
    stand_threshold: float = 0.1,
) -> torch.Tensor:
    """Pose-attitude penalty with the commanded pitch/roll interpreted as an
    offset from the LOCAL TERRAIN PLANE instead of from gravity.

    Mechanism: substitute the (tilt-clamped) local ground normal for gravity --
    ``g_rel_b = R_base^T · (−n̂)`` -- and evaluate the ordinary
    :func:`orientation_command` target formula on it. With the trunk parallel to
    the terrain plane ``g_rel_b = (0,0,−1)`` regardless of yaw, so a
    level-commanded robot is rewarded for slope-parallel posture; on flat ground
    ``n̂ = ẑ`` and the term reduces EXACTLY to :func:`orientation_command`. The
    normal's tilt is clamped to ``max_slope_deg`` so a stair riser or scan
    discontinuity cannot demand a near-vertical trunk.

    ``pitch_up_scale`` (EXPERIMENTAL) scales the PITCH error only when the nose
    is ABOVE the commanded attitude, leaving nose-down at full weight; 1.0 is the
    symmetric default. This term is what stops the robot rearing to climb: it
    charges -0.250 at -30 deg and -0.500 at -45 deg regardless of direction,
    against stall carrots capped at +0.3, so the reward-optimal pitch when
    stalled at a step is only -13.5 deg (-24.5 deg with limb contact) -- never
    the -30..-45 a tall riser needs. At scale 0.3 those optima move to -22.5 and
    -32 deg. The risk is a robot riding permanently nose-up on flat ground, where
    the symmetric term was doing a real job; revert to 1.0 if overall orientation
    tracking regresses.

    Notes:

    * The COMMAND term still samples and observes raw offsets -- composing the
      slope into the command would leak privileged terrain into the blind actor's
      obs. Only this (privileged, train-time) reward reads the terrain.
    * Stick-only. With a gravity-referenced target, staying level out-earned
      slope alignment by ~0.3/s on 26° stairs, so the
      ``slope_aligned_orientation`` carrot is expected to ride on top in the
      stair cfgs; dropping it made the net orientation incentive around steps
      negative and policies learned stair avoidance.
    * ``sensor_names=()`` (or a missing/failed normal) falls back to projected
      gravity, identical to the plain term.
    * The command term's ``error_orientation`` metric stays gravity-referenced
      (monitoring only; approximate on steep tiles).
    """
    from mjlab.utils.lab_api.math import quat_apply_inverse

    from xterra_loco.mjlab.tasks.velocity.mdp.go2_parity_rewards import _ground_normal

    asset: Entity = env.scene[asset_cfg.name]
    normal = _ground_normal(env, sensor_names) if sensor_names else None
    if normal is None:
        g_rel = asset.data.projected_gravity_b
    else:
        # Clamp the normal's tilt to max_slope_deg (same construction as
        # slope_aligned_orientation): limit the horizontal gradient.
        import math as _math

        tan_max = _math.tan(_math.radians(max_slope_deg))
        nz = normal[:, 2].clamp(min=1e-3)
        grad = normal[:, :2] / nz.unsqueeze(1)
        gmag = torch.norm(grad, dim=1, keepdim=True).clamp(min=1e-6)
        grad = grad * (torch.clamp(gmag, max=tan_max) / gmag)
        clamped = torch.cat([grad, torch.ones_like(nz).unsqueeze(1)], dim=1)
        clamped = clamped / torch.norm(clamped, dim=1, keepdim=True)
        g_rel = quat_apply_inverse(asset.data.root_link_quat_w, -clamped)

    cmd = env.command_manager.get_command(command_name)
    pitch_cmd, roll_cmd = cmd[:, 1], cmd[:, 2]
    g_target_x = torch.sin(pitch_cmd)
    g_target_y = -torch.sin(roll_cmd) * torch.cos(pitch_cmd)
    err_x = g_rel[:, 0] - g_target_x
    if pitch_up_scale != 1.0:
        # projected_gravity_b[:,0] = sin(pitch) and the front pitching UP drives
        # it NEGATIVE, so err_x < 0 is "nose higher than commanded".
        err_x = torch.where(err_x < 0.0, err_x * math.sqrt(pitch_up_scale), err_x)
    return (torch.square(err_x) + torch.square(g_rel[:, 1] - g_target_y)) * _stand_scale(
        env, twist_command_name, stand_threshold, stand_scale
    )


# --------------------------------------------------------------------------- #
# StairRough additions                                                          #
# --------------------------------------------------------------------------- #
def orientation_command_slope_gated(
    env: ManagerBasedRlEnv,
    command_name: str,
    sensor_names: tuple[str, ...] = ("terrain_scan",),
    full_below_deg: float = 15.0,
    zero_above_deg: float = 35.0,
    min_gate: float = 0.2,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """:func:`orientation_command` gated DOWN as the local terrain steepens.

    The pose-attitude penalty is fully enforced where the local ground (from
    the terrain-scan normal) is flatter than ``full_below_deg``, and fades
    linearly to ``min_gate``x by ``zero_above_deg``. Rationale (StairRough):
    at 40 deg the ungated penalty (-2.5 * sin^2(40) ~ -1.03/s) outweighs the
    slope-alignment carrot ~25:1 and the policy fights the terrain with a
    level trunk; the commanded pose keeps full authority on its actual
    operating domain (flat/rough tiles) and yields where terrain must win.
    """
    from xterra_loco.mjlab.tasks.velocity.mdp.go2_parity_rewards import _ground_normal

    base = orientation_command(env, command_name, asset_cfg)
    normal = _ground_normal(env, sensor_names)
    if normal is None:
        return base
    slope_deg = torch.rad2deg(torch.acos(normal[:, 2].clamp(-1.0, 1.0)))
    gate = torch.clamp(
        (zero_above_deg - slope_deg) / (zero_above_deg - full_below_deg),
        min_gate,
        1.0,
    )
    return base * gate


def pitch_up_when_stalled_at_step(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    sensor_name: str = "front_limb_touch",
    command_threshold: float = 0.1,
    projected_velocity_threshold: float = 0.15,
    projected_velocity_frac: float | None = None,
    projected_velocity_min: float = 0.10,
    projected_velocity_max: float = 0.50,
    pitch_target_deg: float = -30.0,
    pitch_std: float = 0.5,
    horizontal_force_threshold: float = 10.0,
    horizontal_ratio: float = 1.0,
    upright_gravity_z: float = -0.5,
    limb_indices: tuple[int, ...] | None = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward rearing the nose up when stalled AGAINST a contacted step.

    Fires only when ALL of: commanded to move, NOT progressing along the command,
    a front limb is IN CONTACT with a riser face, and roughly upright. Then pays
    a Gaussian on pitching toward ``pitch_target_deg``
    (``projected_gravity_b[:,0] = sin(pitch)``; the front pitching up drives it
    negative).

    REACTIVE step gate: the blind policy cannot see terrain ahead, so this reads
    a contact sensor and detects a HORIZONTAL-DOMINANT front-limb force (a
    vertical riser pushes horizontally -- the same face test as
    :func:`go2_parity_rewards.lift_limb_on_face_contact`), a
    proprioceptively-grounded signal the blind policy can act on. A privileged
    look-ahead terrain scan instead trained an anticipatory pre-pitch the
    deployed robot has no way to reproduce (permanently OOD).

    ``limb_indices`` selects which ROWS of an all-limb contact sensor count as
    "front", so no dedicated front-only sensor is needed: ``(0, 1)`` against the
    shared four-limb sensor is equivalent to a two-geom front sensor carrying the
    same ``reduce="netforce"``. ``None`` uses every row of the named sensor.
    """
    import math as _math
    from mjlab.sensor import ContactSensor

    from xterra_loco.mjlab.tasks.velocity.mdp.go2_parity_rewards import stall_gate

    asset: Entity = env.scene[asset_cfg.name]
    stalled = stall_gate(
        env, asset, command_name, command_threshold, projected_velocity_threshold,
        projected_velocity_frac, projected_velocity_min, projected_velocity_max,
    )

    # Reactive step gate: a front limb pressed against a riser face registers a
    # horizontal-dominant contact force (||f_xy|| > ratio * |f_z|, above a
    # magnitude floor). ``.any`` over the front limbs = at least one on a face.
    contact: ContactSensor = env.scene[sensor_name]
    f = contact.data.force  # [B, N, 3] world
    assert f is not None
    if limb_indices is not None:
        f = f[:, list(limb_indices), :]
    f_horiz = torch.norm(f[..., :2], dim=-1)  # [B, N]
    f_vert = torch.abs(f[..., 2])
    face = (f_horiz > horizontal_force_threshold) & (
        f_horiz > horizontal_ratio * f_vert
    )
    step_contacted = face.any(dim=-1)  # [B]

    upright = asset.data.projected_gravity_b[:, 2] < upright_gravity_z
    gate = stalled & step_contacted & upright

    grav_x = asset.data.projected_gravity_b[:, 0]
    target_gx = _math.sin(_math.radians(pitch_target_deg))
    pitch_up = torch.exp(-torch.square(grav_x - target_gx) / (pitch_std * pitch_std))
    return gate.float() * pitch_up


def pitch_up_on_limb_contact(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str = "twist",
    command_threshold: float = 0.1,
    pitch_target_deg: float = -45.0,
    pitch_std: float = 0.70,
    force_threshold: float = 5.0,
    upright_gravity_z: float = -0.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """PENALISE failing to pitch the nose up while a limb is against a step.

    Companion to :func:`pitch_up_when_stalled_at_step`, keyed to a DIFFERENT
    event: that term watches the front FEET (``front_limb_touch`` =
    ``{FL,FR}_foot_collision``), i.e. a jammed foot. This one watches the front
    HIPS (``{FL,FR}_hip_collision``) -- the body itself being too low relative to
    the step, for which pitch, not foot lift, is the corrective.

    Keyed to the HIPS rather than the thighs because the hip is geometrically the
    first thing to strike a tall riser. Forward extent from the base body at
    nominal stance:
        hip 0.2785 | foot 0.2056 | calf3 0.1941 | calf2 0.1836 | thigh2 0.1823
    The hip protrudes 7.3 cm beyond the foot and a vertical face meets it first
    at every riser height >= 0.35 m (foot leads below 0.10, calf between 0.10 and
    0.25, thigh only in a narrow band near 0.30). Measured at a 0.429 m riser:
    the hip fires on 2.45% of steps, 97.2% of them STALLS (vs 80.8% for the thigh
    and 6.5% for the front-foot trigger), and 2.38 of those 2.45 points are
    invisible to BOTH the thigh and shank sensors. 46% of front-thigh events have
    NO front-foot contact at all, so the foot-keyed term never sees them -- and
    the policy pitches the WRONG WAY into them (measured pitch at front-thigh
    contact +5.0 deg p50 / +27.5 deg p90, i.e. nose-DOWN, driving the body
    further into the riser).

    REWARD form: returns the Gaussian itself, so a POSITIVE weight pays for
    pitching toward the target. Bounded in [0, 1], 1 at target. The sign does not
    affect the pitch shaping -- ``-|w|(1-G)`` and ``+|w|G`` differ by a CONSTANT
    inside the gate, so ``dG/dpitch`` is identical; the constant only decides
    whether being in contact is net-costly (avoid the contact, and possibly the
    step) or net-neutral (tolerate it, and be paid for the recovery).

    The MAGNITUDE window is narrow and bounded on both sides:
      * LOWER, 0.636 -- rearing to -45 deg is itself penalised by
        ``flat_orientation`` (w -1.0, terrain-relative): -0.017 at the measured
        +7.4 deg to -0.500 at -45 deg, i.e. +0.483 to overcome against a gain of
        |w| * dG = |w| * 0.760. Below 0.636 the rear-up is net-NEGATIVE and the
        term cannot drive it at all.
      * UPPER, 0.75 -- holding the pose costs ``undesired_thigh_contact`` (-0.25
        per contacting body) plus ``flat_orientation`` (-0.50 at -45), so at or
        above 0.75 deliberate thigh contact becomes profitable to FARM.
    0.70 sits inside [0.636, 0.75]; +0.3 is BELOW the lower bound and inert.

    ``pitch_target_deg`` is PROVISIONAL: -30 matches the foot-keyed term, -60 is
    roughly the steepest rear-up the ``upright_gravity_z`` gate still admits, -45
    is the midpoint and wants a sweep to settle.

    ``pitch_std`` = 0.70 MAXIMISES THE MINIMUM GRADIENT over the correction
    required. The policy sits at +7.4 deg (nose-DOWN) when the gate fires, an
    error of 0.836 in ``sin(pitch)`` units against the -45 deg target. Over
    e in [0.15, 0.836]:
        std   miss@now  |grad|@now  min|grad|
        0.50    0.939      0.409      0.409
        0.70    0.760      0.820      0.585   <- max
        1.00    0.503      0.831      0.293
    The naive s = e*sqrt(2) = 1.18, which puts the gradient PEAK at today's
    error, is worse: the gradient then FADES as the robot improves, weakest
    exactly where the correction must finish. Widening costs some absolute
    pressure (penalty at the current pitch 0.939 -> 0.760, -19%); weight -1.21
    would restore it.
    """
    import math as _math

    from mjlab.sensor import ContactSensor

    asset: Entity = env.scene[asset_cfg.name]
    contact: ContactSensor = env.scene[sensor_name]
    f = contact.data.force
    assert f is not None
    touching = (torch.norm(f, dim=-1) > force_threshold).any(dim=-1)

    cmd = env.command_manager.get_command(command_name)
    moving = torch.norm(cmd[:, :2], dim=1) > command_threshold
    # Upright gate: past ~60 deg of tilt the robot is falling, not climbing,
    # and demanding more nose-up would fight the recovery.
    upright = asset.data.projected_gravity_b[:, 2] < upright_gravity_z
    gate = touching & moving & upright

    grav_x = asset.data.projected_gravity_b[:, 0]
    target_gx = _math.sin(_math.radians(pitch_target_deg))
    aligned = torch.exp(
        -torch.square(grav_x - target_gx) / (pitch_std * pitch_std)
    )
    return gate.float() * aligned


class feet_nominal_position:
    """Reward feet held near their NOMINAL stance position in the base frame.

    The nominal is not a hand-typed table: it is read once, on the first call, by
    running forward kinematics on the entity's own ``init_state`` keyframe (the
    same default pose the action offsets are relative to) and expressing each
    site in the ROOT-BODY frame, so it tracks any ``INIT_STATE`` change
    automatically.

    Measured in the BASE frame, so the term is invariant to position and heading,
    and on a slope it asks for the stance the base is tilted into rather than a
    world-horizontal one. Default is the horizontal (xy) components only: the
    vertical offset is ride height, which ``foot_clearance`` and the base-height
    terms already price. Set ``use_z=True`` to pin the full 3-D offset.

    An exp kernel on the per-foot distance, averaged over feet, so the term is
    BOUNDED in [0, 1] and is meant to run at a POSITIVE weight. A ``deadband``
    zeroes the distance inside a radius, so ordinary stepping and the lateral
    excursions a turn needs cost nothing and only a persistently splayed or
    tucked stance is priced. With ``deadband=0`` the term charges every swing
    phase and competes directly with locomotion -- keep the deadband at or above
    the stride the gait actually needs.

    Args:
      asset_cfg: must carry ``site_names`` for the foot/axle sites.
      std: exp kernel width [m] on the post-deadband distance.
      deadband: distance inside which a foot scores exactly 1.0 [m].
      use_z: measure the full 3-D offset instead of xy only.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        self._nominal_b: torch.Tensor | None = None

    def _resolve_nominal(
        self, env: ManagerBasedRlEnv, asset: Entity, site_ids: list[int]
    ) -> torch.Tensor:
        """Site offsets at the default joint pose, in the root frame.

        Runs FK on the SIM's own host-side ``mj_model`` rather than recompiling
        the entity spec: once the entity is attached to the scene,
        ``spec.compile()`` raises and ``spec.copy()`` is not a safe way out.
        Working off the live model also guarantees the nominal is the pose the
        running sim actually uses.

        The scratch ``MjData`` is thrown away, so this never touches sim state.
        The root free joint is placed at the origin with identity orientation,
        which makes the world frame the root frame and drops the rotation.
        """
        import mujoco
        import numpy as np

        model = env.sim.mj_model
        data = mujoco.MjData(model)
        idx = asset.indexing

        qpos = np.array(model.qpos0)
        free_adr = idx.free_joint_q_adr.detach().cpu().numpy()
        if free_adr.size:
            qpos[free_adr] = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        joint_adr = idx.joint_q_adr.detach().cpu().numpy()
        default = asset.data.default_joint_pos[0].detach().cpu().numpy()
        assert joint_adr.shape[0] == default.shape[0], (
            f"{joint_adr.shape[0]} joint qpos addresses vs {default.shape[0]} "
            "default joint positions"
        )
        qpos[joint_adr] = default

        data.qpos[:] = qpos
        mujoco.mj_kinematics(model, data)

        # ``site_ids`` are ENTITY-LOCAL (resolved against ``asset.site_names``);
        # map them through the entity's indexing to global model ids.
        global_sites = idx.site_ids.detach().cpu().numpy()
        root_pos = np.array(data.xpos[idx.root_body_id])
        offsets = np.stack(
            [np.array(data.site_xpos[global_sites[sid]]) - root_pos for sid in site_ids]
        )
        return torch.tensor(
            offsets, dtype=torch.float32, device=asset.data.site_pos_w.device
        )

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
        std: float = 0.10,
        deadband: float = 0.05,
        use_z: bool = False,
    ) -> torch.Tensor:
        from mjlab.utils.lab_api.math import quat_apply_inverse

        asset: Entity = env.scene[asset_cfg.name]
        site_ids = asset_cfg.site_ids
        assert isinstance(site_ids, list) and site_ids, (
            "feet_nominal_position needs explicit site_names on asset_cfg"
        )

        if self._nominal_b is None:
            self._nominal_b = self._resolve_nominal(env, asset, list(site_ids))

        # [B, N, 3] site offsets from the base, rotated into the base frame.
        rel_w = asset.data.site_pos_w[:, site_ids] - asset.data.root_link_pos_w[
            :, None, :
        ]
        quat = asset.data.root_link_quat_w[:, None, :].expand(-1, len(site_ids), 4)
        rel_b = quat_apply_inverse(quat.reshape(-1, 4), rel_w.reshape(-1, 3)).view_as(
            rel_w
        )

        err = rel_b - self._nominal_b[None]
        if not use_z:
            err = err[..., :2]
        dist = (torch.norm(err, dim=-1) - deadband).clamp(min=0.0)
        return torch.exp(-torch.square(dist) / (std * std)).mean(dim=1)


class feet_distance_from_hips:
    """Penalize feet that are too far horizontally from hip default positions."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        self._asset_name = cfg.params.get("asset_cfg", _DEFAULT_ASSET_CFG).name

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    ) -> torch.Tensor:
        asset: Entity = env.scene[asset_cfg.name]
        # Use joint positions to approximate — penalize calf joints far from default
        # (proxy for feet being far from nominal stance).
        calf_pos = asset.data.joint_pos
        default_pos = asset.data.default_joint_pos
        deviation = torch.abs(calf_pos - default_pos)
        return torch.sum(deviation, dim=1)


# --------------------------------------------------------------------------- #
# Action-term-scoped rate penalties (dhav1w)                                   #
# --------------------------------------------------------------------------- #
def _action_term_cols(
    env: ManagerBasedRlEnv,
    term_names: tuple[str, ...],
    local_index: int | None = None,
) -> list[int]:
    """Column indices of ``term_names`` inside the flat action vector.

    The ActionManager concatenates term slices in registration order; offsets are
    rebuilt here from ``active_terms`` / ``action_term_dim`` (cheap: a few ints)
    so the mapping can never drift from the manager's own routing.

    ``local_index``, if given, selects a SINGLE column within each named term
    (``offset + local_index``) instead of the term's whole range -- for scoping a
    penalty to one joint inside a multi-joint action term, e.g. the thigh column
    of a hip/thigh/calf ``Pos_{leg}`` term is local index 1, per the
    ``actuator_names=(hip, thigh, calf)`` order. Still derived from the manager's
    own offsets, so it cannot drift out of sync with a reordering the way a
    hardcoded flat index (e.g. ``[1, 5, 9, 13]``) could.
    """
    am = env.action_manager
    offsets: dict[str, tuple[int, int]] = {}
    idx = 0
    for name, dim in zip(am.active_terms, am.action_term_dim):
        offsets[name] = (idx, idx + dim)
        idx += dim
    cols: list[int] = []
    for name in term_names:
        assert name in offsets, f"unknown action term {name!r}; have {list(offsets)}"
        start, end = offsets[name]
        if local_index is None:
            cols.extend(range(start, end))
        else:
            assert 0 <= local_index < end - start, (
                f"local_index {local_index} out of range for term {name!r} "
                f"(dim {end - start})"
            )
            cols.append(start + local_index)
    return cols


def action_rate_l2_term(
    env: ManagerBasedRlEnv,
    action_term_names: tuple[str, ...] | list[str],
    max_delta: float | None = None,
) -> torch.Tensor:
    """``sum((a_t − a_{t−1})²)`` over the named action terms only.

    Lets the wheel-velocity slice carry a much lighter rate penalty than the
    leg-position slice (arXiv:2506.05516 §4.2: a leg-weight rate penalty spanning
    the wheels fights wheel-velocity tracking, while a fully unconstrained wheel
    slice lets the action std run away).

    ``max_delta`` clamps the per-action delta before squaring, bounding the term
    at ``len(cols) * max_delta^2``. Same shape and rationale as
    :func:`go2_parity_rewards.action_rate_l2`'s clamp.
    """
    am = env.action_manager
    cols = _action_term_cols(env, tuple(action_term_names))
    diff = am.action[:, cols] - am.prev_action[:, cols]
    if max_delta is not None:
        diff = torch.clamp(diff, -max_delta, max_delta)
    return torch.sum(torch.square(diff), dim=1)


def smoothness_term(
    env: ManagerBasedRlEnv,
    action_term_names: tuple[str, ...] | list[str],
    max_delta: float | None = None,
    local_index: int | None = None,
) -> torch.Tensor:
    """``sum((a_t − 2a_{t−1} + a_{t−2})²)`` over the named action terms only.

    ``max_delta`` clamps the per-action jerk before squaring (bounding the term
    at ``len(cols) * max_delta^2``); see :func:`action_rate_l2_term`.

    ``local_index`` scopes this to ONE column inside each named term (see
    :func:`_action_term_cols`) — e.g. ``action_term_names=POS_ACTION_TERMS,
    local_index=1`` is jerk on just the four thigh joints, not the full
    hip/thigh/calf slice each ``Pos_{leg}`` term carries. Jerk (not rate) is
    the right instrument for JITTER specifically: a steady ramp has constant
    ``a_t − a_{t−1}`` but zero second difference, while back-and-forth
    buzzing has near-zero mean rate and large jerk.
    """
    am = env.action_manager
    cols = _action_term_cols(env, tuple(action_term_names), local_index=local_index)
    jerk = am.action[:, cols] - 2.0 * am.prev_action[:, cols] + am.prev_prev_action[:, cols]
    if max_delta is not None:
        jerk = torch.clamp(jerk, -max_delta, max_delta)
    return torch.sum(torch.square(jerk), dim=1)


def action_saturation_l2_term(
    env: ManagerBasedRlEnv,
    action_term_names: tuple[str, ...] | list[str],
    threshold: float,
    max_excess: float | None = None,
) -> torch.Tensor:
    """``sum(max(0, |a| - threshold)^2)`` over the named action terms.

    A DEADZONE penalty on action MAGNITUDE, not on its differences: zero value
    and zero gradient inside ``|a| <= threshold``, quadratic outside.

    The wheel action terms are ``scale 5.0`` into a
    ``(-DHAV1W_WHEEL_VEL_LIMIT, +DHAV1W_WHEEL_VEL_LIMIT)`` velocity-target clip,
    so once ``|a| > VEL_LIMIT/scale`` NOTHING downstream -- physics, obs, or any
    reward reading the robot -- can distinguish ``a=13`` from ``a=84``. Every such
    term's gradient is identically zero out there while ``entropy_coef`` keeps
    paying to grow the action std, which is what let wheel std run 1.18 -> 84.

    ``action_rate_l2_term`` / ``smoothness_term`` DO see past the clip (they read
    the raw action) and, since ``E[(a_t - a_{t-1})^2] = (dmu)^2 + 2 s^2``, they
    are the instrument that opposes the STD. What they cannot see is a mean parked
    at a large constant: a wheel action pinned at 90 has delta 0 and jerk 0 while
    sitting 7.5x past the point where the command stops meaning anything. This
    term reads the LEVEL, not the change; the two are complements, use both.

    ``threshold`` should be the saturation point of the action's own pipeline
    (``VEL_LIMIT / scale``), NOT a tuning knob: below it the term must be exactly
    inert so it never taxes a legitimate full-speed command.

    ``max_excess`` clamps the excess before squaring, bounding the term at
    ``len(cols) * max_excess^2``. Required, not optional in practice: the raw
    action is bounded only by ``clip_actions`` (100), so an unclamped excess would
    square to ~7.7e3 per wheel -- exactly the unbounded-quadratic shape that took
    ``Loss/value`` to 388.
    """
    am = env.action_manager
    cols = _action_term_cols(env, tuple(action_term_names))
    excess = (am.action[:, cols].abs() - threshold).clamp(min=0.0)
    if max_excess is not None:
        excess = excess.clamp(max=max_excess)
    return torch.sum(torch.square(excess), dim=1)


def joint_pos_penalty(
    env: ManagerBasedRlEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    stand_still_scale: float,
    velocity_threshold: float,
    command_threshold: float,
) -> torch.Tensor:
    """L2 leg-pose deviation that scales differently while running vs standing.

    Moving (cmd or body vel above threshold) pays ``||q − q_default||``; standing
    pays ``stand_still_scale ×`` that, so idle poses get an extra pull-back to
    default. Scaled by uprightness (``clamp(−g_z, 0, 0.7)/0.7``) so a fallen
    robot isn't pose-penalized.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = torch.linalg.norm(env.command_manager.get_command(command_name), dim=1)
    body_vel = torch.linalg.norm(asset.data.root_link_lin_vel_b[:, :2], dim=1)
    running_reward = torch.linalg.norm(
        asset.data.joint_pos[:, asset_cfg.joint_ids]
        - asset.data.default_joint_pos[:, asset_cfg.joint_ids],
        dim=1,
    )
    reward = torch.where(
        torch.logical_or(cmd > command_threshold, body_vel > velocity_threshold),
        running_reward,
        stand_still_scale * running_reward,
    )
    reward *= torch.clamp(-asset.data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


# --------------------------------------------------------------------------- #
# Wheel-contact maintenance (dhav1w anti-churn / anti-three-wheeling)          #
# --------------------------------------------------------------------------- #
def wheel_air_dwell(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    grace: float = 0.01,
    ramp: float = 0.04,
    command_name: str | None = None,
    relax_max: float = 0.0,
    vy_ref: float = 0.7,
    wz_ref: float = 2.0,
    stall_relax: float = 0.0,
    stall_velocity_threshold: float = 0.10,
    command_threshold: float = 0.1,
    stall_relax_hold: float = 0.0,
) -> torch.Tensor:
    """Bounded per-wheel airborne-dwell penalty (mean over wheels, 0..1).

    ``clamp((current_air_time − grace)/ramp, 0, 1)`` per wheel: zero during a
    short grace window, saturating at 1 once the wheel has been airborne for
    ``grace + ramp`` seconds. Catches both a wheel held 1 mm off the ground and
    one lifted permanently. Deliberately never fully command-gated: four-wheel
    support is desired while standing and coasting too.

    With ``command_name`` set and ``relax_max > 0`` the penalty is attenuated by
    up to ``relax_max`` in proportion to the LATERAL/YAW command magnitude
    (``|vy|/vy_ref + |wz|/wz_ref``, clamped to 1) -- dynamic skid-steer
    maneuvers legitimately unload wheels. Forward speed does not relax it.

    ``stall_relax``: additional attenuation while STALLED -- command active but
    projected velocity along the commanded direction below
    ``stall_velocity_threshold``, the same gate as the stall-recovery reward
    pack, which REWARDS lifting wheels at a step face. Steady tripod DRIVING has
    healthy projected velocity and never enters the relaxed regime, so the
    anti-three-wheeling pressure is preserved.

    ``stall_relax_hold``: seconds the relaxation PERSISTS after the stall flag
    clears. The clearing motion itself -- lifting wheels while accelerating over
    the step -- has healthy projected velocity, so the instantaneous gate
    re-applied the FULL dwell penalty at precisely the moment of stepping over,
    surcharging the wanted behaviour relative to a free push-back-and-retry loop.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    air = sensor.data.current_air_time
    assert air is not None
    dwell = torch.clamp((air - grace) / ramp, min=0.0, max=1.0).mean(dim=1)
    if command_name is not None and relax_max > 0.0:
        cmd = env.command_manager.get_command(command_name)
        agility = torch.clamp(
            cmd[:, 1].abs() / vy_ref + cmd[:, 2].abs() / wz_ref, max=1.0
        )
        dwell = dwell * (1.0 - relax_max * agility)
    if command_name is not None and stall_relax > 0.0:
        asset: Entity = env.scene["robot"]
        cmd = env.command_manager.get_command(command_name)
        cmd_xy = cmd[:, :2]
        cmd_norm = torch.norm(cmd_xy, dim=1)
        cmd_dir = cmd_xy / cmd_norm.clamp(min=1e-3).unsqueeze(1)
        projected = torch.sum(asset.data.root_link_lin_vel_b[:, :2] * cmd_dir, dim=1)
        stalled = (cmd_norm > command_threshold) & (
            projected < stall_velocity_threshold
        )
        if stall_relax_hold > 0.0:
            hold = getattr(env, "_xt_wheel_dwell_hold", None)
            if hold is None or hold.shape[0] != env.num_envs:
                hold = torch.zeros(env.num_envs, device=env.device)
            hold = torch.clamp(hold - env.step_dt, min=0.0)
            hold = torch.where(
                stalled, torch.full_like(hold, stall_relax_hold), hold
            )
            hold = torch.where(
                env.episode_length_buf <= 1, torch.zeros_like(hold), hold
            )
            env._xt_wheel_dwell_hold = hold
            stalled = stalled | (hold > 0.0)
        dwell = torch.where(stalled, dwell * (1.0 - stall_relax), dwell)
    return dwell


def wheel_touchdown_rate(
    env: ManagerBasedRlEnv,
    sensor_name: str,
) -> torch.Tensor:
    """Touchdown events per second, summed over wheels.

    The ``/step_dt`` makes the configured weight approximately a cost per
    touchdown event (the reward manager multiplies by ``step_dt``). Pairs
    with :func:`wheel_air_dwell`: the dwell term alone can be gamed by rapid
    micro-hops that keep ``current_air_time`` under the grace window; pricing
    each contact cycle closes that loophole.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    return sensor.compute_first_contact(env.step_dt).float().sum(dim=1) / env.step_dt


def _wheel_contact_force_mag(
    env: ManagerBasedRlEnv,
    sensor_name: str,
) -> torch.Tensor:
    """Per-wheel net contact-force magnitude ``|F_i|`` [B, N], current step.

    The sensor is built ``reduce="netforce"``/``num_slots=1`` against the
    terrain body, so each slot is ONE wheel's net force against the ground and
    a wheel out of contact reads exactly 0.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    force = sensor.data.force  # [B, N, 3] world, current step
    assert force is not None
    return torch.norm(force, dim=-1)  # [B, N]


def ground_reaction_force_when_moving(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str = "twist",
    command_threshold: float = 0.1,
    reference_force: float = 0.0,
    max_excess: float | None = None,
) -> torch.Tensor:
    """``moving * sum(max(0, |F_i| - reference_force)^2)`` -- price OVERLOAD, not load.

    EXCESS, not level. The four wheels must together carry ``mg``, and for a fixed
    total the sum of raw ``|F_i|^2`` is already minimised by even four-wheel
    contact, so that form evaluated to a near-constant ``(mg)^2/4`` -- measured
    ~-0.28/step unloaded and ~-0.62/step at the +10 kg payload ceiling, against
    ``base_height``'s -0.025 mean. That is a survival tax on being supported at
    all, worst for exactly the heavy-payload envs the term was added to help, and
    its only real gradient was "unload the wheels".

    Subtracting a per-wheel ``reference_force`` makes ordinary supported rolling
    score exactly 0, so only genuine overload registers: sustained hard loading
    after a touchdown, a wheel wedged against a riser face, or a wheel pressed
    hard under a heavier payload while climbing. That makes this a companion to
    :func:`go2_parity_rewards.soft_landing` (the touchdown SPIKE) rather than a
    tax on the stance phase between touchdowns.

    Gated to ``||cmd|| > command_threshold`` -- the same MOVING envelope
    ``soft_landing`` uses. Mutually exclusive with
    :func:`ground_reaction_force_when_stalled` by construction (the gates are
    exact negations of each other on the same ``cmd_norm``), so the two together
    price every step exactly once.

    ``reference_force`` should be the per-wheel STATIC share at the payload
    CEILING, not at the nominal mass, so no env pays merely for standing up; a
    lighter env then gets extra headroom before the term bites, which is the
    conservative direction. FLAGGED, not fixed: the payload-invariant form would
    derive it per env from that env's randomized total mass.

    ``max_excess`` clamps the excess before squaring (wired through
    ``_clamp_unbounded_penalties``, not the term's own params).
    """
    force_mag = _wheel_contact_force_mag(env, sensor_name)
    excess = (force_mag - reference_force).clamp(min=0.0)
    if max_excess is not None:
        excess = excess.clamp(max=max_excess)
    penalty = torch.sum(torch.square(excess), dim=1)
    command = env.command_manager.get_command(command_name)
    assert command is not None
    cmd_norm = torch.norm(command[:, :3], dim=1)
    return (cmd_norm > command_threshold).float() * penalty


def ground_reaction_force_when_stalled(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str = "twist",
    command_threshold: float = 0.1,
    max_deviation: float | None = None,
) -> torch.Tensor:
    """``no_command * sum((|F_i| - mean_j |F_j|)^2)`` -- price load IMBALANCE while parked.

    IMBALANCE, not level. A parked robot has no lever on its total ground
    reaction at all -- it cannot stand on the ground and not push on it -- so a
    ``sum(|F_i|^2)`` form had nothing the policy could act on while stalled and
    reduced to a constant offset making standing worth ~-0.28/step less.

    What a parked robot CAN change is how the load is DISTRIBUTED across the four
    wheels, by shifting its stance to re-centre itself under the load. That is
    also exactly what the payload band perturbs: a ``base_inertia`` override
    shifts the COM up to +-2.5 cm in x/y, which lands as uneven per-wheel static
    load. The deviation-from-mean form gives a live gradient on precisely that
    while being INVARIANT to payload mass (a perfectly balanced stance scores 0
    at any mass); the heavier-payload half is dropped deliberately because it was
    never actionable.

    Standing on three wheels is caught for free: the airborne wheel reads 0 and
    the mean pulls away from the three loaded ones, so every wheel deviates.

    Mutually exclusive with :func:`ground_reaction_force_when_moving` by
    construction -- see its docstring.

    ``max_deviation`` clamps ``||F_i| - mean|`` before squaring; wired through
    ``_clamp_unbounded_penalties`` for the same reason as ``max_excess``.
    """
    force_mag = _wheel_contact_force_mag(env, sensor_name)
    deviation = (force_mag - force_mag.mean(dim=1, keepdim=True)).abs()
    if max_deviation is not None:
        deviation = deviation.clamp(max=max_deviation)
    penalty = torch.sum(torch.square(deviation), dim=1)
    command = env.command_manager.get_command(command_name)
    assert command is not None
    cmd_norm = torch.norm(command[:, :3], dim=1)
    return (cmd_norm < command_threshold).float() * penalty


def foot_trapped_under_step(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    asset_cfg: SceneEntityCfg,
    command_name: str = "twist",
    command_threshold: float = 0.1,
    projected_velocity_frac: float = 0.5,
    projected_velocity_min: float = 0.10,
    projected_velocity_max: float = 0.50,
    min_upward_force: float = 1.0,
    max_extract_rate: float = 0.5,
) -> torch.Tensor:
    """Reward extracting a foot that is TRAPPED UNDER a step (ascent).

    Detection uses the contact UNILATERALITY condition. A foot in normal stance
    can only be pushed UP by the ground, so in this sensor's convention (force
    the ROBOT exerts on the terrain) a supporting foot always reports
    ``f_z < 0``. A **positive** ``f_z`` means the foot is pushing UP against
    something ABOVE it -- physically only possible when it is hooked under an
    overhang: the nose of the tread above while climbing, or inside the gap of an
    open stair. Nothing in normal locomotion produces it.

    Measured over 400 k foot-samples: the violation fires on 0.000% of loaded
    feet on flat, on slopes and on every DESCENDING stair family, and on 2.6-2.8%
    of stalled feet on the two ASCENDING families. Zero false positives across
    114 k flat samples at 2.5 m/s. High precision, low recall: a reliable
    TRIGGER, not a primary anti-jam signal.

    ``sensor_name`` MUST be a per-contact sensor (``reduce="none"``,
    ``global_frame=True``, ``num_slots >= 2``, with ``normal``/``tangent`` in
    ``fields``). The netforce reduction sums all contacts on a foot, so a foot
    that is simultaneously supporting (large -z) and hooked (small +z) reports a
    net that stays negative and the trap is masked -- per-contact resolution
    roughly doubles detection (0.080% -> 0.184% of loaded feet).

    Payout is the foot site's upward velocity relative to the base (the same
    extraction measure :func:`go2_parity_rewards.lift_limb_on_face_contact`
    uses), gated on the robot also being stalled, so it pays only for actually
    freeing the foot.
    """
    from xterra_loco.mjlab.tasks.velocity.mdp.go2_parity_rewards import stall_gate

    asset: Entity = env.scene[asset_cfg.name]
    contact: ContactSensor = env.scene[sensor_name]
    f = contact.data.force
    assert f is not None
    # [B, n_feet*n_slots, 3] -> [B, n_feet, n_slots, 3]
    n_feet = len(asset_cfg.site_ids)
    fr = f.view(f.shape[0], n_feet, -1, 3)
    mags = torch.norm(fr, dim=-1)
    # a real contact pushing UP on the foot = trapped under something
    trapped = ((mags > min_upward_force) & (fr[..., 2] > min_upward_force)).any(dim=-1)

    site_vel_z = (
        asset.data.site_lin_vel_w[:, asset_cfg.site_ids, 2]
        - asset.data.root_link_lin_vel_w[:, 2:3]
    )
    extract = torch.clamp(site_vel_z, min=0.0, max=max_extract_rate)
    stalled = stall_gate(
        env, asset, command_name, command_threshold, projected_velocity_min,
        projected_velocity_frac, projected_velocity_min, projected_velocity_max,
    ).unsqueeze(1)
    return torch.sum((trapped & stalled).float() * extract, dim=1)


def stance_contact_when_still(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str = "twist",
    command_threshold: float = 0.05,
    grace: float = 0.15,
    ramp: float = 0.15,
) -> torch.Tensor:
    """Penalize feet held off the ground while the robot is told to STAND.

    Mean over feet of ``clamp((air_time - grace)/ramp, 0, 1)``, gated to commands
    below ``command_threshold`` (full 3-D twist norm, so a yaw-only command still
    counts as "moving" and turning in place is never taxed).

    THE COMMAND GATE IS LOAD-BEARING. An ungated wheel-style dwell penalty is
    correct for a WHEELED robot -- wheels should stay down even while driving --
    but wrong for a LEGGED one, which must lift feet to move at all. Measured:
    with grace 0.01 / ramp 0.04 it scored 0.351 while WALKING against 0.252 for
    the standing tripod it was meant to fix, i.e. it charged normal locomotion
    MORE than the pathology (34.5% of foot-samples on a healthy stair climber
    exceeded the full-penalty threshold), and a stair run started with it
    collapsed to mean episode length 33/1500 with 109 base-contact terminations.

    The pathology it targets is specifically a ZERO-COMMAND one: a trained policy
    stood on three legs 99.9% of the time at rest (one rear foot at 0.1% contact
    duty) because nothing in the reward set required ground contact and unloading
    a leg REDUCES joint_torques / mechanical_power / torque_reserve. Gating to
    near-zero commands prices exactly that, and is inert during locomotion.

    ``grace``/``ramp`` are far longer than the wheeled term's (0.15 s vs 0.01 s):
    a standing robot may still make brief postural adjustments.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    air = sensor.data.current_air_time
    assert air is not None
    lifted = torch.clamp((air - grace) / ramp, min=0.0, max=1.0).mean(dim=1)
    cmd = env.command_manager.get_command(command_name)
    still = (torch.norm(cmd[:, :3], dim=1) < command_threshold).float()
    return still * lifted


def track_lin_vel_axis_exp(
    env: ManagerBasedRlEnv,
    command_name: str,
    axis: int,
    k: float = 0.4,
    k_cross: float = 0.11,
    std_base: float = 0.09,
    std_max: float = 1.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """PER-AXIS linear velocity tracking (axis 0 = x, 1 = y).

    Replaces the combined 2-D kernel ``exp(-||cmd_xy - v_xy||^2/s^2)``, which
    scores only the error MAGNITUDE and therefore cannot express "hold y at zero
    while chasing x". Two measured defects of the combined form:

    * **Error masking.** ``dR/de_y ~ R``, so sensitivity to lateral error
      collapses along with the reward. A 0.3 m/s drift costs 0.302 when x is
      perfect but only 0.023 when x is off by 0.8 -- 13x cheaper exactly when the
      robot is struggling and most likely to drift. Per-axis terms charge the
      same 0.151 regardless.
    * **Wide sigma on a pure-forward command.** With a per-command std the
      combined kernel takes sigma from ``||cmd_xy||``, so cmd=(1.2, 0) gives
      sigma=0.81 and 0.5 m/s of sideways drift still scores 0.68. Here sigma_y
      derives from ``|cmd_y|`` instead.

    ``std = k*|cmd_axis| + k_cross*|cmd_other| + std_base`` -- the cross term is
    the point. Legged gait produces real body sway that grows with speed
    (measured ``p90(|v_y|) = 0.053*cmd_x + 0.043``); requiring that p90 to still
    score >= 0.8 gives ``std >= 2.12*p90``, i.e. exactly
    ``0.11*|cmd_other| + 0.09``. A FIXED floor cannot do this -- 0.09 would punish
    normal walking sway, while a floor wide enough for 2 m/s walking (0.31) would
    let a standing robot drift freely. With the cross term the healthy p90 scores
    ~0.79 at every speed while a genuine 0.5 m/s drift at cmd 1.0 scores 0.002.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, :2]
    c_on = cmd[:, axis].abs()
    c_off = cmd[:, 1 - axis].abs()
    v = asset.data.root_link_lin_vel_b[:, axis]
    std = torch.clamp(k * c_on + k_cross * c_off + std_base, max=std_max)
    return torch.exp(-torch.square(cmd[:, axis] - v) / (std * std))


def track_avg_lin_vel_axis_exp(
    env: ManagerBasedRlEnv,
    command_name: str,
    axis: int,
    k: float = 0.4,
    k_cross: float = 0.11,
    std_base: float = 0.09,
    std_max: float = 1.5,
    window_s: float = 1.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Per-axis variant of the 1 s-EMA averaged tracking term.

    Splitting this alongside the instantaneous term matters: leaving the
    averaged reward combined would re-introduce the same error masking on the
    averaged signal. Shares the EMA state with the other avg terms.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, :2]
    v = asset.data.root_link_lin_vel_b[:, :2]
    alpha = min(float(env.step_dt) / max(float(window_s), 1e-3), 1.0)
    ema = getattr(env, "_xt_avgvel_ema", None)
    prev_cmd = getattr(env, "_xt_avgvel_cmd", None)
    if ema is None or ema.shape != v.shape or prev_cmd is None:
        ema = v.clone()
    else:
        just_reset = env.episode_length_buf <= 1
        new_leg = torch.any(cmd != prev_cmd, dim=1) | just_reset
        ema = torch.where(new_leg.unsqueeze(1), v, (1.0 - alpha) * ema + alpha * v)
    env._xt_avgvel_ema = ema.detach()
    env._xt_avgvel_cmd = cmd.clone()
    c_on = cmd[:, axis].abs()
    c_off = cmd[:, 1 - axis].abs()
    std = torch.clamp(k * c_on + k_cross * c_off + std_base, max=std_max)
    return torch.exp(-torch.square(cmd[:, axis] - ema[:, axis]) / (std * std))


# --- Support-polygon stability ---------------------------------------------
# The rest of the set prices the SYMPTOMS of losing balance -- attitude error,
# base contact, wheel lift, per-wheel load imbalance -- but nothing prices the
# geometric condition that produces them: the ground-projected centre of mass
# leaving the convex hull of the ground contact points. Once it does, the net
# gravity moment about the hull edge is unrecoverable by any joint torque and the
# robot is already falling.
#
# The terms below give a live, signed gradient on that margin, evaluated at a
# LOOK-AHEAD point rather than at the current COM -- see
# :func:`support_polygon_margin` for the geometry and
# :func:`com_outside_support_polygon` for the look-ahead.

# Sentinel used in place of +/-inf for masked-out candidates, so that an env with
# no usable geometry yields a large FINITE margin instead of an inf that turns
# into nan the moment a caller multiplies it by a zero gate.
_SUPPORT_BIG = 1.0e6


def support_polygon_margin(
    points_xy: torch.Tensor,
    active: torch.Tensor,
    query_xy: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Signed distance from ``query_xy`` to the convex hull of the active points.

    Returns ``[B]``: **positive** = the query lies OUTSIDE the hull by that many
    metres, **negative** = it lies inside with that much clearance to the nearest
    hull edge, ``0`` = exactly on the boundary. EXACT, to float precision.

    NO CONVEX HULL IS BUILT, and none needs to be: an ordered hull would require
    a sort whose ORDER depends on which wheels happen to be in contact, i.e.
    data-dependent control flow on GPU, for a 4-point polygon. Instead both
    branches are taken over ALL index pairs and selected at the end, which is
    branch-free and batches over envs.

    * **Sign and inside clearance.** For each ordered pair ``(i, j)`` of active
      points, the directed line ``i -> j`` with right-normal ``n`` is a SUPPORTING
      line of the hull exactly when ``n.(p_k - p_i) <= 0`` for every active ``k``
      (the gift-wrapping condition), and then ``n`` is an outward normal. The
      signed distance to that supporting half-plane is ``s = n.(q - p_i)``, and
      ``max s`` over supporting pairs is the exact signed distance whenever it is
      ``<= 0`` -- for an interior point of a convex polygon the nearest boundary
      point is the perpendicular foot on some edge line.

    * **Outside distance.** Once ``max s > 0`` the half-plane maximum only bounds
      the distance from below (a query past a CORNER is nearer the vertex than
      either adjacent edge line). There the exact answer is ``min`` of the
      point-to-SEGMENT distance over all index pairs, including ``i == j``. Every
      hull edge is one of those pairs, and every other pair is a chord lying
      INSIDE the hull that can only score further away, so the min over all pairs
      equals the min over hull edges exactly.

    It degrades correctly as contacts drop out, with no special case in the code:
    two active points give the true point-to-segment distance, one gives the
    point-to-point distance. Both are physically right -- a robot on two wheels is
    stable only if the COM projects onto the line between them.

    Everything is recentred on ``query_xy`` before the geometry, which matters in
    float32: contact points arrive in WORLD coordinates that can be tens of
    metres from the origin, where these differences would otherwise lose most of
    their significant digits.

    Args:
      points_xy: ``[B, N, 2]`` candidate contact points, ground plane.
      active: ``[B, N]`` bool, which points are actually load-bearing.
      query_xy: ``[B, 2]`` the point to test.
      eps: degeneracy floor [m] -- edges shorter than this are skipped, and the
        supporting-line test admits points up to this far on the wrong side.

    With NO active points there is no geometry at all and the return is the
    ``_SUPPORT_BIG`` sentinel; callers are expected to gate that case off.
    """
    p = points_xy - query_xy.unsqueeze(1)  # [B, N, 2], query at the origin
    pair_ok = active.unsqueeze(2) & active.unsqueeze(1)  # [B, N, N]

    p_i = p.unsqueeze(2)  # [B, N, 1, 2]
    edge = p.unsqueeze(1) - p_i  # [B, N, N, 2]  p_j - p_i
    edge_len = torch.norm(edge, dim=-1)  # [B, N, N]

    # --- sign / inside clearance: supporting half-planes ---------------------
    normal = torch.stack([edge[..., 1], -edge[..., 0]], dim=-1) / edge_len.clamp(
        min=eps
    ).unsqueeze(-1)
    # side[b, i, j, k] = n_ij . (p_k - p_i)
    side = (normal.unsqueeze(3) * (p[:, None, None] - p_i.unsqueeze(3))).sum(dim=-1)
    supports = (side <= eps) | ~active[:, None, None, :]
    supporting = supports.all(dim=-1) & pair_ok & (edge_len > eps)  # [B, N, N]
    # q sits at the origin after recentring, so n.(q - p_i) = -n.p_i.
    signed = -(normal * p_i).sum(dim=-1)  # [B, N, N]
    signed = torch.where(supporting, signed, signed.new_full((), -_SUPPORT_BIG))
    inside_margin = signed.flatten(1).max(dim=1).values  # [B]

    # --- outside distance: nearest point on any pair segment -----------------
    length_sq = edge_len * edge_len
    t = (-(p_i * edge).sum(dim=-1) / length_sq.clamp(min=eps * eps)).clamp(0.0, 1.0)
    t = torch.where(length_sq > eps * eps, t, torch.zeros_like(t))
    nearest = p_i + t.unsqueeze(-1) * edge  # [B, N, N, 2]
    pair_dist = torch.norm(nearest, dim=-1)  # [B, N, N]  (query is the origin)
    pair_dist = torch.where(pair_ok, pair_dist, pair_dist.new_full((), _SUPPORT_BIG))
    outside_dist = pair_dist.flatten(1).min(dim=1).values  # [B]

    is_inside = supporting.flatten(1).any(dim=1) & (inside_margin <= 0.0)
    return torch.where(is_inside, inside_margin, outside_dist)


def _whole_body_com_state(asset: Entity) -> tuple[torch.Tensor, torch.Tensor]:
    """``(com_pos_w [B, 3], com_lin_vel_w [B, 3])`` for the WHOLE robot.

    Not ``root_com_*``: those are the BASE LINK's inertial frame, which on a
    quadruped moves several centimetres from the true whole-body COM as the legs
    fold, and which by construction cannot see the leg configuration the policy
    is being asked to fix. Position comes from MuJoCo's ``subtree_com`` at the
    root body (the exact mass-weighted mean over the robot's subtree); velocity
    is the matching mass-weighted mean of the per-body COM velocities, i.e. total
    linear momentum over total mass.

    ``model.body_mass`` may or may not carry a leading world dimension depending
    on whether an event randomizes it, so both layouts are handled.
    """
    data = asset.data
    com_pos_w = data.data.subtree_com[:, data.indexing.root_body_id]  # [B, 3]

    body_mass = data.model.body_mass
    if body_mass.ndim == 1:
        mass = body_mass[data.indexing.body_ids].unsqueeze(0)  # [1, nb]
    else:
        mass = body_mass[:, data.indexing.body_ids]  # [B or 1, nb]
    mass = mass.unsqueeze(-1)  # [., nb, 1]
    body_vel = data.body_com_lin_vel_w  # [B, nb, 3]
    com_vel_w = (body_vel * mass).sum(dim=1) / mass.sum(dim=1).clamp(min=1e-6)
    return com_pos_w, com_vel_w


def com_outside_support_polygon(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    asset_cfg: SceneEntityCfg,
    alpha: float = 0.10,
    contact_force_threshold: float = 1.0,
    safety_margin: float = 0.0,
    min_contacts: int = 3,
    max_distance: float | None = None,
) -> torch.Tensor:
    """Penalize the look-ahead COM leaving the support polygon.

    ``penalty = clamp(d(com_xy + alpha * v_com_xy, hull) + safety_margin, 0)^2``

    where ``hull`` is the convex hull of the ground-plane positions of the
    LOAD-BEARING contact sites and ``d`` is the signed distance of
    :func:`support_polygon_margin` (positive outside). Squared, so the term is
    ``C1`` at the boundary rather than kinked and a small excursion is cheap while
    a real tip-over is not; units are m^2.

    THE PROJECTION IS WORLD ``xy``, NOT TERRAIN-RELATIVE, and that is exact
    rather than an approximation that breaks on slopes: both the COM and the
    contact points are projected along GRAVITY, and the tipping moment about a
    hull edge is generated by gravity alone. The horizontal projection
    foreshortens correctly as the terrain tilts (an up-slope contact point
    projects closer to the COM), so a robot parked across a 45 deg tile reads a
    genuinely smaller margin. Sliding is NOT modelled -- that is a friction-cone
    question and a different term.

    CONTACT POINTS ARE THE AXLE SITES, not the true contact patches, which the
    ``netforce``-reduced sensor does not report. For a wheel rolling on a surface
    the patch sits directly below the axle, so the two agree exactly in this
    ground-plane projection; they diverge only when a wheel is loaded on its
    shoulder against a riser FACE, where the patch moves outward by up to the
    wheel radius and this term is therefore CONSERVATIVE (it under-reports the
    available support). ``asset_cfg.site_ids`` must be ordered to match the
    sensor's slots -- both are built from ``LEG_ORDER`` -- and the lengths are
    asserted equal.

    ALPHA IS A LOOK-AHEAD, NOT A CAPTURE POINT. The extrapolation
    ``com + alpha * v`` is the classical extrapolated-COM / capture-point form,
    whose physical constant is ``alpha = sqrt(h / g)`` -- 0.20 s at dhav1w's
    measured 0.379 m COM height (0.293 m above the axles at the default stance,
    plus the 0.086 m wheel radius). That value answers "can this robot come to a
    stop without moving a foot", the right question for a LEGGED robot mid-step
    and the wrong one for a WHEELED one: steady rolling has no tipping moment at
    all, yet at 2 m/s the physical alpha puts the extrapolated point 0.39 m ahead
    of the COM -- past the 0.2235 m front axle -- and would price ordinary fast
    driving as a fall. (The strictly correct wheeled criterion uses ACCELERATION,
    the ZMP ``com + (h/g) * a_com``, which is NOT what is implemented here.)

    What IS implemented is a predictive margin: where the COM will be in
    ``alpha`` seconds relative to the wheels it is standing on. Genuinely useful
    on stairs, where a wheel takes finite time to reposition, but it charges
    steady high-speed driving too, so ``alpha`` should be SMALL (default 0.10 s,
    half the physical value) and the weight set so the residual charge is a
    nudge. At 0.10 s the penalty stays exactly 0 up to 2.2 m/s of pure forward
    motion on a nominal four-wheel stance.

    Args:
      sensor_name: contact sensor whose slots are the candidate contacts.
      asset_cfg: must carry ``site_names`` for the per-contact sites, in sensor
        slot order.
      alpha: velocity look-ahead [s]. ``0`` reduces this to the static condition.
      contact_force_threshold: ``|F| > this`` counts as load-bearing [N].
      safety_margin: shrink the polygon inward by this before measuring [m], so
        the term bites before the true boundary. ``0`` prices only real exits.
      min_contacts: below this many load-bearing contacts the term returns 0.
        Default 3, the smallest count for which the hull is a 2-D REGION rather
        than a segment. Not a computational limit -- the margin degrades correctly
        at 1 and 2 contacts, see :func:`support_polygon_margin` -- but a
        deliberate one: a wheeled base crossing a 0.25 m riser passes through
        two-wheel states routinely, and there the segment distance is ~0.22 m (the
        COM is a half-wheelbase behind the front axle) on essentially every climb,
        so the term would saturate on normal stair behaviour instead of pricing
        tipping. Those transients are already priced by ``wheel_air_dwell`` and by
        base-contact termination. At 3 contacts the signal is the one worth
        having: a diagonal tripod puts the COM ON the long edge, margin ~0, so the
        term is silent until the robot moves TOWARD the lifted corner.
      max_distance: clamp the excess before squaring [m]; wired through
        ``_clamp_unbounded_penalties`` like every other term of this shape.
    """
    asset: Entity = env.scene[asset_cfg.name]
    sensor: ContactSensor = env.scene[sensor_name]

    force = sensor.data.force  # [B, N, 3]
    assert force is not None
    site_ids = asset_cfg.site_ids
    assert len(site_ids) == force.shape[1], (
        f"{sensor_name} has {force.shape[1]} slots but asset_cfg lists "
        f"{len(site_ids)} sites; the two must be in the same order"
    )
    active = torch.norm(force, dim=-1) > contact_force_threshold  # [B, N]

    points_xy = asset.data.site_pos_w[:, site_ids, :2]  # [B, N, 2]
    com_pos_w, com_vel_w = _whole_body_com_state(asset)
    query_xy = com_pos_w[:, :2] + alpha * com_vel_w[:, :2]

    margin = support_polygon_margin(points_xy, active, query_xy)
    excess = (margin + safety_margin).clamp(min=0.0)
    if max_distance is not None:
        excess = excess.clamp(max=max_distance)
    penalty = torch.square(excess)
    defined = active.sum(dim=1) >= min_contacts
    return torch.where(defined, penalty, torch.zeros_like(penalty))


def terminated_after_iters(
    env: ManagerBasedRlEnv,
    start_iter: int,
    steps_per_iter: int,
) -> torch.Tensor:
    """1.0 for envs that terminated this step, but only after ``start_iter``.

    Same signal as ``go2_parity_rewards.is_terminated`` (time-outs excluded --
    ``termination_manager.terminated`` already masks them), gated so the term is
    identically zero for the first ``start_iter`` PPO iterations: an early
    termination penalty teaches survival-by-standing-still before the tracking
    reward has anything to trade against it.

    ``common_step_counter`` counts env steps, not iterations, so
    ``steps_per_iter`` MUST equal the runner's / PPO cfg's ``num_steps_per_env``.
    If the two drift apart the gate simply opens at the wrong iteration -- it
    cannot silently no-op.

    Args:
      start_iter: first PPO iteration at which the term becomes active.
      steps_per_iter: runner ``num_steps_per_env``, used to convert the env-step
        counter into iterations.
    """
    it = int(env.common_step_counter) // int(steps_per_iter)
    if it < start_iter:
        return torch.zeros(env.num_envs, device=env.device)
    return env.termination_manager.terminated.float()


def overspeed_l2(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    margin: float = 0.30,
    command_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize speed ABOVE the commanded speed, beyond a margin.

    The per-command exp kernel is flat for large errors.  Without this term a
    policy can outrun a low-speed command and still collect progress reward.
    Uses the horizontal speed magnitude so it also catches lateral/yaw commands
    that are "tracked" by simply driving forward.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, :2]
    v = asset.data.root_link_lin_vel_b[:, :2]
    cmd_speed = torch.norm(cmd, dim=1)
    speed = torch.norm(v, dim=1)
    moving = cmd_speed > command_threshold
    excess = torch.clamp(speed - cmd_speed - margin, min=0.0)
    return moving.to(excess.dtype) * torch.square(excess)


def wheel_track_width(
    env: "ManagerBasedRlEnv",
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=("FL_wheel", "FR_wheel", "RL_wheel", "RR_wheel")
    ),
    min_sep: float = 0.20,
) -> torch.Tensor:
    """Penalize front/rear left-right wheel separation below ``min_sep``.

    Separation is measured in the base frame, so yaw does not change it. The
    nominal rear/front separation is ~0.395 m; a positive lower bound keeps the
    policy from folding the legs inward.
    """
    from mjlab.utils.lab_api.math import quat_apply_inverse

    asset: Entity = env.scene[asset_cfg.name]
    names = list(asset.body_names)
    ids = [names.index(n) for n in asset_cfg.body_names]
    pos = asset.data.body_link_pos_w[:, ids, :]
    root = asset.data.root_link_pos_w[:, None, :]
    quat = asset.data.root_link_quat_w[:, None, :].expand(-1, len(ids), 4)
    rel = quat_apply_inverse(
        quat.reshape(-1, 4), (pos - root).reshape(-1, 3)
    ).view(-1, len(ids), 3)
    front = rel[:, 0, 1] - rel[:, 1, 1]
    rear = rel[:, 2, 1] - rel[:, 3, 1]
    sep = torch.minimum(front, rear)
    return torch.clamp(min_sep - sep, min=0.0) ** 2
