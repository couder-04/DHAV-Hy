"""Reward functions ported from the go2 reference set into the mjlab API.

NOTE on tracking rewards: :func:`track_lin_vel_xy_exp` and
:func:`track_ang_vel_z_exp` score the xy / yaw error ONLY — no extra z or
roll-pitch penalty term, which is what mjlab's stock
``track_linear_velocity``/``track_angular_velocity`` add. That difference is why
these are re-ported rather than reused.

Accessor translation: ``root_lin_vel_b`` -> ``root_link_lin_vel_b``,
``root_ang_vel_b`` -> ``root_link_ang_vel_b``, ``applied_torque`` ->
``qfrc_actuator``, ``net_forces_w_history`` -> ``force_history`` [B, N, H, 3].
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import math

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

try:  # ground-normal helper (used by mjlab's own `upright` reward)
    from mjlab.tasks.velocity.mdp.terrain_utils import terrain_normal_from_sensors
except Exception:  # pragma: no cover
    terrain_normal_from_sensors = None  # type: ignore

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")


# --------------------------------------------------------------------------- #
# Task tracking                                                                #
# --------------------------------------------------------------------------- #
def track_lin_vel_xy_exp(
    env: ManagerBasedRlEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """exp(-||cmd_xy - v_xy_b||^2 / std^2). XY only (no z term)."""
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    lin_vel_error = torch.sum(
        torch.square(command[:, :2] - asset.data.root_link_lin_vel_b[:, :2]), dim=1
    )
    return torch.exp(-lin_vel_error / std**2)


def track_avg_lin_vel_xy_exp(
    env: ManagerBasedRlEnv,
    std: float,
    command_name: str,
    window_s: float = 1.0,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """exp(-||cmd_xy - <v_xy>||^2 / std^2) on a time-AVERAGED base velocity.

    Complements the immediate :func:`track_lin_vel_xy_exp`, which is fully
    satisfiable by a momentary forward burst even when the NET motion is an
    oscillation, so it does not penalise a charge-then-slide-back limit cycle.
    This term compares the command to an EMA (time constant ``window_s``) of the
    actual base-frame xy velocity, so a robot oscillating in place scores low
    even while its instantaneous velocity momentarily matches.

    The EMA resets to the current velocity on a command resample (detected by a
    change in ``cmd_xy``) and on episode reset, so a legitimate command change is
    never charged the stale-average error. Per-env state lives on
    ``env._xt_avgvel_{ema,cmd}`` (not in any state_dict; recomputed online).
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
    err = torch.sum(torch.square(cmd - ema), dim=1)
    return torch.exp(-err / (std * std))


def track_ang_vel_z_exp(
    env: ManagerBasedRlEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """exp(-(cmd_yaw - w_z_b)^2 / std^2). Yaw only (no roll/pitch term)."""
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    ang_vel_error = torch.square(command[:, 2] - asset.data.root_link_ang_vel_b[:, 2])
    return torch.exp(-ang_vel_error / std**2)


# --------------------------------------------------------------------------- #
# Body stability                                                               #
# --------------------------------------------------------------------------- #
def lin_vel_z_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _ROBOT,
    max_vel: float | None = None,
) -> torch.Tensor:
    """v_z^2, optionally with |v_z| clamped first.

    Unclamped this is a squared velocity with no ceiling: measured mean -0.041
    but WORST -3.678 (89x the mean), with Loss/value spiking to 20.7.
    ``max_vel`` bounds the term at ``max_vel^2`` while leaving the gradient
    untouched below the cap.
    """
    asset: Entity = env.scene[asset_cfg.name]
    v = asset.data.root_link_lin_vel_b[:, 2]
    if max_vel is not None:
        v = torch.clamp(v, -max_vel, max_vel)
    return torch.square(v)


def ang_vel_xy_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _ROBOT,
    max_rate: float | None = None,
) -> torch.Tensor:
    """sum(w_xy^2), optionally with each component clamped.

    After capping action_rate / smoothness / lin_vel_z / soft_landing this was
    the largest remaining UNBOUNDED penalty: worst -3.004 against a -0.042 mean
    (71x).
    """
    asset: Entity = env.scene[asset_cfg.name]
    w = asset.data.root_link_ang_vel_b[:, :2]
    if max_rate is not None:
        w = torch.clamp(w, -max_rate, max_rate)
    return torch.sum(torch.square(w), dim=1)


def flat_orientation_l2(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=1)


# --------------------------------------------------------------------------- #
# Effort / smoothness                                                          #
# --------------------------------------------------------------------------- #
def joint_torques_l2(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """sum(tau^2) over the selected joints (IsaacLab applied_torque -> qfrc_actuator)."""
    asset: Entity = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.qfrc_actuator[:, asset_cfg.joint_ids]), dim=1)


def action_rate_l2(
    env: ManagerBasedRlEnv, max_delta: float | None = None
) -> torch.Tensor:
    """sum((a_t - a_{t-1})^2), optionally with the per-joint delta clamped.

    Worst per-step term on stair35 level 13: -11.988 against a -0.075 mean, 160x
    -- the largest single-step penalty in the whole set and more than double the
    joint_acc spike that previously drove Loss/value from 0.022 to 3.257.
    Clamping per joint bounds the sum at ``12 * max_delta^2``.
    """
    d = env.action_manager.action - env.action_manager.prev_action
    if max_delta is not None:
        d = torch.clamp(d, -max_delta, max_delta)
    return torch.sum(torch.square(d), dim=1)


# --------------------------------------------------------------------------- #
# Footstep timing / safety                                                     #
# --------------------------------------------------------------------------- #
def feet_air_time(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    threshold: float,
    command_threshold: float = 0.1,
) -> torch.Tensor:
    """Reward steps longer than ``threshold`` (IsaacLab velocity ``feet_air_time``).

    reward = sum_feet (last_air_time - threshold) * first_contact, gated to zero
    when the planar command norm <= command_threshold (IsaacLab hardcodes 0.1).
    """
    sensor: ContactSensor = env.scene[sensor_name]
    first_contact = sensor.compute_first_contact(env.step_dt).float()
    last_air_time = sensor.data.last_air_time
    assert last_air_time is not None
    reward = torch.sum((last_air_time - threshold) * first_contact, dim=1)
    command = env.command_manager.get_command(command_name)
    reward *= torch.norm(command[:, :2], dim=1) > command_threshold
    return reward


def undesired_contacts(
    env: ManagerBasedRlEnv, sensor_name: str, threshold: float
) -> torch.Tensor:
    """Count bodies whose peak contact-force magnitude over history exceeds threshold.

    IsaacLab: max over the force history of ||net_force|| > threshold, summed over
    the sensor's bodies. mjlab exposes ``force_history`` [B, N, H, 3].
    """
    sensor: ContactSensor = env.scene[sensor_name]
    force_history = sensor.data.force_history
    assert force_history is not None, (
        f"sensor '{sensor_name}' must set history_length>0 for undesired_contacts."
    )
    force_mag = torch.norm(force_history, dim=-1)  # [B, N, H]
    is_contact = torch.max(force_mag, dim=-1)[0] > threshold  # [B, N]
    return torch.sum(is_contact.float(), dim=1)


def undesired_load_bearing_contacts(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    threshold: float,
    horizontal_ratio: float = 1.0,
    any_direction_threshold: float | None = None,
) -> torch.Tensor:
    """:func:`undesired_contacts` restricted to LOAD-BEARING contact.

    A history frame counts only when the contact is vertical-dominant
    (``|f_z| >= horizontal_ratio * ||f_xy||`` with ``||f|| > threshold``) —
    weight supported through the limb, the hardware-risk case (a shin resting on
    a step edge). Horizontal-dominant force (brushing a riser face during a
    step-over swing) is free: that is the exact mirror of
    :func:`lift_limb_on_face_contact`'s trigger test, so the stick cannot tax the
    carrot's trigger state (measured -0.185/s shank tax while lift earned ~0).

    ``any_direction_threshold`` is a direction-blind backstop: above this
    magnitude the contact is penalized regardless of direction, so a shin WEDGED
    between open-riser treads (large horizontal jam forces) stays priced. Frame
    convention: world z is vertical — exact on stairs (horizontal tread boxes)
    and conservative on tilted plates and slopes.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    force_history = sensor.data.force_history  # [B, N, H, 3]
    assert force_history is not None, (
        f"sensor '{sensor_name}' must set history_length>0 for "
        "undesired_load_bearing_contacts."
    )
    f_vert = torch.abs(force_history[..., 2])
    f_horiz = torch.norm(force_history[..., :2], dim=-1)
    f_mag = torch.norm(force_history, dim=-1)
    bad = (f_mag > threshold) & (f_vert >= horizontal_ratio * f_horiz)
    if any_direction_threshold is not None:
        bad = bad | (f_mag > any_direction_threshold)
    is_contact = bad.any(dim=-1)  # [B, N] — any frame in history
    return torch.sum(is_contact.float(), dim=1)


# --------------------------------------------------------------------------- #
# Diagonal-pair leg symmetry (joint_mirror)                                    #
# --------------------------------------------------------------------------- #
def joint_mirror(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    mirror_joints: list[list[str]],
) -> torch.Tensor:
    """Penalise asymmetry between paired joints, gated by uprightness.

    Mean over pairs of the L2 difference of matched joint positions, scaled by
    ``clamp(-proj_grav_z, 0, 0.7)/0.7`` so it only applies when roughly upright.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cache = getattr(env, "_xt_joint_mirror_cache", None)
    if cache is None:
        cache = [
            [asset.find_joints(name)[0] for name in pair] for pair in mirror_joints
        ]
        env._xt_joint_mirror_cache = cache

    reward = torch.zeros(env.num_envs, device=env.device)
    for pair in cache:
        diff = torch.sum(
            torch.square(
                asset.data.joint_pos[:, pair[0]] - asset.data.joint_pos[:, pair[1]]
            ),
            dim=-1,
        )
        reward = reward + diff
    if len(mirror_joints) > 0:
        reward = reward / float(len(mirror_joints))
    reward = reward * (
        torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    )
    return reward


# --------------------------------------------------------------------------- #
# Termination                                                                  #
# --------------------------------------------------------------------------- #
def is_terminated(env: ManagerBasedRlEnv) -> torch.Tensor:
    """1.0 for envs terminated this step (excluding time-outs)."""
    return env.termination_manager.terminated.float()


# =========================================================================== #
# FULL reward set (foot kinematics via mjlab SITES, terrain via mjlab terrain  #
# sensors / terrain_normal_from_sensors).                                      #
# =========================================================================== #
def _cmd_norm(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    c = env.command_manager.get_command(command_name)
    return torch.norm(c[:, :2], dim=1) + torch.abs(c[:, 2])


def joint_acc_l2_clamped(
    env: ManagerBasedRlEnv,
    max_joint_acc: float = 80.0,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """``sum_j min(|acc_j|, max_joint_acc)^2`` -- BOUNDED joint-acceleration penalty.

    mjlab's ``joint_acc_l2`` is an UNBOUNDED sum of squared accelerations, and on
    this robot that tail is the problem. Measured per step at weight -5e-7:

        mean -0.031   p99 -0.404   p99.9 -1.085   WORST -2.332

    the largest tail of ANY smoothness term (2.9x action_rate at p99.9) while its
    episode MEAN looked unremarkable -- episode means average the spikes away.
    Those -2.33 spikes imply per-joint accelerations near 623 rad/s^2, ~5x the
    measured p99 of 117, and ``Loss/value`` diverged 0.022 -> 3.257 while it was
    active.

    Clamping rather than cutting the weight: a weight cut scales the useful
    median signal down along with the tail, whereas a clamp leaves ordinary
    motion untouched and bounds only the spikes. HARD BOUNDED at

        n_joints * max_joint_acc^2 = 12 * 80^2 = 76800

    so at weight -3e-7 it can never cost more than -0.023/step against a
    ~+1.5/step baseline. Measured |joint acc| is p50 25.2, p90 61.3, p99 117.2
    rad/s^2, so an 80 rad/s^2 clamp binds on only a few percent of samples.
    """
    asset: Entity = env.scene[asset_cfg.name]
    acc = asset.data.joint_acc[:, asset_cfg.joint_ids]
    bounded = torch.clamp(torch.abs(acc), max=max_joint_acc)
    return torch.sum(torch.square(bounded), dim=1)


def joint_torque_rate_l2(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
    """``sum_j ((tau_j(t) - tau_j(t-1)) / dt)^2`` -- penalise torque SLEW.

    NOT redundant with the rest of the smoothness stack. For a PD actuator
    ``tau = kp(q* - q) - kd*qdot``, so ``dtau/dt`` is a linear combination of
    action rate, joint velocity and joint acceleration -- but those three can
    CANCEL, so torque can spike while each of them looks fine. Measured:
    regressing ``dtau/dt`` on (action_rate, joint_vel, joint_acc) gives
    R^2 = 0.473, i.e. 53% genuinely new information. (Foot acceleration instead
    correlates r = +0.893 with joint_acc -- 80% redundant, which is why no
    foot-acceleration term was added.)

    On hardware this maps to CURRENT SLEW: it stresses the motor driver and
    excites structural resonance. Sizing: the raw term has mean ~175 000, so
    -5e-8 costs ~-0.009/step against a ~+1.5/step baseline.

    IDEMPOTENT WITHIN A STEP. The term is stateful (it needs the previous
    torque), so advancing its state on every call returns ZERO on the second call
    of the same step -- silently killing the term for any caller that evaluates
    rewards more than once per step (a probe, a metrics logger). Guarded on
    ``common_step_counter``, like
    ``mdp.observations.foot_terrain_height_history``'s ring buffer.
    """
    asset: Entity = env.scene[asset_cfg.name]
    tau = asset.data.actuator_force[:, asset_cfg.actuator_ids]
    step_now = int(env.common_step_counter)
    if getattr(env, "_xt_torque_rate_step", None) == step_now:
        cached = getattr(env, "_xt_torque_rate_val", None)
        if cached is not None and cached.shape[0] == tau.shape[0]:
            return cached
    prev = getattr(env, "_xt_prev_actuator_force", None)
    if prev is None or prev.shape != tau.shape:
        env._xt_prev_actuator_force = tau.clone()
        out = torch.zeros(env.num_envs, device=env.device)
    else:
        rate = (tau - prev) / env.step_dt
        env._xt_prev_actuator_force = tau.clone()
        out = torch.sum(torch.square(rate), dim=1)
        # Drop the reset step: a respawn teleport makes tau jump
        # discontinuously, which is not slew the policy caused.
        out = torch.where(env.episode_length_buf <= 1, torch.zeros_like(out), out)
    env._xt_torque_rate_step = step_now
    env._xt_torque_rate_val = out
    return out


def joint_acc_l2(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.joint_acc[:, asset_cfg.joint_ids]), dim=1)


def energy(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """sum(|joint_vel| * |torque|) (IsaacLab applied_torque -> qfrc_actuator)."""
    asset: Entity = env.scene[asset_cfg.name]
    jv = asset.data.joint_vel[:, asset_cfg.joint_ids]
    jt = asset.data.qfrc_actuator[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(jv) * torch.abs(jt), dim=-1)


def smoothness(
    env: ManagerBasedRlEnv, max_delta: float | None = None
) -> torch.Tensor:
    """sum((a_t - 2 a_{t-1} + a_{t-2})^2) (action jerk), optionally clamped.

    Worst per-step -5.852 against a -0.027 mean: 217x, the highest ratio of any
    term. Clamping per joint bounds the sum at ``12 * max_delta^2``.
    """
    am = env.action_manager
    d = am.action - 2.0 * am.prev_action + am.prev_prev_action
    if max_delta is not None:
        d = torch.clamp(d, -max_delta, max_delta)
    return torch.sum(torch.square(d), dim=1)


def pitch_orientation_l2(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    return torch.square(asset.data.projected_gravity_b[:, 0])


def air_time_variance_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str = "twist",
    command_threshold: float = 0.1,
    clip_time: float = 0.5,
) -> torch.Tensor:
    """Penalise uneven stance/swing timing within each diagonal foot pair.

    Foot order in the feet contact sensor: FL, FR, RL, RR. Diagonal A = (FL, RR)
    = (0, 3); Diagonal B = (FR, RL) = (1, 2).
    """
    sensor: ContactSensor = env.scene[sensor_name]
    last_air = torch.clamp(sensor.data.last_air_time, min=0.0, max=clip_time)
    last_contact = torch.clamp(sensor.data.last_contact_time, min=0.0, max=clip_time)
    a = [0, 3]
    b = [1, 2]
    penalty = (
        torch.var(last_air[:, a], dim=1, unbiased=False)
        + torch.var(last_air[:, b], dim=1, unbiased=False)
        + torch.var(last_contact[:, a], dim=1, unbiased=False)
        + torch.var(last_contact[:, b], dim=1, unbiased=False)
    )
    return penalty * (_cmd_norm(env, command_name) > command_threshold).float()


def raibert_foothold_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    asset_cfg: SceneEntityCfg,
    ref_body_names: list[str],
    command_name: str = "twist",
    f0: float = 1.2, k_f: float = 0.5, f_min: float = 1.2, f_max: float = 3.0,
    duty_low: float = 0.5, duty_min: float = 0.3, v_duty_start: float = 1.0, v_duty_end: float = 2.0,
    k_raibert: float = 0.0, k_centrifugal: float = 1.0, nominal_height: float = 0.30,
    std: float = 0.12, yaw_coef: float = 0.22, v_stand: float = 0.1, v_move: float = 0.3,
    tilt_dz: float = 0.12, tilt_std: float = 0.25, angvel_dz: float = 1.5, angvel_std: float = 2.0,
    track_dz: float = 0.4, track_std: float = 0.6,
) -> torch.Tensor:
    """Soft Raibert/Bledt foot-placement reward at touchdown (verbatim).

    Foot positions via SITES (``site_ids``); leg reference points (HFE/thigh)
    via ``ref_body_names`` resolved to body links.
    """
    asset: Entity = env.scene[asset_cfg.name]
    contact: ContactSensor = env.scene[sensor_name]
    v_ref, v_cmd_xy, v_meas_xy, gate = _gait_ref_gate(
        env, asset, command_name, yaw_coef, v_stand, v_move,
        tilt_dz, tilt_std, angvel_dz, angvel_std, track_dz, track_std,
    )
    _, _, t_stance, _ = _gait_freq_duty(v_ref, f0, k_f, f_min, f_max, duty_low, duty_min, v_duty_start, v_duty_end)

    cache = getattr(env, "_xt_raibert_ref_ids", None)
    if cache is None:
        cache = asset.find_bodies(ref_body_names, preserve_order=True)[0]
        env._xt_raibert_ref_ids = cache
    ref_ids = cache
    foot_ids = asset_cfg.site_ids

    root_quat = asset.data.root_link_quat_w
    root_com_pos = asset.data.root_com_pos_w.unsqueeze(1)
    root_com_vel = asset.data.root_com_lin_vel_w.unsqueeze(1)
    omega_w = asset.data.root_link_ang_vel_w.unsqueeze(1)
    ref_pos_w = asset.data.body_link_pos_w[:, ref_ids, :]
    foot_pos_w = asset.data.site_pos_w[:, foot_ids, :]

    v_ref_w = root_com_vel + torch.linalg.cross(omega_w.expand_as(ref_pos_w), ref_pos_w - root_com_pos, dim=-1)
    omega_cmd = env.command_manager.get_command(command_name)[:, 2]
    coef = 0.5 * (nominal_height / 9.81) ** 0.5
    fb = k_raibert * (v_meas_xy - v_cmd_xy)

    err = torch.zeros(env.num_envs, len(foot_ids), device=env.device)
    for i in range(len(foot_ids)):
        v_ref_b = quat_apply_inverse(root_quat, v_ref_w[:, i, :])[:, :2]
        centrifugal = coef * omega_cmd.unsqueeze(1) * torch.stack([v_ref_b[:, 1], -v_ref_b[:, 0]], dim=1)
        dp = 0.5 * t_stance.unsqueeze(1) * v_ref_b + fb + k_centrifugal * centrifugal
        foot_b = quat_apply_inverse(root_quat, foot_pos_w[:, i, :] - ref_pos_w[:, i, :])[:, :2]
        err[:, i] = torch.norm(foot_b - dp, dim=1)

    first_contact = contact.compute_first_contact(env.step_dt).float()
    reward = torch.sum(first_contact * torch.exp(-torch.square(err / std)), dim=1)
    return reward * gate


def joint_deviation_l1(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    diff = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(diff), dim=1)


def base_height(
    env: ManagerBasedRlEnv,
    target_height: float,
    sensor_name: str | None = None,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """(root_z_above_terrain - target)^2, gated by uprightness.

    Height is the per-frame terrain clearance from ``sensor_name`` (a
    ``TerrainHeightSensor``) when given, else absolute world z (flat-ground
    correct).
    """
    asset: Entity = env.scene[asset_cfg.name]
    if sensor_name is not None:
        sensor = env.scene[sensor_name]
        height = sensor.data.heights.mean(dim=1)  # clearance of the base frame
        reward = torch.square(height - target_height)
    else:
        reward = torch.square(asset.data.root_link_pos_w[:, 2] - target_height)
    reward = reward * (torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7)
    return reward


def _ground_normal(env: ManagerBasedRlEnv, sensor_names: tuple[str, ...]) -> torch.Tensor | None:
    if terrain_normal_from_sensors is None:
        return None
    try:
        return terrain_normal_from_sensors(env, sensor_names)
    except Exception:
        return None


def slope_aligned_orientation(
    env: ManagerBasedRlEnv,
    sensor_names: tuple[str, ...] = ("terrain_scan",),
    asset_cfg: SceneEntityCfg = _ROBOT,
    max_slope_deg: float = 40.0,
    std: float = 0.4,
) -> torch.Tensor:
    """Reward trunk-up aligned to the local ground-plane normal.

    Uses mjlab ``terrain_normal_from_sensors`` (the same helper mjlab's
    ``upright`` uses) instead of an explicit least-squares plane fit; equivalent
    target. Falls back to world-up if the helper is unavailable.
    """
    asset: Entity = env.scene[asset_cfg.name]
    normal = _ground_normal(env, sensor_names)
    if normal is None:
        normal = torch.tensor([0.0, 0.0, 1.0], device=env.device).expand(env.num_envs, 3)
    # Clamp slope magnitude so a riser can't demand a vertical trunk.
    tan_max = math.tan(math.radians(max_slope_deg))
    nz = normal[:, 2].clamp(min=1e-3)
    grad = normal[:, :2] / nz.unsqueeze(1)  # (-a, -b) ~ horizontal gradient
    gmag = torch.norm(grad, dim=1, keepdim=True).clamp(min=1e-6)
    grad = grad * (torch.clamp(gmag, max=tan_max) / gmag)
    clamped = torch.cat([grad, torch.ones_like(nz).unsqueeze(1)], dim=1)
    clamped = clamped / torch.norm(clamped, dim=1, keepdim=True)
    up_w = quat_apply(
        asset.data.root_link_quat_w,
        torch.tensor([0.0, 0.0, 1.0], device=env.device).expand(env.num_envs, 3),
    )
    align = torch.sum(up_w * clamped, dim=1)
    return torch.exp(-torch.square(1.0 - align) / (std * std))


def flat_orientation_slope_gated(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _ROBOT,
    sensor_names: tuple[str, ...] = ("terrain_scan",),
    full_below_deg: float = 20.0,
    zero_above_deg: float = 40.0,
) -> torch.Tensor:
    """`flat_orientation_l2` gated to 0 as the local terrain slope rises.

    Slope comes from the mjlab ground normal (``acos(normal_z)``).
    """
    asset: Entity = env.scene[asset_cfg.name]
    normal = _ground_normal(env, sensor_names)
    if normal is None:
        slope_deg = torch.zeros(env.num_envs, device=env.device)
    else:
        slope_deg = torch.rad2deg(torch.acos(normal[:, 2].clamp(-1.0, 1.0)))
    gate = torch.clamp(
        (zero_above_deg - slope_deg) / (zero_above_deg - full_below_deg), 0.0, 1.0
    )
    flat_penalty = torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=1)
    return flat_penalty * gate


def joint_pos_limits(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Penalty as joints approach their soft position limits (5% margin)."""
    asset: Entity = env.scene[asset_cfg.name]
    soft = asset.data.soft_joint_pos_limits[:, asset_cfg.joint_ids]
    soft_lower = soft[..., 0]
    soft_upper = soft[..., 1]
    pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    margin = 0.05 * (soft_upper - soft_lower)
    lower_violation = torch.clamp(soft_lower + margin - pos, min=0.0)
    upper_violation = torch.clamp(pos - soft_upper + margin, min=0.0)
    return torch.sum(lower_violation + upper_violation, dim=1)


def joint_vel_limits(
    env: ManagerBasedRlEnv,
    soft_ratio: float = 0.9,
    max_violation: float = 5.0,
    vel_limit: float = 30.0,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Quadratic penalty on joint speed above a soft limit.

    mjlab has no per-joint ``soft_joint_vel_limits``, so this takes a
    configurable ``vel_limit`` (go2 reference ~30 rad/s) x ``soft_ratio``.
    """
    asset: Entity = env.scene[asset_cfg.name]
    vel = torch.abs(asset.data.joint_vel[:, asset_cfg.joint_ids])
    violation = torch.clamp(vel - vel_limit * soft_ratio, min=0.0, max=max_violation)
    return torch.sum(torch.square(violation), dim=1)


def stand_still(
    env: ManagerBasedRlEnv,
    command_name: str,
    command_threshold: float = 0.1,
    velocity_threshold: float = 0.1,
    upright_gravity_z: float = -0.94,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Pose-error penalty when commanded-still AND measured-still AND upright."""
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    pose_error = torch.sum(
        torch.abs(
            asset.data.joint_pos[:, asset_cfg.joint_ids]
            - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
        ),
        dim=1,
    )
    cmd_norm = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
    meas_norm = torch.norm(asset.data.root_link_lin_vel_w[:, :2], dim=1) + torch.abs(
        asset.data.root_link_ang_vel_b[:, 2]
    )
    upright = asset.data.projected_gravity_b[:, 2] < upright_gravity_z
    return pose_error * (
        (cmd_norm < command_threshold) & (meas_norm < velocity_threshold) & upright
    )


def joint_pos_penalty(
    env: ManagerBasedRlEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    stand_still_scale: float,
    velocity_threshold: float,
    command_threshold: float,
) -> torch.Tensor:
    """L2 leg-pose deviation, scaled up when standing; uprightness-gated."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = torch.norm(env.command_manager.get_command(command_name), dim=1)
    body_vel = torch.norm(asset.data.root_link_lin_vel_b[:, :2], dim=1)
    running = torch.norm(
        asset.data.joint_pos[:, asset_cfg.joint_ids]
        - asset.data.default_joint_pos[:, asset_cfg.joint_ids],
        dim=1,
    )
    reward = torch.where(
        torch.logical_or(cmd > command_threshold, body_vel > velocity_threshold),
        running,
        stand_still_scale * running,
    )
    reward = reward * (torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7)
    return reward


def ipsilateral_foot_distance(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    min_distance: float,
    command_name: str,
    command_threshold: float = 0.1,
) -> torch.Tensor:
    """Penalise same-side front/rear feet getting closer than ``min_distance``.

    Uses foot SITES (order FL, FR, RL, RR via ``site_ids``).
    """
    asset: Entity = env.scene[asset_cfg.name]
    foot = asset.data.site_pos_w[:, asset_cfg.site_ids, :]
    fr_rr = torch.norm(foot[:, 1, :2] - foot[:, 3, :2], dim=-1)
    fl_rl = torch.norm(foot[:, 0, :2] - foot[:, 2, :2], dim=-1)
    penalty = torch.square(torch.clamp(min_distance - fr_rr, min=0.0))
    penalty += torch.square(torch.clamp(min_distance - fl_rl, min=0.0))
    return penalty * (_cmd_norm(env, command_name) > command_threshold).float()


def feet_slide(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Penalise foot horizontal speed while that foot is in contact.

    Foot velocity via SITES; contact via the feet contact sensor force history.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    fh = sensor.data.force_history
    assert fh is not None
    contacts = torch.max(torch.norm(fh, dim=-1), dim=-1)[0] > 1.0  # [B, N]
    asset: Entity = env.scene[asset_cfg.name]
    foot_vel = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]
    return torch.sum(foot_vel.norm(dim=-1) * contacts.float(), dim=1)


def soft_landing(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    command_threshold: float = 0.1,
    max_force: float | None = None,
) -> torch.Tensor:
    """Penalise peak impact force at first contact (gated on a moving command)."""
    sensor: ContactSensor = env.scene[sensor_name]
    first_contact = sensor.compute_first_contact(env.step_dt).float()
    fh = sensor.data.force_history
    assert fh is not None
    force_mag = torch.max(fh.norm(dim=-1), dim=-1)[0]  # [B, N] peak over history
    if max_force is not None:
        # Raw contact force is genuinely unbounded -- measured up to 2777 N on a
        # single landing, giving a -6.234 single-step term against a -0.040 mean.
        # Clamping per foot bounds it while keeping the gradient below the cap.
        force_mag = torch.clamp(force_mag, max=max_force)
    penalty = torch.sum(force_mag * first_contact, dim=1)
    return penalty * (_cmd_norm(env, command_name) > command_threshold).float()


def soft_landing_impulse_rate(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    command_threshold: float = 0.1,
    max_force_rate: float = 10000.0,
) -> torch.Tensor:
    """Penalise abrupt force rise (|F_t - F_{t-1}|/dt) at touchdown."""
    sensor: ContactSensor = env.scene[sensor_name]
    fh = sensor.data.force_history  # [B, N, H, 3], index 0 = most recent
    assert fh is not None and fh.shape[2] >= 2
    mag = fh.norm(dim=-1)  # [B, N, H]
    delta = torch.abs(mag[:, :, 0] - mag[:, :, 1]) / env.step_dt
    delta = torch.clamp(delta, max=max_force_rate)
    first_contact = sensor.compute_first_contact(env.step_dt).float()
    penalty = torch.sum(delta * first_contact, dim=1)
    return penalty * (_cmd_norm(env, command_name) > command_threshold).float()


def foot_descent_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    contact_sensor_name: str = "feet_ground_contact",
    command_name: str | None = None,
    d_max: float = 1.5,
    command_threshold: float = 0.1,
) -> torch.Tensor:
    """Penalise the foot's DOWNWARD speed at the instant it lands.

    ``soft_landing`` and ``soft_landing_impulse_rate`` both act on FORCE, i.e.
    after contact -- a consequence rather than a cause, and poor credit
    assignment because the fix lies several steps earlier in the swing. Arrival
    velocity is directly controllable by the swing; contact force is not.

    MEASURED (93 k airborne samples): there is no deceleration phase. Descent
    speed is FLAT in height -- p90 stays 0.25-0.47 and p99 stays 1.4-2.1 whether
    the foot is 20 cm up or 1 cm up. Over 8.9 k touchdowns mean peak force rises
    57 -> 112 N and p90 rises 88 -> 254 N as descent goes 0.05 -> 1.0 m/s, and
    15% of landings descend faster than 0.30 m/s.

    EVALUATED ONCE PER TOUCHDOWN, not per step. A per-step ``d^2`` weighted by
    nearness to the ground INVERTS above the clamp: a per-step penalty integrated
    over a fixed DISTANCE totals ``f(d)/d``, and clamping makes ``f`` constant,
    so the total falls as ``1/d`` --

        descent 1.2 -> 1.067    1.5 (=cap) -> 1.333 (peak)
        descent 2.0 -> 1.000    4.0        -> 0.500

    i.e. slamming faster became cheaper (over ~900 iterations v_z p01 went
    -1.611 -> -2.129 and max landing force 415 -> 2777 N). Sampling once at
    touchdown removes the integration, so the penalty is monotone in arrival
    speed by construction and bounded in [0, 1] per foot. The proximity weight is
    gone with it -- at touchdown it was ~1 anyway.

    Uses the velocity from the PREVIOUS step: by the time first contact is
    flagged the impact has already changed the foot's velocity.

    DOWNWARD only, so it never fights the foot lift stair climbing needs. NOT
    tangential: |v_xy| at touchdown correlates -0.001 with peak force and the
    worst 1% of landings show 0.561 m/s against a 0.494 median.

    ``compute_first_contact`` is a pure read, so sharing it with ``soft_landing``
    in the same step is safe.
    """
    asset: Entity = env.scene[asset_cfg.name]
    sensor: ContactSensor = env.scene[contact_sensor_name]
    vz = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, 2]

    prev = getattr(env, "_xt_fd_prev_vz", None)
    if prev is None or prev.shape != vz.shape:
        env._xt_fd_prev_vz = vz.clone()
        return torch.zeros(env.num_envs, device=env.device)
    pre_impact = env._xt_fd_prev_vz
    env._xt_fd_prev_vz = vz.clone()

    first = sensor.compute_first_contact(env.step_dt).float()
    # A reset teleports the robot; the cached velocity is from the old episode.
    first = torch.where(
        (env.episode_length_buf <= 1).unsqueeze(1), torch.zeros_like(first), first
    )
    d = torch.clamp(-pre_impact, min=0.0, max=d_max) / max(d_max, 1e-6)
    pen = torch.sum(first * d * d, dim=1)
    if command_name is not None:
        pen = pen * (_cmd_norm(env, command_name) > command_threshold).float()
    return pen


def foot_clearance_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    height_sensor_name: str,
    asset_cfg: SceneEntityCfg,
    target_height: float,
    command_name: str | None = None,
    command_threshold: float = 0.1,
    over_clearance_weight: float = 0.0,
    max_clearance_error: float = 0.25,
    huber_knee: float | None = None,
) -> torch.Tensor:
    """Penalise swing feet below a target clearance above local terrain.

    Per-foot clearance is read from a per-foot ``TerrainHeightSensor``
    (``height_sensor_name`` -> ``.data.heights`` [B, F]); swing is detected from
    the feet contact sensor.

    ``huber_knee`` switches the error shape from a pure quadratic to a HUBER:
    quadratic below the knee, LINEAR above it. ``None`` keeps the exact
    quadratic, so parity configs sharing this function are bit-for-bit unchanged.

    The pure quadratic forces a choice between two failures. A tight
    ``max_clearance_error`` (0.25) saturates -- every riser rising more than
    0.15 m above the foot scores identically, with ZERO gradient, exactly where
    lifting matters. Removing the cap instead lets the quadratic explode: -3.04
    per swing foot at a 0.35 m riser and -5.40 at 0.50 m, against a ~+1.5/step
    stair baseline, which measurably taught riser AVOIDANCE
    (``pyramid_stairs_inv`` ran 4.41 vs 7.68 for the clamped run at matched
    iteration 1417). Huber keeps a non-zero gradient everywhere -- constant
    ``2*knee`` past the knee -- while growing only linearly.

    Sizing: measured deficits are p50 0.079, p90 0.129, so ``huber_knee=0.15``
    leaves ALL normal operation in the quadratic region and linearises only the
    riser regime:
        deficit  0.079 -> -0.094   (p50, unchanged)
        deficit  0.129 -> -0.250   (p90, unchanged)
        deficit  0.25  -> -0.79    (was -0.94 clamped / -0.94 quadratic)
        deficit  0.45  -> -1.69    (was -0.94 clamped / -3.04 unbounded)
        deficit  0.60  -> -2.36    (was -0.94 clamped / -5.40 unbounded)
    ``max_clearance_error`` stays as an OUTER backstop only.
    """
    contact: ContactSensor = env.scene[sensor_name]
    height_sensor = env.scene[height_sensor_name]
    clearance = height_sensor.data.heights  # [B, F] foot height above terrain
    deficit = torch.clamp(target_height - clearance, min=0.0, max=max_clearance_error)
    excess = torch.clamp(clearance - target_height, min=0.0, max=max_clearance_error)

    def _shape(e: torch.Tensor) -> torch.Tensor:
        if huber_knee is None:
            return torch.square(e)
        k = float(huber_knee)
        # continuous in value AND slope at e == k: k^2 and 2k on both sides.
        return torch.where(e <= k, torch.square(e), k * (2.0 * e - k))

    swing = (contact.data.current_contact_time <= 0.0).float()
    penalty = torch.sum(
        (_shape(deficit) + over_clearance_weight * _shape(excess)) * swing, dim=1
    )
    if command_name is not None:
        penalty = penalty * (
            torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1)
            > command_threshold
        )
    return penalty


def _dirw_from(psi: torch.Tensor, cmd_xy: torch.Tensor) -> torch.Tensor:
    """World-frame unit vector of ``cmd_xy`` expressed at heading ``psi``."""
    c, s = torch.cos(psi), torch.sin(psi)
    d = torch.stack(
        [c * cmd_xy[:, 0] - s * cmd_xy[:, 1],
         s * cmd_xy[:, 0] + c * cmd_xy[:, 1]],
        dim=1,
    )
    return d / torch.norm(d, dim=1, keepdim=True).clamp(min=1e-6)


def directional_progress(
    env: ManagerBasedRlEnv,
    command_name: str,
    command_threshold: float = 0.1,
    max_progress_rate: float = 1.5,
    asset_cfg: SceneEntityCfg = _ROBOT,
    cap_to_command: bool = False,
    cap_margin: float = 0.0,
) -> torch.Tensor:
    """Dense reward for NEW base displacement along the commanded direction.

    ``cap_to_command`` stops paying above the commanded speed. The return is the raw rate
    in m/s, so with weight 1 it pays a slope of 1 per m/s, more than any tracking kernel
    can take back once its tail is flat: on rotary r2 the reward at cmd 1 was 5.06 running
    5 m/s and 2.80 running 1 m/s, so overspeed was the optimum at every command and the
    policy ran 3.8 m/s at cmd 1. Capped, the optimum is v = cmd.

    HIGH-WATER-MARK form: a ``clamp(rate, min=0)`` pays full rate on every
    approach while retreat is free, so oscillating against an obstacle re-earns
    the same metre of ground indefinitely (measured: progress farmed at 0.30/s
    while the stall carrots idled, and the robot pushed back and retried instead
    of stepping over). A per-leg cumulative projection is tracked with its
    maximum, and only increments BEYOND that maximum pay. True climbers earn
    identical totals; an oscillator earns nothing until it passes its old
    frontier; backing off to re-angle stays free rather than penalized.

    ANCHORED TO THE COMMANDED HEADING, not to a frozen one. Freezing
    ``R(heading_at_leg_start)`` for a whole leg diverges from
    ``TLocoVelocityCommand``, which integrates the INSTANTANEOUS yaw
    (``expected_net_dx += (cos(yaw_t)*vx - sin(yaw_t)*vy)*dt``): legs last 10 s
    and a commanded yaw of up to 1.0 rad/s rotates the robot several radians
    within one. Measured mismatch between the frozen anchor and where the command
    actually pointed: p50 60.9 deg, p90 142.8, with 32.0% of moving samples beyond
    90 deg -- the anchor pointed BEHIND the command a third of the time. Harmless
    while progress merely clamped at zero, but ``off_direction_penalty`` is
    signed, so it charged the robot for obeying its own yaw command.

    The anchor instead evolves by the COMMANDED yaw rate from the leg's starting
    heading. Actual yaw is never read after the leg anchor, so an UNCOMMANDED
    turn-around cannot re-aim the reward.

    WORLD-ANCHORED per command leg: projecting onto the commanded direction in
    the CURRENT body frame lets yaw re-orientation re-aim the reward, and the
    policy learned to TURN AROUND at stair faces and harvest full progress income
    walking away across flat ground (a one-off ~1 reward turn cost bought a
    permanent ~+0.8/s flat subsidy). The commanded direction is frozen in the
    WORLD frame when the leg starts (``dir_w = R(heading_at_sample) @ cmd_xy``,
    the ``expected_net`` construction of :class:`TLocoVelocityCommand`) and the
    cum/high-water ledger resets per leg, so motion away from where the command
    pointed is negative cumulative progress. A resample (detected by a cmd_xy
    value change; resets resample too) starts a fresh leg, so reversed legs still
    accumulate fresh ground in their own direction. The leg-boundary step's delta
    (respawn teleport / mixed-command motion) is dropped rather than attributed.
    """
    asset: Entity = env.scene[asset_cfg.name]
    root_xy = asset.data.root_link_pos_w[:, :2]
    cmd_xy = env.command_manager.get_command(command_name)[:, :2]
    cmd_norm = torch.norm(cmd_xy, dim=1)
    prev = getattr(env, "_xt_dirprog_prev", None)
    if prev is None or prev.shape[0] != root_xy.shape[0]:
        env._xt_dirprog_prev = root_xy.clone()
        env._xt_dirprog_cum = torch.zeros(env.num_envs, device=env.device)
        env._xt_dirprog_hwm = torch.zeros(env.num_envs, device=env.device)
        env._xt_dirprog_cmd = cmd_xy.clone()
        # Anchor NOW: the stored cmd matches next step's, so the leg-change
        # branch won't fire — a zero anchor here would never be replaced
        # and the term would silently pay 0 forever.
        env._xt_dirprog_psides = asset.data.heading_w.clone()
        env._xt_dirprog_dirw = _dirw_from(env._xt_dirprog_psides, cmd_xy)
        return torch.zeros(env.num_envs, device=env.device)
    delta_w = root_xy - prev
    env._xt_dirprog_prev = root_xy.clone()

    new_leg = (
        torch.any(cmd_xy != env._xt_dirprog_cmd, dim=1)
        | (env.episode_length_buf <= 1)
    )
    if torch.any(new_leg):
        keep = ~new_leg
        # A new leg re-anchors the COMMANDED heading to the actual one; from
        # there it evolves by the commanded yaw rate alone.
        env._xt_dirprog_psides = torch.where(
            keep, env._xt_dirprog_psides, asset.data.heading_w
        )
        env._xt_dirprog_cmd = torch.where(
            keep.unsqueeze(1), env._xt_dirprog_cmd, cmd_xy
        )
        env._xt_dirprog_cum = env._xt_dirprog_cum * keep.float()
        env._xt_dirprog_hwm = env._xt_dirprog_hwm * keep.float()

    # Direction is rebuilt EVERY step from the commanded heading, not held
    # frozen for the whole 10 s leg (see the note above the function).
    env._xt_dirprog_dirw = _dirw_from(env._xt_dirprog_psides, cmd_xy)
    proj = torch.sum(delta_w * env._xt_dirprog_dirw, dim=1)
    proj = torch.where(new_leg, torch.zeros_like(proj), proj)
    env._xt_dirprog_cum = env._xt_dirprog_cum + proj
    new_ground = torch.clamp(env._xt_dirprog_cum - env._xt_dirprog_hwm, min=0.0)
    # Published for terrain_height_gain, which gates on genuinely NEW ground so
    # that bobbing at a step edge cannot re-earn the same metre of climb. Sharing
    # this ledger means there is one anti-farming mechanism, not two.
    env._xt_dirprog_new_ground = new_ground
    env._xt_dirprog_hwm = torch.maximum(env._xt_dirprog_hwm, env._xt_dirprog_cum)

    # Integrate the COMMANDED yaw rate for the next step. Actual yaw is never
    # used after the leg anchor, which is what keeps the turn-around exploit shut.
    wz_cmd = env.command_manager.get_command(command_name)[:, 2]
    env._xt_dirprog_psides = env._xt_dirprog_psides + wz_cmd * env.step_dt

    rate = torch.clamp(new_ground / env.step_dt, min=0.0, max=max_progress_rate)
    if cap_to_command:
        cap = cmd_norm + cap_margin if cap_margin != 0.0 else cmd_norm
        rate = torch.minimum(rate, cap)
    moving = (cmd_norm > command_threshold).float()
    return rate * moving


def _terrain_h_ahead(env, sensor_name: str, cmd_xy: torch.Tensor, asset) -> torch.Tensor:
    """World height of the terrain one ring-radius out, toward the COMMAND.

    ``heights`` is ``frame_z - hit_z`` from a base-framed sensor, so
    ``root_z - heights`` is the ground's own world height -- a hop moves both by
    the same amount and cancels exactly.

    ``reduction="none"`` gives [B, F, N] with a single frame (base). Ray i lies at
    azimuth ``2*pi*i/N``, which the cosine lobe below indexes on, so the sensor
    MUST NOT use a reducing mode (that collapses the ring to one number and
    silently destroys the direction weighting).
    """
    heights = env.scene[sensor_name].data.heights
    if heights.dim() == 3:
        heights = heights[:, 0, :]
    num_rays = heights.shape[1]
    ray_ang = torch.linspace(
        0.0, 2.0 * math.pi, num_rays + 1, device=heights.device
    )[:num_rays]
    cmd_ang = torch.atan2(cmd_xy[:, 1], cmd_xy[:, 0]).unsqueeze(1)
    w = torch.clamp(torch.cos(ray_ang.unsqueeze(0) - cmd_ang), min=0.0) ** 2
    w = w / w.sum(dim=1, keepdim=True).clamp(min=1e-6)
    return asset.data.root_link_pos_w[:, 2] - torch.sum(w * heights, dim=1)


def directional_pull(
    env: ManagerBasedRlEnv,
    command_name: str,
    sensor_name: str = "climb_scan",
    under_sensor_name: str = "base_height_scan",
    alpha: float = 1.0,
    h_ref: float = 0.05,
    command_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Always-on signed pull along the commanded direction, vertical included.

    The reward landscape has flat regions where forward motion and standing still
    score identically, so nothing pulls the robot along:

      * ``directional_progress`` uses a high-water-mark ledger, so after
        retreating d metres the ENTIRE d-metre return pays zero. Measured
        retreats run 2.0-2.6 m, so the hole is metres wide.
      * ``terrain_height_gain`` gates on the same ledger, so climbing inside that
        drawdown earns nothing either, and its 0.02 m/s dead zone silences slow
        ascent.

    SIGNED, so an oscillation nets zero over a cycle and no ledger is needed --
    that is what lets it be always-on without reopening the farming the
    high-water mark blocks. Retreat is charged, not merely unrewarded.

    Normalised by ``|cmd_xy|``: ``pull = 1`` means "moving at exactly the
    commanded speed in the commanded direction", at any command magnitude.

    ``alpha * v_z`` RESTORES PARITY, it is not a bonus: climbing a 40 deg
    staircase at 0.3 m/s path speed puts only 0.230 m/s into the horizontal, so
    without the vertical term climbing would score 0.77 against flat walking's
    1.00. With it, both saturate at 1.00.

    ``slope_up`` gates the vertical on the terrain actually rising, so leaping on
    flat earns nothing; the ``h_ref`` ramp keeps that gate smooth. Saturation at
    +/-1 is intentional: the useful gradient is between standing (0) and
    commanded speed (1). Discriminating climb from flat is
    ``terrain_height_gain``'s job.

    Shares ``directional_progress``'s commanded-heading anchor, so both terms
    agree on which way forward is; returns 0 before that anchor exists.
    """
    asset: Entity = env.scene[asset_cfg.name]
    dirw = getattr(env, "_xt_dirprog_dirw", None)
    if dirw is None:
        return torch.zeros(env.num_envs, device=env.device)

    cmd_xy = env.command_manager.get_command(command_name)[:, :2]
    cmd_norm = torch.norm(cmd_xy, dim=1)

    h_ahead = _terrain_h_ahead(env, sensor_name, cmd_xy, asset)
    under = env.scene[under_sensor_name].data.heights
    if under.dim() == 3:
        under = under[:, 0, :]
    h_under = asset.data.root_link_pos_w[:, 2] - under.mean(dim=1)
    slope_up = torch.clamp((h_ahead - h_under) / max(h_ref, 1e-6), 0.0, 1.0)

    v = asset.data.root_link_lin_vel_w
    along = torch.sum(v[:, :2] * dirw, dim=1)
    pull = (along + alpha * v[:, 2] * slope_up) / cmd_norm.clamp(min=1e-6)
    return torch.clamp(pull, -1.0, 1.0) * (cmd_norm > command_threshold).float()


def terrain_height_gain(
    env: ManagerBasedRlEnv,
    command_name: str,
    sensor_name: str = "climb_scan",
    v_ref: float = 0.15,
    v_dead: float = 0.02,
    progress_ref: float = 0.15,
    command_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Reward for gaining TERRAIN height ahead, while making new ground.

    Nothing else in the reward set pays for going UP. Measured: at a 0.3 m/s
    command the robot tracks velocity almost perfectly (v_x 0.28-0.31) while the
    climb rate is ~0 at EVERY riser height -- 0.0062 m/s at an 0.082 m riser,
    0.0032 at 0.239 m. Body-frame velocity tracking is satisfiable by turning and
    traversing a terrace, so "0.3 m/s" was earned without ascending.

    TERRAIN height, not base height. ``heights`` is ``frame_z - hit_z`` from a
    base-framed sensor, so ``root_z - heights`` is the world height of the ground
    itself: a hop raises both by the same amount and cancels, making the term
    hop-proof by construction where a base-height formulation is not.

    Sampled at a RING one hip-length out (0.30 m), weighted toward the COMMANDED
    direction rather than the heading -- commanded backwards, the terrain in front
    is the wrong information. The cosine lobe is smooth in the command, so a
    resample cannot step-discontinuity the reward. That distance is also roughly
    what the HIM estimator can represent from proprioception.

    GATED ON NEW GROUND from ``directional_progress``'s ledger, not on a height
    high-water mark: a height HWM pins at the maximum, so after a descent any
    later ascent in the same leg earns nothing until it exceeds the old peak (on a
    pyramid the second ascent is silent). Gating on new horizontal ground makes
    descending free, re-ascending while advancing paid, and bobbing in place
    unable to farm.

    Returns 0 if the ledger has not been published yet (i.e. this term ran before
    ``directional_progress`` in the reward order) -- fail closed, never pay
    ungated.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd_xy = env.command_manager.get_command(command_name)[:, :2]
    cmd_norm = torch.norm(cmd_xy, dim=1)
    moving = cmd_norm > command_threshold
    h = _terrain_h_ahead(env, sensor_name, cmd_xy, asset)

    prev = getattr(env, "_xt_climb_prev_h", None)
    if prev is None or prev.shape[0] != h.shape[0]:
        env._xt_climb_prev_h = h.clone()
        return torch.zeros_like(h)
    dh = h - env._xt_climb_prev_h
    env._xt_climb_prev_h = h.clone()
    # A resample re-anchors the ring's weighting, and a reset teleports the
    # robot; neither delta is real climb.
    fresh = env.episode_length_buf <= 1
    dh = torch.where(fresh, torch.zeros_like(dh), dh)

    new_ground = getattr(env, "_xt_dirprog_new_ground", None)
    if new_ground is None:
        return torch.zeros_like(h)

    # DEAD ZONE, not a bare max(dh, 0): rectifying the positive half of zero-mean
    # measurement jitter turns noise into income. Without it the term paid 0.032
    # on FLAT ground (42% of steps); ~1e-4 m/step of ring jitter is 0.005 m/s,
    # 3% of v_ref. 0.02 m/s sits well above that jitter and well below a real
    # 0.15 m/s climb.
    rate = torch.clamp(dh, min=0.0) / env.step_dt
    climb = torch.clamp(
        (rate - v_dead) / max(v_ref - v_dead, 1e-6), 0.0, 1.0
    )
    prog = torch.clamp(new_ground / env.step_dt / progress_ref, 0.0, 1.0)
    return climb * prog * moving.float()


def off_direction_penalty(
    env: ManagerBasedRlEnv,
    command_name: str,
    lateral_scale: float = 0.5,
    dead_zone: float = 0.1,
    max_rate: float = 1.5,
    command_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Penalise world-frame motion that is NOT along the commanded direction.

    ``directional_progress`` clamps at zero, so retreating is merely unrewarded,
    never punished -- deliberate, to leave backing-off-to-re-angle free. Measured
    consequence: runs sit at 0.91-0.97 body-frame tracking while travelling -2.0
    to -2.6 m in WORLD frame, i.e. turning around and walking away is free.

    HORIZONTAL only: ``d_hat`` comes from ``cmd_xy``, so vertical velocity never
    enters and descending a staircase is never mistaken for going the wrong way.

    The dead zone preserves the re-angling allowance. Reuses
    ``directional_progress``'s world anchor, so both terms agree on which way
    "forward" is; returns 0 before that anchor exists.
    """
    asset: Entity = env.scene[asset_cfg.name]
    dirw = getattr(env, "_xt_dirprog_dirw", None)
    if dirw is None:
        return torch.zeros(env.num_envs, device=env.device)

    v_xy = asset.data.root_link_lin_vel_w[:, :2]
    along = torch.sum(v_xy * dirw, dim=1)
    perp = torch.norm(v_xy - along.unsqueeze(1) * dirw, dim=1)

    back = torch.clamp(-along - dead_zone, min=0.0)
    side = torch.clamp(perp - dead_zone, min=0.0)
    cmd_norm = torch.norm(
        env.command_manager.get_command(command_name)[:, :2], dim=1
    )
    pen = torch.clamp(back + lateral_scale * side, max=max_rate)
    return pen * (cmd_norm > command_threshold).float()


def body_lift_when_stalled(
    env: ManagerBasedRlEnv,
    command_name: str,
    command_threshold: float = 0.1,
    body_velocity_threshold: float = 0.30,
    max_assist_rate: float = 0.50,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Reward upward base velocity while forward progress is stalled.

    Drops the privileged forward-raycast ``require_step_ahead`` gate (no mjlab
    terrain raycast); the stall gate is projected forward velocity instead.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    cmd_xy = cmd[:, :2]
    cmd_norm = torch.norm(cmd_xy, dim=1)
    cmd_dir = cmd_xy / cmd_norm.clamp(min=1e-3).unsqueeze(1)
    projected = torch.sum(asset.data.root_link_lin_vel_b[:, :2] * cmd_dir, dim=1)
    in_climb = (cmd_norm > command_threshold) & (projected < body_velocity_threshold)
    lift = torch.clamp(asset.data.root_link_lin_vel_w[:, 2], min=0.0, max=max_assist_rate)
    return in_climb.float() * lift


def stall_gate(
    env: ManagerBasedRlEnv,
    asset: Entity,
    command_name: str,
    command_threshold: float,
    projected_velocity_threshold: float,
    projected_velocity_frac: float | None = None,
    projected_velocity_min: float = 0.10,
    projected_velocity_max: float = 0.50,
) -> torch.Tensor:
    """"Commanded to move but not making that progress" -- shared stall test.

    With ``projected_velocity_frac`` set the bar is RELATIVE:
    ``clip(frac * ||cmd_xy||, min, max)``. An absolute bar cannot mean the same
    thing across a curriculum spanning 0.3 to 7 m/s: 0.10 m/s is "basically
    stopped" at a 0.3 m/s command but "essentially motionless" at 4 m/s, so the
    stall carrots silently stop covering the mid-speed range where a robot can be
    thoroughly stuck against a step while still drifting at 0.3 m/s. Measured on
    the 5 cm stair at a 0.3 m/s command: the absolute 0.10 bar fired 41% of the
    run, ``0.5*||cmd||`` fires 51% and keeps meaning the same thing at 4 m/s.

    ``projected_velocity_frac=None`` keeps the plain absolute threshold.
    """
    cmd_xy = env.command_manager.get_command(command_name)[:, :2]
    cmd_norm = torch.norm(cmd_xy, dim=1)
    cmd_dir = cmd_xy / cmd_norm.clamp(min=1e-3).unsqueeze(1)
    projected = torch.sum(asset.data.root_link_lin_vel_b[:, :2] * cmd_dir, dim=1)
    if projected_velocity_frac is None:
        bar = torch.full_like(cmd_norm, float(projected_velocity_threshold))
    else:
        bar = torch.clamp(
            float(projected_velocity_frac) * cmd_norm,
            float(projected_velocity_min),
            float(projected_velocity_max),
        )
    return (cmd_norm > command_threshold) & (projected < bar)


def feet_clearance_when_stalled(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    height_sensor_name: str,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    command_threshold: float = 0.1,
    projected_velocity_threshold: float = 0.10,
    projected_velocity_frac: float | None = None,
    projected_velocity_min: float = 0.10,
    projected_velocity_max: float = 0.50,
    baseline_clearance: float = 0.08,
    max_clearance: float = 0.30,
) -> torch.Tensor:
    """Reward feet clearing the local terrain while stalled.

    Clearance comes from a per-foot ``TerrainHeightSensor``; the
    command-direction lookahead raycast is dropped (clearance is measured above
    the foot's own terrain sample).
    """
    asset: Entity = env.scene[asset_cfg.name]
    height_sensor = env.scene[height_sensor_name]
    clearance = height_sensor.data.heights  # [B, F]
    excess = torch.clamp(clearance - baseline_clearance, min=0.0, max=max_clearance - baseline_clearance)
    in_climb = stall_gate(
        env, asset, command_name, command_threshold, projected_velocity_threshold,
        projected_velocity_frac, projected_velocity_min, projected_velocity_max,
    )
    return in_climb.float() * torch.sum(excess, dim=1)


def lift_limb_on_face_contact(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    command_threshold: float = 0.1,
    projected_velocity_threshold: float = 0.15,
    projected_velocity_frac: float | None = None,
    projected_velocity_min: float = 0.10,
    projected_velocity_max: float = 0.50,
    horizontal_force_threshold: float = 10.0,
    horizontal_ratio: float = 1.0,
    max_lift_rate: float = 0.5,
) -> torch.Tensor:
    """Reward lifting a limb whose contact force is horizontal-dominant (face).

    Limb lift uses the foot SITES' vertical velocity relative to the base.
    """
    asset: Entity = env.scene[asset_cfg.name]
    contact: ContactSensor = env.scene[sensor_name]
    f = contact.data.force  # [B, N, 3] world
    assert f is not None
    f_horiz = torch.norm(f[..., :2], dim=-1)
    f_vert = torch.abs(f[..., 2])
    face = (f_horiz > horizontal_force_threshold) & (f_horiz > horizontal_ratio * f_vert)
    limb_vel_z = (
        asset.data.site_lin_vel_w[:, asset_cfg.site_ids, 2]
        - asset.data.root_link_lin_vel_w[:, 2:3]
    )
    lift = torch.clamp(limb_vel_z, min=0.0, max=max_lift_rate)
    stalled = stall_gate(
        env, asset, command_name, command_threshold, projected_velocity_threshold,
        projected_velocity_frac, projected_velocity_min, projected_velocity_max,
    ).unsqueeze(1)
    return torch.sum((face & stalled).float() * lift, dim=1)


def flipped_over_penalty(
    env: ManagerBasedRlEnv, threshold: float = -0.3, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
    """relu(projected_gravity_z - threshold): rises monotonically toward inverted."""
    asset: Entity = env.scene[asset_cfg.name]
    return torch.clamp(asset.data.projected_gravity_b[:, 2] - threshold, min=0.0)


# ---- model-based gait stylizer (trot cadence + Raibert foothold) ---------- #
def _gait_freq_duty(v_ref, f0, k_f, f_min, f_max, duty_low, duty_min, v_duty_start, v_duty_end):
    f = torch.clamp(f0 + k_f * v_ref, min=f_min, max=f_max)
    k_d = (duty_low - duty_min) / max(v_duty_end - v_duty_start, 1e-6)
    duty = torch.clamp(duty_low - k_d * (v_ref - v_duty_start), min=duty_min, max=duty_low)
    return f, duty, duty / f, (1.0 - duty) / f


def _gait_ref_gate(env, asset, command_name, yaw_coef, v_stand, v_move,
                   tilt_dz, tilt_std, angvel_dz, angvel_std, track_dz, track_std):
    command = env.command_manager.get_command(command_name)
    v_cmd_xy = command[:, :2]
    v_meas_xy = asset.data.root_link_lin_vel_b[:, :2]
    v_ref = torch.norm(v_cmd_xy, dim=1) + yaw_coef * torch.abs(command[:, 2])
    motion = torch.clamp((v_ref - v_stand) / max(v_move - v_stand, 1e-6), 0.0, 1.0)
    tilt = torch.norm(asset.data.projected_gravity_b[:, :2], dim=1)
    ang = torch.norm(asset.data.root_link_ang_vel_b[:, :2], dim=1)
    track_err = torch.norm(v_cmd_xy - v_meas_xy, dim=1)

    def _dz(x, dz, std):
        return torch.exp(-torch.square(torch.clamp(x - dz, min=0.0) / std))

    gate = motion * _dz(tilt, tilt_dz, tilt_std) * _dz(ang, angvel_dz, angvel_std) * _dz(track_err, track_dz, track_std)
    return v_ref, v_cmd_xy, v_meas_xy, gate


def gait_cadence_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    asset_cfg: SceneEntityCfg = _ROBOT,
    f0: float = 1.2, k_f: float = 0.5, f_min: float = 1.2, f_max: float = 3.0,
    duty_low: float = 0.5, duty_min: float = 0.3, v_duty_start: float = 1.0, v_duty_end: float = 2.0,
    std_rel: float = 0.30, std_floor: float = 0.05, std_ceil: float = 0.15, clip_time: float = 1.0,
    yaw_coef: float = 0.22, v_stand: float = 0.1, v_move: float = 0.3,
    tilt_dz: float = 0.12, tilt_std: float = 0.25, angvel_dz: float = 1.5, angvel_std: float = 2.0,
    track_dz: float = 0.4, track_std: float = 0.6,
) -> torch.Tensor:
    """Phase-invariant velocity-scaled trot cadence reward (verbatim)."""
    asset: Entity = env.scene[asset_cfg.name]
    contact: ContactSensor = env.scene[sensor_name]
    v_ref, v_cmd_xy, v_meas_xy, gate = _gait_ref_gate(
        env, asset, command_name, yaw_coef, v_stand, v_move,
        tilt_dz, tilt_std, angvel_dz, angvel_std, track_dz, track_std,
    )
    _, _, t_stance, t_swing = _gait_freq_duty(v_ref, f0, k_f, f_min, f_max, duty_low, duty_min, v_duty_start, v_duty_end)
    first_contact = contact.compute_first_contact(env.step_dt).float()
    first_air = contact.compute_first_air(env.step_dt).float()
    last_air = torch.clamp(contact.data.last_air_time, min=0.0, max=clip_time)
    last_contact = torch.clamp(contact.data.last_contact_time, min=0.0, max=clip_time)
    swing_std = torch.clamp(std_rel * t_swing, min=std_floor, max=std_ceil).unsqueeze(1)
    stance_std = torch.clamp(std_rel * t_stance, min=std_floor, max=std_ceil).unsqueeze(1)
    swing_match = torch.exp(-torch.square((last_air - t_swing.unsqueeze(1)) / swing_std))
    stance_match = torch.exp(-torch.square((last_contact - t_stance.unsqueeze(1)) / stance_std))
    reward = torch.sum(first_contact * swing_match + first_air * stance_match, dim=1)
    return reward * gate


class GaitReward:
    """Trot diagonal-sync reward (verbatim port of the IsaacLab ManagerTermBase)."""

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        self.contact: ContactSensor = env.scene[cfg.params["sensor_name"]]
        pairs = cfg.params["synced_feet_pair_names"]
        # Resolve foot indices within the contact sensor (order = primary match order).
        self._pairs = cfg.params.get("_pair_ids")
        self._env = env

    def _resolve(self, env, sensor):
        # Foot order in feet_ground_contact: FL, FR, RL, RR (geom pattern order).
        # Diagonal A = (FL, RR) -> (0, 3); Diagonal B = (FR, RL) -> (1, 2).
        return [[0, 3], [1, 2]]

    def __call__(self, env: ManagerBasedRlEnv, std: float, command_name: str, max_err: float,
                 velocity_threshold: float, command_threshold: float, sensor_name: str,
                 synced_feet_pair_names, asset_cfg: SceneEntityCfg = _ROBOT,
                 forward_command_threshold: float | None = None) -> torch.Tensor:
        contact = env.scene[sensor_name]
        asset: Entity = env.scene[asset_cfg.name]
        pairs = self._resolve(env, contact)
        air = contact.data.current_air_time
        con = contact.data.current_contact_time

        def _sync(a, b):
            sq_air = torch.clip(torch.square(air[:, a] - air[:, b]), max=max_err ** 2)
            sq_con = torch.clip(torch.square(con[:, a] - con[:, b]), max=max_err ** 2)
            return torch.exp(-(sq_air + sq_con) / std)

        def _async(a, b):
            sq_a = torch.clip(torch.square(air[:, a] - con[:, b]), max=max_err ** 2)
            sq_b = torch.clip(torch.square(con[:, a] - air[:, b]), max=max_err ** 2)
            return torch.exp(-(sq_a + sq_b) / std)

        sync = _sync(pairs[0][0], pairs[0][1]) * _sync(pairs[1][0], pairs[1][1])
        asyncr = (_async(pairs[0][0], pairs[1][0]) * _async(pairs[0][1], pairs[1][1])
                  * _async(pairs[0][0], pairs[1][1]) * _async(pairs[1][0], pairs[0][1]))
        command = env.command_manager.get_command(command_name)
        command_active = torch.norm(command, dim=1) > command_threshold
        body_vel = torch.norm(asset.data.root_com_lin_vel_b[:, :2], dim=1)
        active = torch.logical_or(command_active, body_vel > velocity_threshold)
        reward = sync * asyncr
        return torch.where(active, reward, torch.zeros_like(reward))
