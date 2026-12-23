"""Deepak's MK9 / MK8_Stable base reward in S4 policy-tick units."""

from dataclasses import dataclass

import torch
from torch import Tensor

from deep.s4.costs.safety import available_torque_nm
from deep.s4.state import HIP_JOINT_INDICES, LEG_JOINT_INDICES, WHEEL_JOINT_INDICES, S4StepState

DEEPAK_MK9_TERM_NAME = "R_deepak_mk9"


@dataclass(frozen=True)
class DeepakMk9Pose:
    """Leg posture reference and the inner 90% of each MJCF joint range, in rad.

    Attributes
    ----------
    default_positions_rad, soft_lower_rad, soft_upper_rad : Tensor
        One value per leg joint in policy order.
    """

    default_positions_rad: Tensor
    soft_lower_rad: Tensor
    soft_upper_rad: Tensor


def is_straight_command(velocity_commands: Tensor) -> Tensor:
    """Return the MK9 straight-command mask from lateral and yaw-rate commands."""
    return (velocity_commands[:, 1:].abs() < 0.05).all(dim=1)


def _tracking(error: Tensor, variance: float, tail_width: float, tail_weight: float) -> Tensor:
    return torch.exp(-error.square() / variance) + tail_weight * (
        1.0 - error.abs() / tail_width
    ).clamp_min(0.0)


def _clearance_penalty(clearances_m: Tensor, margin_m: float) -> Tensor:
    return ((margin_m - clearances_m).clamp_min(0.0) / 0.05).square().sum(dim=1)


RELAXED_HIGH_SPEED_TERMS = (
    "pose",
    "lin_vel_z",
    "energy",
    "leg_torques",
    "torque_sat",
    "sat_run",
    "stance_slip",
    "rear_behind",
)


def deepak_mk9_terms(
    state: S4StepState,
    pose: DeepakMk9Pose,
    *,
    high_speed_relax_m_s: float | None = None,
) -> dict[str, Tensor]:
    """Return the weighted MK9 contributions whose sum is the per-tick reward.

    Deepak's 0.02 s factor is a common scale and is dropped to match the other
    per-tick S4 terms. Push recovery is fixed at one. Cross-track and stepping
    reference terms are omitted.

    Parameters
    ----------
    state : S4StepState
        This tick's state with MK9 history and geometry.
    pose : DeepakMk9Pose
        Default leg pose and soft joint limits from the S4 robot.
    high_speed_relax_m_s : float or None, optional
        Forward command speed (m/s) above which rolling-only gait-choking terms
        smoothly relax over a 2 m/s span while safety and tracking stay at 100%.

    Returns
    -------
    dict[str, Tensor]
        Named weighted sub-terms, one scalar per robot.
    """
    mk9 = state.deepak_mk9
    if mk9 is None:
        raise ValueError("R_deepak_mk9 requires simulator geometry and MK9 history")

    command_forward_m_s, command_lateral_m_s, command_yaw_rad_s = state.velocity_commands.unbind(1)
    forward_m_s, lateral_m_s, vertical_m_s = state.base_linear_velocity_body_m_s.unbind(1)
    roll_rad_s, pitch_rad_s, yaw_rad_s = state.base_angular_velocity_body_rad_s.unbind(1)
    forward_error_m_s = (forward_m_s - command_forward_m_s).clamp(-1.0, 1.0)
    is_standing = state.velocity_commands.norm(dim=1) < 0.05
    is_forward = (command_forward_m_s.abs() > 0.2) | (forward_m_s.abs() > 0.5)
    is_straight = is_straight_command(state.velocity_commands)
    speed_fraction = (command_forward_m_s.abs() / 3.0).clamp(max=1.0)
    target_height_m = 0.4405 - 0.03 * speed_fraction
    height_error = ((state.base_height_m - target_height_m).abs() - 0.02).clamp_min(0.0) / 0.04
    height_penalty = torch.where(
        height_error < 1.0, height_error.square(), 2.0 * height_error - 1.0
    )

    leg_indices = list(LEG_JOINT_INDICES)
    wheel_indices = list(WHEEL_JOINT_INDICES)
    leg_positions_rad = state.joint_positions_rad[:, leg_indices]
    pose_errors = (leg_positions_rad - pose.default_positions_rad).square().reshape(-1, 4, 3)
    hip_error, thigh_error, calf_error = pose_errors.sum(dim=1).unbind(1)
    pose_error = 6.0 * hip_error + (1.0 - 0.5 * speed_fraction) * (thigh_error + 0.5 * calf_error)
    stand_motion = forward_m_s.square() + lateral_m_s.square() + 0.1 * yaw_rad_s.square()

    action_change = state.actions - state.previous_actions
    leg_action_smooth = action_change[:, leg_indices] - (
        state.previous_actions[:, leg_indices] - state.previous_previous_actions[:, leg_indices]
    )
    torque_ratios = state.applied_torques_nm.abs() / available_torque_nm(state)
    geometry = mk9.geometry
    progress = torch.minimum(forward_m_s.clamp_min(-1.0), command_forward_m_s)
    soft_violation_rad = (pose.soft_lower_rad - leg_positions_rad).clamp_min(0.0) + (
        leg_positions_rad - pose.soft_upper_rad
    ).clamp_min(0.0)
    longitudinal_slip = torch.where(
        state.wheel_contacts, geometry.wheel_longitudinal_slip_m_s.square(), 0.0
    )
    lateral_slide = torch.where(
        state.wheel_contacts, geometry.wheel_lateral_velocity_m_s.square(), 0.0
    )
    hip_abduction_rad = state.joint_positions_rad[:, list(HIP_JOINT_INDICES)].abs()

    terms = {
        "track_vx": 3.0 * _tracking(forward_error_m_s, 0.04, 2.0, 0.5),
        "track_vy": 1.5 * _tracking(lateral_m_s - command_lateral_m_s, 0.01, 0.5, 0.5),
        "track_wz": 2.0 * _tracking(yaw_rad_s - command_yaw_rad_s, 0.0225, 1.0, 1.0),
        "progress": 3.0
        * (command_forward_m_s >= 1.0)
        * progress
        / command_forward_m_s.clamp_min(1.0),
        "heading_drift": -3.0 * (is_forward & is_straight) * mk9.heading_error_rad.sin().square(),
        "orientation": -10.0 * state.gravity_body_frame[:, :2].square().sum(dim=1),
        "base_height": -3.0 * height_penalty,
        "lin_vel_z": -2.0 * vertical_m_s.square(),
        "ang_vel_xy": -0.1 * (roll_rad_s.square() + pitch_rad_s.square()),
        "pose": -1.5 * (1.0 + 3.0 * is_standing) * pose_error,
        "stand_motion": -1.0 * is_standing * stand_motion / 0.01,
        "action_rate_legs": -0.02 * action_change[:, leg_indices].square().sum(dim=1),
        "action_rate_wheels": -0.002 * action_change[:, wheel_indices].square().sum(dim=1),
        "action_smooth": -0.01 * leg_action_smooth.square().sum(dim=1),
        "joint_acc": -1e-5 * state.joint_accelerations_rad_s2[:, leg_indices].square().sum(dim=1),
        "energy": -1e-3
        * (state.applied_torques_nm * state.joint_velocities_rad_s).abs().sum(dim=1),
        "leg_torques": -5e-5 * state.applied_torques_nm[:, leg_indices].square().sum(dim=1),
        "torque_sat": -5.0
        * (torque_ratios[:, leg_indices] - 0.60).clamp_min(0.0).square().sum(dim=1),
        "sat_run": -0.1 * (mk9.saturation_run_ticks - 3).clamp(0, 6).square().sum(dim=1),
        "knee_clearance": -10.0 * _clearance_penalty(geometry.knee_clearances_m, 0.08),
        "same_side_clearance": -10.0 * _clearance_penalty(geometry.same_side_clearances_m, 0.26),
        "left_right_clearance": -10.0 * _clearance_penalty(geometry.left_right_clearances_m, 0.24),
        "joint_limits": -10.0 * soft_violation_rad.sum(dim=1),
        "stance_slip": -0.05 * longitudinal_slip.sum(dim=1),
        "lateral_slide": -4.0 * (command_yaw_rad_s.abs() < 0.05) * lateral_slide.sum(dim=1),
        "rear_behind": -2.0 * _clearance_penalty(geometry.rear_wheel_forward_from_hip_m, -0.10),
        "hip_abd": -30.0 * (hip_abduction_rad - 0.08).clamp_min(0.0).square().sum(dim=1),
    }
    if high_speed_relax_m_s is not None:
        high_speed_gate = ((command_forward_m_s - high_speed_relax_m_s) / 2.0).clamp(0.0, 1.0)
        relax_scale = 1.0 - 0.85 * high_speed_gate
        for term_name in RELAXED_HIGH_SPEED_TERMS:
            terms[term_name] = terms[term_name] * relax_scale
        hip_deadband_rad = (0.08 + 0.17 * high_speed_gate).unsqueeze(1)
        terms["hip_abd"] = -30.0 * (hip_abduction_rad - hip_deadband_rad).clamp_min(
            0.0
        ).square().sum(dim=1)
    return terms
