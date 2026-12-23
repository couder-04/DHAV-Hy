"""Posture costs C7 attitude and C8 height and hips (Pipeline page s4-st-spec, section 3).

Every function maps an `S4StepState` to float32 (num_envs,) non-negative per-tick costs.
"""

import torch
from torch import Tensor

from deep.s4.costs.config import CostConfig
from deep.s4.state import HIP_JOINT_INDICES, S4StepState, roll_pitch_rad


def attitude(state: S4StepState, config: CostConfig) -> Tensor:
    """C7: roll beyond 8 deg plus pitch beyond 5 deg (10 deg in a launch or brake ramp) (rad).

    Angles are measured from the commanded pose (D88), so a pose command is not a cost.
    """
    roll_rad, pitch_rad = roll_pitch_rad(state.gravity_body_frame)
    roll_error_rad = (roll_rad - state.pose_commands[:, 2]).abs()
    pitch_error_rad = (pitch_rad - state.pose_commands[:, 1]).abs()
    pitch_limit_rad = torch.where(
        state.is_command_ramping,
        config.ramp_pitch_limit_rad,
        config.steady_pitch_limit_rad,
    )
    roll_excess = (roll_error_rad - config.steady_roll_limit_rad).clamp(min=0.0)
    pitch_excess = (pitch_error_rad - pitch_limit_rad).clamp(min=0.0)
    return roll_excess + pitch_excess


def height_and_hips(state: S4StepState, config: CostConfig) -> Tensor:
    """C8: distance of the base height outside 0.41-0.485 m plus hip angles beyond 0.15 rad.

    The height band moves with the commanded height offset (D88). A robot counts as stepping,
    with the wider 0.30 rad hip limit, when any wheel is off the ground.
    """
    lower_m, upper_m = config.height_band_m
    height_offset_m = state.pose_commands[:, 0]
    below_m = (lower_m + height_offset_m - state.base_height_m).clamp(min=0.0)
    above_m = (state.base_height_m - upper_m - height_offset_m).clamp(min=0.0)
    if config.strafe_only_hip_relax:
        is_hip_relaxed = (
            state.velocity_commands[:, 1].abs() >= config.strafe_hip_relax_threshold_m_s
        )
    else:
        is_hip_relaxed = ~state.wheel_contacts.all(dim=1)
    hip_limit_rad = torch.where(
        is_hip_relaxed, config.stepping_hip_limit_rad, config.hip_limit_rad
    ).unsqueeze(1)
    hip_angles_rad = state.joint_positions_rad[:, list(HIP_JOINT_INDICES)].abs()
    hip_excess_rad = (hip_angles_rad - hip_limit_rad).clamp(min=0.0).sum(dim=1)
    total = below_m + above_m + hip_excess_rad
    if config.low_height_floor_m is not None and config.low_height_penalty_weight > 0.0:
        floor_deficit_m = (config.low_height_floor_m + height_offset_m - state.base_height_m).clamp(
            min=0.0
        )
        total = total + config.low_height_penalty_weight * floor_deficit_m.square()
    if config.rear_calf_limit_rad is not None and config.rear_calf_penalty_weight > 0.0:
        rear_calf_rad = state.joint_positions_rad[:, [10, 14]]
        rc_excess = (rear_calf_rad - config.rear_calf_limit_rad).clamp(min=0.0)
        total = total + config.rear_calf_penalty_weight * (
            rc_excess + 5.0 * rc_excess.square()
        ).sum(dim=1)
    if config.all_calf_stop_penalty_weight > 0.0:
        calves = state.joint_positions_rad[:, [2, 6, 10, 14]]
        stop_pen = calves.new_zeros(calves.shape[0])
        if config.all_calf_upper_limit_rad is not None:
            hi_ex = (calves - config.all_calf_upper_limit_rad).clamp(min=0.0)
            stop_pen = stop_pen + (hi_ex + 3.0 * hi_ex.square()).sum(dim=1)
        if config.all_calf_lower_limit_rad is not None:
            lo_ex = (config.all_calf_lower_limit_rad - calves).clamp(min=0.0)
            stop_pen = stop_pen + (lo_ex + 3.0 * lo_ex.square()).sum(dim=1)
        hips = state.joint_positions_rad[:, [0, 4, 8, 12]]
        hip_ex = (hips.abs() - 0.72).clamp(min=0.0)
        thighs = state.joint_positions_rad[:, [1, 5, 9, 13]]
        th_hi = (thighs - 2.40).clamp(min=0.0)
        th_lo = (-1.55 - thighs).clamp(min=0.0)
        stop_pen = stop_pen + (hip_ex + th_hi + th_lo).sum(dim=1)
        total = total + config.all_calf_stop_penalty_weight * stop_pen
    if config.calf_target_penalty_weight > 0.0:
        calf_targets = -1.33 + 0.25 * state.actions[:, [2, 6, 10, 14]]
        target_pen = calf_targets.new_zeros(calf_targets.shape[0])
        if config.calf_target_upper_limit_rad is not None:
            t_hi = (calf_targets - config.calf_target_upper_limit_rad).clamp(min=0.0)
            target_pen = target_pen + (t_hi + 2.0 * t_hi.square()).sum(dim=1)
        if config.calf_target_lower_limit_rad is not None:
            t_lo = (config.calf_target_lower_limit_rad - calf_targets).clamp(min=0.0)
            target_pen = target_pen + (t_lo + 2.0 * t_lo.square()).sum(dim=1)
        total = total + config.calf_target_penalty_weight * target_pen
    return total
