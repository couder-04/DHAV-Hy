"""Sideways, turning and heading rewards R5-R7 (Pipeline page s4-st-spec, section 2).

Every function maps an `S4StepState` to float32 (num_envs,) per-tick values.
"""

import torch
from torch import Tensor

from deep.s4.rewards.config import RewardConfig
from deep.s4.state import S4StepState


def _two_scale_reward(measured: Tensor, command: Tensor, config: RewardConfig) -> Tensor:
    """Ajitesh's two-scale kernel plus progress along the commanded direction.

    0.6 exp(-e^2 / 0.25^2) + 0.4 exp(-e^2 / 0.7^2) + 1.2 progress, active if |c| >= 0.08.
    Progress is read as R2's form on the commanded axis:
    clip(v sign(c), -1, |c|) / max(|c|, 1) (our reading; the spec writes "clip(progress)").
    """
    error = measured - command
    kernel = config.narrow_kernel_weight * torch.exp(
        -(error / config.narrow_kernel_width).square()
    ) + config.wide_kernel_weight * torch.exp(-(error / config.wide_kernel_width).square())
    command_size = command.abs()
    along_command = measured * torch.sign(command)
    clipped = torch.minimum(along_command.clamp(min=config.progress_floor_m_s), command_size)
    progress = clipped / command_size.clamp(min=config.progress_normaliser_floor_m_s)
    is_active = command_size >= config.turn_active_threshold
    return torch.where(is_active, kernel + config.lateral_progress_weight * progress, 0.0)


def sideways_tracking(state: S4StepState, config: RewardConfig) -> Tensor:
    """R5: two-scale sideways tracking of v_y against c_y (m/s)."""
    return _two_scale_reward(
        state.base_linear_velocity_body_m_s[:, 1], state.velocity_commands[:, 1], config
    )


def turn_tracking(state: S4StepState, config: RewardConfig) -> Tensor:
    """R6: the same two-scale form on the true yaw rate against c_z (rad/s)."""
    return _two_scale_reward(
        state.base_angular_velocity_body_rad_s[:, 2], state.velocity_commands[:, 2], config
    )


def heading_hold(state: S4StepState, config: RewardConfig) -> Tensor:
    """R7 heading term: -(1 - exp(-dpsi^2 / sigma^2)) when no turn is asked (|c_z| < 0.08).

    The driver half of R7 (c_z = 0.5 (psi_target - psi) on half the robots) lives in the
    command sampler; this is the angle penalty, returned as a non-positive reward.
    """
    is_straight = state.velocity_commands[:, 2].abs() < config.turn_active_threshold
    penalty = 1.0 - torch.exp(-(state.heading_error_rad / config.heading_sigma_rad).square())
    return torch.where(is_straight, -penalty, 0.0)
