"""Forward and backward speed rewards R1-R4 (Pipeline page s4-st-spec, section 2).

Every function maps an `S4StepState` to float32 (num_envs,) per-tick values.
"""

import torch
from torch import Tensor

from deep.s4.rewards.config import RewardConfig
from deep.s4.state import S4StepState


def speed_kernel(error_m_s: Tensor, config: RewardConfig) -> Tensor:
    """Exp core plus linear tail: exp(-e^2 / 0.2^2) + 0.5 max(0, 1 - |e| / 2) (Deepak MK9)."""
    core = torch.exp(-(error_m_s / config.tracking_sigma_m_s).square())
    tail = (1.0 - error_m_s.abs() / config.tracking_tail_width_m_s).clamp(min=0.0)
    return core + config.tracking_tail_weight * tail


def forward_tracking(state: S4StepState, config: RewardConfig) -> Tensor:
    """R1 forward tracking, active for c_x >= 0: kernel of e = v_x - c_x.

    The registry splits R1 into one head per D77 speed band by gating on
    `state.speed_band_index`, so slow bands keep their own value heads.
    """
    command_m_s = state.velocity_commands[:, 0]
    error_m_s = state.base_linear_velocity_body_m_s[:, 0] - command_m_s
    is_forward = (
        command_m_s > 0.0 if config.require_positive_forward_command else command_m_s >= 0.0
    )
    return torch.where(is_forward, speed_kernel(error_m_s, config), 0.0)


def progress(state: S4StepState, config: RewardConfig) -> Tensor:
    """R2 progress: 1[c_x >= 1] clip(v_x, -1, c_x) / max(c_x, 1) (Deepak lesson 3).

    A pull at every speed below the command, never paying more than the command.
    """
    command_m_s = state.velocity_commands[:, 0]
    is_active = command_m_s >= config.progress_min_command_m_s
    clipped_speed_m_s = torch.minimum(
        state.base_linear_velocity_body_m_s[:, 0].clamp(min=config.progress_floor_m_s),
        command_m_s,
    )
    normaliser_m_s = command_m_s.clamp(min=config.progress_normaliser_floor_m_s)
    return torch.where(is_active, clipped_speed_m_s / normaliser_m_s, 0.0)


def high_speed_bonus(state: S4StepState, config: RewardConfig) -> Tensor:
    """R3: max(0, min(v_x, c_x, v_max(w)) - 5.5)^2, paid only where the world allows the speed."""
    speed_m_s = torch.minimum(
        torch.minimum(state.base_linear_velocity_body_m_s[:, 0], state.velocity_commands[:, 0]),
        state.max_speed_m_s,
    )
    return (speed_m_s - config.high_speed_onset_m_s).clamp(min=0.0).square()


def backward_tracking(state: S4StepState, config: RewardConfig) -> Tensor:
    """R4: the R1 kernel for reverse commands (c_x < 0)."""
    command_m_s = state.velocity_commands[:, 0]
    error_m_s = state.base_linear_velocity_body_m_s[:, 0] - command_m_s
    return torch.where(command_m_s < 0, speed_kernel(error_m_s, config), 0.0)
