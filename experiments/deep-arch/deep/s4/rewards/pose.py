"""Pose reward R8 (Pipeline page s4-st-spec, section 2; pose commands D63, D88)."""

import torch
from torch import Tensor

from deep.s4.rewards.config import RewardConfig
from deep.s4.state import S4StepState, roll_pitch_rad


def pose_tracking(state: S4StepState, config: RewardConfig) -> Tensor:
    """R8: exp(-(h - h*)^2 / sigma_h^2) + the same kernels for pitch and roll.

    The height target is the nominal 0.440 m plus the commanded offset (D88).

    Returns
    -------
    Tensor
        float32 (num_envs,), between 0 and 3.
    """
    roll_rad, pitch_rad = roll_pitch_rad(state.gravity_body_frame)
    target_height_m = config.nominal_base_height_m + state.pose_commands[:, 0]
    height_term = torch.exp(
        -((state.base_height_m - target_height_m) / config.pose_height_sigma_m).square()
    )
    pitch_term = torch.exp(
        -((pitch_rad - state.pose_commands[:, 1]) / config.pose_pitch_sigma_rad).square()
    )
    roll_term = torch.exp(
        -((roll_rad - state.pose_commands[:, 2]) / config.pose_roll_sigma_rad).square()
    )
    return height_term + pitch_term + roll_term
