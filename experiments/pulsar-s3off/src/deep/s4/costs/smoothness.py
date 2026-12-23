"""The move-well costs C4-C6: joint acceleration, action jitter, body jerk (s4-st-spec, 3j, 3k).

Every function maps an `S4StepState` to float32 (num_envs,) non-negative per-tick costs.
"""

import torch
from torch import Tensor

from deep.s4.costs.config import CostConfig
from deep.s4.state import LEG_JOINT_INDICES, S4StepState


def joint_acceleration(state: S4StepState, config: CostConfig) -> Tensor:
    """C4: RMS of the leg joint accelerations over the 12 leg joints (rad/s^2).

    The per-band budgets (D82: 5 / 40 rolling, 50 / 180 stepping, fast bands by experiment)
    are constraint budgets, not part of the per-tick value.
    """
    del config  # C4 has no shape parameter
    leg_accelerations = state.joint_accelerations_rad_s2[:, list(LEG_JOINT_INDICES)]
    return leg_accelerations.square().mean(dim=1).sqrt()


def _leg_action_jitter(state: S4StepState) -> Tensor:
    """Return sum (a_t - a_t-1)^2 + sum (a_t - 2 a_t-1 + a_t-2)^2 over the 12 leg actions."""
    leg_indices = list(LEG_JOINT_INDICES)
    current = state.actions[:, leg_indices]
    previous = state.previous_actions[:, leg_indices]
    before_previous = state.previous_previous_actions[:, leg_indices]
    first_difference = (current - previous).square().sum(dim=1)
    second_difference = (current - 2.0 * previous + before_previous).square().sum(dim=1)
    return first_difference + second_difference


def action_jitter(state: S4StepState, config: CostConfig) -> Tensor:
    """C5a (D80, D81): unscaled leg action rate plus 2nd difference, the same in every band."""
    del config  # C5a has no shape parameter
    return _leg_action_jitter(state)


def speed_scaled_action_jitter(state: S4StepState, config: CostConfig) -> Tensor:
    """C5b (D81, own head): C5a times (2 / max(2, |c|))^2, |c| the planar command speed."""
    command_speed_m_s = state.velocity_commands[:, :2].norm(dim=1)
    reference_m_s = config.speed_scale_reference_m_s
    scale = (reference_m_s / command_speed_m_s.clamp(min=reference_m_s)).square()
    return _leg_action_jitter(state) * scale


def body_jerk_and_impacts(state: S4StepState, config: CostConfig) -> Tensor:
    """C6: max(0, |a_z| - 1.5 g) plus `body_jerk_weight_s` times the body jerk norm.

    Jerk is the finite difference of the body acceleration over one tick (m/s^3).
    """
    threshold_g: float | Tensor = config.impact_threshold_g
    if config.high_speed_impact_onset_m_s is not None:
        command_speed_m_s = state.velocity_commands[:, :2].norm(dim=1)
        threshold_g = torch.where(
            command_speed_m_s >= config.high_speed_impact_onset_m_s,
            config.high_speed_impact_threshold_g,
            config.impact_threshold_g,
        )
    impact_m_s2 = (
        state.base_linear_acceleration_body_m_s2[:, 2].abs() - threshold_g * config.gravity_m_s2
    ).clamp(min=0.0)
    period_s = config.tick_period_s if state.policy_period_s is None else state.policy_period_s
    jerk_m_s3 = (
        state.base_linear_acceleration_body_m_s2 - state.previous_base_linear_acceleration_body_m_s2
    ).norm(dim=1) / period_s
    return impact_m_s2 + config.body_jerk_weight_s * jerk_m_s3
