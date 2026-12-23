"""Costs C11 cost of transport, C12 standstill drift, C13 policy spread (s4-st-spec, section 3).

Every function maps an `S4StepState` to float32 (num_envs,) non-negative per-tick costs.
"""

import torch
from torch import Tensor

from deep.s4.costs.config import CostConfig
from deep.s4.state import S4StepState


def cost_of_transport(state: S4StepState, config: CostConfig) -> Tensor:
    """C11: sum |tau qdot| / (m g max(|c|, 1)), |c| the planar command speed (dimensionless)."""
    mechanical_power_w = (state.applied_torques_nm * state.joint_velocities_rad_s).abs().sum(dim=1)
    command_speed_m_s = state.velocity_commands[:, :2].norm(dim=1)
    weight_speed_w = (
        state.total_mass_kg
        * config.gravity_m_s2
        * command_speed_m_s.clamp(min=config.cot_min_command_m_s)
    )
    cot = mechanical_power_w / weight_speed_w
    if config.cot_taper_start_m_s is not None:
        span_m_s = config.cot_taper_end_m_s - config.cot_taper_start_m_s
        progress = ((command_speed_m_s - config.cot_taper_start_m_s) / span_m_s).clamp(0.0, 1.0)
        taper_scale = 1.0 - progress * (1.0 - config.cot_taper_min_scale)
        cot = cot * taper_scale
    return cot


def standstill_drift(state: S4StepState, config: CostConfig) -> Tensor:
    """C12: planar base speed (m/s) while the velocity command is exactly zero.

    Summed over ticks times the tick period, it is the drift in metres that the
    "<= 0.05 m in 10 s" budget bounds.
    """
    del config  # C12 has no shape parameter
    is_standing_command = (state.velocity_commands == 0).all(dim=1)
    planar_speed_m_s = state.base_linear_velocity_body_m_s[:, :2].norm(dim=1)
    return planar_speed_m_s * is_standing_command.float()


def policy_spread(state: S4StepState, config: CostConfig) -> Tensor:
    """C13 (G21): sum over the 16 actions of max(0, sigma - 0.3), sigma in action units.

    Per dimension, not the mean: a mean hides one blown-up group (s4-st-q5, 3b).
    """
    if not config.enable_policy_spread_cost:
        return torch.zeros(
            state.env_count, dtype=state.action_std.dtype, device=state.action_std.device
        )
    return (state.action_std - config.action_std_limit).clamp(min=0.0).sum(dim=1)
