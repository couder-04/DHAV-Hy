"""Wheel costs C9 slip and speed, C10 stance length (Pipeline page s4-st-spec, section 3).

Every function maps an `S4StepState` to float32 (num_envs,) non-negative per-tick costs.
"""

import torch
from torch import Tensor

from deep.s4.costs.config import CostConfig
from deep.s4.state import WHEEL_JOINT_INDICES, S4StepState


def wheel_slip_and_speed(state: S4StepState, config: CostConfig) -> Tensor:
    """C9, all in m/s: contact slip + wheel overspeed + touchdown skid.

    - contact slip |omega r - v_c| summed over wheels on the ground;
    - wheel speed above 44 rad/s, times the wheel radius;
    - the slip of wheels touching down this tick, counted once more (touchdown skid).
    """
    wheel_speeds_rad_s = state.joint_velocities_rad_s[:, list(WHEEL_JOINT_INDICES)].abs()
    if config.use_live_wheel_cap_limit and state.wheel_speed_cap_rad_s is not None:
        speed_limit_rad_s: float | Tensor = (
            state.wheel_speed_cap_rad_s - config.wheel_speed_cap_margin_rad_s
        ).clamp(min=0.0)
    else:
        speed_limit_rad_s = config.wheel_speed_limit_rad_s
    overspeed_m_s = (wheel_speeds_rad_s - speed_limit_rad_s).clamp(min=0.0) * config.wheel_radius_m
    if config.signed_touchdown_slip:
        signed_slip_m_s = state.wheel_contact_slip_m_s
        brake_slip_m_s = (signed_slip_m_s - config.touchdown_brake_deadband_m_s).clamp(min=0.0)
        spinout_slip_m_s = (-signed_slip_m_s - config.touchdown_spinout_deadband_m_s).clamp(min=0.0)
        contact_weight = (
            torch.where(
                state.wheel_is_first_contact,
                config.touchdown_first_contact_multiplier,
                1.0,
            )
            * state.wheel_contacts.float()
        )
        return ((brake_slip_m_s + spinout_slip_m_s) * contact_weight + overspeed_m_s).sum(dim=1)
    contact_slip_m_s = state.wheel_contact_slip_m_s * state.wheel_contacts.float()
    touchdown_skid_m_s = state.wheel_contact_slip_m_s * state.wheel_is_first_contact.float()
    return (contact_slip_m_s + overspeed_m_s + touchdown_skid_m_s).sum(dim=1)


def short_stance(state: S4StepState, config: CostConfig) -> Tensor:
    """C10: number of wheels that lifted off this tick after a stance shorter than 60 ms."""
    is_short = state.wheel_last_stance_s < config.min_stance_s
    cost = (state.wheel_is_first_air & is_short).float().sum(dim=1)
    if config.stance_max_command_m_s is not None:
        command_speed_m_s = state.velocity_commands[:, :2].norm(dim=1)
        cost = torch.where(command_speed_m_s <= config.stance_max_command_m_s, cost, 0.0)
    return cost
