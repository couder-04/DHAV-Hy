"""Wheel costs C9 slip and speed, C10 stance length (Pipeline page s4-st-spec, section 3).

Every function maps an `S4StepState` to float32 (num_envs,) non-negative per-tick costs.
"""

from torch import Tensor

from deep.s4.costs.config import CostConfig
from deep.s4.state import WHEEL_JOINT_INDICES, S4StepState


def wheel_slip_and_speed(state: S4StepState, config: CostConfig) -> Tensor:
    """C9, all in m/s: contact slip + wheel overspeed + touchdown skid.

    - contact slip |omega r - v_c| summed over wheels on the ground;
    - wheel speed above 44 rad/s, times the wheel radius;
    - the slip of wheels touching down this tick, counted once more (touchdown skid).
    """
    contact_slip_m_s = state.wheel_contact_slip_m_s * state.wheel_contacts.float()
    wheel_speeds_rad_s = state.joint_velocities_rad_s[:, list(WHEEL_JOINT_INDICES)].abs()
    overspeed_m_s = (
        wheel_speeds_rad_s - config.wheel_speed_limit_rad_s
    ).clamp(min=0.0) * config.wheel_radius_m
    touchdown_skid_m_s = state.wheel_contact_slip_m_s * state.wheel_is_first_contact.float()
    return (contact_slip_m_s + overspeed_m_s + touchdown_skid_m_s).sum(dim=1)


def short_stance(state: S4StepState, config: CostConfig) -> Tensor:
    """C10: number of wheels that lifted off this tick after a stance shorter than 60 ms."""
    is_short = state.wheel_last_stance_s < config.min_stance_s
    return (state.wheel_is_first_air & is_short).float().sum(dim=1)
