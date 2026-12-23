"""Optional 33-35 rad/s skating reward terms and alive bonus (wired via `with_extra_reward_terms`).

None of these terms alter the default `TERM_NAMES` registry unless explicitly appended by an arm.
Every reward function maps an `S4StepState` to float32 (num_envs,) per-tick values.
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from deep.s4.state import THIGH_JOINT_INDICES, WHEEL_JOINT_INDICES, S4StepState

WHEEL_PRESPIN_TERM_NAME = "R_wheel_prespin"
STANCE_RETRACT_TERM_NAME = "R_stance_retract_vel"
HIGHSTRIDE_AIR_TIME_TERM_NAME = "R_highstride_air_time"
ALIVE_BONUS_TERM_NAME = "R_alive_bonus"


@dataclass(frozen=True, kw_only=True)
class SkatingRewardConfig:
    """Shape and speed-gate parameters for 33-35 rad/s skating rewards and alive bonus.

    Attributes
    ----------
    prespin_default_cap_rad_s : float
        Fallback wheel speed cap (rad/s) when `state.wheel_speed_cap_rad_s` is None.
    prespin_margin_rad_s : float
        Offset below the active wheel cap for the swing pre-spin target (rad/s).
    prespin_sigma_rad_s : float
        Gaussian width around the pre-spin target (rad/s).
    prespin_gate_start_m_s, prespin_gate_full_m_s : float
        Linear forward-command ramp corners for swing wheel pre-spin (m/s).
    retract_target_rad_s : float
        Target backward thigh retraction speed during stance (rad/s).
    retract_gate_start_m_s, retract_gate_full_m_s : float
        Linear forward-command ramp corners for stance leg retraction (m/s).
    air_time_threshold_s, air_time_cap_s : float
        Minimum air time rewarded on touchdown and upper cap on rewarded air time (s).
    air_time_gate_start_m_s, air_time_gate_full_m_s : float
        Linear forward-command ramp corners for high-stride air time (m/s).
    alive_bonus_value : float
        Per-tick survival reward returned by `alive_bonus`.
    """

    prespin_default_cap_rad_s: float = 34.0
    prespin_margin_rad_s: float = 3.0
    prespin_sigma_rad_s: float = 6.0
    prespin_gate_start_m_s: float = 2.5
    prespin_gate_full_m_s: float = 4.0
    retract_target_rad_s: float = 14.0
    retract_gate_start_m_s: float = 2.5
    retract_gate_full_m_s: float = 4.5
    air_time_threshold_s: float = 0.14
    air_time_cap_s: float = 0.35
    air_time_gate_start_m_s: float = 3.5
    air_time_gate_full_m_s: float = 5.0
    alive_bonus_value: float = 1.0

    def __post_init__(self) -> None:
        """Reject invalid widths, targets, or gate spans."""
        positives = (
            self.prespin_default_cap_rad_s,
            self.prespin_sigma_rad_s,
            self.retract_target_rad_s,
        )
        if any(not 0.0 < value < math.inf for value in positives):
            raise ValueError("skating reward scales and targets must be finite and positive")
        if not 0.0 <= self.prespin_margin_rad_s < self.prespin_default_cap_rad_s:
            raise ValueError("prespin_margin_rad_s must be in [0, prespin_default_cap_rad_s)")
        for name, start_m_s, full_m_s in (
            ("prespin", self.prespin_gate_start_m_s, self.prespin_gate_full_m_s),
            ("retract", self.retract_gate_start_m_s, self.retract_gate_full_m_s),
            ("air_time", self.air_time_gate_start_m_s, self.air_time_gate_full_m_s),
        ):
            if not 0.0 <= start_m_s < full_m_s < math.inf:
                raise ValueError(f"{name} gate requires 0 <= start < full < inf")
        if not 0.0 <= self.air_time_threshold_s < self.air_time_cap_s < math.inf:
            raise ValueError("need 0 <= air_time_threshold_s < air_time_cap_s < inf")
        if not 0.0 <= self.alive_bonus_value < math.inf:
            raise ValueError("alive_bonus_value must be finite and nonnegative")


def _speed_gate(forward_command_m_s: Tensor, start_m_s: float, full_m_s: float) -> Tensor:
    """Return float32 (num_envs,) linear ramp in [0, 1] over [start_m_s, full_m_s]."""
    return ((forward_command_m_s - start_m_s) / (full_m_s - start_m_s)).clamp(0.0, 1.0)


def wheel_prespin(state: S4StepState, config: SkatingRewardConfig) -> Tensor:
    """Swing-only wheel pre-spin toward ``wheel_cap - margin``, gated at skating speeds."""
    gate = _speed_gate(
        state.velocity_commands[:, 0],
        config.prespin_gate_start_m_s,
        config.prespin_gate_full_m_s,
    )
    wheel_speeds_rad_s = state.joint_velocities_rad_s[:, list(WHEEL_JOINT_INDICES)]
    if state.wheel_speed_cap_rad_s is not None:
        cap_rad_s = state.wheel_speed_cap_rad_s
    else:
        cap_rad_s = torch.full_like(wheel_speeds_rad_s, config.prespin_default_cap_rad_s)
    target_rad_s = (cap_rad_s - config.prespin_margin_rad_s).clamp(min=1.0)
    ramp = (wheel_speeds_rad_s / target_rad_s).clamp(0.0, 1.0)
    gaussian = torch.exp(-((wheel_speeds_rad_s - target_rad_s) / config.prespin_sigma_rad_s).square())
    is_airborne = (~state.wheel_contacts).float()
    return gate * ((0.5 * ramp + 0.5 * gaussian) * is_airborne).mean(dim=1)


def stance_retract_vel(state: S4StepState, config: SkatingRewardConfig) -> Tensor:
    """Reward positive (backward-sweeping) thigh angular velocity while the wheel is in stance."""
    gate = _speed_gate(
        state.velocity_commands[:, 0],
        config.retract_gate_start_m_s,
        config.retract_gate_full_m_s,
    )
    thigh_speeds_rad_s = state.joint_velocities_rad_s[:, list(THIGH_JOINT_INDICES)]
    retract_fraction = (thigh_speeds_rad_s / config.retract_target_rad_s).clamp(0.0, 1.0)
    return gate * (retract_fraction * state.wheel_contacts.float()).mean(dim=1)


def highstride_air_time(state: S4StepState, config: SkatingRewardConfig) -> Tensor:
    """Reward touchdown after airborne phases longer than ``air_time_threshold_s`` at speed."""
    if state.wheel_last_air_s is None:
        return torch.zeros(state.env_count, dtype=torch.float32, device=state.base_height_m.device)
    gate = _speed_gate(
        state.velocity_commands[:, 0],
        config.air_time_gate_start_m_s,
        config.air_time_gate_full_m_s,
    )
    max_excess_s = config.air_time_cap_s - config.air_time_threshold_s
    air_excess_s = (state.wheel_last_air_s - config.air_time_threshold_s).clamp(
        min=0.0, max=max_excess_s
    )
    on_touchdown_s = air_excess_s * state.wheel_is_first_contact.float()
    return gate * on_touchdown_s.sum(dim=1)


def alive_bonus(state: S4StepState, config: SkatingRewardConfig) -> Tensor:
    """Return constant per-tick survival bonus ``config.alive_bonus_value`` for every env."""
    return torch.full(
        (state.env_count,),
        config.alive_bonus_value,
        dtype=torch.float32,
        device=state.base_height_m.device,
    )
