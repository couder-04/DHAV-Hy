"""Fading reference priors as reward terms with their own critic head (D71, D84, D85).

Each prior is r_t = w(training) g(c_t) exp(-mean_j (q_j - q_ref,j)^2 / sigma^2) over the 12
leg joints: w is a `FadingWeight` that reaches exactly 0 (D71), g gates the prior to the
commands its reference covers. The term is added to the registry only when its arm is on
(`deep.s4.terms.with_extra_reward_terms`), so B0's head order is unchanged.

The priors advance a phase oscillator on every call, so the environment must evaluate the
registry exactly once per policy tick (as `deep.s4.terms.evaluate_terms` does).
"""

from dataclasses import dataclass, field

import torch
from torch import Tensor

from deep.s1.frame_layout import FRAME_PERIOD_S
from deep.s4.fading import FadeSchedule, FadingWeight
from deep.s4.references.joint_reference import GaitReference
from deep.s4.references.phase import PhaseOscillator
from deep.s4.references.stepping import SteppingGait, SteppingReference
from deep.s4.state import LEG_JOINT_INDICES, S4StepState
from deep.s4.terms import TermSpec

GAIT_PRIOR_TERM_NAME = "prior_gait_reference"  # X2 / G1 joint angles with the G2 rhythm
STEPPING_PRIOR_TERM_NAME = "prior_stepping_reference"  # D84 stepping trot


@dataclass(frozen=True, kw_only=True)
class GaitPriorConfig:
    """The G1 / G2 fading prior (arm X2 with the X6 rhythm, D85).

    Attributes
    ----------
    kernel_width_rad : float
        sigma of the joint-angle kernel (RMS error over 12 joints, rad). Required.
    minimum_forward_command_m_s : float
        The prior acts only at forward commands at or above this (Ajitesh's prior: from
        6-7 m/s, s4-st-rest). Required.
    fade : FadeSchedule
        Weight schedule (D71; D85 cites 1 until iteration 350, 0 at 750). Required.
    tick_period_s : float
        Policy tick (50 Hz).
    """

    kernel_width_rad: float
    minimum_forward_command_m_s: float
    fade: FadeSchedule
    tick_period_s: float = FRAME_PERIOD_S


@dataclass(frozen=True, kw_only=True)
class SteppingPriorConfig:
    """Deepak's stepping prior for sideways steps and turning in place (D84).

    The command gate is g = clamp(max(|vy| / full_lateral, |wz| / full_yaw), 0, 1) times a
    forward-speed gate, 1 up to ``forward_gate_full_m_s`` and linear to 0 at
    ``forward_gate_zero_m_s`` (s4-st-deepak: only below 0.4-0.8 m/s).

    Attributes
    ----------
    kernel_width_rad : float
        sigma of the joint-angle kernel (rad). Required.
    full_lateral_command_m_s, full_yaw_command_rad_s : float
        Commands at which the gate reaches 1. Required.
    forward_gate_full_m_s, forward_gate_zero_m_s : float
        Forward-speed gate corners (m/s). Required.
    fade : FadeSchedule
        Weight schedule (D71, D84). Required.
    gait : SteppingGait
        Trot timing and lift (Deepak's values by default).
    tick_period_s : float
        Policy tick (50 Hz).
    """

    kernel_width_rad: float
    full_lateral_command_m_s: float
    full_yaw_command_rad_s: float
    forward_gate_full_m_s: float
    forward_gate_zero_m_s: float
    fade: FadeSchedule
    gait: SteppingGait = field(default_factory=SteppingGait)
    tick_period_s: float = FRAME_PERIOD_S

    def __post_init__(self) -> None:
        """Reject gates that divide by zero."""
        if min(self.full_lateral_command_m_s, self.full_yaw_command_rad_s) <= 0.0:
            raise ValueError("full gate commands must be positive")
        if not 0.0 <= self.forward_gate_full_m_s < self.forward_gate_zero_m_s:
            raise ValueError("need 0 <= forward_gate_full_m_s < forward_gate_zero_m_s")


def joint_kernel(joint_positions_rad: Tensor, reference_rad: Tensor, width_rad: float) -> Tensor:
    """Return float32 (num_envs,) exp(-mean_j (q_j - q_ref,j)^2 / sigma^2) over leg joints.

    ``joint_positions_rad`` is float (num_envs, 16) in policy order; ``reference_rad`` float
    (num_envs, 12) in gait_cycle order (the same legs and joints without the wheels).
    """
    leg_positions_rad = joint_positions_rad[:, list(LEG_JOINT_INDICES)].float()
    mean_square_rad2 = (leg_positions_rad - reference_rad).square().mean(dim=1)
    return torch.exp(-mean_square_rad2 / width_rad**2)


class GaitReferencePrior:
    """The G1 joint-angle prior driven by a G2 rhythm oscillator f(v)."""

    def __init__(self, reference: GaitReference, config: GaitPriorConfig) -> None:
        self.reference, self.config = reference, config
        self.weight = FadingWeight(config.fade)
        self.oscillator = PhaseOscillator(reference.frequency_hz, config.tick_period_s)

    def __call__(self, state: S4StepState) -> Tensor:
        """Advance the phase one tick and return float32 (num_envs,) prior values."""
        forward_command_m_s = state.velocity_commands[:, 0]
        phase_rad = self.oscillator.advance(forward_command_m_s, state.episode_time_s)
        if self.weight.value == 0.0:
            return torch.zeros_like(phase_rad)
        reference_rad = self.reference.joint_angles_rad(phase_rad, forward_command_m_s)
        kernel = joint_kernel(
            state.joint_positions_rad, reference_rad, self.config.kernel_width_rad
        )
        is_active = forward_command_m_s >= self.config.minimum_forward_command_m_s
        return self.weight.value * torch.where(is_active, kernel, 0.0)

    def term_spec(self) -> TermSpec:
        """Return the registry entry of this prior (a reward term with its own head)."""
        return TermSpec(GAIT_PRIOR_TERM_NAME, "reward", self)


class SteppingReferencePrior:
    """Deepak's stepping trot as a fading prior for sideways steps and turns in place."""

    def __init__(self, config: SteppingPriorConfig) -> None:
        self.config = config
        self.reference = SteppingReference(config.gait)
        self.weight = FadingWeight(config.fade)
        self.oscillator = PhaseOscillator(
            lambda command_m_s: torch.full_like(command_m_s, config.gait.frequency_hz),
            config.tick_period_s,
        )

    def command_gate(self, velocity_commands: Tensor) -> Tensor:
        """Return float32 (num_envs,) gate in [0, 1] from vx, vy (m/s) and wz (rad/s)."""
        config = self.config
        forward_m_s, lateral_m_s, yaw_rad_s = velocity_commands.float().abs().unbind(dim=1)
        turn_gate = torch.maximum(
            lateral_m_s / config.full_lateral_command_m_s,
            yaw_rad_s / config.full_yaw_command_rad_s,
        ).clamp(0.0, 1.0)
        gate_span_m_s = config.forward_gate_zero_m_s - config.forward_gate_full_m_s
        forward_gate = (1.0 - (forward_m_s - config.forward_gate_full_m_s) / gate_span_m_s).clamp(
            0.0, 1.0
        )
        return turn_gate * forward_gate

    def __call__(self, state: S4StepState) -> Tensor:
        """Advance the trot phase one tick and return float32 (num_envs,) prior values."""
        phase_rad = self.oscillator.advance(state.velocity_commands[:, 0], state.episode_time_s)
        if self.weight.value == 0.0:
            return torch.zeros_like(phase_rad)
        reference_rad = self.reference.joint_angles_rad(phase_rad, state.velocity_commands)
        kernel = joint_kernel(
            state.joint_positions_rad, reference_rad, self.config.kernel_width_rad
        )
        return self.weight.value * self.command_gate(state.velocity_commands) * kernel

    def term_spec(self) -> TermSpec:
        """Return the registry entry of this prior (a reward term with its own head)."""
        return TermSpec(STEPPING_PRIOR_TERM_NAME, "reward", self)
