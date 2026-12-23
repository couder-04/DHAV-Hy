"""Torque-speed limits of the S4 motors in torch, batched for the simulator (D37, D76).

Legs: the organisers' dyno curve tau(w) = min(38.71, 53.34 - 0.9759 w - 0.04997 w^2), knee x2
torque and /2 speed, mirrored on the braking side; identical to
`deep.data.collection.actuators.measured_limits(..., is_braking_mirrored=True)`.
Wheels: the simulator's line W-A, tau = 14 (1 - w/45), the DC-motor clip mjlab applies
(saturation 14 N m, no-load speed 45 rad/s, continuous limit 14 N m).
"""

import torch
from torch import Tensor

from deep.data.collection.actuators import HIP_THIGH_INDICES, KNEE_INDICES, LEG_PLATEAU_NM
from deep.leg_actuators import (
    DEFAULT_LEG_ACTUATOR_LAW,
    EVALUATOR_HIP_THIGH_DC,
    EVALUATOR_KNEE_DC,
    LegActuatorLaw,
)
from deep.s4.env.config import WheelSpeedCapModel
from deep.s4.state import JOINT_COUNT, WHEEL_JOINT_INDICES

LEG_CURVE_INTERCEPT_NM = 53.34
LEG_CURVE_LINEAR_NM_S = 0.9759
LEG_CURVE_QUADRATIC_NM_S2 = 0.04997
KNEE_TORQUE_MULTIPLIER = 2.0
KNEE_SPEED_MULTIPLIER = 0.5
WHEEL_STALL_TORQUE_NM = 14.0  # D37 W-A
WHEEL_NO_LOAD_SPEED_RAD_S = 45.0  # D37 W-A, and the official +-45 rad/s clip


def leg_curve_nm(speed_rad_s: Tensor) -> Tensor:
    """Return the hip / thigh motoring torque limit (N m) at non-negative speeds (rad/s)."""
    curve = (
        LEG_CURVE_INTERCEPT_NM
        - LEG_CURVE_LINEAR_NM_S * speed_rad_s
        - LEG_CURVE_QUADRATIC_NM_S2 * speed_rad_s.square()
    )
    return curve.clamp(max=LEG_PLATEAU_NM).clamp(min=0.0)


def _joint_multipliers(reference: Tensor) -> tuple[Tensor, Tensor]:
    """Return (torque, speed) multipliers per joint, shaped (16,): knees x2 torque, /2 speed."""
    torque_multiplier = torch.ones(JOINT_COUNT, dtype=reference.dtype, device=reference.device)
    speed_multiplier = torch.ones_like(torque_multiplier)
    torque_multiplier[list(KNEE_INDICES)] = KNEE_TORQUE_MULTIPLIER
    speed_multiplier[list(KNEE_INDICES)] = KNEE_SPEED_MULTIPLIER
    return torque_multiplier, speed_multiplier


def leg_torque_limits_nm(
    joint_speed_rad_s: Tensor, torque_scale: Tensor, speed_scale: Tensor
) -> tuple[Tensor, Tensor]:
    """Return (lower, upper) leg limits (N m), mirrored braking, for (..., 16) speeds.

    Parameters
    ----------
    joint_speed_rad_s : Tensor
        float (..., 16) joint speeds in policy order (rad/s).
    torque_scale, speed_scale : Tensor
        float (..., 16) or broadcastable motor scales (k_t, voltage), dimensionless.

    Returns
    -------
    tuple[Tensor, Tensor]
        Lower and upper limits, float (..., 16); wheel entries are left at 0.
    """
    torque_multiplier, speed_multiplier = _joint_multipliers(joint_speed_rad_s)
    curve_speed_rad_s = joint_speed_rad_s / (speed_multiplier * speed_scale)
    scale_nm = torque_multiplier * torque_scale
    # Mirrored braking: the limit depends on |speed| only, the same in both directions.
    upper_nm = scale_nm * leg_curve_nm(curve_speed_rad_s.abs())
    leg_mask = torch.zeros(JOINT_COUNT, dtype=torch.bool, device=joint_speed_rad_s.device)
    leg_mask[list(HIP_THIGH_INDICES + KNEE_INDICES)] = True
    upper_nm = torch.where(leg_mask, upper_nm, 0.0)
    return -upper_nm, upper_nm


def wheel_torque_limits_nm(
    wheel_speed_rad_s: Tensor,
    torque_scale: Tensor | float = 1.0,
    speed_scale: Tensor | float = 1.0,
    *,
    cap_rad_s: Tensor | None = None,
    model: WheelSpeedCapModel = "clip",
) -> tuple[Tensor, Tensor]:
    """Return (lower, upper) W-A limits (N m) for float (...) wheel speeds (rad/s).

    The line 14 (1 - w/45) motoring, 14 (-1 - w/45) on the other side, both bounded
    by the 14 N m continuous limit: the same arithmetic as mjlab's DC-motor clip.
    """
    no_load_rad_s = (
        cap_rad_s if cap_rad_s is not None and model == "torque_line" else WHEEL_NO_LOAD_SPEED_RAD_S
    )
    return wheel_dc_limits_nm(
        wheel_speed_rad_s,
        WHEEL_STALL_TORQUE_NM * torque_scale,
        no_load_rad_s * speed_scale,
        cap_rad_s if model == "clip" else None,
    )


def wheel_dc_limits_nm(
    wheel_speed_rad_s: Tensor,
    stall_nm: Tensor | float,
    no_load_rad_s: Tensor | float,
    driving_cap_rad_s: Tensor | None,
) -> tuple[Tensor, Tensor]:
    """Return signed DC torque limits with an optional driving cutoff."""
    lower_nm, upper_nm = _dc_torque_limits_nm(wheel_speed_rad_s, stall_nm, no_load_rad_s)
    if driving_cap_rad_s is not None:
        lower_nm = torch.where(
            wheel_speed_rad_s <= -driving_cap_rad_s, lower_nm.clamp_min(0), lower_nm
        )
        upper_nm = torch.where(
            wheel_speed_rad_s >= driving_cap_rad_s, upper_nm.clamp_max(0), upper_nm
        )
    return lower_nm, upper_nm


def _dc_torque_limits_nm(
    joint_speed_rad_s: Tensor, stall_nm: Tensor | float, no_load_rad_s: Tensor | float
) -> tuple[Tensor, Tensor]:
    """Return signed DC limits for motors whose stall torque equals their effort cap."""
    corner_rad_s = torch.as_tensor(
        no_load_rad_s * 2.0, dtype=joint_speed_rad_s.dtype, device=joint_speed_rad_s.device
    )
    speed_rad_s = joint_speed_rad_s.clamp(-corner_rad_s, corner_rad_s)
    upper_nm = (stall_nm * (1.0 - speed_rad_s / no_load_rad_s)).clamp(max=stall_nm)
    lower_nm = (stall_nm * (-1.0 - speed_rad_s / no_load_rad_s)).clamp(min=-stall_nm)
    return lower_nm, upper_nm


def joint_torque_limits_nm(  # noqa: PLR0913
    joint_speed_rad_s: Tensor,
    torque_scale: Tensor,
    speed_scale: Tensor,
    *,
    scale_wheel_motor_limits: bool = True,
    wheel_cap_rad_s: Tensor | None = None,
    wheel_cap_model: WheelSpeedCapModel = "clip",
    leg_actuator_law: LegActuatorLaw = DEFAULT_LEG_ACTUATOR_LAW,
) -> tuple[Tensor, Tensor]:
    """Return (lower, upper) limits (N m) for all 16 joints: leg curve plus wheel line."""
    if leg_actuator_law == "evaluator_dc":
        stall_nm = joint_speed_rad_s.new_full((JOINT_COUNT,), EVALUATOR_HIP_THIGH_DC[0])
        no_load = joint_speed_rad_s.new_full((JOINT_COUNT,), EVALUATOR_HIP_THIGH_DC[1])
        stall_nm[list(KNEE_INDICES)], no_load[list(KNEE_INDICES)] = EVALUATOR_KNEE_DC
        lower_nm, upper_nm = _dc_torque_limits_nm(
            joint_speed_rad_s, stall_nm * torque_scale, no_load * speed_scale
        )
    else:
        lower_nm, upper_nm = leg_torque_limits_nm(joint_speed_rad_s, torque_scale, speed_scale)
    wheel_indices = list(WHEEL_JOINT_INDICES)
    wheel_speed_rad_s = joint_speed_rad_s[..., wheel_indices]
    if scale_wheel_motor_limits:
        wheel_torque_scale = torch.broadcast_to(torque_scale, joint_speed_rad_s.shape)[
            ..., wheel_indices
        ]
        wheel_speed_scale = torch.broadcast_to(speed_scale, joint_speed_rad_s.shape)[
            ..., wheel_indices
        ]
    else:
        wheel_torque_scale = wheel_speed_scale = 1.0
    wheel_lower_nm, wheel_upper_nm = wheel_torque_limits_nm(
        wheel_speed_rad_s,
        wheel_torque_scale,
        wheel_speed_scale,
        cap_rad_s=wheel_cap_rad_s,
        model=wheel_cap_model,
    )
    lower_nm, upper_nm = lower_nm.clone(), upper_nm.clone()
    lower_nm[..., wheel_indices] = wheel_lower_nm
    upper_nm[..., wheel_indices] = wheel_upper_nm
    return lower_nm, upper_nm
