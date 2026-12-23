"""Torch versions of the S3 physics caps in ``deep.s3.formulas`` (same formulas, SI units).

Every function takes and returns tensors of any matching shape, keeps the
dtype, and is TorchScript-compatible: module constants enter as default arguments because
TorchScript cannot read float globals. ``tests/s3/test_limiter_caps.py`` checks
each one against its numpy original on random inputs.
"""

import math

import torch
from torch import Tensor

from deep.s0.physics import GRAVITY_M_S2

# Organisers' measured leg curve (deep/data/collection/actuators.py, user 28 Nov).
LEG_PLATEAU_NM = 38.71
LEG_CURVE_OFFSET_NM = 53.34
LEG_CURVE_LINEAR_NM_S = 0.9759
LEG_CURVE_QUADRATIC_NM_S2 = 0.04997
# Knee: twice the torque at half the speed (actuators.py KNEE multipliers).
KNEE_TORQUE_MULTIPLIER = 2.0
KNEE_SPEED_MULTIPLIER = 0.5
# Wheel line W-A, tau = 14 (1 - w / 45) N m (D37).
WHEEL_STALL_NM = 14.0
WHEEL_NO_LOAD_RAD_S = 45.0


def brake_grip_m_s2(
    grip: Tensor, downhill_angle_rad: Tensor, gravity_m_s2: float = GRAVITY_M_S2
) -> Tensor:
    """T2 brake-grip cap g (mu cos a - sin a), angle positive downhill (formulas L2).

    The same form caps speeding up when the angle is the uphill angle.
    """
    return gravity_m_s2 * (grip * torch.cos(downhill_angle_rad) - torch.sin(downhill_angle_rad))


def turn_grip_m_s2(grip: Tensor, gravity_m_s2: float = GRAVITY_M_S2) -> Tensor:
    """T3 cap on |v wz| from grip, g mu (formulas L3)."""
    return gravity_m_s2 * grip


def rollover_m_s2(
    track_width_m: Tensor, height_m: Tensor, gravity_m_s2: float = GRAVITY_M_S2
) -> Tensor:
    """T8d lateral roll-over cap g w / (2 h)."""
    return gravity_m_s2 * track_width_m / (2 * height_m)


def lean_m_s2(roll_rad: Tensor, gravity_m_s2: float = GRAVITY_M_S2) -> Tensor:
    """A3 lean cap on |v wz + dvy/dt|, g tan(phi_max)."""
    return gravity_m_s2 * torch.tan(roll_rad)


def pitch_limit_m_s2(
    support_distance_m: Tensor, height_m: Tensor, gravity_m_s2: float = GRAVITY_M_S2
) -> Tensor:
    """A2 nosedive / front-lift cap g x / h (x CoM to the wheel contact)."""
    return gravity_m_s2 * support_distance_m / height_m


def stop_distance_m(speed_m_s: Tensor, delay_s: Tensor, deceleration_m_s2: Tensor) -> Tensor:
    """T2 stop distance v tau + v^2 / (2 a), infinite when a <= 0 (R-b)."""
    safe_deceleration_m_s2 = deceleration_m_s2.clamp_min(1e-12)
    distance_m = speed_m_s * delay_s + speed_m_s**2 / (2 * safe_deceleration_m_s2)
    return torch.where(deceleration_m_s2 > 0, distance_m, torch.full_like(distance_m, float("inf")))


def stop_speed_cap_m_s(distance_m: Tensor, delay_s: Tensor, deceleration_m_s2: Tensor) -> Tensor:
    """Largest speed whose ``stop_distance_m`` fits in ``distance_m``; 0 when a <= 0.

    Solves v tau + v^2 / (2 a) = d for v >= 0: v = a (sqrt(tau^2 + 2 d / a) - tau).
    """
    safe_deceleration_m_s2 = deceleration_m_s2.clamp_min(1e-12)
    root = torch.sqrt(delay_s**2 + 2 * distance_m / safe_deceleration_m_s2)
    speed_m_s = safe_deceleration_m_s2 * (root - delay_s)
    return torch.where(deceleration_m_s2 > 0, speed_m_s, torch.zeros_like(speed_m_s))


def push_capture_m_s(
    support_half_width_m: Tensor, height_m: Tensor, gravity_m_s2: float = GRAVITY_M_S2
) -> Tensor:
    """T8b capture-point velocity sqrt(g / h) x half width (A7)."""
    return torch.sqrt(gravity_m_s2 / height_m) * support_half_width_m


def leg_curve_nm(
    speed_rad_s: Tensor,
    coefficients: tuple[float, float, float, float] = (
        LEG_PLATEAU_NM,
        LEG_CURVE_OFFSET_NM,
        LEG_CURVE_LINEAR_NM_S,
        LEG_CURVE_QUADRATIC_NM_S2,
    ),
) -> Tensor:
    """Hip / thigh motoring torque (N m) at non-negative joint speed (rad/s).

    ``coefficients`` = (plateau, offset, linear, quadratic); keep the default.
    """
    plateau_nm, offset_nm, linear_nm_s, quadratic_nm_s2 = coefficients
    curve_nm = offset_nm - linear_nm_s * speed_rad_s - quadratic_nm_s2 * speed_rad_s * speed_rad_s
    return torch.clamp(torch.clamp(curve_nm, max=plateau_nm), min=0.0)


def knee_curve_nm(
    speed_rad_s: Tensor,
    multipliers: tuple[float, float] = (KNEE_TORQUE_MULTIPLIER, KNEE_SPEED_MULTIPLIER),
) -> Tensor:
    """Knee torque (N m): the leg curve with twice the torque at half the speed."""
    torque_multiplier, speed_multiplier = multipliers
    return torque_multiplier * leg_curve_nm(speed_rad_s / speed_multiplier)


def wheel_line_nm(
    speed_rad_s: Tensor,
    line: tuple[float, float] = (WHEEL_STALL_NM, WHEEL_NO_LOAD_RAD_S),
) -> Tensor:
    """Wheel torque (N m) on the W-A line 14 (1 - w / 45), zero past no-load (D37)."""
    stall_nm, no_load_rad_s = line
    return torch.clamp(stall_nm * (1 - speed_rad_s / no_load_rad_s), min=0.0)


def degrees_to_radians(angle_deg: Tensor) -> Tensor:
    """Convert degrees (S2 slope heads) to radians."""
    return angle_deg * (math.pi / 180.0)
