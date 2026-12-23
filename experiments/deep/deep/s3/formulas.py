"""Report-only comparison equations from the S3 design and brief section 8."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from deep.s0.physics import GRAVITY_M_S2


def brake_grip_m_s2(grip: float, downhill_angle_rad: float) -> float:
    """Return the T2 brake-grip cap from S3 L2, with angle positive downhill."""
    return float(GRAVITY_M_S2 * (grip * np.cos(downhill_angle_rad) - np.sin(downhill_angle_rad)))


def turn_grip_m_s2(grip: float) -> float:
    """Return the T3 cap on absolute v times yaw rate from S3 L3."""
    return GRAVITY_M_S2 * grip


def rollover_m_s2(track_width_m: float, height_m: float) -> float:
    """Return the T8d lateral cap from the support moment balance in section 8."""
    return GRAVITY_M_S2 * track_width_m / (2 * height_m)


def lean_m_s2(roll_rad: float) -> float:
    """Return the T3 cap on absolute v times yaw rate plus lateral acceleration, S3 A3."""
    return float(GRAVITY_M_S2 * np.tan(roll_rad))


def pitch_limit_m_s2(support_distance_m: float, height_m: float) -> float:
    """Return the S3 A2 pitch limit for T2 nosedive or T8c front lift."""
    return GRAVITY_M_S2 * support_distance_m / height_m


def stop_distance_m(speed_m_s: float, delay_s: float, deceleration_m_s2: float) -> float:
    """Return the T2 distance including command delay, S3 R-b."""
    if deceleration_m_s2 <= 0:
        return float("inf")
    return speed_m_s * delay_s + speed_m_s**2 / (2 * deceleration_m_s2)


@dataclass(frozen=True)
class BrakeCurve:
    """Vehicle speeds (K,) and mapped mirrored braking forces (K,) in SI units."""

    speed_m_s: ArrayLike
    force_n: ArrayLike


def mirrored_stop_distance_m(
    speed_m_s: float, delay_s: float, grip_cap_m_s2: float, mass_kg: float, curve: BrakeCurve
) -> float:
    """Integrate T2 R-b over the mapped measured mirrored leg curve."""
    grid_m_s = np.asarray(curve.speed_m_s, dtype=float)
    force_n = np.asarray(curve.force_n, dtype=float)
    if (
        grid_m_s.ndim != 1
        or force_n.shape != grid_m_s.shape
        or len(grid_m_s) < 2
        or grid_m_s[0] != 0
        or grid_m_s[-1] < speed_m_s
        or np.any(np.diff(grid_m_s) <= 0)
    ):
        raise ValueError("brake curve must cover zero through the requested speed")
    if speed_m_s == 0:
        return 0.0
    integration_m_s = np.unique(
        np.r_[np.linspace(0, speed_m_s, 513), grid_m_s[grid_m_s < speed_m_s]]
    )
    deceleration_m_s2 = np.minimum(
        grip_cap_m_s2, np.interp(integration_m_s, grid_m_s, force_n) / mass_kg
    )
    if np.any(deceleration_m_s2 <= 0):
        return float("inf")
    return float(
        speed_m_s * delay_s + np.trapezoid(integration_m_s / deceleration_m_s2, integration_m_s)
    )


def push_capture_m_s(support_half_width_m: float, height_m: float) -> float:
    """Return the T8b capture-point velocity estimate from S3 A7."""
    return float(np.sqrt(GRAVITY_M_S2 / height_m) * support_half_width_m)
