"""Thresholds of the cost terms C1-C13 (Pipeline page s4-st-spec, section 3).

Numbers the spec gives are defaults with their source; numbers it leaves open are required.
Budgets d_j and barrier weights are not here: they belong to `deep.s4.constraints`.
"""

import math
from dataclasses import dataclass

from deep.s1.frame_layout import FRAME_PERIOD_S

STANDARD_GRAVITY_M_S2 = 9.81
FALL_TILT_RAD = 1.0  # s4-st-spec C1: tilt > 1.0 rad
FALL_HEIGHT_M = 0.12  # s4-st-spec C1: base < 0.12 m
WHEEL_RADIUS_M = 0.086  # s4-st-out: rolling top speed 45 rad/s x 0.086 m


@dataclass(frozen=True, kw_only=True)
class CostConfig:
    """Thresholds and inner weights of C1-C13.

    Attributes
    ----------
    self_clearance_floor_m : float
        C2: a smallest self clearance below this counts as a hit. Required: the organisers
        report the minimum self clearance but give no pass line.
    torque_shaping_weight : float
        C3: weight of the shaping part (from 60 % of the derated curve) against the
        overload-run indicator inside the one C3 head. Required.
    body_jerk_weight_s : float
        C6: seconds that turn the body jerk RMS (m/s^3) into the m/s^2 of the impact part.
        Required.
    """

    self_clearance_floor_m: float
    torque_shaping_weight: float
    body_jerk_weight_s: float
    fall_tilt_rad: float = FALL_TILT_RAD
    fall_height_m: float = FALL_HEIGHT_M
    fk_clearance_floors_m: tuple[float, float, float] = (0.08, 0.25, 0.24)  # spec C2
    torque_overload_fraction: float = 0.8  # s4-st-spec C3: |tau| > 0.8 tau_avail
    torque_overload_run_s: float = 0.1  # s4-st-spec C3: longer than 0.1 s
    torque_shaping_onset_fraction: float = 0.6  # s4-st-spec C3: shaping from 60 %
    speed_scale_reference_m_s: float = 2.0  # s4-st-spec C5b: (2 / max(2, |c|))^2
    impact_threshold_g: float = 1.5  # s4-st-spec C6: |a_z| above 1.5 g
    steady_roll_limit_rad: float = math.radians(8.0)  # s4-st-spec C7
    steady_pitch_limit_rad: float = math.radians(5.0)  # s4-st-spec C7
    ramp_pitch_limit_rad: float = math.radians(10.0)  # s4-st-spec C7: launch and brake
    height_band_m: tuple[float, float] = (0.41, 0.485)  # s4-st-spec C8
    hip_limit_rad: float = 0.15  # s4-st-spec C8
    stepping_hip_limit_rad: float = 0.30  # s4-st-spec C8: when stepping
    wheel_speed_limit_rad_s: float = 44.0  # s4-st-spec C9
    wheel_radius_m: float = WHEEL_RADIUS_M
    min_stance_s: float = 0.06  # s4-st-spec C10: stance per wheel >= 60 ms
    cot_min_command_m_s: float = 1.0  # s4-st-spec C11: m g max(|c|, 1)
    action_std_limit: float = 0.3  # s4-st-spec C13, G21
    tick_period_s: float = FRAME_PERIOD_S
    gravity_m_s2: float = STANDARD_GRAVITY_M_S2
