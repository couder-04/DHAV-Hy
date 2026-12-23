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


def _require_nonnegative(name: str, value: float | None) -> None:
    if value is not None and (not math.isfinite(value) or value < 0.0):
        raise ValueError(f"{name} must be finite and nonnegative")


@dataclass(frozen=True, kw_only=True)
class CostConfig:
    """Thresholds and inner weights of C1-C13.

    Attributes
    ----------
    self_clearance_floor_m : float
        C2: a smallest self clearance below this counts as a hit. D109 Q22: 0.03 m, the
        organisers' near-miss line; a cost floor, not a gate (contact itself is the gate).
    torque_shaping_weight : float
        C3: weight of the shaping part (from 60 % of the derated curve) against the
        overload-run indicator inside the one C3 head. Required.
    body_jerk_weight_s : float
        C6: seconds that turn the body jerk RMS (m/s^3) into the m/s^2 of the impact part.
        Required.
    fall_height_m : float
        C1: terrain-relative base height (m) below which a fall cost fires; must match
        ``S4EnvConfig.fall_height_m`` so C1 and episode termination stay consistent.
    clearance_penalty_weight : float
        C2: weight of the graded FK clearance penalty added inside ``leg_hit`` when
        ``cat_physical_only`` is enabled (0 keeps the binary physical-hit output).
    clearance_penalty_scale_m : float
        C2: clearance deficit scale (m) dividing ``max(0, floor_k - clearance_k)`` before
        squaring in the graded clearance penalty.
    """

    torque_shaping_weight: float
    body_jerk_weight_s: float
    self_clearance_floor_m: float = 0.03  # D109 Q22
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
    enable_policy_spread_cost: bool = True
    cat_physical_only: bool = False
    clearance_penalty_weight: float = 0.0
    clearance_penalty_scale_m: float = 0.05
    hard_fk_clearance_floors_m: tuple[float, float, float] | None = None
    use_live_wheel_cap_limit: bool = False
    wheel_speed_cap_margin_rad_s: float = 1.0
    signed_touchdown_slip: bool = False
    touchdown_brake_deadband_m_s: float = 0.15
    touchdown_spinout_deadband_m_s: float = 0.35
    touchdown_first_contact_multiplier: float = 3.0
    stance_max_command_m_s: float | None = None
    strafe_only_hip_relax: bool = False
    strafe_hip_relax_threshold_m_s: float = 0.08
    low_height_floor_m: float | None = None
    low_height_penalty_weight: float = 0.0
    cot_taper_start_m_s: float | None = None
    cot_taper_end_m_s: float = 6.5
    cot_taper_min_scale: float = 0.05
    high_speed_impact_onset_m_s: float | None = None
    high_speed_impact_threshold_g: float = 3.5
    rear_calf_limit_rad: float | None = None
    rear_calf_penalty_weight: float = 0.0
    all_calf_upper_limit_rad: float | None = None
    all_calf_lower_limit_rad: float | None = None
    all_calf_stop_penalty_weight: float = 0.0
    calf_target_upper_limit_rad: float | None = None
    calf_target_lower_limit_rad: float | None = None
    calf_target_penalty_weight: float = 0.0

    def __post_init__(self) -> None:
        """Validate optional cost-shaping parameters."""
        floors = self.hard_fk_clearance_floors_m
        if floors is not None and (
            len(floors) != 3 or any(not math.isfinite(v) or v < 0.0 for v in floors)
        ):
            raise ValueError("hard_fk_clearance_floors_m must hold 3 finite nonnegative values")
        for name in (
            "clearance_penalty_weight",
            "wheel_speed_cap_margin_rad_s",
            "touchdown_brake_deadband_m_s",
            "touchdown_spinout_deadband_m_s",
            "touchdown_first_contact_multiplier",
            "stance_max_command_m_s",
            "low_height_penalty_weight",
            "low_height_floor_m",
            "high_speed_impact_onset_m_s",
            "rear_calf_penalty_weight",
            "all_calf_stop_penalty_weight",
            "calf_target_penalty_weight",
        ):
            _require_nonnegative(name, getattr(self, name))
        if self.rear_calf_limit_rad is not None and not math.isfinite(self.rear_calf_limit_rad):
            raise ValueError("rear_calf_limit_rad must be finite")
        for lname in (
            "all_calf_upper_limit_rad",
            "all_calf_lower_limit_rad",
            "calf_target_upper_limit_rad",
            "calf_target_lower_limit_rad",
        ):
            val = getattr(self, lname)
            if val is not None and not math.isfinite(val):
                raise ValueError(f"{lname} must be finite")
        if (
            not math.isfinite(self.clearance_penalty_scale_m)
            or self.clearance_penalty_scale_m <= 0.0
        ):
            raise ValueError("clearance_penalty_scale_m must be finite and positive")
        if self.cot_taper_start_m_s is not None:
            if not 0.0 <= self.cot_taper_start_m_s < self.cot_taper_end_m_s < math.inf:
                raise ValueError("need 0 <= cot_taper_start_m_s < cot_taper_end_m_s")
            if not 0.0 <= self.cot_taper_min_scale <= 1.0:
                raise ValueError("cot_taper_min_scale must be in [0, 1]")
        if self.high_speed_impact_onset_m_s is not None and (
            not math.isfinite(self.high_speed_impact_threshold_g)
            or self.high_speed_impact_threshold_g < self.impact_threshold_g
        ):
            raise ValueError(
                "high_speed_impact_threshold_g must be finite and >= impact_threshold_g"
            )
