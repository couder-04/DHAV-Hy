"""Configuration records of the S3 limiter.

Every value the design leaves open is a required field with no default
(common rules: never invent a design number). Defaults exist only where a
decision gives the value, and cite it.
"""

import math
from dataclasses import dataclass

from deep.leg_actuators import DEFAULT_LEG_ACTUATOR_LAW, LegActuatorLaw, check_leg_actuator_law
from deep.s0.physics import ROBOT_MASS_KG, WHEEL_RADIUS_M
from deep.s1.frame_layout import FRAME_PERIOD_S
from deep.s3.limiter.belief_layout import GAUSS_HEAD_COUNT

Triple = tuple[float, float, float]
Quad = tuple[float, float, float, float]


def dwell_ticks(duration_s: float, tick_s: float, *, strictly_longer: bool = False) -> int:
    """Count whole ticks needed to reach a duration, accounting for ratio roundoff."""
    ratio = duration_s / tick_s
    if strictly_longer:
        return math.floor(math.nextafter(ratio, math.inf)) + 1
    return math.ceil(math.nextafter(ratio, -math.inf))


@dataclass(frozen=True)
class DeclaredRange:
    """A8: the declared stick range, the only clamp applied to the stick (m/s, rad/s)."""

    vx_min_m_s: float
    vx_max_m_s: float
    vy_max_m_s: float
    wz_max_rad_s: float


@dataclass(frozen=True)
class BeliefBounds:
    """D38 careful bounds: mu -/+ k sigma per Gaussian head, then the ground-ahead drop.

    ``conformal_k`` has one entry per Gaussian head in ``GAUSS_HEAD_NAMES`` order,
    from split-conformal calibration (no default: it is measured).
    """

    conformal_k: tuple[float, ...]
    ground_ahead_drop: float = 0.5  # D38: Delta = 0.5 fixed for now (Worlds patches).

    def __post_init__(self) -> None:
        """Reject values that would break the limiter's shapes or rules."""
        if len(self.conformal_k) != GAUSS_HEAD_COUNT:
            raise ValueError(f"conformal_k needs {GAUSS_HEAD_COUNT} entries, one per Gaussian head")


@dataclass(frozen=True)
class StanceConfig:
    """CoM height and support distances (m) from ``deep.s3.geometry.at_stance`` (A2, D46)."""

    height_m: float
    front_distance_m: float
    rear_distance_m: float
    track_width_m: float


@dataclass(frozen=True)
class GovernorConfig:
    """A1 S-curve limits per axis (vx, vy, wz): m/s2, m/s2, rad/s2 and m/s3, m/s3, rad/s3."""

    accel_max: Triple
    jerk_max: Triple
    tick_s: float = FRAME_PERIOD_S  # 50 Hz policy tick (S1 frame layout).
    use_directional_rate_limits: bool = True


@dataclass(frozen=True)
class StandConfig:
    """A4 zero-command deadband per axis (m/s, m/s, rad/s)."""

    deadband: Triple


@dataclass(frozen=True)
class PushHoldConfig:
    """A7 short lower speed cap after S2's push_recent rises above a threshold."""

    probability_threshold: float
    hold_s: float
    speed_cap_m_s: float
    use_integer_ticks: bool = True


@dataclass(frozen=True)
class SafeModeConfig:
    """D49 safe mode: entry and exit thresholds and the careful values used inside it.

    ``spread_threshold`` has one entry per Gaussian head (same units as the head);
    use ``float('inf')`` for heads that must not trigger.
    """

    spread_threshold: tuple[float, ...]
    risk_dwell_s: float
    exit_fraction: float
    exit_dwell_s: float
    careful_grip: float
    speed_cap_m_s: float
    use_integer_ticks: bool = True

    def __post_init__(self) -> None:
        """Reject values that would break the limiter's shapes or rules."""
        if len(self.spread_threshold) != GAUSS_HEAD_COUNT:
            raise ValueError(f"spread_threshold needs {GAUSS_HEAD_COUNT} entries")
        if not 0 < self.exit_fraction <= 1:
            raise ValueError("exit_fraction must be in (0, 1] so exit is no easier than entry")
        if not self.risk_dwell_s >= 0 or not self.exit_dwell_s >= 0:
            raise ValueError("safe-mode dwell times must be non-negative")


@dataclass(frozen=True)
class TorqueMarginConfig:
    """R-c draft (D50): tau_lb = curve(|w|) x motor_lb x derating - friction_ub per group.

    Groups in ``TORQUE_GROUP_NAMES`` order (hip, thigh, calf, wheel).
    """

    derating: Quad
    friction_upper_nm: Quad


@dataclass(frozen=True)
class RiskSelectionConfig:
    """D34 candidate grid and the per-second risk budget eps (D44, value open)."""

    risk_budget_per_s: float
    candidate_count: int
    use_largest_admissible: bool = True

    def __post_init__(self) -> None:
        """Reject values that would break the limiter's shapes or rules."""
        if self.candidate_count < 2:
            raise ValueError("candidate_count must be at least 2 (standstill and full command)")


@dataclass(frozen=True)
class B0Formulas:
    """D109 (Q15-Q18) B0 additions to the envelope; each one is a later arm when data exists.

    ``LimiterConfig.b0 = None`` keeps the older envelope. ``torque_headroom_margin`` (A6) has
    no design value yet, so it is required.
    """

    torque_headroom_margin: float  # Q17 A6: cap where headroom_lb < margin (value open).
    robot_mass_kg: float = ROBOT_MASS_KG  # Q15 m: unloaded robot, dhav1w.xml (deep.s0.physics).
    wheel_radius_m: float = WHEEL_RADIUS_M  # Q17 A6 wheel speed -> vx (deep.s0.physics).
    reverse_cap_m_s: float = 2.0  # D109 Q17: reverse cap 2 m/s.
    lateral_cap_m_s: float = 1.5  # D109 Q17: vy cap 1.5 m/s (Worlds page 8 ranges).
    use_payload_height: bool = True  # D109 Q15: h' = (m h + m_p z_p) / (m + m_p).
    use_slope_pitch_terms: bool = True  # D109 Q16: g (l cos a / h - sin a), page s3-r10.
    use_side_slope_rollover: bool = True  # D109 Q16: g (w cos phi / (2 h) - sin phi).
    use_reachable_speed_cap: bool = True  # D109 Q17 A5: reachable speed = declared vx_max.
    use_torque_speed_cap: bool = True  # D109 Q17 A6: dyno curve + torque_headroom lb.
    use_root_sum_square_spread: bool = True  # D109 Q18: sigma' = sqrt(sigma^2 + spread^2).
    torque_speed_cap_floor_m_s: float = 0.0  # Safe floor on A6 vx cap (0 preserves legacy).
    bypass_torque_speed_cap: bool = False  # Explicit bypass switch for A6 cap.

    def __post_init__(self) -> None:
        """Reject values that would break the formulas."""
        if not 0 <= self.torque_headroom_margin < 1:
            raise ValueError("torque_headroom_margin must be in [0, 1)")
        if self.robot_mass_kg <= 0 or self.wheel_radius_m <= 0:
            raise ValueError("robot_mass_kg and wheel_radius_m must be positive")
        if self.reverse_cap_m_s < 0 or self.lateral_cap_m_s < 0:
            raise ValueError("reverse_cap_m_s and lateral_cap_m_s are magnitudes (>= 0)")
        if not math.isfinite(self.torque_speed_cap_floor_m_s) or (
            self.torque_speed_cap_floor_m_s < 0
        ):
            raise ValueError("torque_speed_cap_floor_m_s must be non-negative and finite")


@dataclass(frozen=True)
class LimiterConfig:
    """Everything the limiter needs. ``stop_distance_budget_m`` None turns R-b off (Q2 open)."""

    declared: DeclaredRange
    bounds: BeliefBounds
    stance: StanceConfig
    governor: GovernorConfig
    stand: StandConfig
    push_hold: PushHoldConfig
    safe_mode: SafeModeConfig
    torque_margin: TorqueMarginConfig
    risk_selection: RiskSelectionConfig
    lean_max_rad: float
    stop_distance_budget_m: float | None
    is_gravity_pitch_used: bool
    use_planar_command_speed: bool = True
    clamp_adverse_slope: bool = True
    b0: B0Formulas | None = None  # D109 Q15-Q18; None = the envelope before D109.
    leg_actuator_law: LegActuatorLaw = DEFAULT_LEG_ACTUATOR_LAW

    wheel_max_speed_rad_s: float | None = None
    # Optional non-zero floors to prevent over-clamping moving commands to u = [0, 0, 0] (P0-3).
    # All default to 0.0 so legacy configs and golden tests stay bit-identical.
    min_moving_vx_cap_m_s: float = 0.0
    min_accel_cap_m_s2: float = 0.0
    min_brake_cap_m_s2: float = 0.0
    min_vw_cap_m_s2: float = 0.0

    def __post_init__(self) -> None:
        """Validate the actuator and floor settings before scripting the limiter."""
        check_leg_actuator_law(self.leg_actuator_law)
        speed = self.wheel_max_speed_rad_s
        if speed is not None and (not math.isfinite(speed) or speed <= 0):
            raise ValueError("wheel_max_speed_rad_s must be positive and finite")
        for field_name, value in (
            ("min_moving_vx_cap_m_s", self.min_moving_vx_cap_m_s),
            ("min_accel_cap_m_s2", self.min_accel_cap_m_s2),
            ("min_brake_cap_m_s2", self.min_brake_cap_m_s2),
            ("min_vw_cap_m_s2", self.min_vw_cap_m_s2),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{field_name} must be non-negative and finite")
