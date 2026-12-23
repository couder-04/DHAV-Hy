"""Configuration records of the S3 limiter.

Every value the design leaves open is a required field with no default
(common rules: never invent a design number). Defaults exist only where a
decision gives the value, and cite it.
"""

from dataclasses import dataclass

from deep.s1.frame_layout import FRAME_PERIOD_S
from deep.s3.limiter.belief_layout import GAUSS_HEAD_COUNT

Triple = tuple[float, float, float]
Quad = tuple[float, float, float, float]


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

    def __post_init__(self) -> None:
        """Reject values that would break the limiter's shapes or rules."""
        if len(self.spread_threshold) != GAUSS_HEAD_COUNT:
            raise ValueError(f"spread_threshold needs {GAUSS_HEAD_COUNT} entries")
        if not 0 < self.exit_fraction <= 1:
            raise ValueError("exit_fraction must be in (0, 1] so exit is no easier than entry")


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

    def __post_init__(self) -> None:
        """Reject values that would break the limiter's shapes or rules."""
        if self.candidate_count < 2:
            raise ValueError("candidate_count must be at least 2 (standstill and full command)")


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
