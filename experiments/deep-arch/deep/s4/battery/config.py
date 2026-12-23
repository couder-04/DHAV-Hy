"""Configuration records of the S4 battery.

Every value the design leaves open is a required field with no default
(common rules: never invent a design number). Constants and defaults cite the
decision or source that gives them.
"""

import math
from dataclasses import dataclass
from typing import Literal

# D77: tracking floors per speed band, lower bound inclusive, upper exclusive (m/s).
SPEED_BANDS_M_S = ((0.0, 1.0), (1.0, 3.0), (3.0, 5.0), (5.0, 8.0), (8.0, 9.0), (9.0, float("inf")))
HIGH_COMMAND_START_M_S = 6.0  # D77: speed is maximised over 6 m/s ... vx_max
LONG_RUN_DURATION_S = 300.0  # D101: every arm gets a 5-minute continuous test
LONG_RUN_SCORE_WINDOW_S = 60.0  # D101: scored per minute
WIN_STANDARD_ERRORS = 2.0  # s4-plan-rule: an arm wins by more than 2 SE
DEFAULT_BASE_SEED = 313  # S3 paired-seed base (deep.s3.harness.grid.paired_seed)
WHEEL_RADIUS_M = 0.086  # Hardware wheel radius (m)
WHEEL_CAP_NEAR_MARGIN_RAD_S = 1.0  # Threshold below cap counted as "at cap" (rad/s)
DASH_DISTANCE_M = 100.0  # 100 m dash distance (m)
WHEEL_CAP_SET = "wheel_cap"
SCENARIO_SET_NAMES = ("d77", "long_run", "organiser_2026_11_30", WHEEL_CAP_SET)
WheelCapModel = Literal["target_clip", "clip", "torque_line"]
WheelSpeedGateMetric = Literal["actual", "motor_driven"]


def band_label(command_m_s: float) -> str:
    """Return the D77 band label ("0-1" ... "9+") of a command's absolute speed."""
    speed_m_s = abs(command_m_s)
    for lower_m_s, upper_m_s in SPEED_BANDS_M_S:
        if lower_m_s <= speed_m_s < upper_m_s:
            return (
                f"{lower_m_s:g}+" if upper_m_s == float("inf") else f"{lower_m_s:g}-{upper_m_s:g}"
            )
    raise ValueError(f"no D77 band holds {command_m_s} m/s")


BAND_LABELS = tuple(band_label(lower_m_s) for lower_m_s, _ in SPEED_BANDS_M_S)


def _check_positive_finite(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be positive and finite")


@dataclass(frozen=True, kw_only=True)
class CommandSegment:
    """One constant stick command of a scenario (vx, vy in m/s; yaw in rad/s)."""

    duration_s: float
    vx_m_s: float
    vy_m_s: float = 0.0
    yaw_rad_s: float = 0.0

    def __post_init__(self) -> None:
        """Reject empty segments."""
        if self.duration_s <= 0:
            raise ValueError("a command segment needs a positive duration")


@dataclass(frozen=True, kw_only=True)
class PushSpec:
    """A horizontal push on the base: force (N), direction, start after the command, duration."""

    force_n: float
    direction: Literal["forward", "sideways"]
    start_after_command_s: float
    duration_s: float


@dataclass(frozen=True, kw_only=True)
class RunTiming:
    """Script timing of every battery run (all open in the design: required)."""

    stand_s: float
    stop_ramp_m_s2: float
    standstill_s: float
    command_ramp_m_s2: float | None
    speed_window_skip_s: float
    measure_each_segment: bool = True


@dataclass(frozen=True, kw_only=True)
class WorldSettings:
    """World of every battery run: D109 Q29 nominal battery world by default."""

    grip: float = 0.8  # D109 Q29
    delay_level: Literal["zero", "nominal"] = "nominal"  # D109 Q29: delays at their middle
    is_fractional_observation_delay: bool = True  # False matches whole-tick evaluator timing.
    sensor_noise: Literal["off", "collection", "envsuite"] = "envsuite"  # D109 Q29
    is_command_clipped: bool = False  # D109 Q13
    wheel_speed_cap_rad_s: float | None = None
    wheel_cap_model: WheelCapModel = "target_clip"

    def __post_init__(self) -> None:
        """Reject invalid wheel speed caps."""
        if self.wheel_speed_cap_rad_s is not None:
            _check_positive_finite(self.wheel_speed_cap_rad_s, "wheel_speed_cap_rad_s")


@dataclass(frozen=True, kw_only=True)
class D77Scenarios:
    """Commands of the D77 part: band tracking, high speeds and the long run."""

    band_commands_m_s: tuple[float, ...]
    high_command_step_m_s: float
    command_duration_s: float
    long_run_pattern: tuple[CommandSegment, ...]


@dataclass(frozen=True, kw_only=True)
class WheelCapScenarios:
    """Configuration for the 33-35 rad/s wheel speed cap battery set.

    ``include_downhill_forward`` defaults to ``False`` (positive slope with
    negative ``vx`` fallback) until negative-slope terrain support is confirmed.
    """

    caps_rad_s: tuple[float, ...] = (33.0, 34.0, 35.0, 45.0)
    stress_cap_rad_s: float = 33.0
    reference_cap_rad_s: float = 45.0
    band_commands_m_s: tuple[float, ...] = (0.5, 2.0, 3.0, 4.0, 6.5, 8.5, 10.0)
    dash_command_m_s: float = 11.0
    dash_duration_s: float = 20.0
    command_duration_s: float = 6.0
    include_downhill_forward: bool = False
    include_long_run: bool = False
    wheel_cap_model: WheelCapModel = "target_clip"

    def __post_init__(self) -> None:
        """Validate caps and positive durations."""
        if not self.caps_rad_s:
            raise ValueError("caps_rad_s must be non-empty")
        for cap_rad_s in self.caps_rad_s:
            _check_positive_finite(cap_rad_s, "caps_rad_s entry")
        _check_positive_finite(self.stress_cap_rad_s, "stress_cap_rad_s")
        _check_positive_finite(self.reference_cap_rad_s, "reference_cap_rad_s")
        _check_positive_finite(self.dash_duration_s, "dash_duration_s")
        _check_positive_finite(self.command_duration_s, "command_duration_s")


@dataclass(frozen=True, kw_only=True)
class OrganiserFallRule:
    """The public evaluator's run rule (D109 Q28, eval_policy_dhav1w.py)."""

    discard_s: float = 2.5  # D109 Q28: first 2.5 s of each command discarded
    upright_gravity_z: float = math.sqrt(1.0 - 0.9**2)  # evaluator: sin(tilt) < 0.9
    upright_fraction_min: float = 0.95  # D109 Q28
    mean_height_min_m: float = 0.1  # D109 Q28


@dataclass(frozen=True, kw_only=True)
class OrganiserScenarios:
    """The organisers' 30 Nov scenario set (D109 Q28 where it gives a value)."""

    pushes: tuple[PushSpec, ...]
    command_duration_s: float = 6.0  # D109 Q28: 6 s per command
    near_miss_clearance_m: float = 0.03  # organisers' feedback 30 Nov: "near misses < 0.03 m"
    count_harness_falls: bool = True
    add_both_pushes_run: bool = False  # D109 Q28 sets True (old default kept)
    both_pushes_gap_s: float = 2.0  # D109 Q28
    fall_rule: OrganiserFallRule | None = None  # D109 Q28 sets OrganiserFallRule()


@dataclass(frozen=True, kw_only=True)
class ScoreRules:
    """D77 gate, floors and speed score; wheel-cap gate is off by default."""

    tilt_limit_rad: float
    is_self_contact_gated: bool
    are_lines_gated: bool
    band_vx_error_max_m_s: dict[str, float]
    metric_max: dict[str, float]
    score_order: Literal["weighted", "mean_speed_then_top_speed"] = "weighted"
    top_speed_weight: float | None = None
    mean_speed_weight: float | None = None
    wheel_speed_gate_rad_s: float | None = None
    is_wheel_speed_gated: bool = False
    wheel_speed_gate_tolerance_rad_s: float = 0.0
    wheel_speed_gate_metric: WheelSpeedGateMetric = "actual"
    is_organiser_fall_gated: bool = False

    def __post_init__(self) -> None:
        """Reject unknown band labels, invalid wheel gate settings, or missing weights."""
        unknown = set(self.band_vx_error_max_m_s) - set(BAND_LABELS)
        if unknown:
            raise ValueError(f"unknown D77 bands {sorted(unknown)}; use {BAND_LABELS}")
        if self.wheel_speed_gate_rad_s is not None:
            _check_positive_finite(self.wheel_speed_gate_rad_s, "wheel_speed_gate_rad_s")
        tol_rad_s = self.wheel_speed_gate_tolerance_rad_s
        if not math.isfinite(tol_rad_s) or tol_rad_s < 0.0:
            raise ValueError("wheel_speed_gate_tolerance_rad_s must be non-negative and finite")
        has_weights = self.top_speed_weight is not None and self.mean_speed_weight is not None
        if self.score_order == "weighted" and not has_weights:
            raise ValueError("a weighted score needs top_speed_weight and mean_speed_weight")


@dataclass(frozen=True, kw_only=True)
class CompareRules:
    """Win-rule settings: the bootstrap is open in the design, so both values are required."""

    bootstrap_count: int
    bootstrap_seed: int
    standard_errors: float = WIN_STANDARD_ERRORS
    win_rule: Literal["per_seed_bootstrap", "both_reported"] = "both_reported"

    def __post_init__(self) -> None:
        """Require enough bootstrap draws for a sample standard deviation."""
        if self.bootstrap_count < 2:
            raise ValueError("bootstrap_count must be at least two")


@dataclass(frozen=True, kw_only=True)
class BatteryConfig:
    """Everything one battery run needs."""

    timing: RunTiming
    world: WorldSettings
    d77: D77Scenarios
    organiser: OrganiserScenarios
    score: ScoreRules
    compare: CompareRules
    episode_seed_count: int
    line_seed_count: int
    scenario_sets: tuple[str, ...]
    base_seed: int = DEFAULT_BASE_SEED
    wheel_target_clip_rad_s: float | None = None
    wheel_cap: WheelCapScenarios | None = None
    save_trace_kinds: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Reject unknown scenario sets, invalid wheel clips, and empty seed counts."""
        if self.wheel_target_clip_rad_s is not None:
            _check_positive_finite(self.wheel_target_clip_rad_s, "wheel_target_clip_rad_s")
        unknown = set(self.scenario_sets) - set(SCENARIO_SET_NAMES)
        if unknown:
            raise ValueError(f"unknown scenario sets {sorted(unknown)}")
        if self.episode_seed_count < 1 or self.line_seed_count < 0:
            raise ValueError("episode_seed_count must be >= 1 and line_seed_count >= 0")
