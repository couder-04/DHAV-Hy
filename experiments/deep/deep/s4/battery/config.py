"""Configuration records of the S4 battery.

Every value the design leaves open is a required field with no default
(common rules: never invent a design number). Constants and defaults cite the
decision or source that gives them.
"""

from dataclasses import dataclass
from typing import Literal

# D77: tracking floors per speed band, lower bound inclusive, upper exclusive (m/s).
SPEED_BANDS_M_S = ((0.0, 1.0), (1.0, 3.0), (3.0, 5.0), (5.0, 8.0), (8.0, 9.0), (9.0, float("inf")))
HIGH_COMMAND_START_M_S = 6.0  # D77: speed is maximised over 6 m/s ... vx_max
LONG_RUN_DURATION_S = 300.0  # D101: every arm gets a 5-minute continuous test
LONG_RUN_SCORE_WINDOW_S = 60.0  # D101: scored per minute
WIN_STANDARD_ERRORS = 2.0  # s4-plan-rule: an arm wins by more than 2 SE
DEFAULT_BASE_SEED = 313  # S3 paired-seed base (deep.s3.harness.grid.paired_seed)
SCENARIO_SET_NAMES = ("d77", "long_run", "organiser_2026_11_30")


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


@dataclass(frozen=True, kw_only=True)
class CommandSegment:
    """One constant stick command of a scenario (m/s, rad/s) held for ``duration_s``."""

    duration_s: float
    vx_m_s: float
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
    """Script timing of every battery run (all open in the design: required).

    ``command_ramp_m_s2`` None steps the stick to each segment's value;
    ``speed_window_skip_s`` is skipped after each command change before
    delivered speed and tracking error are measured.
    """

    stand_s: float
    stop_ramp_m_s2: float
    standstill_s: float
    command_ramp_m_s2: float | None
    speed_window_skip_s: float


@dataclass(frozen=True, kw_only=True)
class WorldSettings:
    """World of every battery run (required: the organisers' values are not known)."""

    grip: float
    delay_level: Literal["zero", "nominal"]
    sensor_noise: Literal["off", "collection", "envsuite"]
    is_command_clipped: bool


@dataclass(frozen=True, kw_only=True)
class D77Scenarios:
    """Commands of the D77 part: band tracking, high speeds and the long run."""

    band_commands_m_s: tuple[float, ...]
    high_command_step_m_s: float
    command_duration_s: float
    long_run_pattern: tuple[CommandSegment, ...]


@dataclass(frozen=True, kw_only=True)
class OrganiserScenarios:
    """Open values of the organisers' 30 Nov scenario set (not given in their feedback)."""

    command_duration_s: float
    pushes: tuple[PushSpec, ...]
    near_miss_clearance_m: float = 0.03  # organisers' feedback 30 Nov: "near misses < 0.03 m"


@dataclass(frozen=True, kw_only=True)
class ScoreRules:
    """D77 gate, floors and speed score; floor values are open (D77), so all are required.

    ``band_vx_error_max_m_s`` maps a band label to the largest allowed vx RMS
    error; ``metric_max`` maps a run metric name to its largest allowed value
    over the D77 runs. ``top_speed_weight`` and ``mean_speed_weight`` combine
    D77's two speed terms into the score that the win rule compares.
    """

    tilt_limit_rad: float
    is_self_contact_gated: bool
    are_lines_gated: bool
    band_vx_error_max_m_s: dict[str, float]
    metric_max: dict[str, float]
    top_speed_weight: float
    mean_speed_weight: float

    def __post_init__(self) -> None:
        """Reject unknown band labels."""
        unknown = set(self.band_vx_error_max_m_s) - set(BAND_LABELS)
        if unknown:
            raise ValueError(f"unknown D77 bands {sorted(unknown)}; use {BAND_LABELS}")


@dataclass(frozen=True, kw_only=True)
class CompareRules:
    """Win-rule settings: the bootstrap is open in the design, so both values are required."""

    bootstrap_count: int
    bootstrap_seed: int
    standard_errors: float = WIN_STANDARD_ERRORS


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

    def __post_init__(self) -> None:
        """Reject unknown scenario sets and empty seed counts."""
        unknown = set(self.scenario_sets) - set(SCENARIO_SET_NAMES)
        if unknown:
            raise ValueError(f"unknown scenario sets {sorted(unknown)}")
        if self.episode_seed_count < 1 or self.line_seed_count < 0:
            raise ValueError("episode_seed_count must be >= 1 and line_seed_count >= 0")
