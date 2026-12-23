"""Settings of the S4 joystick command draw (M1.6; Pipeline pages s4-st-6, s4-st-spec 5).

Ranges the design gives are defaults with their source; shares and timings it leaves open
are required.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass

from deep.s4.commands.bands import SPEED_BAND_COUNT

COMMAND_KINDS = ("forward", "reverse", "standstill")


@dataclass(frozen=True, kw_only=True)
class CommandConfig:
    """How commands are drawn per robot.

    Attributes
    ----------
    top_speed_m_s : float
        Upper edge of the "9+" band (D77 gives none). Required; the organisers test flat
        commands up to +11 m/s (feedback 30 Nov).
    band_weights : tuple[float, ...]
        Relative share of each D77 band among forward commands (6 values). Required.
    kind_shares : Mapping[str, float]
        Shares of "forward", "reverse", "standstill" commands (sum 1). Required.
    sideways_share, turn_share, pose_share : float
        Probability that a draw has a non-zero vy, wz, pose command. Required.
    pose_margin_fraction : float
        Training pose range = declared range x (1 + margin) (D88 draft 10 %). Required.
    resample_interval_s : tuple[float, float]
        Time between command changes, drawn uniformly (Worlds page 8: 2-6 s, open). Required.
    ramp_share : float
        Share of command changes that ramp instead of stepping. Required.
    ramp_rate_m_s2 : float
        Speed change rate of a ramp. Required.
    is_capped_by_world : bool
        Clip forward speeds to v_max(w) (s4-st-6: commands inside what the world allows).
        Required.
    is_ramp_enabled : bool
        When True, ``ramp_share`` of newly drawn commands ramp their vx toward the target at
        ``ramp_rate_m_s2`` while the rest step immediately. Default False keeps stepping all.
    """

    top_speed_m_s: float
    band_weights: tuple[float, ...]
    kind_shares: Mapping[str, float]
    sideways_share: float
    turn_share: float
    pose_share: float
    pose_margin_fraction: float
    resample_interval_s: tuple[float, float]
    ramp_share: float
    ramp_rate_m_s2: float
    is_capped_by_world: bool
    reverse_range_m_s: tuple[float, float] = (-2.0, 0.0)  # s4-st-spec coverage matrix
    sideways_limit_m_s: float = 1.5  # s4-st-spec coverage matrix: +-1.5
    turn_limit_rad_s: float = 2.0  # s4-st-spec coverage matrix: +-2.0
    pose_height_range_m: tuple[float, float] = (-0.30, 0.05)  # D88
    pose_pitch_limit_rad: float = 0.30  # D88
    pose_roll_limit_rad: float = 0.20  # D88
    heading_driver_share: float = 0.5  # s4-st-spec R7: half the robots
    heading_driver_gain_per_s: float = 0.5  # s4-st-spec R7: c_z = 0.5 (psi_target - psi)
    restrict_heading_driver: bool = True
    is_ramp_enabled: bool = False
    initial_standstill_share: float = 0.0
    initial_standstill_s: tuple[float, float] = (2.0, 3.5)

    def __post_init__(self) -> None:
        """Check the band weights and kind shares."""
        if len(self.band_weights) != SPEED_BAND_COUNT or min(self.band_weights) < 0:
            raise ValueError(f"band_weights needs {SPEED_BAND_COUNT} non-negative values")
        if set(self.kind_shares) != set(COMMAND_KINDS):
            raise ValueError(f"kind_shares needs exactly {COMMAND_KINDS}")
        if (
            not all(0.0 <= share <= 1.0 for share in self.kind_shares.values())
            or abs(sum(self.kind_shares.values()) - 1.0) > 1e-9
        ):
            raise ValueError("kind_shares must be non-negative and sum to 1")
        if self.is_ramp_enabled:
            if not 0.0 <= self.ramp_share <= 1.0:
                raise ValueError("ramp_share must be in [0, 1]")
            if not math.isfinite(self.ramp_rate_m_s2) or self.ramp_rate_m_s2 <= 0.0:
                raise ValueError("ramp_rate_m_s2 must be finite and positive")
        if not 0.0 <= self.initial_standstill_share <= 1.0:
            raise ValueError("initial_standstill_share must be in [0, 1]")
        low_s, high_s = self.initial_standstill_s
        if not (math.isfinite(low_s) and math.isfinite(high_s) and 0.0 < low_s <= high_s):
            raise ValueError("initial_standstill_s must be finite with 0 < low <= high")
