"""Shape parameters of the reward terms R1-R8 (Pipeline page s4-st-spec, section 2).

Numbers the spec gives are defaults with their source; numbers it leaves open are required.
Term weights are not here: they belong to the advantage mix (`deep.s4.ppo.config`).
"""

from dataclasses import dataclass

NOMINAL_BASE_HEIGHT_M = 0.440  # D88: pose height offsets are measured from this


@dataclass(frozen=True, kw_only=True)
class RewardConfig:
    """Kernel widths, gates and onsets of R1-R8.

    Attributes
    ----------
    heading_sigma_rad : float
        R7 width sigma of 1 - exp(-dpsi^2 / sigma^2). Required: the spec gives no value.
    pose_height_sigma_m, pose_pitch_sigma_rad, pose_roll_sigma_rad : float
        R8 kernel widths. Required: the spec gives no value.
    """

    heading_sigma_rad: float
    pose_height_sigma_m: float
    pose_pitch_sigma_rad: float
    pose_roll_sigma_rad: float
    tracking_sigma_m_s: float = 0.2  # s4-st-spec R1: exp(-e^2 / 0.2^2)
    tracking_tail_weight: float = 0.5  # s4-st-spec R1: + 0.5 max(0, 1 - |e| / 2)
    tracking_tail_width_m_s: float = 2.0  # s4-st-spec R1
    progress_min_command_m_s: float = 1.0  # s4-st-spec R2: 1[c_x >= 1]
    progress_floor_m_s: float = -1.0  # s4-st-spec R2: clip(v_x, -1, c_x)
    progress_normaliser_floor_m_s: float = 1.0  # s4-st-spec R2: / max(c_x, 1)
    high_speed_onset_m_s: float = 5.5  # s4-st-spec R3: max(0, min(v, c, v_max) - 5.5)^2
    turn_active_threshold: float = 0.08  # s4-st-spec R5, R6, R7: |c| >= 0.08
    narrow_kernel_width: float = 0.25  # s4-st-spec R5: 0.6 exp(-e^2 / 0.25^2)
    narrow_kernel_weight: float = 0.6
    wide_kernel_width: float = 0.7  # s4-st-spec R5: 0.4 exp(-e^2 / 0.7^2)
    wide_kernel_weight: float = 0.4
    lateral_progress_weight: float = 1.2  # s4-st-spec R5: + 1.2 clip(progress)
    nominal_base_height_m: float = NOMINAL_BASE_HEIGHT_M
    require_positive_forward_command: bool = False

    def __post_init__(self) -> None:
        """Reject kernel widths that would divide by zero."""
        widths = (
            self.heading_sigma_rad,
            self.pose_height_sigma_m,
            self.pose_pitch_sigma_rad,
            self.pose_roll_sigma_rad,
            self.tracking_sigma_m_s,
            self.tracking_tail_width_m_s,
            self.narrow_kernel_width,
            self.wide_kernel_width,
        )
        if min(widths) <= 0:
            raise ValueError("reward kernel widths must be positive")
