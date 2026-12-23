"""S4 reward terms R1-R8 (Pipeline page s4-st-spec, section 2)."""

from deep.s4.rewards.config import NOMINAL_BASE_HEIGHT_M, RewardConfig
from deep.s4.rewards.lateral import heading_hold, sideways_tracking, turn_tracking
from deep.s4.rewards.pose import pose_tracking
from deep.s4.rewards.skating import (
    ALIVE_BONUS_TERM_NAME,
    HIGHSTRIDE_AIR_TIME_TERM_NAME,
    STANCE_RETRACT_TERM_NAME,
    WHEEL_PRESPIN_TERM_NAME,
    SkatingRewardConfig,
    alive_bonus,
    highstride_air_time,
    stance_retract_vel,
    wheel_prespin,
)
from deep.s4.rewards.tracking import (
    backward_tracking,
    forward_tracking,
    high_speed_bonus,
    progress,
    speed_kernel,
)

__all__ = [
    "ALIVE_BONUS_TERM_NAME",
    "HIGHSTRIDE_AIR_TIME_TERM_NAME",
    "NOMINAL_BASE_HEIGHT_M",
    "STANCE_RETRACT_TERM_NAME",
    "WHEEL_PRESPIN_TERM_NAME",
    "RewardConfig",
    "SkatingRewardConfig",
    "alive_bonus",
    "backward_tracking",
    "forward_tracking",
    "heading_hold",
    "high_speed_bonus",
    "highstride_air_time",
    "pose_tracking",
    "progress",
    "sideways_tracking",
    "speed_kernel",
    "stance_retract_vel",
    "turn_tracking",
    "wheel_prespin",
]
