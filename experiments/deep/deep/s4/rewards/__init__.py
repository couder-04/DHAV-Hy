"""S4 reward terms R1-R8 (Pipeline page s4-st-spec, section 2)."""

from deep.s4.rewards.config import NOMINAL_BASE_HEIGHT_M, RewardConfig
from deep.s4.rewards.lateral import heading_hold, sideways_tracking, turn_tracking
from deep.s4.rewards.pose import pose_tracking
from deep.s4.rewards.tracking import (
    backward_tracking,
    forward_tracking,
    high_speed_bonus,
    progress,
    speed_kernel,
)

__all__ = [
    "NOMINAL_BASE_HEIGHT_M",
    "RewardConfig",
    "backward_tracking",
    "forward_tracking",
    "heading_hold",
    "high_speed_bonus",
    "pose_tracking",
    "progress",
    "sideways_tracking",
    "speed_kernel",
    "turn_tracking",
]
