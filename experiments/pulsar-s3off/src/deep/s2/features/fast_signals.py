"""Read the policy-rate wheel signal available for the D91 event arm."""

from deep.s1.frame_layout import FRAME_SLICES, JOINT_SPEED_SCALE, WHEEL_JOINTS
from deep.s2.features.array_backend import FeatureArray


def wheel_speeds_rad_s(frames: FeatureArray) -> FeatureArray:
    """Return FL, FR, RL, RR speeds from float (..., frame channel) observations."""
    joint_speeds = frames[..., FRAME_SLICES["joint_speeds"]]
    return joint_speeds[..., list(WHEEL_JOINTS)] / JOINT_SPEED_SCALE
