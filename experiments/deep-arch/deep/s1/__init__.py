"""Build sensor history from the evaluator's 60-channel frames.

Frames arrive every 20 ms. The output combines recent raw rows (F1),
thinned older rows (F2), and faded averages (F3), with optional count
and real-row mask columns. PhysicsCalibration configures the derived
channels, and HistoryConfig and a fill strategy configure LayeredHistory.

    channels = frame_channels(episode_frames)
    config = HistoryConfig(include_mask=True)
    features = history_features(channels, config, CopyFill())
"""

from deep.s1.fills import (
    FILLS,
    CopyFill,
    FillStatistics,
    HistoryFill,
    MeanFill,
    RandomFill,
    ZeroFill,
)
from deep.s1.frame_layout import (
    BODY_RATE_SCALE,
    COMMAND_COLUMNS,
    FADE_BANK_S,
    FRAME_PERIOD_S,
    FRAME_SIZE,
    FRAME_SLICES,
    JOINT_SPEED_SCALE,
    KNEE_JOINTS,
    WHEEL_JOINTS,
)
from deep.s1.history import (
    HistoryConfig,
    LayeredHistory,
    episode_started,
    history_features,
    history_fill,
    layer_columns,
)
from deep.s1.physics_channels import (
    PHYSICS_CHANNEL_COUNT,
    PhysicsCalibration,
    channel_count,
    frame_channels,
    physics_channels,
    roll_from_gravity_rad,
)

__all__ = [
    "BODY_RATE_SCALE",
    "COMMAND_COLUMNS",
    "FADE_BANK_S",
    "FILLS",
    "FRAME_PERIOD_S",
    "FRAME_SIZE",
    "FRAME_SLICES",
    "JOINT_SPEED_SCALE",
    "KNEE_JOINTS",
    "PHYSICS_CHANNEL_COUNT",
    "WHEEL_JOINTS",
    "CopyFill",
    "FillStatistics",
    "HistoryConfig",
    "HistoryFill",
    "LayeredHistory",
    "MeanFill",
    "PhysicsCalibration",
    "RandomFill",
    "ZeroFill",
    "channel_count",
    "episode_started",
    "frame_channels",
    "history_features",
    "history_fill",
    "layer_columns",
    "physics_channels",
    "roll_from_gravity_rad",
]
