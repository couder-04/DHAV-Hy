"""Define the evaluator's 60-channel observation and its encoded scales."""

FRAME_PERIOD_S = 0.02
FRAME_SIZE = 60

FRAME_SLICES = {
    "command": slice(0, 3),  # Forward, sideways, and yaw rate (m/s, m/s, rad/s).
    "body_rate": slice(3, 6),
    "gravity_body_frame": slice(6, 9),  # Unit vector pointing down.
    "joint_positions": slice(9, 25),  # Radians from stance, with wheel angles zeroed.
    "joint_speeds": slice(25, 41),
    "last_action": slice(41, 57),
    "pose_command": slice(57, 60),  # Height, pitch, and roll (m, rad, rad).
}
COMMAND_COLUMNS = (*range(0, 3), *range(57, 60))

BODY_RATE_SCALE = 0.25  # Applied to body angular rates in rad/s.
JOINT_SPEED_SCALE = 0.05  # Applied to joint speeds in rad/s.
KNEE_JOINTS = (2, 6, 10, 14)
WHEEL_JOINTS = (3, 7, 11, 15)
FADE_BANK_S = tuple(0.1 * 2**fade_index for fade_index in range(7))
