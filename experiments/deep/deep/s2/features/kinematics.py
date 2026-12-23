"""Derive longitudinal speed, slip and wheel-height differences from seen joints."""

from deep.s1.frame_layout import FRAME_SLICES, JOINT_SPEED_SCALE
from deep.s2.baselines import (
    CALF_LENGTH_M,
    CALF_REST_ANGLES_RAD,
    THIGH_LENGTH_M,
    THIGH_REST_ANGLES_RAD,
    WHEEL_RADIUS_M,
)
from deep.s2.features.array_backend import ArrayBackend, FeatureArray

# DHAV1W joint origins from dhav1w_rl.urdf, in FL, FR, RL, RR order.
HIP_FORWARD_M = (0.2235, 0.2235, -0.2235, -0.2235)
SIDE_SIGNS = (1, -1, 1, -1)
HIP_LATERAL_M = 0.0535
THIGH_LATERAL_M = 0.09435
WHEEL_LATERAL_M = 0.04596966
WHEEL_BELOW_CALF_M = 0.22088353


def physics_inputs(frames: FeatureArray, backend: ArrayBackend) -> FeatureArray:
    """Return floating (..., 10) extras from held frames (..., 60).

    The columns are four leg speeds and four slips (m/s), followed by the
    front-minus-rear and left-minus-right low wheel height differences (m).
    """
    joint_shape = frames.shape[:-1] + (4, 4)
    poses_rad = frames[..., FRAME_SLICES["joint_positions"]].reshape(joint_shape)
    speeds_rad_s = (
        frames[..., FRAME_SLICES["joint_speeds"]].reshape(joint_shape) / JOINT_SPEED_SCALE
    )
    thigh_rad, calf_rad = poses_rad[..., 1], poses_rad[..., 2]
    thigh_speed_rad_s, calf_speed_rad_s = speeds_rad_s[..., 1], speeds_rad_s[..., 2]
    # Positive leg pitch moves the wheel backward relative to the base, making its
    # compensating base-speed term positive, like the forward rolling contribution.
    rim_m_s = WHEEL_RADIUS_M * speeds_rad_s[..., 3]
    leg_m_s = (
        rim_m_s
        + THIGH_LENGTH_M * backend.cosine(thigh_rad) * thigh_speed_rad_s
        + CALF_LENGTH_M
        * backend.cosine(thigh_rad + calf_rad)
        * (thigh_speed_rad_s + calf_speed_rad_s)
    )
    slip_m_s = rim_m_s - backend.max_channel(leg_m_s)[..., None]
    gravity = frames[..., FRAME_SLICES["gravity_body_frame"]]
    wheel_down_m = _wheel_down_m(poses_rad, gravity, backend)
    # Maximum down projection is the minimum height in each pair.
    front_m = backend.maximum(wheel_down_m[..., 0], wheel_down_m[..., 1])
    rear_m = backend.maximum(wheel_down_m[..., 2], wheel_down_m[..., 3])
    left_m = backend.maximum(wheel_down_m[..., 0], wheel_down_m[..., 2])
    right_m = backend.maximum(wheel_down_m[..., 1], wheel_down_m[..., 3])
    return backend.concatenate(
        [leg_m_s, slip_m_s, (rear_m - front_m)[..., None], (right_m - left_m)[..., None]]
    )


def _wheel_down_m(
    poses_rad: FeatureArray, gravity: FeatureArray, backend: ArrayBackend
) -> FeatureArray:
    """Project four wheel-centre positions (m) onto the observed down unit vector."""
    hip_rad = poses_rad[..., 0]
    thigh_rad = poses_rad[..., 1] + backend.constant_like(THIGH_REST_ANGLES_RAD, poses_rad)
    calf_rad = poses_rad[..., 2] + backend.constant_like(CALF_REST_ANGLES_RAD, poses_rad)
    leg_forward_m = -THIGH_LENGTH_M * backend.sine(thigh_rad) - WHEEL_BELOW_CALF_M * backend.sine(
        thigh_rad + calf_rad
    )
    leg_up_m = -THIGH_LENGTH_M * backend.cosine(thigh_rad) - WHEEL_BELOW_CALF_M * backend.cosine(
        thigh_rad + calf_rad
    )
    side = backend.constant_like(SIDE_SIGNS, poses_rad)
    leg_lateral_m = side * (THIGH_LATERAL_M + WHEEL_LATERAL_M)
    hip_sine, hip_cosine = backend.sine(hip_rad), backend.cosine(hip_rad)
    forward_m = backend.constant_like(HIP_FORWARD_M, poses_rad) + leg_forward_m
    lateral_m = side * HIP_LATERAL_M + hip_cosine * leg_lateral_m - hip_sine * leg_up_m
    up_m = hip_sine * leg_lateral_m + hip_cosine * leg_up_m
    return forward_m * gravity[..., 0:1] + lateral_m * gravity[..., 1:2] + up_m * gravity[..., 2:3]
