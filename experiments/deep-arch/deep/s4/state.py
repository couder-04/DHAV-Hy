"""One policy tick of batched robot state, the single input of every S4 reward and cost term.

The environment (mjlab on a GPU, or a toy model on the CPU) fills an `S4StepState` each tick;
rewards, costs, the test battery and the critic's privileged inputs only read it. Every tensor
has the environment count ``num_envs`` as its leading axis. Joint axes follow the policy order
of the evaluator: FL, FR, RL, RR legs, each hip, thigh, calf, wheel (16 joints).
"""

from dataclasses import dataclass, fields

import torch
from torch import Tensor

from deep.data.collection.actuators import HIP_THIGH_INDICES, KNEE_INDICES
from deep.s1.frame_layout import WHEEL_JOINTS

JOINT_COUNT = 16
WHEEL_COUNT = 4
LEG_BODY_COUNT = 12  # hip, thigh, calf per leg: the D69 leg-hit body list
FK_CLEARANCE_NAMES = ("knee", "same_side", "left_right")  # s4-st-spec C2, in this order
LEG_JOINT_INDICES = tuple(sorted(HIP_THIGH_INDICES + KNEE_INDICES))
HIP_JOINT_INDICES = (0, 4, 8, 12)
THIGH_JOINT_INDICES = (1, 5, 9, 13)
WHEEL_JOINT_INDICES = tuple(WHEEL_JOINTS)

# Trailing shape of every field; () is a per-environment scalar.
FIELD_SHAPES: dict[str, tuple[int, ...]] = {
    "base_linear_velocity_body_m_s": (3,),
    "base_angular_velocity_body_rad_s": (3,),
    "gravity_body_frame": (3,),
    "base_height_m": (),
    "base_linear_acceleration_body_m_s2": (3,),
    "previous_base_linear_acceleration_body_m_s2": (3,),
    "heading_error_rad": (),
    "joint_positions_rad": (JOINT_COUNT,),
    "joint_velocities_rad_s": (JOINT_COUNT,),
    "joint_accelerations_rad_s2": (JOINT_COUNT,),
    "applied_torques_nm": (JOINT_COUNT,),
    "torque_lower_limits_nm": (JOINT_COUNT,),
    "torque_upper_limits_nm": (JOINT_COUNT,),
    "torque_overload_run_s": (JOINT_COUNT,),
    "actions": (JOINT_COUNT,),
    "previous_actions": (JOINT_COUNT,),
    "previous_previous_actions": (JOINT_COUNT,),
    "action_std": (JOINT_COUNT,),
    "velocity_commands": (3,),
    "pose_commands": (3,),
    "is_command_ramping": (),
    "wheel_contacts": (WHEEL_COUNT,),
    "wheel_is_first_contact": (WHEEL_COUNT,),
    "wheel_is_first_air": (WHEEL_COUNT,),
    "wheel_last_stance_s": (WHEEL_COUNT,),
    "wheel_contact_slip_m_s": (WHEEL_COUNT,),
    "leg_floor_contacts": (LEG_BODY_COUNT,),
    "self_contact_counts": (),
    "self_contact_max_force_n": (),
    "min_self_clearance_m": (),
    "fk_clearances_m": (len(FK_CLEARANCE_NAMES),),
    "max_speed_m_s": (),
    "total_mass_kg": (),
    "episode_time_s": (),
    "speed_band_index": (),
    "policy_period_s": (),
    "wheel_speed_cap_rad_s": (WHEEL_COUNT,),
    "wheel_last_air_s": (WHEEL_COUNT,),
}


@dataclass(frozen=True)
class DeepakMk9Geometry:
    """Per-robot geometry and wheel velocities used by the MK9 reward.

    Attributes
    ----------
    knee_clearances_m : Tensor
        Four calf-link heights above their local ground (m), in policy leg order.
    same_side_clearances_m, left_right_clearances_m : Tensor
        Two 3D wheel-centre separations (m) per robot, by side and axle respectively.
    rear_wheel_forward_from_hip_m : Tensor
        Two rear wheel-centre offsets from their hips along body X (m).
    wheel_longitudinal_slip_m_s, wheel_lateral_velocity_m_s : Tensor
        Four yaw-aligned wheel-centre velocities (m/s), with signed rim speed
        subtracted from the longitudinal component.
    """

    knee_clearances_m: Tensor
    same_side_clearances_m: Tensor
    left_right_clearances_m: Tensor
    rear_wheel_forward_from_hip_m: Tensor
    wheel_longitudinal_slip_m_s: Tensor
    wheel_lateral_velocity_m_s: Tensor


@dataclass(frozen=True)
class DeepakMk9State:
    """MK9 measurements and history, present only for the experimental reward.

    Attributes
    ----------
    geometry : DeepakMk9Geometry
        Geometry and wheel velocities for this tick.
    heading_error_rad : Tensor
        Yaw relative to the straight-command reference, in rad.
    saturation_run_ticks : Tensor
        Consecutive ticks above 0.8 of available torque, for all 16 joints.
    """

    geometry: DeepakMk9Geometry
    heading_error_rad: Tensor
    saturation_run_ticks: Tensor


@dataclass(frozen=True)
class S4StepState:
    """Batched state of one policy tick (tensors on one device, ``num_envs`` leading).

    Attributes
    ----------
    base_linear_velocity_body_m_s, base_angular_velocity_body_rad_s : Tensor
        float32 (num_envs, 3): true base velocity in the body frame (m/s, rad/s).
    gravity_body_frame : Tensor
        float32 (num_envs, 3): unit vector pointing down, in the body frame.
    base_height_m : Tensor
        float32 (num_envs,): base height above the terrain under it (m).
    base_linear_acceleration_body_m_s2, previous_base_linear_acceleration_body_m_s2 : Tensor
        float32 (num_envs, 3): base acceleration this tick and the tick before (m/s^2).
    heading_error_rad : Tensor
        float32 (num_envs,): wrapped heading target minus heading (rad).
    joint_positions_rad, joint_velocities_rad_s, joint_accelerations_rad_s2 : Tensor
        float32 (num_envs, 16), policy order (rad, rad/s, rad/s^2).
    applied_torques_nm, torque_lower_limits_nm, torque_upper_limits_nm : Tensor
        float32 (num_envs, 16): applied torque and the motor limits at the current speed (N m).
    torque_overload_run_s : Tensor
        float32 (num_envs, 16): time each joint has stayed above the C3 overload line (s).
    actions, previous_actions, previous_previous_actions : Tensor
        float32 (num_envs, 16): policy actions at ticks t, t-1, t-2 (action units).
    action_std : Tensor
        float32 (num_envs, 16): action spread of the policy in action units (C13, G21).
    velocity_commands : Tensor
        float32 (num_envs, 3): governed command vx, vy (m/s), wz (rad/s).
    pose_commands : Tensor
        float32 (num_envs, 3): height offset from nominal (m), pitch, roll (rad) (D88).
    is_command_ramping : Tensor
        bool (num_envs,): the command is in a launch or brake ramp (C7 phase).
    wheel_contacts, wheel_is_first_contact, wheel_is_first_air : Tensor
        bool (num_envs, 4): wheel on the ground, touched down this tick, lifted off this tick.
    wheel_last_stance_s : Tensor
        float32 (num_envs, 4): length of the stance that ended or runs now (s).
    wheel_contact_slip_m_s : Tensor
        float32 (num_envs, 4): contact slip |omega r - v_c| (m/s), 0 in the air.
    leg_floor_contacts : Tensor
        bool (num_envs, 12): hip, thigh, calf of each leg touching the floor (D69).
    self_contact_counts : Tensor
        int64 (num_envs,): robot-on-robot geom contacts this tick (organisers' self-contact).
    self_contact_max_force_n : Tensor
        float32 (num_envs,): largest self-contact normal force (N).
    min_self_clearance_m : Tensor
        float32 (num_envs,): smallest cross-leg and trunk-to-lower-leg distance (m).
    fk_clearances_m : Tensor
        float32 (num_envs, 3): forward-kinematics clearances in `FK_CLEARANCE_NAMES` order (m).
    max_speed_m_s : Tensor
        float32 (num_envs,): v_max(w), the speed the world allows (m/s).
    total_mass_kg : Tensor
        float32 (num_envs,): robot plus payload mass (kg).
    episode_time_s : Tensor
        float32 (num_envs,): time since the episode started (s).
    speed_band_index : Tensor
        int64 (num_envs,): D77 speed band of the forward command.
    policy_period_s : Tensor or None
        float32 (num_envs,): each robot's policy period (s) under S0 loop_rate; None when the
        run uses the fixed 0.02 s period.
    wheel_speed_cap_rad_s : Tensor or None
        float32 (num_envs, 4): live per-robot wheel speed cap (rad/s) when enabled.
    wheel_last_air_s : Tensor or None
        float32 (num_envs, 4): duration of the air phase that just ended or is running (s).
    deepak_mk9 : DeepakMk9State or None
        Additional measurements and history for the MK9 reward.
    """

    base_linear_velocity_body_m_s: Tensor
    base_angular_velocity_body_rad_s: Tensor
    gravity_body_frame: Tensor
    base_height_m: Tensor
    base_linear_acceleration_body_m_s2: Tensor
    previous_base_linear_acceleration_body_m_s2: Tensor
    heading_error_rad: Tensor
    joint_positions_rad: Tensor
    joint_velocities_rad_s: Tensor
    joint_accelerations_rad_s2: Tensor
    applied_torques_nm: Tensor
    torque_lower_limits_nm: Tensor
    torque_upper_limits_nm: Tensor
    torque_overload_run_s: Tensor
    actions: Tensor
    previous_actions: Tensor
    previous_previous_actions: Tensor
    action_std: Tensor
    velocity_commands: Tensor
    pose_commands: Tensor
    is_command_ramping: Tensor
    wheel_contacts: Tensor
    wheel_is_first_contact: Tensor
    wheel_is_first_air: Tensor
    wheel_last_stance_s: Tensor
    wheel_contact_slip_m_s: Tensor
    leg_floor_contacts: Tensor
    self_contact_counts: Tensor
    self_contact_max_force_n: Tensor
    min_self_clearance_m: Tensor
    fk_clearances_m: Tensor
    max_speed_m_s: Tensor
    total_mass_kg: Tensor
    episode_time_s: Tensor
    speed_band_index: Tensor
    policy_period_s: Tensor | None = None
    wheel_speed_cap_rad_s: Tensor | None = None
    wheel_last_air_s: Tensor | None = None
    deepak_mk9: DeepakMk9State | None = None

    def __post_init__(self) -> None:
        """Check that every field has the documented trailing shape and one batch size."""
        env_count = self.base_height_m.shape[0]
        for state_field in fields(self):
            value = getattr(self, state_field.name)
            if value is None or state_field.name == "deepak_mk9":
                continue
            expected = (env_count, *FIELD_SHAPES[state_field.name])
            if tuple(value.shape) != expected:
                raise ValueError(
                    f"{state_field.name} has shape {tuple(value.shape)}, expected {expected}"
                )

    @property
    def env_count(self) -> int:
        """Number of environments in the batch."""
        return self.base_height_m.shape[0]


def zero_state(env_count: int, *, device: str | torch.device = "cpu") -> S4StepState:
    """Return a state of zeros (bools False, gravity straight down) for tests and resets."""
    values: dict[str, Tensor] = {}
    for name, trailing_shape in FIELD_SHAPES.items():
        if name in ("policy_period_s", "wheel_speed_cap_rad_s", "wheel_last_air_s"):
            continue  # Optional fields default to None.
        shape = (env_count, *trailing_shape)
        if name.startswith(("is_", "wheel_contacts", "wheel_is_", "leg_floor")):
            values[name] = torch.zeros(shape, dtype=torch.bool, device=device)
        elif name in ("self_contact_counts", "speed_band_index"):
            values[name] = torch.zeros(shape, dtype=torch.int64, device=device)
        else:
            values[name] = torch.zeros(shape, dtype=torch.float32, device=device)
    values["gravity_body_frame"][:, 2] = -1.0
    return S4StepState(deepak_mk9=None, **values)


def roll_pitch_rad(gravity_body_frame: Tensor) -> tuple[Tensor, Tensor]:
    """Return float (num_envs,) roll and pitch (rad) from the body-frame gravity direction.

    With roll phi and pitch theta (Z-Y-X), the downward unit vector in the body frame is
    (sin theta, -sin phi cos theta, -cos phi cos theta).
    """
    pitch_rad = torch.asin(gravity_body_frame[:, 0].clamp(-1.0, 1.0))
    roll_rad = torch.atan2(-gravity_body_frame[:, 1], -gravity_body_frame[:, 2])
    return roll_rad, pitch_rad


def tilt_rad(gravity_body_frame: Tensor) -> Tensor:
    """Return float (num_envs,) angle between the body z axis and the vertical (rad)."""
    return torch.acos((-gravity_body_frame[:, 2]).clamp(-1.0, 1.0))
