"""Build `S4StepState` from one tick of raw simulator readings (pure torch, any device).

The simulator-specific part (reading arrays from mjlab) only fills a `SimulatorReading`;
everything that needs history or frame changes lives here so it is tested on the CPU:
body-frame velocities and gravity, finite-difference accelerations, heading error, wheel
touch-down / lift-off and stance length, torque overload runs, and the action history.
"""

import math
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from deep.s4.costs.safety import available_torque_nm
from deep.s4.env.trackers import OverloadRunTracker
from deep.s4.rewards.extra_deepak_mk9 import is_straight_command
from deep.s4.state import JOINT_COUNT, WHEEL_COUNT, DeepakMk9Geometry, DeepakMk9State, S4StepState

CONTACT_FORCE_THRESHOLD_N = 1.0  # a wheel or leg counts as touching above 1 N normal force


@dataclass(frozen=True)
class SimulatorReading:
    """One tick of raw simulator values, world frame, joints in policy order.

    Attributes
    ----------
    base_quaternion_wxyz : Tensor
        float32 (num_envs, 4): base orientation, world from body, scalar first.
    base_linear_velocity_world_m_s, base_angular_velocity_world_rad_s : Tensor
        float32 (num_envs, 3): base velocity in the world frame (m/s, rad/s).
    base_height_m : Tensor
        float32 (num_envs,): base height above the terrain under it (m).
    joint_positions_rad, joint_velocities_rad_s, applied_torques_nm : Tensor
        float32 (num_envs, 16): absolute joint angles (rad), speeds (rad/s), torques (N m).
    torque_lower_limits_nm, torque_upper_limits_nm : Tensor
        float32 (num_envs, 16): motor limits at the current joint speed (N m).
    wheel_normal_force_n : Tensor
        float32 (num_envs, 4): wheel-ground normal force (N).
    wheel_contact_slip_m_s : Tensor
        float32 (num_envs, 4): |omega r - v_contact| at the wheel (m/s).
    leg_floor_force_n : Tensor
        float32 (num_envs, 12): hip, thigh, calf floor contact force per leg (N, D69 bodies).
    self_contact_counts : Tensor
        int64 (num_envs,): robot-on-robot geom contacts this tick.
    self_contact_max_force_n, min_self_clearance_m : Tensor
        float32 (num_envs,): largest self-contact normal force (N), smallest self distance (m).
    fk_clearances_m : Tensor
        float32 (num_envs, 3): knee, same-side, left-right clearances (m).
    wheel_speed_cap_rad_s : Tensor or None
        float32 (num_envs, 4): live per-robot wheel speed cap (rad/s) when enabled.
    deepak_mk9_geometry : DeepakMk9Geometry or None
        Per-wheel and per-pair inputs for the MK9 reward, when enabled.
    """

    base_quaternion_wxyz: Tensor
    base_linear_velocity_world_m_s: Tensor
    base_angular_velocity_world_rad_s: Tensor
    base_height_m: Tensor
    joint_positions_rad: Tensor
    joint_velocities_rad_s: Tensor
    applied_torques_nm: Tensor
    torque_lower_limits_nm: Tensor
    torque_upper_limits_nm: Tensor
    wheel_normal_force_n: Tensor
    wheel_contact_slip_m_s: Tensor
    leg_floor_force_n: Tensor
    self_contact_counts: Tensor
    self_contact_max_force_n: Tensor
    min_self_clearance_m: Tensor
    fk_clearances_m: Tensor
    wheel_speed_cap_rad_s: Tensor | None = None
    deepak_mk9_geometry: DeepakMk9Geometry | None = None


@dataclass(frozen=True)
class TickContext:
    """Values the environment owns this tick (commands, world, policy outputs).

    Attributes
    ----------
    velocity_commands, pose_commands : Tensor
        float32 (num_envs, 3): governed vx, vy (m/s), wz (rad/s); height (m), pitch, roll (rad).
    is_command_ramping : Tensor
        bool (num_envs,): launch or brake ramp (C7).
    heading_target_rad : Tensor
        float32 (num_envs,): heading the command asks for (rad, world yaw).
    actions, action_std : Tensor
        float32 (num_envs, 16): this tick's actions and the policy spread (action units).
    max_speed_m_s, total_mass_kg : Tensor
        float32 (num_envs,): v_max(w) (m/s) and robot plus payload mass (kg).
    speed_band_index : Tensor
        int64 (num_envs,): D77 band of the forward command.
    """

    velocity_commands: Tensor
    pose_commands: Tensor
    is_command_ramping: Tensor
    heading_target_rad: Tensor
    actions: Tensor
    action_std: Tensor
    max_speed_m_s: Tensor
    total_mass_kg: Tensor
    speed_band_index: Tensor
    policy_period_s: Tensor | None = None


def rotate_world_to_body(quaternion_wxyz: Tensor, vector_world: Tensor) -> Tensor:
    """Return float (num_envs, 3) vectors in the body frame: R(q)^T v for world-from-body q."""
    scalar = quaternion_wxyz[:, :1]
    axis = -quaternion_wxyz[:, 1:]  # the inverse rotation of a unit quaternion
    cross = torch.cross(axis, vector_world, dim=1)
    return vector_world + 2.0 * (scalar * cross + torch.cross(axis, cross, dim=1))


def yaw_rad(quaternion_wxyz: Tensor) -> Tensor:
    """Return float (num_envs,) world yaw (rad) of a world-from-body quaternion (Z-Y-X)."""
    w, x, y, z = quaternion_wxyz.unbind(dim=1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def wrap_angle_rad(angle_rad: Tensor) -> Tensor:
    """Return angles wrapped to [-pi, pi)."""
    return torch.remainder(angle_rad + math.pi, 2.0 * math.pi) - math.pi


class S4StateBuilder:
    """Keep per-environment history and turn readings into `S4StepState` each policy tick.

    Parameters
    ----------
    env_count : int
        Number of environments.
    policy_period_s : float
        Policy tick (s), 0.02 at 50 Hz.
    overload_fraction : float
        C3 overload line as a fraction of the available torque (s4-st-spec: 0.8).
    deepak_mk9 : bool
        Track the heading reference and saturation ticks for the MK9 reward.
    """

    def __init__(
        self,
        env_count: int,
        policy_period_s: float,
        overload_fraction: float,
        *,
        device: str = "cpu",
        deepak_mk9: bool = False,
    ) -> None:
        self.period_s = policy_period_s
        self.deepak_mk9 = deepak_mk9
        if deepak_mk9:
            self.was_straight = torch.zeros(env_count, dtype=torch.bool, device=device)
            self.straight_heading_rad = torch.zeros(env_count, device=device)
            self.saturation_run_ticks = torch.zeros(
                env_count, JOINT_COUNT, dtype=torch.int64, device=device
            )
        self.overloads = OverloadRunTracker(env_count, overload_fraction, device=device)
        zeros_3 = torch.zeros(env_count, 3, device=device)
        zeros_joints = torch.zeros(env_count, JOINT_COUNT, device=device)
        self.previous_velocity_world_m_s = zeros_3.clone()
        self.previous_acceleration_body_m_s2 = zeros_3.clone()
        self.previous_joint_velocities_rad_s = zeros_joints.clone()
        self.previous_actions = zeros_joints.clone()
        self.previous_previous_actions = zeros_joints.clone()
        self.was_wheel_in_contact = torch.zeros(
            env_count, WHEEL_COUNT, dtype=torch.bool, device=device
        )
        self.stance_s = torch.zeros(env_count, WHEEL_COUNT, device=device)
        self.last_stance_s = torch.zeros(env_count, WHEEL_COUNT, device=device)
        self.air_s = torch.zeros(env_count, WHEEL_COUNT, device=device)
        self.last_air_s = torch.zeros(env_count, WHEEL_COUNT, device=device)
        self.episode_time_s = torch.zeros(env_count, device=device)
        # The first tick after a reset has no history: differences are zero, not a jump.
        self.has_history = torch.zeros(env_count, dtype=torch.bool, device=device)

    def reset(self, env_mask: Tensor) -> None:
        """Clear the history of the environments in the bool (num_envs,) mask."""
        for buffer in (
            self.previous_velocity_world_m_s,
            self.previous_acceleration_body_m_s2,
            self.previous_joint_velocities_rad_s,
            self.previous_actions,
            self.previous_previous_actions,
            self.stance_s,
            self.last_stance_s,
            self.air_s,
            self.last_air_s,
            self.episode_time_s,
        ):
            buffer.masked_fill_(env_mask.reshape(-1, *([1] * (buffer.ndim - 1))), 0.0)
        self.was_wheel_in_contact.masked_fill_(env_mask[:, None], False)
        self.has_history.masked_fill_(env_mask, False)
        self.overloads.reset(env_mask)
        if self.deepak_mk9:
            self.reset_straight_heading(env_mask)
            self.saturation_run_ticks.masked_fill_(env_mask[:, None], 0)

    def reset_straight_heading(self, env_mask: Tensor) -> None:
        """Rearm the heading latch for robots starting a newly sampled command."""
        self.was_straight.masked_fill_(env_mask, False)

    def latch_straight_heading(self, velocity_commands: Tensor, quaternion_wxyz: Tensor) -> None:
        """Latch world yaw before the first physics tick of a straight command."""
        is_straight = is_straight_command(velocity_commands)
        self.straight_heading_rad = torch.where(
            is_straight & ~self.was_straight, yaw_rad(quaternion_wxyz), self.straight_heading_rad
        )
        self.was_straight = is_straight

    def build(self, reading: SimulatorReading, context: TickContext) -> S4StepState:
        """Return the state of this tick and advance the history."""
        period_s = context.policy_period_s
        if period_s is None and isinstance(self.period_s, Tensor):
            period_s = self.period_s  # Built with per-robot S0 loop-rate periods.
        period_column_s = self.period_s if period_s is None else period_s[:, None]
        quaternion = reading.base_quaternion_wxyz
        heading_rad = yaw_rad(quaternion)
        velocity_body = rotate_world_to_body(quaternion, reading.base_linear_velocity_world_m_s)
        angular_body = rotate_world_to_body(quaternion, reading.base_angular_velocity_world_rad_s)
        down_world = torch.zeros_like(velocity_body)
        down_world[:, 2] = -1.0
        history = self.has_history.unsqueeze(1).float()
        # Difference in the world frame, then rotate: a body-frame difference would add a fake
        # omega x v term whenever the base rotates (8 m/s at 2 rad/s pitch rate reads 16 m/s^2).
        velocity_world = reading.base_linear_velocity_world_m_s
        acceleration_world = (velocity_world - self.previous_velocity_world_m_s) / period_column_s
        acceleration = history * rotate_world_to_body(quaternion, acceleration_world)
        joint_acceleration = (
            history * (reading.joint_velocities_rad_s - self.previous_joint_velocities_rad_s)
        ) / period_column_s
        wheel_contacts = reading.wheel_normal_force_n > CONTACT_FORCE_THRESHOLD_N
        state = S4StepState(
            base_linear_velocity_body_m_s=velocity_body,
            base_angular_velocity_body_rad_s=angular_body,
            gravity_body_frame=rotate_world_to_body(quaternion, down_world),
            base_height_m=reading.base_height_m,
            base_linear_acceleration_body_m_s2=acceleration,
            previous_base_linear_acceleration_body_m_s2=self.previous_acceleration_body_m_s2.clone(),
            heading_error_rad=wrap_angle_rad(context.heading_target_rad - heading_rad),
            joint_positions_rad=reading.joint_positions_rad,
            joint_velocities_rad_s=reading.joint_velocities_rad_s,
            joint_accelerations_rad_s2=joint_acceleration,
            applied_torques_nm=reading.applied_torques_nm,
            torque_lower_limits_nm=reading.torque_lower_limits_nm,
            torque_upper_limits_nm=reading.torque_upper_limits_nm,
            torque_overload_run_s=self.overloads.update(
                reading.applied_torques_nm,
                reading.torque_lower_limits_nm,
                reading.torque_upper_limits_nm,
                period_column_s,
            ).clone(),
            actions=context.actions,
            previous_actions=self.previous_actions.clone(),
            previous_previous_actions=self.previous_previous_actions.clone(),
            action_std=context.action_std,
            velocity_commands=context.velocity_commands,
            pose_commands=context.pose_commands,
            is_command_ramping=context.is_command_ramping,
            **self._wheel_fields(wheel_contacts, reading.wheel_contact_slip_m_s, period_column_s),
            leg_floor_contacts=reading.leg_floor_force_n > CONTACT_FORCE_THRESHOLD_N,
            self_contact_counts=reading.self_contact_counts,
            self_contact_max_force_n=reading.self_contact_max_force_n,
            min_self_clearance_m=reading.min_self_clearance_m,
            fk_clearances_m=reading.fk_clearances_m,
            max_speed_m_s=context.max_speed_m_s,
            total_mass_kg=context.total_mass_kg,
            episode_time_s=self.episode_time_s.clone(),
            speed_band_index=context.speed_band_index,
            policy_period_s=period_s,
            wheel_speed_cap_rad_s=reading.wheel_speed_cap_rad_s,
            deepak_mk9=None,
        )
        if self.deepak_mk9 and reading.deepak_mk9_geometry is not None:
            state = replace(
                state,
                deepak_mk9=self._deepak_mk9_state(state, reading.deepak_mk9_geometry, heading_rad),
            )
        self._advance(acceleration, reading, context)
        return state

    def _deepak_mk9_state(
        self, state: S4StepState, geometry: DeepakMk9Geometry, heading_rad: Tensor
    ) -> DeepakMk9State:
        is_saturated = state.applied_torques_nm.abs() / available_torque_nm(state) > 0.8
        self.saturation_run_ticks = torch.where(is_saturated, self.saturation_run_ticks + 1, 0)
        return DeepakMk9State(
            geometry, heading_rad - self.straight_heading_rad, self.saturation_run_ticks
        )

    def _wheel_fields(
        self, wheel_contacts: Tensor, slip_m_s: Tensor, period_column_s: float | Tensor
    ) -> dict[str, Tensor]:
        # The first tick after a reset has no previous contact state: no touch-down events.
        has_history = self.has_history.unsqueeze(1)
        is_first_contact = wheel_contacts & ~self.was_wheel_in_contact & has_history
        is_first_air = ~wheel_contacts & self.was_wheel_in_contact & has_history
        # A stance that just ended keeps its length; a running stance reports its length so far.
        self.last_stance_s = torch.where(is_first_air, self.stance_s, self.last_stance_s)
        self.stance_s = torch.where(wheel_contacts, self.stance_s + period_column_s, 0.0)
        last_stance_s = torch.where(wheel_contacts, self.stance_s, self.last_stance_s)
        self.last_air_s = torch.where(is_first_contact, self.air_s, self.last_air_s)
        self.air_s = torch.where(~wheel_contacts, self.air_s + period_column_s, 0.0)
        last_air_s = torch.where(~wheel_contacts, self.air_s, self.last_air_s)
        self.was_wheel_in_contact = wheel_contacts
        return {
            "wheel_contacts": wheel_contacts,
            "wheel_is_first_contact": is_first_contact,
            "wheel_is_first_air": is_first_air,
            "wheel_last_stance_s": last_stance_s.clone(),
            "wheel_last_air_s": last_air_s.clone(),
            "wheel_contact_slip_m_s": torch.where(wheel_contacts, slip_m_s, 0.0),
        }

    def _advance(
        self, acceleration: Tensor, reading: SimulatorReading, context: TickContext
    ) -> None:
        self.previous_velocity_world_m_s = reading.base_linear_velocity_world_m_s.clone()
        self.previous_acceleration_body_m_s2 = acceleration.clone()
        self.previous_joint_velocities_rad_s = reading.joint_velocities_rad_s.clone()
        self.previous_previous_actions = self.previous_actions
        self.previous_actions = context.actions.clone()
        self.episode_time_s = self.episode_time_s + (
            self.period_s if context.policy_period_s is None else context.policy_period_s
        )
        self.has_history = torch.ones_like(self.has_history)
