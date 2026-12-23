"""Tests for the simulator-reading -> S4StepState builder (pure torch, CPU)."""

import math
import traceback

import torch

from deep.s4.env.state_builder import (
    S4StateBuilder,
    SimulatorReading,
    TickContext,
    rotate_world_to_body,
    wrap_angle_rad,
    yaw_rad,
)

PERIOD_S = 0.02


def _yaw_quaternion(yaw_rad_value: float, env_count: int = 2) -> torch.Tensor:
    half = yaw_rad_value / 2
    return torch.tensor([[math.cos(half), 0.0, 0.0, math.sin(half)]] * env_count)


def _reading(env_count=2, *, velocity=(1.0, 0.0, 0.0), wheel_force=0.0, torque=0.0, yaw=0.0):
    zeros = torch.zeros(env_count, 16)
    return SimulatorReading(
        base_quaternion_wxyz=_yaw_quaternion(yaw, env_count),
        base_linear_velocity_world_m_s=torch.tensor([velocity] * env_count),
        base_angular_velocity_world_rad_s=torch.zeros(env_count, 3),
        base_height_m=torch.full((env_count,), 0.45),
        joint_positions_rad=zeros,
        joint_velocities_rad_s=torch.full((env_count, 16), velocity[0]),
        applied_torques_nm=torch.full((env_count, 16), torque),
        torque_lower_limits_nm=torch.full((env_count, 16), -10.0),
        torque_upper_limits_nm=torch.full((env_count, 16), 10.0),
        wheel_normal_force_n=torch.full((env_count, 4), wheel_force),
        wheel_contact_slip_m_s=torch.full((env_count, 4), 0.3),
        leg_floor_force_n=torch.zeros(env_count, 12),
        self_contact_counts=torch.zeros(env_count, dtype=torch.int64),
        self_contact_max_force_n=torch.zeros(env_count),
        min_self_clearance_m=torch.full((env_count,), 0.05),
        fk_clearances_m=torch.full((env_count, 3), 0.1),
    )


def _context(env_count=2, *, action=0.0, heading=0.0):
    return TickContext(
        velocity_commands=torch.zeros(env_count, 3),
        pose_commands=torch.zeros(env_count, 3),
        is_command_ramping=torch.zeros(env_count, dtype=torch.bool),
        heading_target_rad=torch.full((env_count,), heading),
        actions=torch.full((env_count, 16), action),
        action_std=torch.full((env_count, 16), 0.2),
        max_speed_m_s=torch.full((env_count,), 8.0),
        total_mass_kg=torch.full((env_count,), 15.0),
        speed_band_index=torch.zeros(env_count, dtype=torch.int64),
    )


def test_body_frame_rotation_and_heading():
    # Facing +y (yaw 90 deg), a world +x velocity is to the robot's right: body (0, -1, 0).
    body = rotate_world_to_body(_yaw_quaternion(math.pi / 2), torch.tensor([[1.0, 0, 0]] * 2))
    torch.testing.assert_close(body, torch.tensor([[0.0, -1.0, 0.0]] * 2), atol=1e-6, rtol=0)
    torch.testing.assert_close(yaw_rad(_yaw_quaternion(0.7)), torch.full((2,), 0.7))
    wrapped = wrap_angle_rad(torch.tensor([3 * math.pi / 2, -3 * math.pi / 2]))
    torch.testing.assert_close(wrapped, torch.tensor([-math.pi / 2, math.pi / 2]))
    builder = S4StateBuilder(2, PERIOD_S, 0.8)
    state = builder.build(_reading(yaw=math.pi / 2), _context(heading=math.pi))
    torch.testing.assert_close(state.heading_error_rad, torch.full((2,), math.pi / 2))
    torch.testing.assert_close(state.gravity_body_frame, torch.tensor([[0.0, 0, -1]] * 2))


def test_accelerations_start_at_zero_then_finite_difference():
    builder = S4StateBuilder(2, PERIOD_S, 0.8)
    first = builder.build(_reading(velocity=(1.0, 0, 0)), _context())
    assert float(first.base_linear_acceleration_body_m_s2.abs().max()) == 0.0
    assert float(first.joint_accelerations_rad_s2.abs().max()) == 0.0
    second = builder.build(_reading(velocity=(1.2, 0, 0)), _context())
    expected_m_s2 = 0.2 / PERIOD_S
    assert abs(float(second.base_linear_acceleration_body_m_s2[0, 0]) - expected_m_s2) < 1e-4
    assert abs(float(second.joint_accelerations_rad_s2[0, 3]) - expected_m_s2) < 1e-4
    third = builder.build(_reading(velocity=(1.2, 0, 0)), _context())
    assert (
        abs(float(third.previous_base_linear_acceleration_body_m_s2[0, 0]) - expected_m_s2) < 1e-4
    )
    torch.testing.assert_close(third.episode_time_s, torch.full((2,), 2 * PERIOD_S))


def test_wheel_contact_events_and_stance_length():
    builder = S4StateBuilder(2, PERIOD_S, 0.8)
    air = builder.build(_reading(wheel_force=0.0), _context())
    assert not air.wheel_contacts.any() and float(air.wheel_contact_slip_m_s.abs().max()) == 0.0
    touch = builder.build(_reading(wheel_force=50.0), _context())
    assert touch.wheel_is_first_contact.all() and not touch.wheel_is_first_air.any()
    builder.build(_reading(wheel_force=50.0), _context())
    lift = builder.build(_reading(wheel_force=0.0), _context())
    assert lift.wheel_is_first_air.all()
    torch.testing.assert_close(lift.wheel_last_stance_s, torch.full((2, 4), 2 * PERIOD_S))
    torch.testing.assert_close(touch.wheel_contact_slip_m_s, torch.full((2, 4), 0.3))


def test_overload_runs_and_action_history():
    builder = S4StateBuilder(2, PERIOD_S, 0.8)
    for action in (1.0, 2.0, 3.0):
        state = builder.build(_reading(torque=9.0), _context(action=action))
    torch.testing.assert_close(state.torque_overload_run_s, torch.full((2, 16), 3 * PERIOD_S))
    torch.testing.assert_close(state.actions, torch.full((2, 16), 3.0))
    torch.testing.assert_close(state.previous_actions, torch.full((2, 16), 2.0))
    torch.testing.assert_close(state.previous_previous_actions, torch.full((2, 16), 1.0))
    below = builder.build(_reading(torque=7.0), _context(action=4.0))
    assert float(below.torque_overload_run_s.abs().max()) == 0.0


def test_reset_clears_only_masked_environments():
    builder = S4StateBuilder(2, PERIOD_S, 0.8)
    builder.build(_reading(velocity=(1.0, 0, 0), wheel_force=50.0), _context(action=1.0))
    builder.reset(torch.tensor([True, False]))
    state = builder.build(_reading(velocity=(2.0, 0, 0), wheel_force=50.0), _context(action=2.0))
    assert float(state.base_linear_acceleration_body_m_s2[0, 0]) == 0.0  # no history after reset
    assert abs(float(state.base_linear_acceleration_body_m_s2[1, 0]) - 1.0 / PERIOD_S) < 1e-3
    assert bool(state.wheel_is_first_contact[0].all()) and not bool(
        state.wheel_is_first_contact[1].any()
    )
    assert float(state.previous_actions[0, 0]) == 0.0 and float(state.previous_actions[1, 0]) == 1.0
    assert float(state.episode_time_s[0]) == 0.0


def run():
    results = []
    for name, check in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                check()
                results.append((name, "pass", ""))
            except Exception:
                results.append((name, "FAIL", traceback.format_exc()))
    return results


if __name__ == "__main__":
    for name, status, note in run():
        print(f"[{status}] {name}" + (f"\n{note}" if note else ""))
