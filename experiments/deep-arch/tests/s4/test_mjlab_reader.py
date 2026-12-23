"""Tests for the mjlab -> SimulatorReading reader with stand-in robot and sensors (CPU)."""

import traceback
from types import SimpleNamespace

import torch

from deep.s2.targets import JOINT_NAMES
from deep.s4.env.actuator_curves import WHEEL_STALL_TORQUE_NM
from deep.s4.env.mjlab_reader import (
    CALF_BODY_NAMES,
    LEG_BODY_NAMES,
    WHEEL_BODY_NAMES,
    WHEEL_GEOM_NAMES,
    ContactSensors,
    MjlabReader,
)
from deep.s4.env.state_builder import S4StateBuilder, TickContext
from deep.s4.state import WHEEL_JOINT_INDICES

ENV_COUNT = 2
MARGIN_M = 0.03


def _robot():
    # mjlab order differs from policy order: reversed, so a missing map would show.
    joint_names = tuple(f"{name}_joint" for name in reversed(JOINT_NAMES))
    body_names = ("base", *LEG_BODY_NAMES, *WHEEL_BODY_NAMES)
    joint_pos = torch.arange(16.0).flip(0).repeat(ENV_COUNT, 1)  # policy joint k has value k
    body_pos = torch.zeros(ENV_COUNT, len(body_names), 3)
    wheel_xy = {"FL": (0.3, 0.2), "FR": (0.3, -0.2), "RL": (-0.3, 0.2), "RR": (-0.3, -0.2)}
    for name, (x, y) in wheel_xy.items():
        body_pos[:, body_names.index(f"{name}_wheel")] = torch.tensor([x, y, 0.086])
    for name in CALF_BODY_NAMES:
        body_pos[:, body_names.index(name), 2] = 0.2
    body_pos[1, body_names.index("RR_calf_link"), 2] = 0.05
    data = SimpleNamespace(
        joint_pos=joint_pos,
        joint_vel=torch.zeros(ENV_COUNT, 16),
        qfrc_actuator=joint_pos * 0.5,
        root_link_quat_w=torch.tensor([[1.0, 0, 0, 0]] * ENV_COUNT),
        root_link_lin_vel_w=torch.tensor([[2.0, 0, 0]] * ENV_COUNT),
        root_link_ang_vel_w=torch.zeros(ENV_COUNT, 3),
        root_link_pos_w=torch.tensor([[0.0, 0, 0.45]] * ENV_COUNT),
        body_link_pos_w=body_pos,
        body_link_lin_vel_w=torch.zeros(ENV_COUNT, len(body_names), 3),
    )
    return SimpleNamespace(joint_names=joint_names, body_names=body_names, data=data)


def _sensors():
    # Sensor slots in a different order from the policy (reversed), with distinct forces per wheel.
    wheel_names = tuple(f"robot/{name}" for name in reversed(WHEEL_GEOM_NAMES))
    wheel_force = torch.zeros(ENV_COUNT, 4, 3)
    wheel_force[:, :, 2] = torch.tensor([40.0, 30.0, 20.0, 10.0])  # slot order: RR, RL, FR, FL
    wheel = SimpleNamespace(primary_names=wheel_names, data=SimpleNamespace(force=wheel_force))
    leg_names = tuple(reversed(LEG_BODY_NAMES))
    leg_force = torch.zeros(ENV_COUNT, 12, 3)
    leg_force[1, 0, 2] = 30.0  # slot 0 = RR calf (reversed order), on the floor in env 1
    leg = SimpleNamespace(primary_names=leg_names, data=SimpleNamespace(force=leg_force))
    self_contact = SimpleNamespace(
        data=SimpleNamespace(
            found=torch.tensor([[1], [2]]),  # env 0: a near miss inside the margin, not touching
            force=torch.tensor([[[0.0, 0, 0]], [[0.0, 0, 20.0]]]),
            dist=torch.tensor([[0.02], [-0.0012]]),
        )
    )
    return ContactSensors(wheel, leg, self_contact)


def test_joint_order_contacts_and_clearances():
    reader = MjlabReader(_robot(), _sensors(), MARGIN_M)
    reading = reader.read(torch.ones(ENV_COUNT, 16), torch.ones(ENV_COUNT, 16))
    torch.testing.assert_close(reading.joint_positions_rad[0], torch.arange(16.0))
    torch.testing.assert_close(reading.applied_torques_nm[0], torch.arange(16.0) * 0.5)
    # Policy order FL, FR, RL, RR from slots RR, RL, FR, FL.
    torch.testing.assert_close(
        reading.wheel_normal_force_n[0], torch.tensor([10.0, 20.0, 30.0, 40.0])
    )
    assert reading.leg_floor_force_n[1, 11] == 30.0 and reading.leg_floor_force_n[0].sum() == 0
    torch.testing.assert_close(reading.self_contact_counts, torch.tensor([0, 2]))
    torch.testing.assert_close(reading.self_contact_max_force_n, torch.tensor([0.0, 20.0]))
    torch.testing.assert_close(reading.min_self_clearance_m, torch.tensor([0.02, -0.0012]))
    torch.testing.assert_close(reading.fk_clearances_m[:, 0], torch.tensor([0.2, 0.05]))
    torch.testing.assert_close(reading.fk_clearances_m[:, 1:], torch.tensor([[0.6, 0.4]] * 2))
    # Wheels still at 0 rad/s while the centres stand still: no slip.
    assert float(reading.wheel_contact_slip_m_s.abs().max()) == 0.0
    assert reading.torque_upper_limits_nm.shape == (ENV_COUNT, 16)


def test_zero_margin_reports_no_near_miss_when_nothing_touches():
    """MULTICCD on (margin 0): no pair found reads as an unseen clearance (inf), never 0 m."""
    sensors = _sensors()
    sensors.self_contact.data.found = torch.tensor([[0], [2]])  # env 0: nothing in range
    reading = MjlabReader(_robot(), sensors, 0.0).read(
        torch.ones(ENV_COUNT, 16), torch.ones(ENV_COUNT, 16)
    )
    assert torch.isinf(reading.min_self_clearance_m[0]) and reading.self_contact_counts[0] == 0
    torch.testing.assert_close(reading.min_self_clearance_m[1], torch.tensor(-0.0012))


def test_reading_feeds_the_state_builder():
    reader = MjlabReader(_robot(), _sensors(), MARGIN_M)
    builder = S4StateBuilder(ENV_COUNT, 0.02, 0.8)
    zeros = torch.zeros(ENV_COUNT, 3)
    context = TickContext(
        velocity_commands=zeros,
        pose_commands=zeros,
        is_command_ramping=torch.zeros(ENV_COUNT, dtype=torch.bool),
        heading_target_rad=torch.zeros(ENV_COUNT),
        actions=torch.zeros(ENV_COUNT, 16),
        action_std=torch.zeros(ENV_COUNT, 16),
        max_speed_m_s=torch.full((ENV_COUNT,), 8.0),
        total_mass_kg=torch.full((ENV_COUNT,), 15.0),
        speed_band_index=torch.zeros(ENV_COUNT, dtype=torch.int64),
    )
    state = builder.build(
        reader.read(torch.ones(ENV_COUNT, 16), torch.ones(ENV_COUNT, 16)), context
    )
    assert bool(state.leg_floor_contacts[1, 11]) and not bool(state.leg_floor_contacts[0].any())
    assert state.wheel_contacts.all()
    torch.testing.assert_close(
        state.base_linear_velocity_body_m_s[:, 0], torch.full((ENV_COUNT,), 2.0)
    )


def test_reader_passes_wheel_torque_scale_to_motor_limits():
    reader = MjlabReader(_robot(), _sensors(), MARGIN_M, scale_wheel_motor_limits=True)
    torque_scale = torch.full((ENV_COUNT, 16), 0.5)
    reading = reader.read(torque_scale, torch.ones_like(torque_scale))
    wheel_limits = reading.torque_upper_limits_nm[:, list(WHEEL_JOINT_INDICES)]
    torch.testing.assert_close(
        wheel_limits, torch.full_like(wheel_limits, WHEEL_STALL_TORQUE_NM / 2)
    )


def test_missing_joint_is_named():
    robot = _robot()
    robot.joint_names = robot.joint_names[1:]
    try:
        MjlabReader(robot, _sensors(), MARGIN_M)
    except ValueError as error:
        assert "joint" in str(error)
    else:
        raise AssertionError("a robot without a policy joint was accepted")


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
