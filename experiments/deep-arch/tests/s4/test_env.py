"""Check the S4 actuator curves and environment settings; mjlab parts skip without mjlab.

Set S4_ROBOT_XML to the organisers' robot MJCF to also compile the robot entity (CPU only).
"""

import importlib.util
import os
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from deep.data.collection.actuators import measured_limits
from deep.s4.env import (
    OverloadRunTracker,
    S4EnvConfig,
    joint_torque_limits_nm,
    leg_torque_limits_nm,
)
from deep.s4.state import LEG_JOINT_INDICES, WHEEL_JOINT_INDICES

HAS_MJLAB = importlib.util.find_spec("mjlab") is not None
STANCE_RAD = (0.0, 0.65, -1.44, 0.0) * 2 + (0.0, 0.87, -1.37528, 0.0) * 2


def _config(xml_path="robot.xml"):
    return S4EnvConfig(
        robot_xml_path=Path(xml_path),
        default_joint_positions_rad=STANCE_RAD,
        integrator="implicitfast",
        self_clearance_margin_m=0.1,
        leg_action_bound=4.0,
    )


def test_leg_curve_equals_measured_limits_on_grid():
    rng = np.random.default_rng(0)
    legs = list(LEG_JOINT_INDICES)
    for speed_rad_s in np.linspace(-40.0, 40.0, 161):
        speeds = np.full(16, speed_rad_s) + rng.uniform(-0.5, 0.5, 16)
        torque_scale, speed_scale = rng.uniform(0.7, 1.1, 16), rng.uniform(0.7, 1.05, 16)
        expected_lower, expected_upper = measured_limits(
            speeds, torque_scale, speed_scale, is_braking_mirrored=True
        )
        lower, upper = leg_torque_limits_nm(
            torch.tensor(speeds), torch.tensor(torque_scale), torch.tensor(speed_scale)
        )
        np.testing.assert_allclose(lower.numpy()[legs], expected_lower[legs], atol=1e-6)
        np.testing.assert_allclose(upper.numpy()[legs], expected_upper[legs], atol=1e-6)


def test_wheel_line_w_a():
    speeds = torch.zeros(5, 16, dtype=torch.float64)
    wheel_speeds = torch.tensor([0.0, 10.0, 30.0, 45.0, -20.0], dtype=torch.float64)
    speeds[:, list(WHEEL_JOINT_INDICES)] = wheel_speeds.unsqueeze(1)
    lower, upper = joint_torque_limits_nm(speeds, torch.ones(16), torch.ones(16))
    wheel = WHEEL_JOINT_INDICES[0]
    expected_upper = torch.tensor(
        [14.0, 14 * (1 - 10 / 45), 14 * (1 - 30 / 45), 0.0, 14.0], dtype=torch.float64
    )
    torch.testing.assert_close(upper[:, wheel], expected_upper)
    torch.testing.assert_close(
        lower[:, wheel],
        torch.tensor([-14.0, -14.0, -14.0, -14.0, 14 * (-1 + 20 / 45)], dtype=torch.float64),
    )


def test_official_gains_and_timing():
    config = _config()
    assert (config.leg_stiffness_nm_rad, config.leg_damping_nm_s_rad) == (40.0, 1.0)
    assert (config.wheel_damping_nm_s_rad, config.wheel_target_clip_rad_s) == (0.5, 45.0)
    assert config.decimation == 40 and abs(config.policy_period_s - 0.02) < 1e-12
    assert config.impratio == 100.0  # organisers' MJCF <option impratio="100">


def test_wheel_curve_uses_per_wheel_motor_scales():
    speeds = torch.full((2, 16), 18.0)
    torque_scale, speed_scale = torch.ones(16), torch.ones(2, 16)
    wheels = list(WHEEL_JOINT_INDICES)
    torque_scale[wheels] = 0.8
    speed_scale[:, wheels] = torch.tensor([[0.8], [1.0]])
    _, upper = joint_torque_limits_nm(
        speeds, torque_scale, speed_scale, scale_wheel_motor_limits=True
    )
    expected_nm = torch.tensor([[5.6], [6.72]]).expand(-1, 4)
    torch.testing.assert_close(upper[:, wheels], expected_nm)


def test_overload_tracker():
    tracker = OverloadRunTracker(1, 0.8)
    torques, upper = torch.zeros(1, 16), torch.full((1, 16), 10.0)
    torques[0, 0] = 9.0
    for _ in range(3):
        run_s = tracker.update(torques, -upper, upper, 0.02)
    assert abs(float(run_s[0, 0]) - 0.06) < 1e-6 and float(run_s[0, 1]) == 0.0
    torques[0, 0] = 5.0
    assert float(tracker.update(torques, -upper, upper, 0.02)[0, 0]) == 0.0


def test_mjlab_actuators_and_env_config():
    if not HAS_MJLAB:
        print("skip: mjlab not installed (run in /var/tmp/pulsar_s4/venv)")
        return
    # mjlab exists only in the S4 environment, so these imports wait until it is known.
    from mjlab.actuator.actuator import ActuatorCmd  # noqa: PLC0415

    from deep.s4.env.mjlab_actuator import DynoLegActuator  # noqa: PLC0415
    from deep.s4.env.mjlab_config import actuator_cfgs, env_cfg  # noqa: PLC0415

    hip_thigh, knee, wheel = actuator_cfgs(_config())
    assert (hip_thigh.stiffness, hip_thigh.damping, knee.stiffness, knee.damping) == (
        40.0,
        1.0,
        40.0,
        1.0,
    )
    assert (wheel.stiffness, wheel.damping, wheel.velocity_limit, wheel.saturation_effort) == (
        0.0,
        0.5,
        45.0,
        14.0,
    )
    assert (knee.curve_torque_multiplier, knee.curve_speed_multiplier) == (2.0, 0.5)
    speeds = torch.tensor([[0.0, 12.0, -20.0]])
    command = ActuatorCmd(
        position_target=torch.full((1, 3), 5.0),
        velocity_target=torch.zeros(1, 3),
        effort_target=torch.zeros(1, 3),
        pos=torch.zeros(1, 3),
        vel=speeds,
    )
    params = {
        "stiffness": torch.full((1, 3), 40.0),
        "damping": torch.full((1, 3), 1.0),
        "force_limit": torch.full((1, 3), 77.42),
        "curve_torque_scale": torch.full((1, 3), 2.0),
        "curve_speed_scale": torch.full((1, 3), 0.5),
    }
    torques = DynoLegActuator.control_law(params, command)
    full_speeds = torch.zeros(3, 16, dtype=torch.float64)
    full_speeds[:, 2] = speeds[0].double()
    _, upper = leg_torque_limits_nm(full_speeds, torch.ones(16), torch.ones(16))
    expected = torch.minimum(200.0 - speeds[0].double(), upper[:, 2])
    torch.testing.assert_close(torques[0].double(), expected, atol=1e-4, rtol=0)
    cfg = env_cfg(_config(os.environ.get("S4_ROBOT_XML", "robot.xml")), env_count=2)
    assert cfg.decimation == 40 and cfg.sim.mujoco.timestep == 0.0005
    # The organisers' MJCF option, which mjlab's attach drops (PARAM log, 2 Dec 2026).
    assert (cfg.sim.mujoco.cone, cfg.sim.mujoco.impratio) == ("elliptic", 100.0)
    assert list(cfg.actions)[:2] == ["FL_legs", "FL_wheel"] and len(cfg.actions) == 8
    corrected = env_cfg(
        replace(
            _config(),
            clip_wheel_targets=True,
            wheel_target_clip_rad_s=32.0,
            use_max_leg_ground_force=True,
        ),
        env_count=2,
    )
    assert corrected.actions["FL_wheel"].clip == {"FL_wheel_joint": (-32.0, 32.0)}
    assert (
        next(sensor for sensor in corrected.scene.sensors if sensor.name == "leg_ground").reduce
        == "maxforce"
    )
    if "S4_ROBOT_XML" in os.environ:
        from mjlab.entity import Entity  # noqa: PLC0415

        model = Entity(cfg.scene.entities["robot"]).spec.compile()
        assert model.nu == 16


def test_wheel_guards_add_four_spheres():
    assert not _config().has_wheel_guards
    guarded = replace(_config(), has_wheel_guards=True)
    assert guarded.has_wheel_guards
    if not HAS_MJLAB:
        return
    from tempfile import TemporaryDirectory  # noqa: PLC0415

    from deep.s4.env.mjlab_config import (  # noqa: PLC0415
        WHEEL_GUARD_COLLISION_BIT,
        load_robot_spec,
    )

    xml = """<mujoco><worldbody><body name="base">
      <geom name="FL_wheel_collision" type="cylinder" size="0.1 0.03" pos="0.2 0.2 0"/>
      <geom name="FR_wheel_collision" type="cylinder" size="0.1 0.03" pos="0.2 -0.2 0"/>
      <geom name="RL_wheel_collision" type="cylinder" size="0.1 0.03" pos="-0.2 0.2 0"/>
      <geom name="RR_wheel_collision" type="cylinder" size="0.1 0.03" pos="-0.2 -0.2 0"/>
    </body></worldbody></mujoco>"""
    with TemporaryDirectory() as scratch:
        path = Path(scratch) / "robot.xml"
        path.write_text(xml, encoding="utf-8")
        plain = load_robot_spec(path, has_wheel_guards=False)
        assert [g.name for g in plain.geoms if g.name.endswith("_guard")] == []
        with_guards = load_robot_spec(path, has_wheel_guards=True)
        guards = [g for g in with_guards.geoms if g.name.endswith("_guard")]
        assert sorted(g.name for g in guards) == [
            "FL_wheel_guard",
            "FR_wheel_guard",
            "RL_wheel_guard",
            "RR_wheel_guard",
        ]
        assert all(
            g.contype == WHEEL_GUARD_COLLISION_BIT and g.conaffinity == WHEEL_GUARD_COLLISION_BIT
            for g in guards
        )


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
