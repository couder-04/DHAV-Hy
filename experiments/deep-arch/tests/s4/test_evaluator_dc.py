"""CPU checks for evaluator DC legs from training configuration to the battery."""

import json
from dataclasses import asdict, replace
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest import SkipTest, TestCase
from unittest.mock import patch

import torch
import yaml

from deep.s1.frame_layout import FRAME_SIZE, FRAME_SLICES, JOINT_SPEED_SCALE
from deep.s3.limiter.belief_layout import GAUSS_HEAD_COUNT, GAUSS_HEAD_NAMES
from deep.s3.limiter.build import build_limiter
from deep.s3.limiter.export import load_limiter, save_limiter
from deep.s4 import checkpoint_test
from deep.s4.battery import runtime
from deep.s4.env.actuator_curves import joint_torque_limits_nm
from deep.s4.env.mjlab_backend import MjlabBackend
from deep.s4.export.checkpoint import rebuild_actor
from deep.s4.observations.layout import ActorObservationLayout
from deep.s4.robot_config import load_robot_config
from deep.s4.robot_train import _learner, _save, build_constraint, robot_learner_spec
from deep.s4.worlds.planner import WORLD_COLUMNS
from tests.s3 import run_checks
from tests.s3.test_limiter_build import VALUES
from tests.s4 import test_checkpoint_test as checkpoint_fixtures
from tests.s4 import test_tick_graph_parity as backend_fixtures
from tests.s4.test_robot_train import _test_config

LAW = "evaluator_dc"


def test_signed_torque_limits(_output):
    speeds = torch.tensor([0, 5, 9.5, 19, 25], dtype=torch.float64)
    # Upper bound at positive speed, including negative-only torque past no-load speed
    # and the knee's single feasible value at speeds past its corner.
    positive_upper = speeds.new_tensor(
        [
            [40, 80],
            [29.491106849, 37.964427397],
            [20.033103013, 0.132412054],
            [0.066206027, -79.735175893],
            [-12.544465754, -80],
        ]
    )
    columns = [0, 2]
    for sign in (1, -1):
        joint_speeds = (sign * speeds[:, None]).expand(-1, 16)
        scale = torch.ones_like(joint_speeds)
        lower, upper = joint_torque_limits_nm(joint_speeds, scale, scale, leg_actuator_law=LAW)
        if sign == 1:
            torch.testing.assert_close(lower[:, columns], -positive_upper[0].expand(5, -1))
            torch.testing.assert_close(upper[:, columns], positive_upper, atol=1e-8, rtol=0)
        else:
            torch.testing.assert_close(lower[:, columns], -positive_upper, atol=1e-8, rtol=0)
            torch.testing.assert_close(upper[:, columns], positive_upper[0].expand(5, -1))
        torch.testing.assert_close(upper[:, 1], upper[:, 0])
        torch.testing.assert_close(lower[:, 1], lower[:, 0])


def test_robot_config_round_trip(output):
    path = _test_config(output)
    assert load_robot_config(path).robot.leg_actuator_law == "dyno_p50"
    values = json.loads(path.read_text())
    values["robot"]["leg_actuator_law"] = LAW
    path.write_text(json.dumps(values))
    robot = load_robot_config(path).robot
    assert robot.leg_actuator_law == LAW
    values["robot"] = asdict(robot)
    path.write_text(json.dumps(values, default=str))
    assert load_robot_config(path).robot == robot
    values["robot"]["leg_actuator_law"] = "unknown"
    path.write_text(json.dumps(values, default=str))
    with TestCase().assertRaisesRegex(ValueError, "unknown leg_actuator_law"):
        load_robot_config(path)


def _limiter_inputs(values_path, conformal_path, measured_path):
    values = json.loads(VALUES.read_text())
    values["torque_margin"] = {"derating": [1] * 4, "friction_upper_nm": [0] * 4}
    values_path.write_text(json.dumps(values))
    conformal_path.write_text(
        json.dumps({"head_order": GAUSS_HEAD_NAMES, "conformal_k": [1] * GAUSS_HEAD_COUNT})
    )
    measured_path.write_text(
        json.dumps({"torque_headroom_margin": 0, "governor_rate_deadband_m_s2": 0})
    )
    return values


def test_s3_build_and_reload_choose_the_motoring_curve(output):
    paths = [output / f"{name}.json" for name in ("values", "conformal", "measured")]
    values = _limiter_inputs(*paths)
    frame = torch.zeros(3, FRAME_SIZE)
    speeds = torch.tensor([0.0, -5.0, 25.0])
    frame[:, FRAME_SLICES["joint_speeds"]] = speeds[:, None] * JOINT_SPEED_SCALE
    mean = torch.ones(3, GAUSS_HEAD_COUNT)
    sigma = torch.zeros_like(mean)
    dyno = build_limiter(*paths, robots=3)
    assert dyno.leg_actuator_law == "dyno_p50"
    dyno_caps = dyno.torque_available(mean, sigma, frame)
    torch.testing.assert_close(dyno_caps[0, :3], torch.tensor([38.71, 38.71, 77.42]))
    values["leg_actuator_law"] = LAW
    paths[0].write_text(json.dumps(values))
    scripted_path = output / "limiter.pt"
    save_limiter(build_limiter(*paths, robots=3), scripted_path, values_path=paths[2])
    limiter = load_limiter(scripted_path)
    assert limiter.leg_actuator_law == LAW
    caps = limiter.torque_available(mean, sigma, frame)
    torch.testing.assert_close(
        caps[:, :3],
        torch.tensor([[40.0, 40.0, 80.0], [29.491107, 29.491107, 37.964427], [0, 0, 0]]),
    )
    torch.testing.assert_close(caps[:, 3], dyno_caps[:, 3])


@torch.no_grad()
def test_mjlab_applied_torques_match_reader_after_motor_randomisation(output):
    if find_spec("mjlab") is None:
        raise SkipTest("requires mjlab (envs/s4)")
    config = replace(backend_fixtures._config(output), leg_actuator_law=LAW)
    backend = MjlabBackend(config, backend_fixtures._options(), 2, "cpu", seed=17)
    backend_fixtures._reset_backend(backend)
    for name, factors in (("kt", [1.2, 0.9]), ("voltage", [1.1, 0.95]), ("battery_r", [0, 0.2])):
        backend.worlds[:, WORLD_COLUMNS.index(name)] = torch.tensor(factors)
    backend._motor_limits(torch.full((2, 16), 10.0), torch.full((2, 16), 5.0))
    assert backend.torque_scale[0, 0] > 1.3
    assert backend.torque_scale[1, 0] < 0.9 * 0.95
    robot = backend.robot
    positions = robot.data.joint_pos.clone()
    speeds = positions.new_tensor([[0, 5, 5, 0] * 4, [0, -5, -5, 0] * 4])
    robot.write_joint_state_to_sim(positions, speeds)
    leg_columns = [index for index in range(16) if index % 4 != 3]
    for direction in (1, -1):
        robot.set_joint_position_target(positions + 10 * direction)
        backend.scene.write_data_to_sim()
        backend.sim.forward()
        backend.scene.update(config.physics_timestep_s)
        reading = backend.reader.read(backend.torque_scale, backend.speed_scale)
        expected = (
            reading.torque_upper_limits_nm if direction == 1 else reading.torque_lower_limits_nm
        )
        torch.testing.assert_close(
            reading.applied_torques_nm[:, leg_columns], expected[:, leg_columns]
        )


def test_checkpoint_export_and_battery_enforce_the_selected_law(output):
    setup = checkpoint_fixtures._setup(output)
    setup_path = output / "setup.json"
    values = json.loads(setup_path.read_text())
    config_path = output / values["training_config"]
    config = json.loads(config_path.read_text())
    config["robot"]["leg_actuator_law"] = LAW
    config_path.write_text(json.dumps(config))
    values.pop("actuator_model")
    values["actuator"] = "sim"
    setup_path.write_text(json.dumps(values))
    with TestCase().assertRaisesRegex(ValueError, "requires actuator dcmotor or auto"):
        checkpoint_test._load_setup(setup_path)

    values["actuator"] = "dcmotor"
    setup_path.write_text(json.dumps(values))
    with TestCase().assertRaisesRegex(ValueError, "evaluator_dc.*deploy.yaml"):
        checkpoint_test._load_setup(setup_path)
    template_path = setup.export.template_deploy_path
    template = yaml.safe_load(template_path.read_text())
    effort = [40, 40, 80, 14] * 4
    template["effort_limit"] = effort
    template["actuator"] = {
        "kind": ["dc_motor"] * 16,
        "saturation_effort": effort.copy(),
        "velocity_limit": [19.0315, 19.0315, 9.51575, 45] * 4,
    }
    template_path.write_text(yaml.safe_dump(template))
    setup = checkpoint_test._load_setup(setup_path)
    setup = replace(setup, export=replace(setup.export, latency_call_count=20))
    assert setup.actuator_model == "dcmotor"
    training = setup.training
    spec = robot_learner_spec(training, ActorObservationLayout().size)
    learner = _learner(training, spec, build_constraint(training.constraint, "cpu"))
    checkpoint = output / "update-000001.pt"
    _save(checkpoint, learner, 1)
    with TestCase().assertRaisesRegex(ValueError, "dyno_p50.*evaluator_dc"):
        rebuild_actor(checkpoint, training)

    _save(checkpoint, learner, 1, leg_actuator_law=LAW)
    torch.jit.script(checkpoint_fixtures.StreamingStub()).save(str(setup.belief_path))
    limiter_values = _limiter_inputs(setup.limiter_values, setup.conformal_k, setup.measured_values)
    policy_dir = output / "policy"
    with TestCase().assertRaisesRegex(ValueError, "dyno_p50.*evaluator_dc"):
        checkpoint_test._export_checkpoint(checkpoint, setup, policy_dir)
    limiter_values["leg_actuator_law"] = LAW
    setup.limiter_values.write_text(json.dumps(limiter_values))
    assert checkpoint_test._export_checkpoint(checkpoint, setup, policy_dir) == 1
    policy = torch.jit.load(str(policy_dir / "final.pt"), map_location="cpu")
    assert policy.limiter.leg_actuator_law == LAW
    _check_battery_actuator(policy_dir, setup, policy)


def _check_battery_actuator(policy_dir, setup, policy):
    driver = SimpleNamespace(
        policy=policy, command_range=([0, 0, 0], [1, 1, 1]), runtime=SimpleNamespace()
    )
    options = runtime.RuntimeOptions(
        scripts_dir=setup.scripts_dir,
        output_dir=policy_dir.parent,
        scene_tag="test",
        episode_timeout_s=setup.episode_timeout_s,
        actuator_model="sim",
        gains="policy",
    )
    with patch.object(runtime, "_load_drivers", return_value=(None, (driver,), ())) as load:
        with TestCase().assertRaisesRegex(ValueError, "require battery actuator"):
            runtime.BatteryRuntime(policy_dir, options, setup.battery)
        with patch.object(
            runtime, "_geometry", return_value=(SimpleNamespace(base_clearance_m=0.5), {})
        ):
            for mode in ("dcmotor", "auto"):
                runtime.BatteryRuntime(
                    policy_dir, replace(options, actuator_model=mode), setup.battery
                )
                args, kwargs = load.call_args
                assert args[0].actuator_model == "sim"
                assert kwargs["evaluator_actuator_model"] == mode


def run(output_dir: Path) -> list[tuple[str, str, str]]:
    return run_checks(output_dir, globals())
