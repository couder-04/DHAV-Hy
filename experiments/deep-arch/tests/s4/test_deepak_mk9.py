"""Numerical recipe, CPU training integration, and resume checks for S4 MK9."""

import io
import json
import math
import sys
import traceback
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast
from unittest.mock import patch

import torch

from deep.s2.targets import JOINT_NAMES
from deep.s4 import robot_train
from deep.s4.env.mjlab_reader import WHEEL_BODY_NAMES, MjlabReader, RobotEntity
from deep.s4.env.state_builder import S4StateBuilder
from deep.s4.observations.layout import ActorObservationLayout
from deep.s4.references.priors import GAIT_PRIOR_TERM_NAME
from deep.s4.rewards.extra_deepak_mk9 import (
    DEEPAK_MK9_TERM_NAME,
    DeepakMk9Pose,
    deepak_mk9_terms,
)
from deep.s4.robot_checkpoint import CRITIC_HEAD_KEYS, resume_robot_checkpoint
from deep.s4.robot_config import load_robot_config
from deep.s4.robot_learner import _learner, build_constraint, robot_learner_spec
from deep.s4.state import LEG_JOINT_INDICES, DeepakMk9Geometry, DeepakMk9State, zero_state
from deep.s4.train import main
from tests.s4.test_mjlab_reader import _robot, _sensors
from tests.s4.test_robot_environment import ENV_COUNT
from tests.s4.test_robot_train import FixedBackend, _test_config
from tests.s4.test_state_builder import _context, _reading, _yaw_quaternion

CHECKPOINT_DIRECTORY = (
    Path(__file__).resolve().parents[3] / "deep_work/vast_s4/best_candidates/turbo_v3_s3off_u30"
)


def _geometry(count):
    return DeepakMk9Geometry(
        knee_clearances_m=torch.tensor([[0.03, 0.055, 0.1, 0.1]]).expand(count, -1),
        same_side_clearances_m=torch.tensor([[0.21, 0.235]]).expand(count, -1),
        left_right_clearances_m=torch.tensor([[0.19, 0.3]]).expand(count, -1),
        rear_wheel_forward_from_hip_m=torch.tensor([[-0.15, -0.05]]).expand(count, -1),
        wheel_longitudinal_slip_m_s=torch.tensor([[0.4, 9.0, -0.3, 9.0]]).expand(count, -1),
        wheel_lateral_velocity_m_s=torch.tensor([[-0.2, 9.0, 0.1, 9.0]]).expand(count, -1),
    )


def _recipe_fixture():
    state = zero_state(2)
    state.joint_positions_rad[:, :3] = torch.tensor([0.13, 0.2, 0.4])
    state.actions[0, [0, 3]] = torch.tensor([2.0, 3.0])
    state.previous_actions[0, [0, 3]] = torch.tensor([0.5, 1.0])
    state.previous_previous_actions[0, 0] = 0.25
    state.joint_accelerations_rad_s2[0, [0, 3]] = 100.0
    state.applied_torques_nm[0, [0, 3]] = torch.tensor([-9.0, 6.0])
    state.joint_velocities_rad_s[0, [0, 3]] = torch.tensor([2.0, -3.0])
    default_positions_rad = torch.zeros(12)
    default_positions_rad[0] = 0.03
    soft_upper_rad = torch.ones(12)
    soft_upper_rad[2] = 0.3
    pose = DeepakMk9Pose(default_positions_rad, -torch.ones(12), soft_upper_rad)
    saturation_run_ticks = torch.zeros(2, 16, dtype=torch.long)
    saturation_run_ticks[0, [0, 3]] = torch.tensor([4, 10])
    return (
        replace(
            state,
            velocity_commands=torch.tensor([[3.0, 0.0, 0.0], [0.03, 0.02, 0.025]]),
            base_linear_velocity_body_m_s=torch.tensor([[1.5, 0.1, 0.4], [-0.07, 0.02, 0.0]]),
            base_angular_velocity_body_rad_s=torch.tensor([[0.3, 0.4, 0.15], [0.0, 0.0, 0.025]]),
            base_height_m=torch.tensor([0.5105, 0.4802]),
            gravity_body_frame=torch.tensor([[0.3, -0.4, -math.sqrt(0.75)], [0.0, 0.0, -1.0]]),
            wheel_contacts=torch.tensor([[True, False, True, False], [False] * 4]),
            torque_lower_limits_nm=torch.full((2, 16), -10.0),
            torque_upper_limits_nm=torch.full((2, 16), 20.0),
            deepak_mk9=DeepakMk9State(
                _geometry(2), torch.tensor([math.pi / 6, math.pi / 6]), saturation_run_ticks
            ),
        ),
        pose,
    )


# First robot moves at full commanded speed fraction, second meets the standing gate.
EXPECTED_WEIGHTED_TERMS = {
    "track_vx": (3.0 * (math.exp(-25) + 0.25), 3.0 * (math.exp(-0.25) + 0.475)),
    "track_vy": (1.5 * (math.exp(-1) + 0.4), 2.25),
    "track_wz": (2.0 * (math.exp(-1) + 0.85), 4.0),
    "progress": (1.5, 0.0),
    "heading_drift": (-0.75, 0.0),
    "orientation": (-2.5, 0.0),
    "base_height": (-9.0, -0.75),
    "lin_vel_z": (-0.32, 0.0),
    "ang_vel_xy": (-0.025, 0.0),
    "pose": (-0.18, -1.0764),
    "stand_motion": (0.0, -0.53625),
    "action_rate_legs": (-0.045, 0.0),
    "action_rate_wheels": (-0.008, 0.0),
    "action_smooth": (-0.015625, 0.0),
    "joint_acc": (-0.1, 0.0),
    "energy": (-0.036, 0.0),
    "leg_torques": (-0.00405, 0.0),
    "torque_sat": (-0.45, 0.0),
    "sat_run": (-3.7, 0.0),
    "knee_clearance": (-12.5, -12.5),
    "same_side_clearance": (-12.5, -12.5),
    "left_right_clearance": (-10.0, -10.0),
    "joint_limits": (-1.0, -1.0),
    "stance_slip": (-0.0125, 0.0),
    "lateral_slide": (-0.2, 0.0),
    "rear_behind": (-2.0, -2.0),
    "hip_abd": (-0.075, -0.075),
}


def test_recipe_terms_and_turn_gate():
    state, pose = _recipe_fixture()
    assert deepak_mk9_terms(state, pose).keys() == EXPECTED_WEIGHTED_TERMS.keys()
    commands = state.velocity_commands.clone()
    commands[0, 2] = 0.05
    term_values = deepak_mk9_terms(replace(state, velocity_commands=commands), pose)
    assert term_values["heading_drift"][0] == term_values["lateral_slide"][0] == 0.0


def test_history_uses_pre_step_yaw_and_consecutive_saturation_ticks():
    builder = S4StateBuilder(2, 0.02, 0.95, deepak_mk9=True)
    context = replace(_context(), velocity_commands=torch.tensor([[1.0, 0.0, 0.0]] * 2))
    builder.latch_straight_heading(context.velocity_commands, _yaw_quaternion(0.2))
    reading = replace(_reading(yaw=0.5, torque=9.0), deepak_mk9_geometry=_geometry(2))
    reading.applied_torques_nm[:, 1] = 8.0
    for _ in range(3):
        builder.build(reading, context)
    state = builder.build(reading, context)
    assert state.deepak_mk9 is not None
    torch.testing.assert_close(state.deepak_mk9.heading_error_rad, torch.full((2,), 0.3))
    assert state.deepak_mk9.saturation_run_ticks[0, :2].tolist() == [4, 0]
    assert not state.torque_overload_run_s.any()
    first_robot = torch.tensor([True, False])
    builder.reset_straight_heading(first_robot)
    builder.latch_straight_heading(context.velocity_commands, _yaw_quaternion(0.4))
    state = builder.build(reading, context)
    assert state.deepak_mk9 is not None
    torch.testing.assert_close(state.deepak_mk9.heading_error_rad, torch.tensor([0.1, 0.3]))
    builder.reset(first_robot)
    reading.applied_torques_nm[1, 0] = 0.0
    state = builder.build(reading, context)
    assert state.deepak_mk9 is not None
    assert state.deepak_mk9.saturation_run_ticks[:, 0].tolist() == [1, 0]


def test_mjlab_geometry_yaw_projection_and_legacy_fk_parity():
    robot = _robot()
    entity = cast(RobotEntity, robot)
    enabled = MjlabReader(entity, _sensors(), 0.03, deepak_mk9=True)
    legacy = MjlabReader(entity, _sensors(), 0.03)
    robot.data.root_link_quat_w[:] = _yaw_quaternion(math.pi / 2)
    wheel_index = robot.body_names.index(WHEEL_BODY_NAMES[0])
    robot.data.body_link_lin_vel_w[:, wheel_index] = torch.tensor([1.0, -2.0, 3.0])
    front_wheel_joint = robot.joint_names.index("FL_wheel_joint")
    robot.data.joint_vel[:, front_wheel_joint] = -10.0
    scales = torch.ones(2, 1)
    enabled_reading = enabled.read(
        scales, scales, wheel_radius_m=0.1, calf_terrain_height_m=torch.full((2, 4), 0.02)
    )
    legacy_reading = legacy.read(scales, scales, wheel_radius_m=0.1)
    assert legacy_reading.deepak_mk9_geometry is None
    torch.testing.assert_close(enabled_reading.fk_clearances_m, legacy_reading.fk_clearances_m)
    geometry = enabled_reading.deepak_mk9_geometry
    assert geometry is not None
    torch.testing.assert_close(
        geometry.knee_clearances_m[1], torch.tensor([0.18, 0.18, 0.18, 0.03])
    )
    torch.testing.assert_close(geometry.same_side_clearances_m[0], torch.tensor([0.6, 0.6]))
    torch.testing.assert_close(geometry.left_right_clearances_m[0], torch.tensor([0.4, 0.4]))
    torch.testing.assert_close(geometry.rear_wheel_forward_from_hip_m[0], torch.tensor([0.2, -0.2]))
    torch.testing.assert_close(
        geometry.wheel_longitudinal_slip_m_s[0], torch.tensor([-1.0, 0, 0, 0])
    )
    torch.testing.assert_close(
        geometry.wheel_lateral_velocity_m_s[0], torch.tensor([-1.0, 0, 0, 0])
    )


class _Mk9Backend(FixedBackend):
    def __init__(self, *args, deepak_mk9=False):
        self.deepak_mk9 = deepak_mk9
        super().__init__(*args)

    def step(self, actions):
        step = super().step(actions)
        if self.deepak_mk9:
            step = replace(
                step, reading=replace(step.reading, deepak_mk9_geometry=_geometry(ENV_COUNT))
            )
        return step


def test_cli_reward_config_off_parity_and_weighted_means():
    with TemporaryDirectory(dir="/tmp") as scratch:
        root = Path(scratch)
        config_path = _test_config(root)
        values = json.loads(config_path.read_text(encoding="utf-8"))
        values["environment"]["is_s3_off"] = True
        ranges_rad = {JOINT_NAMES[index]: (-1.0, 1.0) for index in LEG_JOINT_INDICES}
        metrics = {}
        for run_name, switch in (("default", None), ("off", False), ("on", True)):
            values["output_dir"] = run_name
            if switch is not None:
                values["extra_rewards"] = {"deepak_mk9": switch}
            config_path.write_text(json.dumps(values), encoding="utf-8")
            args = ["deep.s4.train", "--config", str(config_path), "--zero-belief", "--steps", "1"]
            with (
                patch.object(robot_train, "MjlabBackend", _Mk9Backend),
                patch.object(robot_train, "mjcf_leg_joint_ranges", return_value=ranges_rad),
                patch.object(sys, "argv", args),
                redirect_stdout(io.StringIO()),
            ):
                assert main() == 0
            metrics[run_name] = json.loads(
                (root / run_name / "metrics.jsonl").read_text(encoding="utf-8")
            )
        config = load_robot_config(config_path)
    assert config.extra_rewards.deepak_mk9
    weights = config.training_ppo.reward_weights
    assert weights[DEEPAK_MK9_TERM_NAME] == 1.0 and sum(weights.values()) == 1.0
    timings = {"updates_per_s", "robot_steps_per_s"}
    assert {key: value for key, value in metrics["default"].items() if key not in timings} == {
        key: value for key, value in metrics["off"].items() if key not in timings
    }
    assert "deepak_mk9_terms" not in metrics["off"]
    weighted_means = metrics["on"]["deepak_mk9_terms"]
    assert weighted_means.keys() == EXPECTED_WEIGHTED_TERMS.keys()
    summed_mean = sum(weighted_means.values())
    composite_mean = metrics["on"]["term_means"][DEEPAK_MK9_TERM_NAME]
    assert math.isclose(summed_mean, composite_mean, rel_tol=1e-6, abs_tol=1e-5), (
        summed_mean,
        composite_mean,
    )


def test_resume_real_mk9_head():
    config = load_robot_config(CHECKPOINT_DIRECTORY / "ppo_config.json")
    config = replace(
        config, device="cpu", extra_rewards=replace(config.extra_rewards, deepak_mk9=True)
    )
    assert config.reward_term_names[-2:] == (GAIT_PRIOR_TERM_NAME, DEEPAK_MK9_TERM_NAME)
    spec = robot_learner_spec(config, ActorObservationLayout().size)
    learner = _learner(config, spec, build_constraint(config.constraint, config.device))
    checkpoint_path = CHECKPOINT_DIRECTORY / "update-000030.pt"
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    split = len(config.reward_term_names) - 1
    fresh = {key: learner.parts.critic.state_dict()[key][split].clone() for key in CRITIC_HEAD_KEYS}
    start, _ = resume_robot_checkpoint(
        checkpoint_path,
        learner,
        leg_actuator_law=config.robot.leg_actuator_law,
        reward_count=split + 1,
    )
    assert start == 30 and not learner.optimizer.state
    for key, loaded in learner.parts.actor.state_dict().items():
        if key == "input_scale" and key not in saved["actor"]:
            # Checkpoints from before the input scale load as the unscaled network.
            assert torch.equal(loaded, torch.ones_like(loaded)), key
            continue
        assert torch.equal(loaded, saved["actor"][key]), key
    for key, loaded in learner.parts.critic.state_dict().items():
        expected = saved["critic"][key]
        if key in fresh:
            assert torch.equal(loaded[split], fresh[key]), key
            expected = torch.cat((expected[:split], fresh[key].unsqueeze(0), expected[split:]))
        assert torch.equal(loaded, expected), key


def run():
    state, pose = _recipe_fixture()
    weighted = deepak_mk9_terms(state, pose)
    results = []
    for name, expected in EXPECTED_WEIGHTED_TERMS.items():
        try:
            torch.testing.assert_close(weighted[name], torch.tensor(expected), atol=3e-5, rtol=1e-6)
            results.append((name, "pass", ""))
        except AssertionError:
            results.append((name, "FAIL", traceback.format_exc()))
    for name, check in sorted(globals().items()):
        if not name.startswith("test_"):
            continue
        if (
            name == "test_resume_real_mk9_head"
            and not (CHECKPOINT_DIRECTORY / "update-000030.pt").is_file()
        ):
            results.append((name, "skip", f"external checkpoint absent: {CHECKPOINT_DIRECTORY}"))
            continue
        try:
            check()
            results.append((name, "pass", ""))
        except Exception:
            results.append((name, "FAIL", traceback.format_exc()))
    return results


if __name__ == "__main__":
    results = run()
    for name, status, note in results:
        print(f"{status} {name} {note}")
    sys.exit(any(status == "FAIL" for _, status, _ in results))
