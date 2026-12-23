"""CPU tests for Step 0 S4 changes: endings, graded C2, diagnostics, ramps, S3-off."""

import json
import math
import sys
import traceback
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from deep.s1.physics_channels import PhysicsCalibration
from deep.s2.belief_vector import S2_BELIEF_SIZE
from deep.s4 import robot_train
from deep.s4.commands.sampler import JoystickCommandSampler
from deep.s4.costs import leg_hit
from deep.s4.costs.config import FALL_HEIGHT_M, FALL_TILT_RAD
from deep.s4.env.config import S4EnvConfig
from deep.s4.env.mjlab_backend import MjlabBackend, MjlabBackendConfig
from deep.s4.env.mjlab_reader import MjlabReader
from deep.s4.env.robot_environment import (
    BackendStep,
    EpisodePlan,
    RobotEnvironment,
    RobotEnvironmentConfig,
    RobotEnvironmentParts,
)
from deep.s4.env.state_builder import S4StateBuilder, SimulatorReading
from deep.s4.observations.belief import BeliefStage
from deep.s4.observations.layout import ActorObservationLayout
from deep.s4.ppo.diagnostics import term_advantage_diagnostics
from deep.s4.robot_config import load_robot_config
from deep.s4.state import zero_state
from deep.s4.terms import TERM_NAMES, build_terms
from deep.s4.train import main as train_main
from tests.s4.test_b0_fixes import _base_cost_config, _base_reward_config
from tests.s4.test_draws import _command_config
from tests.s4.test_mjlab_reader import ENV_COUNT as READER_ENV_COUNT
from tests.s4.test_mjlab_reader import MARGIN_M, _robot, _sensors
from tests.s4.test_robot_environment import ENV_COUNT, PERIOD_S, ConstantBelief, FakeBackend
from tests.s4.test_robot_train import FixedBackend, _test_config
from tests.s4.test_terms import TERMS


def _env_config(**overrides: object) -> S4EnvConfig:
    defaults: dict[str, object] = {
        "robot_xml_path": Path("unused.xml"),
        "default_joint_positions_rad": (0.0,) * 16,
        "leg_action_bound": 4.0,
    }
    return S4EnvConfig(**(defaults | overrides))


def _backend_stub(config: S4EnvConfig) -> MjlabBackend:
    backend = object.__new__(MjlabBackend)
    backend.config = config
    backend._fall_cos = math.cos(FALL_TILT_RAD)
    return backend


def _standing_reading(count: int) -> SimulatorReading:
    zeros_16 = torch.zeros(count, 16)
    return SimulatorReading(
        base_quaternion_wxyz=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * count),
        base_linear_velocity_world_m_s=torch.zeros(count, 3),
        base_angular_velocity_world_rad_s=torch.zeros(count, 3),
        base_height_m=torch.full((count,), 0.45),
        joint_positions_rad=zeros_16,
        joint_velocities_rad_s=zeros_16,
        applied_torques_nm=zeros_16,
        torque_lower_limits_nm=torch.full((count, 16), -20.0),
        torque_upper_limits_nm=torch.full((count, 16), 20.0),
        wheel_normal_force_n=torch.full((count, 4), 40.0),
        wheel_contact_slip_m_s=torch.zeros(count, 4),
        leg_floor_force_n=torch.zeros(count, 12),
        self_contact_counts=torch.zeros(count, dtype=torch.int64),
        self_contact_max_force_n=torch.zeros(count),
        min_self_clearance_m=torch.full((count,), 0.10),
        fk_clearances_m=torch.tensor([[0.15, 0.30, 0.30]] * count),
    )


def test_episode_endings_fall_height_knee_floor_and_leg_floor() -> None:
    reading = _standing_reading(4)
    reading.base_height_m[:] = torch.tensor([0.10, 0.20, 0.45, 0.45])
    reading.fk_clearances_m[2, 0] = 0.04
    reading.leg_floor_force_n[3, 5] = 1.5

    # Default behaviour: only env 0 (< 0.12 m) terminates.
    default_backend = _backend_stub(_env_config())
    assert default_backend._terminated(reading).tolist() == [True, False, False, False]

    # Raised fall_height_m terminates env 1 (0.20 < 0.25) as well.
    high_fall = _backend_stub(_env_config(fall_height_m=0.25))
    assert high_fall._terminated(reading).tolist() == [True, True, False, False]

    # knee_floor_m terminates env 2 (knee clearance 0.04 < 0.06).
    knee_backend = _backend_stub(_env_config(knee_floor_m=0.06))
    assert knee_backend._terminated(reading).tolist() == [True, False, True, False]

    # is_leg_floor_terminal terminates env 3 (1.5 N > 1.0 N), not <= 1.0 N.
    leg_backend = _backend_stub(_env_config(is_leg_floor_terminal=True))
    assert leg_backend._terminated(reading).tolist() == [True, False, False, True]
    sub_threshold = _standing_reading(2)
    sub_threshold.leg_floor_force_n[0, 2] = 1.0
    sub_threshold.leg_floor_force_n[1, 2] = 1.01
    assert leg_backend._terminated(sub_threshold).tolist() == [False, True]


def test_knee_floor_implies_terrain_relative_calf_clearance() -> None:
    options = MjlabBackendConfig(
        joint_reset_noise_rad=0.0,
        reset_keyframe="stand",
        always_delay=False,
        belief_include_commands=True,
        belief_include_physics=False,
        physics_calibration=PhysicsCalibration(),
        terrain_relative_calf_clearance=False,
    )
    assert not MjlabBackend._uses_terrain_relative_calf_clearance(_env_config(), options)
    assert MjlabBackend._uses_terrain_relative_calf_clearance(
        _env_config(knee_floor_m=0.06), options
    )

    robot = _robot()
    calf_ground_m = torch.tensor([[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, -0.20]])
    # Env 1 RR calf is at world z = 0.05 above terrain z = -0.20 -> 0.25 m terrain-relative.
    ones = torch.ones(READER_ENV_COUNT, 16)
    raw_reading = MjlabReader(
        robot, _sensors(), MARGIN_M, terrain_relative_calf_clearance=False
    ).read(ones, ones, calf_terrain_height_m=calf_ground_m)
    terrain_reading = MjlabReader(
        robot,
        _sensors(),
        MARGIN_M,
        terrain_relative_calf_clearance=MjlabBackend._uses_terrain_relative_calf_clearance(
            _env_config(knee_floor_m=0.06), options
        ),
    ).read(ones, ones, calf_terrain_height_m=calf_ground_m)
    backend = _backend_stub(_env_config(knee_floor_m=0.06, is_self_contact_terminal=False))
    # Without terrain-relative clearance env 1's world z = 0.05 < 0.06 would falsely terminate.
    assert backend._terminated(raw_reading).tolist() == [False, True]
    # With knee_floor_m implying terrain-relative clearance, both are >= 0.20 m -> no termination.
    assert backend._terminated(terrain_reading).tolist() == [False, False]


def test_robot_config_fall_height_consistency_and_optional_keys() -> None:
    with TemporaryDirectory() as scratch:
        path = _test_config(Path(scratch))
        values = json.loads(path.read_text())

        # Matching fall_height_m plus all new optional keys succeed.
        values["robot"].update(fall_height_m=0.22, knee_floor_m=0.05, is_leg_floor_terminal=True)
        values["costs"].update(
            fall_height_m=0.22,
            clearance_penalty_weight=0.4,
            clearance_penalty_scale_m=0.04,
        )
        values["commands"]["is_ramp_enabled"] = True
        path.write_text(json.dumps(values))
        loaded = load_robot_config(path)
        assert loaded.robot.fall_height_m == 0.22
        assert loaded.robot.knee_floor_m == 0.05
        assert loaded.robot.is_leg_floor_terminal is True
        assert loaded.costs.fall_height_m == 0.22
        assert loaded.costs.clearance_penalty_weight == 0.4
        assert loaded.costs.clearance_penalty_scale_m == 0.04
        assert loaded.commands.is_ramp_enabled is True

        # Explicit nulls keep defaults without error.
        values["robot"].update(fall_height_m=None, knee_floor_m=None, is_leg_floor_terminal=None)
        values["costs"].update(clearance_penalty_weight=None, clearance_penalty_scale_m=None)
        values["costs"].pop("fall_height_m")
        values["commands"]["is_ramp_enabled"] = None
        values["stages"]["limiter_path"] = None
        path.write_text(json.dumps(values))
        null_loaded = load_robot_config(path)
        assert null_loaded.robot.fall_height_m == FALL_HEIGHT_M
        assert null_loaded.robot.knee_floor_m is None
        assert null_loaded.robot.is_leg_floor_terminal is False
        assert null_loaded.costs.clearance_penalty_weight == 0.0
        assert null_loaded.costs.clearance_penalty_scale_m == 0.05
        assert null_loaded.commands.is_ramp_enabled is False
        assert null_loaded.stages.limiter_path is None

        # Mismatched fall_height_m when both are given raises ValueError.
        values["robot"]["fall_height_m"] = 0.25
        values["costs"]["fall_height_m"] = 0.12
        path.write_text(json.dumps(values))
        try:
            load_robot_config(path)
        except ValueError as error:
            assert "fall_height_m" in str(error)
        else:
            raise AssertionError("mismatched robot.fall_height_m and costs.fall_height_m accepted")


def test_graded_clearance_inside_c2_preserves_defaults_and_term_count() -> None:
    floor_hit = torch.zeros(3, 12, dtype=torch.bool)
    floor_hit[2, 0] = True
    state = replace(
        zero_state(3),
        leg_floor_contacts=floor_hit,
        fk_clearances_m=torch.tensor(
            [
                [0.15, 0.30, 0.30],  # above all floors (0.08, 0.25, 0.24)
                [0.05, 0.20, 0.24],  # deficits (0.03, 0.05, 0.0), no physical hit
                [0.03, 0.25, 0.19],  # deficits (0.05, 0.0, 0.05) + physical hit
            ]
        ),
        min_self_clearance_m=torch.full((3,), 0.10),
    )

    # Default weight 0 keeps today's exact output.
    base = _base_cost_config(cat_physical_only=True)
    torch.testing.assert_close(leg_hit(state, base), torch.tensor([0.0, 0.0, 1.0]))

    # Non-cat_physical_only ignores clearance_penalty_weight.
    non_physical = _base_cost_config(
        cat_physical_only=False, clearance_penalty_weight=0.5, clearance_penalty_scale_m=0.05
    )
    torch.testing.assert_close(leg_hit(state, non_physical), torch.tensor([0.0, 1.0, 1.0]))

    # cat_physical_only with weight > 0 adds weight * sum_k (deficit_k / scale)^2.
    graded = _base_cost_config(
        cat_physical_only=True, clearance_penalty_weight=0.5, clearance_penalty_scale_m=0.05
    )
    expected = torch.tensor(
        [
            0.0,
            0.5 * ((0.03 / 0.05) ** 2 + (0.05 / 0.05) ** 2),
            1.0 + 0.5 * ((0.05 / 0.05) ** 2 + (0.05 / 0.05) ** 2),
        ]
    )
    torch.testing.assert_close(leg_hit(state, graded), expected, atol=1e-6, rtol=0)

    # Number of cost terms is unchanged so checkpoints still resume.
    terms = build_terms(_base_reward_config(), graded)
    assert tuple(term.name for term in terms) == TERM_NAMES


def test_learning_diagnostics_advantage_share_cosine_and_env_health() -> None:
    # 1) Direct mathematical verification of share and cosine.
    term_names = ("R_a", "R_b", "C_x")
    # Shape (4, 1, 3): R_a = [1, -1, 1, -1], R_b = [1, 1, -1, -1] (orthogonal), C_x = [-2, 2, -2, 2]
    term_adv = torch.tensor(
        [
            [[1.0, 1.0, -2.0]],
            [[-1.0, 1.0, 2.0]],
            [[1.0, -1.0, -2.0]],
            [[-1.0, -1.0, 2.0]],
        ]
    )
    # Signed weights: +1.0 for R_a, +0.0 for R_b, -0.5 for C_x -> weighted C_x = [1, -1, 1, -1].
    signed_weights = torch.tensor([1.0, 0.0, -0.5])
    mixed = (term_adv * signed_weights).sum(dim=-1)
    mixed_norm = (mixed - mixed.mean()) / (mixed.std() + 1e-8)
    shares, cosines = term_advantage_diagnostics(term_adv, signed_weights, mixed_norm, term_names)
    assert abs(shares["R_a"] - 0.5) < 1e-6
    assert shares["R_b"] == 0.0
    assert abs(shares["C_x"] - 0.5) < 1e-6
    assert abs(cosines["R_a"] - 1.0) < 1e-5
    assert cosines["R_b"] == 0.0
    assert abs(cosines["C_x"] - 1.0) < 1e-5

    # 2) End-to-end logging to metrics.jsonl with known heights and contacts.
    class DiagBackend(FixedBackend):
        def _report(self, is_terminated: torch.Tensor) -> BackendStep:
            step = super()._report(is_terminated)
            step.reading.base_height_m[:] = torch.tensor([0.20, 0.40, 0.60])
            step.reading.leg_floor_force_n[0, 0] = 5.0  # leg-floor contact on robot 0
            step.reading.self_contact_counts[1] = 1  # self contact on robot 1
            return step

    with TemporaryDirectory() as scratch:
        root = Path(scratch)
        path = _test_config(root)
        values = json.loads(path.read_text())
        values["environment"]["is_s3_off"] = True
        values["stages"]["limiter_path"] = None
        values["robot"]["is_self_contact_terminal"] = False
        path.write_text(json.dumps(values))
        argv = ["deep.s4.train", "--config", str(path), "--zero-belief", "--steps", "1"]
        with (
            patch.object(robot_train, "MjlabBackend", DiagBackend),
            patch.object(sys, "argv", argv),
        ):
            assert train_main() == 0
        row = json.loads((root / "out/metrics.jsonl").read_text().splitlines()[0])
        assert set(row["term_advantage_share"]) == set(TERM_NAMES)
        assert set(row["term_advantage_cosine"]) == set(TERM_NAMES)
        assert all(math.isfinite(v) for v in row["term_advantage_share"].values())
        assert all(-1.0 <= v <= 1.0 for v in row["term_advantage_cosine"].values())
        total_share = sum(row["term_advantage_share"].values())
        assert abs(total_share - 1.0) < 1e-5 or total_share == 0.0
        # 2 of 3 robots have contact on every tick -> contact_tick_share == 2/3.
        assert abs(row["contact_tick_share"] - (2.0 / 3.0)) < 1e-6
        # Heights across 6 robot-ticks: [0.20, 0.20, 0.40, 0.40, 0.60, 0.60] -> p50=0.40, p05=0.20.
        assert abs(row["base_height_p05_m"] - 0.20) < 1e-6
        assert abs(row["base_height_p50_m"] - 0.40) < 1e-6


def _ramp_environment(
    *,
    env_count: int = ENV_COUNT,
    is_ramp_enabled: bool,
    ramp_share: float,
    ramp_rate_m_s2: float,
    resample_interval_s: tuple[float, float] = (0.06, 0.06),
) -> RobotEnvironment:
    class SizedBackend(FakeBackend):
        def __init__(self) -> None:
            super().__init__()
            self.env_count = env_count

        def apply_worlds(self, env_mask: torch.Tensor, world_values: torch.Tensor) -> None:
            pass

        def _report(self, is_terminated: torch.Tensor) -> BackendStep:
            reading = _standing_reading(env_count)
            frame = torch.zeros(env_count, 60)
            frame[:, 5] = -1.0
            return BackendStep(reading, frame, torch.zeros(env_count, 8), is_terminated)

        def step(self, actions: torch.Tensor) -> BackendStep:
            self.step_count += 1
            return self._report(torch.zeros(env_count, dtype=torch.bool))

        def observe(self) -> BackendStep:
            return self._report(torch.zeros(env_count, dtype=torch.bool))

    cmd_cfg = _command_config(
        is_ramp_enabled=is_ramp_enabled,
        ramp_share=ramp_share,
        ramp_rate_m_s2=ramp_rate_m_s2,
        resample_interval_s=resample_interval_s,
        band_weights=(0.0, 0.0, 0.0, 1.0, 0.0, 0.0),  # 5-8 m/s so targets are large
        heading_driver_share=0.0,
    )
    parts = RobotEnvironmentParts(
        backend=SizedBackend(),
        planner=lambda count: EpisodePlan(
            world_values=torch.zeros(count, 5),
            episode_length_s=torch.full((count,), 10.0),
            max_speed_m_s=torch.full((count,), 10.0),
            total_mass_kg=torch.full((count,), 15.0),
        ),
        command_sampler=JoystickCommandSampler(cmd_cfg, seed=0),
        belief_stage=BeliefStage(ConstantBelief(), S2_BELIEF_SIZE),
        belief_view=None,
        limiter=None,
        terms=TERMS,
        builder=S4StateBuilder(env_count, PERIOD_S, 0.8),
        layout=ActorObservationLayout(),
        policy_period_s=PERIOD_S,
        seed=0,
    )
    config = RobotEnvironmentConfig(region_top_m_s=11.0, heading_gain_per_s=0.5, is_s3_off=True)
    return RobotEnvironment(parts, config)


def test_joystick_ramp_rate_limit_and_step_share() -> None:
    rate_m_s2 = 2.0
    max_step_m_s = rate_m_s2 * PERIOD_S

    # Default off: commands jump directly to target.
    off_env = _ramp_environment(is_ramp_enabled=False, ramp_share=1.0, ramp_rate_m_s2=rate_m_s2)
    off_env.reset()
    assert off_env.command_ramp is None
    assert float(off_env.governed_command[:, 0].min()) >= 5.0

    # Ramp on with ramp_share=1.0: every tick changes vx by at most rate * period across resamples.
    ramp_env = _ramp_environment(
        is_ramp_enabled=True,
        ramp_share=1.0,
        ramp_rate_m_s2=rate_m_s2,
        resample_interval_s=(0.06, 0.06),
    )
    ramp_env.reset()
    previous_vx = ramp_env.governed_command[:, 0].clone()
    assert bool((previous_vx.abs() <= max_step_m_s + 1e-6).all())
    zero_actions = torch.zeros(ENV_COUNT, 16)
    for _ in range(12):
        ramp_env.step(zero_actions, zero_actions)
        current_vx = ramp_env.governed_command[:, 0].clone()
        delta = (current_vx - previous_vx).abs()
        assert bool((delta <= max_step_m_s + 1e-6).all()), f"delta {delta} > {max_step_m_s}"
        previous_vx = current_vx

    # Mixed ramp_share=0.5: roughly half ramp and half step immediately.
    mixed_env = _ramp_environment(
        env_count=200,
        is_ramp_enabled=True,
        ramp_share=0.5,
        ramp_rate_m_s2=rate_m_s2,
        resample_interval_s=(10.0, 10.0),
    )
    mixed_env.reset()
    assert mixed_env.command_ramp is not None
    ramped_fraction = float(mixed_env.command_ramp.is_ramped.float().mean())
    assert 0.35 < ramped_fraction < 0.65
    ramped = mixed_env.command_ramp.is_ramped
    assert bool((mixed_env.governed_command[ramped, 0] <= max_step_m_s + 1e-6).all())
    assert bool((mixed_env.governed_command[~ramped, 0] >= 5.0 - 1e-6).all())


def run() -> list[tuple[str, str, str]]:
    """Run all Step 0 change tests."""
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
