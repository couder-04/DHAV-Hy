"""D109 S4 training items: Q7 mirror, Q22, Q24, Q25, Q26, Q31, Q33, Q34, Q35 (CPU, stand-ins)."""

import math
import tempfile
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from deep.s0.parameters import WORLD_PARAMETER_NAMES
from deep.s2.belief_vector import BELIEF_COLUMN_NAMES
from deep.s4 import d109_defaults
from deep.s4.auxiliary.heads import RunningStandardiser
from deep.s4.costs.config import CostConfig
from deep.s4.distill.config import DaggerConfig
from deep.s4.distill.dataset import AggregatedDataset
from deep.s4.env.action_bound import leg_action_bound_report
from deep.s4.env.config import S4EnvConfig
from deep.s4.env.robot_environment import RobotEnvironmentConfig
from deep.s4.export.export import ExportConfig, build_policy, export_policy
from deep.s4.mirror_table import (
    actor_entries,
    build_table,
    critic_entries,
    mirror_tables,
    table_report,
)
from deep.s4.observations.privileged import privileged_state_size
from deep.s4.observations.terrain import flat_plane_wheel_terrain_height
from deep.s4.references.priors import SteppingReferencePrior
from tests.s4.test_export import HISTORY_TICKS, _config, _parts, _term_major
from tests.s4.test_robot_environment import ENV_COUNT, _environment


def _row(entries: list, name: str) -> dict:
    return next(row for row in table_report(entries) if row["name"] == name)


def test_mirror_tables_follow_the_one_rule():
    tables = mirror_tables()
    assert len(tables.actor_observations.signs) == 210
    critic_size = 210 + privileged_state_size() + len(WORLD_PARAMETER_NAMES)
    assert len(tables.critic_observations.signs) == critic_size
    entries = actor_entries()
    assert _row(entries, "command.1")["sign"] == -1.0  # vy flips
    assert _row(entries, "command.0")["sign"] == 1.0  # vx kept
    hip = _row(entries, "joint_positions.FL_hip")
    assert hip["partner"] == "joint_positions.FR_hip" and hip["sign"] == -1.0
    thigh = _row(entries, "joint_speeds.RL_thigh")
    assert thigh["partner"] == "joint_speeds.RR_thigh" and thigh["sign"] == 1.0
    if "vy.mu" in BELIEF_COLUMN_NAMES:
        assert _row(entries, "belief.vy.mu")["sign"] == -1.0
        assert _row(entries, "belief.vy.sigma")["sign"] == 1.0  # spreads never flip
    critic = critic_entries()
    lower = _row(critic, "torque_lower_limits_nm.FL_hip")
    assert lower["partner"] == "torque_upper_limits_nm.FR_hip" and lower["sign"] == -1.0
    assert _row(critic, "world.side_deg")["sign"] == -1.0


def test_mirroring_twice_is_the_identity():
    generator = torch.Generator().manual_seed(0)
    tables = mirror_tables(include_wheel_terrain_height=True)
    for table in (tables.actor_observations, tables.critic_observations, tables.actions):
        values = torch.randn(5, len(table.signs), generator=generator)
        torch.testing.assert_close(table.apply(table.apply(values)), values)
    terrain = critic_entries(include_wheel_terrain_height=True)
    assert _row(terrain, "wheel_terrain_height_m.RL")["partner"] == "wheel_terrain_height_m.RR"
    try:
        build_table([("a", 1.0), ("a", 1.0)])
    except ValueError as error:
        assert "unique" in str(error)
    else:
        raise AssertionError("duplicate names must be refused")


def test_cost_floor_and_integrator_defaults():
    costs = CostConfig(torque_shaping_weight=1.0, body_jerk_weight_s=0.01)
    assert costs.self_clearance_floor_m == 0.03  # Q22
    env = S4EnvConfig(
        robot_xml_path=Path("robot.xml"),
        default_joint_positions_rad=(0.0,) * 16,
        self_clearance_margin_m=0.1,
        leg_action_bound=1.0,
    )
    assert env.integrator == "implicitfast" == d109_defaults.INTEGRATOR  # Q24


def test_leg_action_bound_from_joint_ranges():
    ranges = {}
    for leg in ("FL", "FR", "RL", "RR"):
        ranges[f"{leg}_hip"] = (-0.5, 0.5)
        ranges[f"{leg}_thigh"] = (-1.0, 2.0)
        ranges[f"{leg}_calf"] = (-2.5, -0.5)
    default_rad = [0.0, 0.65, -1.44, 0.0] * 4
    report = leg_action_bound_report(ranges, default_rad)
    # hip 0.5 / 0.125 = 4.0; thigh max(1.65, 1.35) / 0.25 = 6.6; calf max(1.06, 0.94) / 0.25
    assert math.isclose(report["joints"]["FL_hip"]["action_reach"], 4.0)
    assert math.isclose(report["leg_action_bound"], 6.6)
    assert report["widest_joint"] == "FL_thigh"
    try:
        leg_action_bound_report(ranges, default_rad[:15])
    except ValueError as error:
        assert "16 values" in str(error)
    else:
        raise AssertionError("a short stance must be refused")


def test_governor_rate_deadband_marks_the_ramp_phase():
    environment, _backend, _belief = _environment()
    environment.reset()
    environment.config = RobotEnvironmentConfig(
        region_top_m_s=11.0, heading_gain_per_s=0.5, governor_rate_deadband_m_s2=1.0
    )
    environment.previous_governed_command = torch.zeros(ENV_COUNT, 3)
    environment.governed_command = torch.zeros(ENV_COUNT, 3)
    environment.governed_command[:, 0] = torch.tensor([0.0, 0.05, -0.04])  # 0, 2.5, -2 m/s2
    stick = torch.zeros(ENV_COUNT, 3)
    assert environment._is_command_ramping(stick).tolist() == [False, True, True]
    environment.governed_command[:, 0] = torch.tensor([0.01, 0.01, 0.01])  # 0.5 m/s2
    environment.previous_governed_command[:, 0] = 0.0
    assert environment._is_command_ramping(stick).tolist() == [False, False, False]


def test_wheel_terrain_height_is_appended_to_the_critic():
    environment, _backend, _belief = _environment()
    _actor, plain = environment.reset()
    environment.parts = replace(
        environment.parts, wheel_terrain_height=flat_plane_wheel_terrain_height
    )
    actor, critic = environment.reset()
    assert critic.shape[1] == plain.shape[1] + 4
    assert torch.equal(critic[:, -4:], torch.zeros(ENV_COUNT, 4))
    columns = tuple(range(critic.shape[1] - 4, critic.shape[1]))
    targets = d109_defaults.auxiliary_targets(actor.shape[1], columns)
    names = [target.name for target in targets]
    assert names == ["body_velocity", "grip", "payload", "slope", "wheel_terrain_height"]
    assert all(target.is_standardised and target.weight == 1.0 for target in targets)
    assert len(targets[0].critic_columns) == 3


def test_running_standardiser_matches_batch_moments():
    generator = torch.Generator().manual_seed(1)
    first = torch.randn(40, 3, generator=generator) * 5 + 2
    second = torch.randn(25, 3, generator=generator) * 0.5 - 1
    standardiser = RunningStandardiser(3)
    standardiser.update(first)
    standardiser.update(second)
    every = torch.cat((first, second))
    expected = (every - every.mean(0)) / every.std(0, unbiased=False)
    torch.testing.assert_close(standardiser.standardise(every), expected)


def test_d109_schedules():
    fade = d109_defaults.PRIOR_FADE
    weights = [fade.weight_at(value) for value in (0.0, 0.35, 0.55, 0.75)]
    np.testing.assert_allclose(weights, [1.0, 1.0, 0.5, 0.0], atol=1e-12)
    assert math.isclose(d109_defaults.ANCHOR_FADE.weight_at(0.25), 0.5)
    betas = [d109_defaults.DAGGER_BETA.beta_at(index) for index in range(4)]
    np.testing.assert_allclose(betas, [0.5, 0.38, 0.26, 0.15])
    gait = d109_defaults.gait_prior_config()
    assert gait.kernel_width_rad == 0.25 and gait.minimum_forward_command_m_s == 6.0
    prior = SteppingReferencePrior(d109_defaults.stepping_prior_config())
    commands = torch.tensor(
        [[0.5, 0.3, 0.0], [1.5, 0.3, 0.0], [0.5, 0.1, 0.6], [0.5, 0.1, 0.4], [-0.5, -0.3, 0.0]]
    )
    assert prior.command_gate(commands).tolist() == [1.0, 0.0, 1.0, 0.0, 1.0]


def test_dagger_dataset_keeps_the_newest_samples():
    dataset = AggregatedDataset(5)
    dataset.add_round(torch.arange(3.0)[:, None], torch.zeros(3, 1))
    dataset.add_round(torch.arange(10.0, 14.0)[:, None], torch.zeros(4, 1))
    assert dataset.round_sample_counts == (1, 4)
    assert dataset.round_observations[0].flatten().tolist() == [2.0]
    dataset.add_round(torch.arange(20.0, 26.0)[:, None], torch.zeros(6, 1))
    assert dataset.round_sample_counts == (5,)
    assert dataset.round_observations[0].flatten().tolist() == [21.0, 22.0, 23.0, 24.0, 25.0]
    assert AggregatedDataset().max_sample_count is None  # old behaviour: keep all
    fields = DaggerConfig.__dataclass_fields__
    assert fields["max_sample_count"].default is None
    assert d109_defaults.DAGGER_MAX_SAMPLE_COUNT == 2_000_000


def _first_output(policy, history: np.ndarray) -> torch.Tensor:
    with torch.no_grad():
        return policy(torch.from_numpy(_term_major(history))[None])


def test_export_resets_on_first_call():
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder)
        config = _config(
            output,
            is_reset_on_backfilled_history=False,
            is_reset_on_first_call=d109_defaults.EXPORT_RESET_ON_FIRST_CALL,
        )
        rng = np.random.default_rng(0)
        history = rng.normal(size=(HISTORY_TICKS, 60)).astype(np.float32)
        clean = _first_output(build_policy(_parts(), config), history)
        used = build_policy(_parts(), config)
        for _ in range(5):
            _first_output(used, rng.normal(size=(HISTORY_TICKS, 60)).astype(np.float32))
        old_rule = build_policy(_parts(), replace(config, is_reset_on_first_call=False))
        for _ in range(5):
            _first_output(old_rule, rng.normal(size=(HISTORY_TICKS, 60)).astype(np.float32))
        assert not torch.allclose(_first_output(old_rule, history), clean)
        export_policy((used.s2_network, used.limiter, used.actor), config, output / "export")
        loaded = torch.jit.load(str(output / "export" / "final.pt"), map_location="cpu")
        torch.testing.assert_close(_first_output(loaded, history), clean)
    defaults = ExportConfig(history=config.history, commands=config.commands,
                            template_deploy_path=config.template_deploy_path)  # fmt: skip
    assert (defaults.latency_limit_ms, defaults.latency_statistic) == (10.0, "p99_ms")
    assert not defaults.is_reset_on_first_call  # old default; D109 arms set it


def run():
    """Run every check; return (name, status, note) rows."""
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
