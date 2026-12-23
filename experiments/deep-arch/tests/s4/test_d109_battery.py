"""D109 battery switches: Q8 per-seed win rule, Q28 organiser rules, Q29 mean-speed score."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from deep.data.collection.episode_world import EpisodeWorld
from deep.s3.harness.episode import ScriptedEpisode
from deep.s3.harness.run_options import EpisodeRecordingOptions
from deep.s3.harness.world_setup import WorldOptions
from deep.s4 import d109_defaults
from deep.s4.battery import compare
from deep.s4.battery.config import OrganiserFallRule
from deep.s4.battery.config_io import battery_config_from_dict
from deep.s4.battery.episode import BatteryEpisode
from deep.s4.battery.run_metrics import organiser_fall_columns
from deep.s4.battery.runner import PolicyLabel, policy_result, run_scenarios
from deep.s4.battery.scenarios import battery_scenarios, organiser_scenarios
from deep.s4.battery.score import speed_score
from deep.s4.battery.timeline import ScheduledTimeline
from tests.s3 import run_checks
from tests.s4.battery_fixtures import CONFIG_VALUES, SyntheticPolicy, make_config, timing_of

TICK_S = 0.02


def _d109_config(**changes: object):
    """Synthetic config with the D109 switches; organiser commands 6 s long (Q28)."""
    values = d109_defaults.battery_values(CONFIG_VALUES)
    values["organiser"] = values["organiser"] | {"command_duration_s": 6.0}
    return replace(battery_config_from_dict(values), **changes)


def test_old_defaults_are_kept(_output: Path) -> None:
    config = make_config()
    assert config.compare.win_rule == "both_reported"
    assert not config.organiser.add_both_pushes_run and config.organiser.fall_rule is None
    assert len([s for s in organiser_scenarios(config) if s.kind == "push"]) == 2
    d109 = _d109_config()
    assert d109.compare.win_rule == "per_seed_bootstrap"
    assert d109.score.score_order == "mean_speed_then_top_speed"
    assert d109.organiser.fall_rule == OrganiserFallRule()


def test_both_pushes_run_is_added_two_seconds_apart(_output: Path) -> None:
    pushes = [s for s in organiser_scenarios(_d109_config()) if s.kind == "push"]
    assert len(pushes) == 3  # left, right, and one run with both (Q28 second reading)
    both = pushes[-1]
    assert both.push.start_after_command_s == 1.0 and both.command_m_s == 5
    assert [push.start_after_command_s for push in both.later_pushes] == [3.0]
    assert both.later_pushes[0].direction == "sideways"
    try:
        organiser_scenarios(
            make_config(organiser=replace(make_config().organiser, add_both_pushes_run=True))
        )
    except ValueError as error:
        assert "after the 2.0 s command" in str(error)
    else:
        raise AssertionError("a both-pushes run longer than the command must be refused")


def test_both_pushes_are_applied_in_sequence(_output: Path) -> None:
    scenario = next(
        s for s in organiser_scenarios(_d109_config()) if s.name.endswith("push_both_2s_apart")
    )
    world_values = {"push_count": 0, "start": 0, "patch_count": 0, "probe_on": 0, "air_cda": 0}
    data = SimpleNamespace(xfrc_applied=np.zeros((1, 6)), xmat=np.eye(3).reshape(1, 9))
    scene = SimpleNamespace(data=data, index=SimpleNamespace(base_id=0), mass_kg=23.7)
    world = EpisodeWorld(
        scene, world_values, {"mu": 0.8, "stick_n": 0}, 20, np.random.default_rng(0)
    )
    config = _d109_config()
    timeline = ScheduledTimeline(
        scenario.cell(config.world), scenario.segments, timing_of(config), command_ramp_m_s2=None
    )
    driver = SimpleNamespace(runtime=SimpleNamespace(default_joint_pos=np.zeros(16)))
    hooks = BatteryEpisode(
        timeline,
        driver,
        WorldOptions(),
        EpisodeRecordingOptions(),
        (scenario.push, False, scenario.later_pushes),
    )
    with patch.object(ScriptedEpisode, "bind", lambda *_args: None):
        hooks.bind(world, actuator=None)
    forces = {}
    for tick_index in range(int((timeline.test_start_s + 4.0) / TICK_S)):
        elapsed_s = tick_index * TICK_S
        hooks.command(elapsed_s)
        world.apply_forces(elapsed_s)
        forces[round(elapsed_s - timeline.test_start_s, 2)] = data.xfrc_applied[0, :3].copy()
    np.testing.assert_allclose(forces[1.1], [150, 0, 0], atol=1e-9)
    np.testing.assert_allclose(forces[2.0], 0, atol=1e-9)
    np.testing.assert_allclose(forces[3.1], [0, 150, 0], atol=1e-9)


def _trace(tilt_rad: np.ndarray, height_m: float) -> dict:
    time_s = np.arange(tilt_rad.size) * TICK_S
    rpy_rad = np.zeros((tilt_rad.size, 3))
    rpy_rad[:, 1] = tilt_rad
    position_m = np.zeros((tilt_rad.size, 3))
    position_m[:, 2] = height_m
    return {"time_s": time_s, "rpy_rad": rpy_rad, "position_m": position_m}


def test_organiser_fall_rule(_output: Path) -> None:
    rule = OrganiserFallRule()
    assert np.isclose(np.degrees(np.arccos(rule.upright_gravity_z)), 64.16, atol=0.01)
    tick_count = int(6.0 / TICK_S)
    tilt_rad = np.zeros(tick_count)
    tilt_rad[: int(0.04 * tick_count)] = np.radians(70.0)  # 4 % tipped: still a pass
    calm = organiser_fall_columns(_trace(tilt_rad, 0.3), rule, (0.0, 6.0))
    assert np.isclose(calm["upright_fraction"], 0.96) and not calm["organiser_fell"]
    tilt_rad[: int(0.06 * tick_count)] = np.radians(70.0)  # 6 % tipped: < 95 % upright
    assert organiser_fall_columns(_trace(tilt_rad, 0.3), rule, (0.0, 6.0))["organiser_fell"]
    low = organiser_fall_columns(_trace(np.zeros(tick_count), 0.05), rule, (0.0, 6.0))
    assert low["organiser_fell"] and np.isclose(low["height_mean_m"], 0.05)


def test_mean_speed_score(_output: Path) -> None:
    rules = _d109_config().score
    assert speed_score(9.0, 7.5, rules) == 7.5
    assert speed_score(9.0, 7.5, make_config().score) == 0.5 * 9.0 + 0.5 * 7.5


def _arm_results(config, arm: str, tops: tuple[float, ...]) -> list[dict]:
    scenarios = battery_scenarios(config, 9.0)
    results = []
    for seed, top in enumerate(tops):
        policy = SyntheticPolicy(1.0, top)
        records = run_scenarios(
            scenarios, lambda s, run_seed, policy=policy: policy(s, run_seed, config), config
        )
        label = PolicyLabel(policy="p", arm=arm, training_seed=str(seed))
        results.append(policy_result(label, records, [], config))
    return results


def test_per_seed_bootstrap_win_rule(_output: Path) -> None:
    config = _d109_config(scenario_sets=("d77",))
    results = _arm_results(config, "base", (7.0, 7.1, 7.2))
    results += _arm_results(config, "fast", (8.0, 8.1, 8.2))
    rows = {
        row["arm"]: row
        for row in compare.comparison_table(results, "base", config.score, config.compare)
    }
    fast = rows["fast"]
    assert fast["verdict"] == "wins" and len(fast["per_seed"]) == 3
    assert all(row["difference"] > 2 * row["se_bootstrap"] for row in fast["per_seed"])
    assert "reported only" in fast["se_label"]
    rows_ok = [{"difference": 1.0, "se_bootstrap": 0.1}] * 3
    assert compare.per_seed_verdict(rows_ok, (3, 3), 2.0) == "wins"
    one_bad = rows_ok[:2] + [{"difference": 0.1, "se_bootstrap": 0.1}]
    assert compare.per_seed_verdict(one_bad, (3, 3), 2.0) == "no win"
    assert compare.per_seed_verdict(rows_ok, (3, 2), 2.0).startswith("undecided")


def test_top_speed_breaks_a_mean_speed_tie(_output: Path) -> None:
    config = _d109_config(scenario_sets=("d77",))
    results = _arm_results(config, "base", (7.0, 7.1, 7.2))
    results += _arm_results(config, "fast", (8.0, 8.1, 8.2))
    tied = [{"seed_index": index, "difference": 0.01, "se_bootstrap": 1.0} for index in range(3)]
    with patch.object(compare, "per_seed_bootstrap", lambda *_args: tied):
        rows = compare.comparison_table(results, "base", config.score, config.compare)
    fast = next(row for row in rows if row["arm"] == "fast")
    assert fast["verdict"] == "tie on mean speed: wins on top speed"
    assert np.isclose(fast["tie_break_top_speed_difference_m_s"], 1.0)


def run(output_dir: Path) -> list[tuple[str, str, str]]:
    """Run the D109 battery checks."""
    return run_checks(output_dir, globals())
