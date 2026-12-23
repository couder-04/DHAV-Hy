"""S4 battery: scenarios, timeline, push force, run records, D77 score, win rule, S3 lines."""

import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from deep.data.collection.episode_world import EpisodeWorld
from deep.s3.harness.episode import ScriptedEpisode
from deep.s3.harness.grid import Cell, paired_seed
from deep.s3.harness.run_options import EpisodeRecordingOptions
from deep.s3.harness.timeline import Phase
from deep.s3.harness.world_setup import WorldOptions
from deep.s4.battery.compare import comparison_table, se_across_seeds
from deep.s4.battery.config import CommandSegment, PushSpec, band_label
from deep.s4.battery.config_io import load_battery_config
from deep.s4.battery.episode import BatteryEpisode
from deep.s4.battery.organiser_table import organiser_summary, organiser_text
from deep.s4.battery.report import read_policy_result, write_policy_result
from deep.s4.battery.runner import PolicyLabel, policy_result, run_scenarios
from deep.s4.battery.s3_lines import battery_lines, run_line, summarize_lines
from deep.s4.battery.scenarios import (
    Scenario,
    battery_scenarios,
    high_commands_m_s,
    organiser_scenarios,
)
from deep.s4.battery.timeline import ScheduledTimeline
from tests.s3 import run_checks
from tests.s4.battery_fixtures import CONFIG_VALUES, SyntheticPolicy, make_config, timing_of

FIXTURE = Path(__file__).parent / "fixtures" / "s3_v6_deepak_him_ppo_lines.json"


def test_bands_and_high_commands(_output: Path) -> None:
    assert [band_label(value) for value in (0, 0.99, 1, 4.5, 5, 8.5, 9, 11, -1)] == [
        "0-1", "0-1", "1-3", "3-5", "5-8", "8-9", "9+", "9+", "1-3",
    ]  # fmt: skip
    assert high_commands_m_s(9.5, 1.0) == (6.0, 7.0, 8.0, 9.0, 9.5)
    assert high_commands_m_s(8.0, 1.0) == (6.0, 7.0, 8.0)
    assert high_commands_m_s(5.0, 1.0) == ()


def test_organiser_set_has_every_named_scenario(_output: Path) -> None:
    config = make_config()
    scenarios = organiser_scenarios(config)
    kinds = Counter(scenario.kind for scenario in scenarios)
    assert kinds == {"flat": 11, "ramp": 8, "push": 2, "payload": 11}
    flat = sorted(s.command_m_s for s in scenarios if s.kind == "flat")
    assert flat == [float(value) for value in range(1, 12)]
    ramps = {(s.slope_deg, s.command_m_s) for s in scenarios if s.kind == "ramp"}
    assert ramps == {(slope, vx) for slope in (15, 25) for vx in (0, 6, 11, -1)}
    pushes = [s for s in scenarios if s.kind == "push"]
    assert all(s.command_m_s == 5 and s.push.force_n == 150 for s in pushes)
    payload = next(s for s in scenarios if s.kind == "payload")
    assert payload.payload_kg == 10
    assert payload.world_overrides() == {"payload_x": 0.05, "payload_y": 0.05, "payload_z": 0.10}
    cell = payload.cell(config.world)
    assert cell.payload_kg == 10 and cell.leg_delay_ms == 0  # delay level "zero"
    every = battery_scenarios(config, 8.0)
    assert len(every) == 3 + 3 + 1 + 32
    long_run = next(s for s in every if s.kind == "long_run")
    assert long_run.duration_s == 300.0 and len(long_run.segments) == 20


def test_scheduled_timeline_phases_and_ramp(_output: Path) -> None:
    config = make_config()
    segments = (
        CommandSegment(duration_s=1.0, vx_m_s=2.0),
        CommandSegment(duration_s=1.0, vx_m_s=-1.0),
    )
    cell = Cell(test="B:x", axis="x", speed_m_s=2.0)
    timeline = ScheduledTimeline(cell, segments, timing_of(config), command_ramp_m_s2=None)
    sticks = [timeline.tick(index * 0.02, 0.0) for index in range(400)]
    sticks = sticks[: sticks.index(None)]
    counts = Counter(stick.phase for stick in sticks)
    assert counts == {Phase.STAND: 25, Phase.TEST: 100, Phase.STOP_RAMP: 13, Phase.STANDSTILL: 20}
    expected = timeline.expected_ticks()
    assert all(expected[phase] == counts.get(phase, 0) for phase in Phase)
    test = [stick.speed_m_s for stick in sticks if stick.phase == Phase.TEST]
    assert test[:50] == [2.0] * 50 and test[50:] == [-1.0] * 50
    ramped = ScheduledTimeline(cell, segments, timing_of(config), command_ramp_m_s2=4.0)
    assert ramped.command_at(0.25) == (1.0, 0.0) and ramped.command_at(1.25) == (1.0, 0.0)


def test_push_is_applied_in_newtons(_output: Path) -> None:
    world_values = {"push_count": 0, "start": 0, "patch_count": 0, "probe_on": 0, "air_cda": 0}
    for direction, expected in (("forward", [150, 0, 0]), ("sideways", [0, 150, 0])):
        data = SimpleNamespace(xfrc_applied=np.zeros((1, 6)), xmat=np.eye(3).reshape(1, 9))
        scene = SimpleNamespace(data=data, index=SimpleNamespace(base_id=0), mass_kg=23.7)
        world = EpisodeWorld(
            scene, world_values, {"mu": 0.8, "stick_n": 0}, 20, np.random.default_rng(0)
        )
        push = PushSpec(force_n=150, direction=direction, start_after_command_s=1, duration_s=0.2)
        scenario = Scenario(
            name="p", scenario_set="s", kind="push",
            segments=(CommandSegment(duration_s=3, vx_m_s=5),), push=push,
        )  # fmt: skip
        timeline = ScheduledTimeline(
            scenario.cell(make_config().world), scenario.segments,
            timing_of(make_config()), command_ramp_m_s2=None,
        )  # fmt: skip
        driver = SimpleNamespace(runtime=SimpleNamespace(default_joint_pos=np.zeros(16)))
        hooks = BatteryEpisode(
            timeline, driver, WorldOptions(), EpisodeRecordingOptions(), (push, True)
        )
        # The S3 bind compiles geometry probes; only the push scheduling is checked here.
        with patch.object(ScriptedEpisode, "bind", lambda *_args: None):
            hooks.bind(world, actuator=None)
        start_s = timeline.test_start_s + 1.0
        world.apply_forces(start_s - 0.02)
        np.testing.assert_array_equal(data.xfrc_applied, 0)
        world.apply_forces(start_s + 0.1)
        np.testing.assert_allclose(data.xfrc_applied[0, :3], expected, atol=1e-9)


def _battery(policy: SyntheticPolicy, name: str, arm: str, seed: str, config=None) -> dict:
    config = config or make_config()
    scenarios = battery_scenarios(config, 9.0)
    records = run_scenarios(scenarios, lambda scenario, s: policy(scenario, s, config), config)
    label = PolicyLabel(policy=name, arm=arm, training_seed=seed)
    return policy_result(label, records, [], config)


def test_run_records_and_organiser_summary(output: Path) -> None:
    result = _battery(SyntheticPolicy(1.0, 8.5, tip_slope_deg=25), "p", "a", "0")
    runs = {(run["scenario"], run["seed_index"]): run for run in result["runs"]}
    flat_six = runs["organiser_2026_11_30/flat_vx_+6", 0]
    assert np.isclose(flat_six["peak_vx_m_s"], 6.0 + flat_six["seed"] % 7 * 0.01)
    assert flat_six["window_ticks"] == 75 and not flat_six["fell"]
    tipped = runs["organiser_2026_11_30/ramp_25deg_vx_+0", 0]
    assert tipped["fell"] and np.isclose(tipped["fall_time_s"], 0.5)
    assert np.isclose(tipped["max_tilt_deg"], np.degrees(2.6))
    assert tipped["slide_back_mean_m_s"] == 0.0
    touched = runs["organiser_2026_11_30/flat_vx_+11", 0]
    assert touched["self_contact_ticks"] == 100 and touched["self_contact_max_force_n"] == 20
    assert touched["self_contact_pairs"] == ["RR_calf | RR_hip"]
    summary = organiser_summary(result["runs"])
    assert summary["runs"] == 64 and summary["falls"] == 8  # 4 ramp commands x 2 seeds
    assert summary["self_contact_rows"] == 2 and summary["near_misses"] == 0
    assert np.isclose(summary["max_vx_m_s"], 8.5 + max(s % 7 for s in [touched["seed"]]) * 0.01)
    assert "8 falls" in organiser_text("p", summary)
    minutes = runs["long_run/5_minutes", 0]["per_minute"]
    assert len(minutes) == 5 and all(not minute["fell"] for minute in minutes)
    path = write_policy_result(result, output / "p")
    assert read_policy_result(path)["d77"] == json.loads(json.dumps(result["d77"]))
    assert (output / "p" / "organiser_2026_11_30.csv").read_text().count("\n") == 65


def test_d77_gate_floors_and_score(_output: Path) -> None:
    result = _battery(SyntheticPolicy(1.0, 8.5, tip_slope_deg=25), "p", "a", "0")
    d77 = result["d77"]
    assert not d77["gate_pass"] and d77["score"] is None and d77["floors_pass"]
    assert any("ramp_25deg" in reason for reason in d77["gate_failures"])
    config = make_config(scenario_sets=("d77",))
    clean = _battery(SyntheticPolicy(1.0, 8.5), "p", "a", "0", config)["d77"]
    assert clean["gate_pass"] and clean["floors_pass"]
    noise = np.mean([seed % 7 * 0.01 for seed in _seeds(config)])
    assert np.isclose(clean["top_speed_m_s"], 8.5 + noise)
    assert np.isclose(clean["mean_speed_m_s"], np.mean([6, 7, 8, 8.5]) + noise)
    assert np.isclose(clean["score"], 0.5 * clean["top_speed_m_s"] + 0.5 * clean["mean_speed_m_s"])
    slow = _battery(SyntheticPolicy(0.5, 8.5), "p", "a", "0", config)["d77"]
    assert not slow["floors_pass"] and slow["score"] is None
    assert any(reason.startswith("band 1-3") for reason in slow["floor_failures"])


def _seeds(config) -> list[int]:
    return [paired_seed("B:d77", index, config.base_seed) for index in range(2)]


def test_win_rule_both_standard_errors(_output: Path) -> None:
    config = make_config(scenario_sets=("d77",))
    results = [
        _battery(SyntheticPolicy(1.0, top), "p", arm, str(seed), config)
        for arm, tops in (("base", (7.0, 7.1, 7.2)), ("fast", (8.0, 8.1, 8.2)))
        for seed, top in enumerate(tops)
    ]
    results.append(_battery(SyntheticPolicy(1.0, 9.0, tip_slope_deg=0), "p", "fall", "0"))
    rows = {
        row["arm"]: row for row in comparison_table(results, "base", config.score, config.compare)
    }
    assert rows["base"]["verdict"] == "reference"
    fast = rows["fast"]
    assert fast["verdict_across_seeds"] == "wins" and fast["verdict_bootstrap_episodes"] == "wins"
    expected_se = se_across_seeds(
        [r["d77"]["score"] for r in results[3:6]], [r["d77"]["score"] for r in results[:3]]
    )
    assert np.isclose(fast["se_across_seeds"], expected_se) and fast["difference"] > 0.5
    assert fast["se_bootstrap_episodes"] > 0
    assert rows["fall"]["verdict"].startswith("loses: gate")
    assert se_across_seeds([1.0], [2.0, 3.0]) is None


def test_s3_v6_line_outcomes_reproduced(_output: Path) -> None:
    fixture = json.loads(FIXTURE.read_text())
    summary = summarize_lines(fixture["lines"], "deepak_him_ppo")
    # design/experiments/s3_garuda_v6_2026-11-30/analysis_design_2026-11-30.txt
    assert summary["line_count"] == 135
    assert summary["outcomes"] == {
        "edge": 13, "all_pass": 54, "fails_first": 8, "not_reached": 0,
        "out_of_range": 60, "no_edge": 0,
    }  # fmt: skip
    assert summary["cell_states"] == {"fail": 32, "out_of_range": 351, "pass": 248}


def test_battery_lines_run_with_d95_edge(_output: Path) -> None:
    selected = battery_lines("deepak_him_ppo")
    kinds = Counter(kind for kind, _ in selected)
    assert kinds == {"push": 10, "stop": 30, "grip": 8}
    kind, line = next((kind, line) for kind, line in selected if kind == "push")

    def check(cell: Cell, seed_index: int, _audit: bool) -> str:
        return "pass" if cell.push_delta_m_s <= 1.0 else "fail"

    report = run_line(kind, line, check, lambda cell: True, seed_count=2)
    assert report["edge_all_easier_pass_index"] == 3 and report["kind"] == "push"
    assert report["coarse"]["4"] == "fail"


def test_config_json_round_trip(output: Path) -> None:
    path = output / "battery.json"
    path.write_text(json.dumps(CONFIG_VALUES))
    assert load_battery_config(path) == make_config()
    broken = dict(CONFIG_VALUES, score=dict(CONFIG_VALUES["score"]))
    del broken["score"]["tilt_limit_rad"]
    path.write_text(json.dumps(broken))
    try:
        load_battery_config(path)
    except TypeError as error:
        assert "tilt_limit_rad" in str(error)
    else:
        raise AssertionError("a missing required value must be refused")


def run(output_dir: Path) -> list[tuple[str, str, str]]:
    """Run the battery checks."""
    return run_checks(output_dir, globals())
