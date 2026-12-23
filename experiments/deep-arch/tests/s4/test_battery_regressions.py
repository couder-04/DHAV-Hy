"""Regression checks for S4 battery records, schedules, and score gates."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from deep.s3.harness.grid import Cell
from deep.s3.harness.timeline import Phase
from deep.s4.battery.compare import ArmResults, se_bootstrap_episodes
from deep.s4.battery.config import CommandSegment
from deep.s4.battery.organiser_table import organiser_detail_rows
from deep.s4.battery.run_metrics import run_record
from deep.s4.battery.runner import PolicyLabel, policy_result, run_rules
from deep.s4.battery.scenarios import Scenario, organiser_scenarios
from deep.s4.battery.score import floor_failures, gate_failures
from deep.s4.battery.timeline import ScheduledTimeline
from tests.s3 import run_checks
from tests.s4.battery_fixtures import SyntheticPolicy, make_config, timing_of


def test_repeated_segment_instances_follow_schedule(_output: Path) -> None:
    config = make_config()
    start = CommandSegment(duration_s=1.0, vx_m_s=2.0)
    reverse = CommandSegment(duration_s=1.0, vx_m_s=-1.0)
    timeline = ScheduledTimeline(
        Cell(test="B:x", axis="x", speed_m_s=2.0),
        (start, reverse, start),
        timing_of(config),
        command_ramp_m_s2=None,
    )
    assert [timeline.command_at(time_s)[0] for time_s in (0.5, 1.5, 2.5)] == [2, -1, 2]


def test_pre_test_harness_fall_produces_run_record(_output: Path) -> None:
    config = make_config()
    scenario = organiser_scenarios(config)[0]
    episode = SyntheticPolicy(1.0, 10.0)(scenario, 0, config)
    standing = episode.trace["phase"] == Phase.STAND
    keys = ("phase", "time_s", "rpy_rad", "leg_hit", "motion", "stick")
    trace = {key: episode.trace[key][standing] for key in keys}
    record = run_record(
        episode.row | {"events": [{"kind": "fall"}], "phases": {}},
        trace,
        scenario,
        run_rules(config),
    )
    assert record["fell"] and record["harness_fall_events"] == 1
    assert record["window_ticks"] == 0 and record["peak_vx_m_s"] is None
    assert record["fall_time_after_command_s"] is None


def test_each_segment_has_its_own_settle_window(_output: Path) -> None:
    config = make_config()
    config = replace(config, timing=replace(config.timing, measure_each_segment=True))
    scenario = Scenario(
        name="reverse",
        scenario_set="long_run",
        kind="long_run",
        segments=(
            CommandSegment(duration_s=1.0, vx_m_s=0.0),
            CommandSegment(duration_s=1.0, vx_m_s=-1.0),
        ),
    )
    episode = SyntheticPolicy(1.0, 10.0)(scenario, 0, config)
    record = run_record(episode.row, episode.trace, scenario, run_rules(config))
    assert record["window_ticks"] == 50 and record["mean_vx_m_s"] == -0.5
    assert record["per_minute"][0]["window_ticks"] == 50
    assert "slide_back_peak_m_s" not in record


def test_organiser_fall_counts_include_harness_events_when_enabled(_output: Path) -> None:
    config = make_config()
    config = replace(config, organiser=replace(config.organiser, count_harness_falls=True))
    scenario = organiser_scenarios(config)[0]
    episode = SyntheticPolicy(1.0, 10.0)(scenario, 0, config)
    record = run_record(
        episode.row | {"events": [{"kind": "fall"}]}, episode.trace, scenario, run_rules(config)
    )
    assert not record["fell"]
    result = policy_result(
        PolicyLabel(policy="p", arm="a", training_seed="0"), [record], [], config
    )
    summary = result["organiser_2026_11_30"]
    assert summary["falls"] == 1 and summary["max_vx_m_s"] is None
    assert organiser_detail_rows([record], count_harness_falls=True)[0]["fell"]


def test_gated_line_reports_and_finite_floor_metrics_required(_output: Path) -> None:
    config = make_config()
    rules = replace(
        config.score,
        are_lines_gated=True,
        band_vx_error_max_m_s={"0-1": 0.5},
        metric_max={"cot": 1.0},
    )
    assert gate_failures([], [], rules) == ["gated lines: no reports"]
    failures = floor_failures(
        [{"kind": "band", "cot": 0.5}, {"kind": "high", "cot": np.nan}],
        {"0-1": np.nan},
        rules,
    )
    assert len(failures) == 2 and all("non-finite" in failure for failure in failures)


def test_bootstrap_needs_draws_and_at_least_one_replicated_command(_output: Path) -> None:
    config = make_config()
    try:
        replace(config.compare, bootstrap_count=1)
    except ValueError as error:
        assert "bootstrap_count" in str(error)
    else:
        raise AssertionError("a sample standard deviation needs at least two draws")
    run = {"kind": "high", "command_m_s": 6.0, "peak_vx_m_s": 5.0, "mean_vx_m_s": 5.0}
    arm = ArmResults("a", ({"runs": [run]},))
    assert se_bootstrap_episodes(arm, arm, config.score, config.compare) is None


def run(output_dir: Path) -> list[tuple[str, str, str]]:
    """Run the battery checks."""
    return run_checks(output_dir, globals())
