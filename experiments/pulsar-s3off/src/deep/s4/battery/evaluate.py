"""Evaluate an exported policy with the shared battery runtime."""

import os
from dataclasses import replace
from functools import partial
from pathlib import Path

from deep.s4.battery.config import BatteryConfig
from deep.s4.battery.runner import (
    PolicyLabel,
    ScenarioEpisode,
    policy_result,
    run_parallel_scenarios,
    run_scenarios,
)
from deep.s4.battery.runtime import BatteryRuntime, RuntimeOptions
from deep.s4.battery.s3_lines import battery_lines, run_line
from deep.s4.battery.scenarios import battery_scenarios


def _worker_episode(
    policy_dir: Path, options: RuntimeOptions, config: BatteryConfig
) -> ScenarioEpisode:
    worker_options = replace(options, scene_tag=f"{options.scene_tag}_{os.getpid()}")
    return BatteryRuntime(policy_dir, worker_options, config).scenario_episode


def evaluate_policy(
    policy_dir: Path,
    options: RuntimeOptions,
    label: PolicyLabel,
    config: BatteryConfig,
    *,
    workers: int = 1,
) -> dict:
    """Collect scenario and S3 line results, then apply the battery scoring rules."""
    runtime = BatteryRuntime(policy_dir, options, config)
    scenarios = battery_scenarios(config, runtime.vx_max_m_s)
    if workers == 1:
        records = run_scenarios(scenarios, runtime.scenario_episode, config)
    else:
        make_episode = partial(_worker_episode, policy_dir, options, config)
        records = run_parallel_scenarios(scenarios, make_episode, config, workers=workers)
    line_reports = []
    if config.line_seed_count:
        for kind, line in battery_lines(label.policy):
            line_reports.append(
                run_line(
                    kind,
                    line,
                    runtime.line_check,
                    runtime.policy_range.allows,
                    config.line_seed_count,
                )
            )
    return policy_result(label, records, line_reports, config)
