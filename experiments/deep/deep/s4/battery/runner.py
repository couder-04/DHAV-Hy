"""Run every battery scenario on every episode seed and assemble the per-policy result."""

from collections.abc import Callable
from dataclasses import dataclass

from deep.s3.harness.episode import EpisodeResult
from deep.s3.harness.grid import paired_seed
from deep.s4.battery.config import BatteryConfig
from deep.s4.battery.organiser_table import organiser_summary
from deep.s4.battery.run_metrics import RunRules, run_record
from deep.s4.battery.scenarios import Scenario
from deep.s4.battery.score import d77_result

# (scenario, seed) -> S3 episode result; the runtime binds the policy and simulator.
ScenarioEpisode = Callable[[Scenario, int], EpisodeResult]


@dataclass(frozen=True, kw_only=True)
class PolicyLabel:
    """Names of the policy under test: its arm and its training seed (the win-rule seed)."""

    policy: str
    arm: str
    training_seed: str


def run_rules(config: BatteryConfig) -> RunRules:
    """Return the per-run reduction rules of a battery config."""
    return RunRules(
        tilt_limit_rad=config.score.tilt_limit_rad,
        speed_window_skip_s=config.timing.speed_window_skip_s,
        near_miss_clearance_m=config.organiser.near_miss_clearance_m,
    )


def run_scenarios(
    scenarios: list[Scenario], episode: ScenarioEpisode, config: BatteryConfig
) -> list[dict]:
    """Run each scenario on ``episode_seed_count`` paired seeds and return the run records."""
    rules = run_rules(config)
    records = []
    for scenario in scenarios:
        test_code = scenario.cell(config.world).test
        for seed_index in range(config.episode_seed_count):
            seed = paired_seed(test_code, seed_index, config.base_seed)
            result = episode(scenario, seed)
            record = run_record(result.row | {"seed": seed}, result.trace, scenario, rules)
            records.append(record | {"seed_index": seed_index})
    return records


def policy_result(
    label: PolicyLabel, records: list[dict], line_reports: list[dict], config: BatteryConfig
) -> dict:
    """Return the JSON-ready battery result of one policy (runs, lines, D77, organiser summary)."""
    return {
        "policy": label.policy,
        "arm": label.arm,
        "training_seed": label.training_seed,
        "scenario_sets": list(config.scenario_sets),
        "episode_seed_count": config.episode_seed_count,
        "d77": d77_result(records, line_reports, config.score),
        "organiser_2026_11_30": organiser_summary(records),
        "lines": line_reports,
        "runs": records,
    }
