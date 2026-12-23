"""Run every battery scenario on every episode seed and assemble the per-policy result."""

from collections.abc import Callable
from dataclasses import dataclass
from multiprocessing import get_context

import numpy as np
import torch

from deep.s3.harness.episode import EpisodeResult
from deep.s3.harness.grid import paired_seed
from deep.s4.battery.config import WHEEL_CAP_SET, BatteryConfig
from deep.s4.battery.organiser_table import organiser_summary
from deep.s4.battery.report import TRACE_DUMP_KEY
from deep.s4.battery.run_metrics import RunRules, run_record
from deep.s4.battery.scenarios import Scenario
from deep.s4.battery.score import d77_result
from deep.s4.battery.wheel_cap_metrics import wheel_velocities_rad_s
from deep.s4.battery.wheel_cap_score import wheel_cap_result

# (scenario, seed) -> S3 episode result; the runtime binds the policy and simulator.
ScenarioEpisode = Callable[[Scenario, int], EpisodeResult]
ScenarioEpisodeFactory = Callable[[], ScenarioEpisode]


@dataclass(frozen=True, kw_only=True)
class PolicyLabel:
    """Names of the policy under test: its arm and its training seed (the win-rule seed)."""

    policy: str
    arm: str
    training_seed: str


def run_rules(config: BatteryConfig) -> RunRules:
    """Return the per-run reduction rules of a battery config."""
    cap_rad_s = (
        config.world.wheel_speed_cap_rad_s
        if config.world.wheel_speed_cap_rad_s is not None
        else config.wheel_target_clip_rad_s
    )
    return RunRules(
        tilt_limit_rad=config.score.tilt_limit_rad,
        speed_window_skip_s=config.timing.speed_window_skip_s,
        near_miss_clearance_m=config.organiser.near_miss_clearance_m,
        measure_each_segment=config.timing.measure_each_segment,
        organiser_fall=config.organiser.fall_rule,
        wheel_speed_cap_rad_s=cap_rad_s,
        wheel_cap_model=config.world.wheel_cap_model,
    )


def _compact_trace_dump(trace: dict) -> dict[str, np.ndarray] | None:
    wheel_vel_rad_s = wheel_velocities_rad_s(trace)
    if wheel_vel_rad_s is None or "time_s" not in trace or "motion" not in trace:
        return None
    dump = {
        "time_s": np.asarray(trace["time_s"], dtype=np.float32),
        "wheel_vel_rad_s": np.asarray(wheel_vel_rad_s, dtype=np.float32),
        "vx_m_s": np.asarray(trace["motion"][:, 0], dtype=np.float32),
    }
    if "stick" in trace:
        dump["command_vx_m_s"] = np.asarray(trace["stick"][:, 0], dtype=np.float32)
    if "phase" in trace:
        dump["phase"] = np.asarray(trace["phase"], dtype=np.int32)
    return dump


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
            row = record | {"seed_index": seed_index}
            if scenario.kind in config.save_trace_kinds:
                trace_dump = _compact_trace_dump(result.trace)
                if trace_dump is not None:
                    row[TRACE_DUMP_KEY] = trace_dump
            records.append(row)
    return records


def _run_scenario_chunk(
    scenarios: list[Scenario], make_episode: ScenarioEpisodeFactory, config: BatteryConfig
) -> list[dict]:
    torch.set_num_threads(1)
    return run_scenarios(scenarios, make_episode(), config)


def run_parallel_scenarios(
    scenarios: list[Scenario],
    make_episode: ScenarioEpisodeFactory,
    config: BatteryConfig,
    *,
    workers: int,
) -> list[dict]:
    """Use one runtime per chunk and return the original scenario and seed order."""
    if workers < 1:
        raise ValueError("workers must be positive")
    if not scenarios:
        return []
    if workers == 1:
        return run_scenarios(scenarios, make_episode(), config)
    scenario_count = len(scenarios)
    worker_count = min(workers, scenario_count)
    tasks = [
        (
            scenarios[
                index
                * scenario_count
                // worker_count : (index + 1)
                * scenario_count
                // worker_count
            ],
            make_episode,
            config,
        )
        for index in range(worker_count)
    ]
    with get_context("spawn").Pool(worker_count) as pool:
        chunks = pool.starmap(_run_scenario_chunk, tasks)
    return [record for chunk in chunks for record in chunk]


def policy_result(
    label: PolicyLabel, records: list[dict], line_reports: list[dict], config: BatteryConfig
) -> dict:
    """Return the JSON-ready battery result of one policy (runs, lines, D77, organiser, cap)."""
    has_wheel_cap = any(record.get("scenario_set") == WHEEL_CAP_SET for record in records)
    ref_cap = config.wheel_cap.reference_cap_rad_s if config.wheel_cap is not None else 45.0
    return {
        "policy": label.policy,
        "arm": label.arm,
        "training_seed": label.training_seed,
        "scenario_sets": list(config.scenario_sets),
        "episode_seed_count": config.episode_seed_count,
        "d77": d77_result(records, line_reports, config.score),
        "organiser_2026_11_30": organiser_summary(
            records, count_harness_falls=config.organiser.count_harness_falls
        ),
        **(
            {"wheel_cap": wheel_cap_result(records, config.score, reference_cap_rad_s=ref_cap)}
            if has_wheel_cap
            else {}
        ),
        **({"count_harness_falls": True} if config.organiser.count_harness_falls else {}),
        "lines": line_reports,
        "runs": records,
    }
