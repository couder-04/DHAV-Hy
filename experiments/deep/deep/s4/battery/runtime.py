"""Load one policy folder (TorchScript + deploy.yaml) into the S3 harness for the battery.

Needs MuJoCo and the organisers' evaluator scripts (``scripts_dir``); tests
replace this module's episode function with a stub.
"""

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from deep.data.collection.cli import _load_drivers
from deep.data.collection.config import CollectionConfig
from deep.jobs.s3_tests.episodes import episode_outcome
from deep.jobs.s3_tests.planner import PolicyRange
from deep.jobs.s3_tests.runtime import RuntimeSettings, _geometry
from deep.s3.edges import EpisodeOutcome
from deep.s3.harness.episode import EpisodeEnvironment, EpisodeResult, run_episode
from deep.s3.harness.grid import Cell, paired_seed
from deep.s3.harness.run_options import EpisodeRecordingOptions, apply_official_gains
from deep.s3.harness.timeline import Timing
from deep.s3.harness.world_setup import WorldOptions
from deep.s4.battery.config import BatteryConfig
from deep.s4.battery.episode import BatteryEpisodeSettings, run_battery_episode
from deep.s4.battery.scenarios import Scenario

# The battery always records self contact (organisers fail it) and smoothness (D77 floors).
BATTERY_RECORDING = EpisodeRecordingOptions(
    is_self_contact_recorded=True, is_smoothness_recorded=True
)


@dataclass(frozen=True, kw_only=True)
class RuntimeOptions:
    """Simulator inputs of a battery run (paths and actuator law are machine / arm choices)."""

    scripts_dir: Path
    output_dir: Path
    scene_tag: str
    episode_timeout_s: float
    actuator_model: str
    gains: Literal["policy", "official"]


class BatteryRuntime:
    """One loaded policy: battery scenarios and S3 line cells as episode functions."""

    def __init__(self, policy_dir: Path, options: RuntimeOptions, config: BatteryConfig) -> None:
        self.config = config
        timing = Timing(
            stand_s=config.timing.stand_s,
            ramp_m_s2=config.timing.stop_ramp_m_s2,
            standstill_s=config.timing.standstill_s,
        )
        world_options = WorldOptions(sensor_noise=config.world.sensor_noise)
        collection = CollectionConfig(
            scripts_dir=str(options.scripts_dir),
            driver_dirs=(str(policy_dir),),
            output_dir=options.output_dir,
            duration_s=0,
            command_mode="driver",
            hold="uniform",
            episode_timeout_s=options.episode_timeout_s,
            actuator_model=options.actuator_model,
            is_delay_always_enabled=True,
        )
        stack, (driver,), _ = _load_drivers(collection)
        if options.gains == "official":
            apply_official_gains(driver.runtime)  # D86: official gains, no shim
        settings = RuntimeSettings(
            scripts=options.scripts_dir,
            policies_dir=policy_dir.parent,
            manifest=policy_dir / "deploy.yaml",
            output=options.output_dir,
            scene_tag=options.scene_tag,
            timeout_s=options.episode_timeout_s,
            timing=timing,
            world=world_options,
        )
        geometry, _ = _geometry(stack, settings, driver)
        self.stance_clearance_m = geometry.base_clearance_m
        lower, upper = (tuple(map(float, bounds)) for bounds in driver.command_range)
        self.policy_range = PolicyRange(lower, upper)
        self.vx_max_m_s = upper[0]
        self.environment = EpisodeEnvironment(
            stack=stack,
            driver=driver,
            config=collection,
            scene_tag=options.scene_tag,
            timing=timing,
            world_options=world_options,
            recording=BATTERY_RECORDING,
        )
        self.line_environment = replace(self.environment, timing=Timing())

    def scenario_episode(self, scenario: Scenario, seed: int) -> EpisodeResult:
        """Run one battery scenario on one seed."""
        settings = BatteryEpisodeSettings(
            world=self.config.world,
            command_ramp_m_s2=self.config.timing.command_ramp_m_s2,
            stance_clearance_m=self.stance_clearance_m,
            worker_index=os.getpid(),
        )
        return run_battery_episode(self.environment, scenario, seed, settings)

    def line_check(self, cell: Cell, seed_index: int, _is_audit: bool) -> EpisodeOutcome:
        """Run one S3 line cell with the S3 script and timing; return its outcome."""
        seed = paired_seed(cell.test, seed_index, self.config.base_seed)
        result = run_episode(
            self.line_environment, cell, seed, os.getpid(), self.stance_clearance_m
        )
        return episode_outcome(result.row)
