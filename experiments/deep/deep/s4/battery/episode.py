"""Run one battery scenario through the S3 harness (collection runner + S3 recording)."""

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from deep.data.collection.actuators import EpisodeActuator
from deep.data.collection.episode_hooks import ScriptComplete
from deep.data.collection.episode_runner import DriverRuntime, EpisodeRunner
from deep.data.collection.episode_world import EpisodeWorld
from deep.data.collection.evaluator_noise import EvaluatorNoise
from deep.s3.harness.episode import (
    EpisodeEnvironment,
    EpisodeResult,
    ScriptedEpisode,
    TraceOnlyRecording,
    run_result,
)
from deep.s3.harness.run_options import EpisodeRecordingOptions
from deep.s3.harness.world_setup import WorldOptions, parameters
from deep.s4.battery.config import PushSpec, WorldSettings
from deep.s4.battery.scenarios import Scenario
from deep.s4.battery.timeline import ScheduledTimeline

PUSH_ANGLE_RAD = {"forward": 0.0, "sideways": np.pi / 2}  # relative to the heading at push start


@dataclass(frozen=True, kw_only=True)
class BatteryEpisodeSettings:
    """Per-policy settings shared by every scenario run."""

    world: WorldSettings
    command_ramp_m_s2: float | None
    stance_clearance_m: float
    worker_index: int = 0


class BatteryEpisode(ScriptedEpisode):
    """S3 scripted episode with a push given in newtons and an optional unclipped stick."""

    def __init__(
        self,
        timeline: ScheduledTimeline,
        driver: DriverRuntime,
        options: WorldOptions,
        recording: EpisodeRecordingOptions,
        scenario_world: tuple[PushSpec | None, bool],
    ) -> None:
        super().__init__(timeline, driver, options, recording)
        self.push, self.is_command_clipped = scenario_world

    def bind(self, world: EpisodeWorld, actuator: EpisodeActuator) -> None:
        """Bind as S3 does, then schedule the push with the compiled robot mass."""
        super().bind(world, actuator)
        if self.push is None:
            return
        # EpisodeWorld applies mass x delta_v / duration, so this delta_v gives force_n.
        delta_speed_m_s = self.push.force_n * self.push.duration_s / world.scene.mass_kg
        world.scripted_push = (
            self.timeline.test_start_s + self.push.start_after_command_s,
            self.push.duration_s,
            delta_speed_m_s,
            PUSH_ANGLE_RAD[self.push.direction],
        )

    def command(self, elapsed_s: float) -> NDArray[np.float64]:
        """Return the clipped stick (S3 behaviour) or the requested stick unclipped."""
        if self.is_command_clipped:
            return super().command(elapsed_s)
        stick = self.timeline.tick(elapsed_s, 0.0, False)
        if stick is None:
            raise ScriptComplete
        self.stick = stick
        self.command_values = np.array([stick.speed_m_s, 0.0, stick.yaw_rad_s])
        return self.command_values


def run_battery_episode(
    environment: EpisodeEnvironment,
    scenario: Scenario,
    seed: int,
    settings: BatteryEpisodeSettings,
) -> EpisodeResult:
    """Run one scenario with the collection runner, as ``deep.s3.harness.episode.run_episode``."""
    driver = environment.driver
    cell = scenario.cell(settings.world)
    timeline = ScheduledTimeline(
        cell, scenario.segments, environment.timing, command_ramp_m_s2=settings.command_ramp_m_s2
    )
    hooks = BatteryEpisode(
        timeline,
        driver,
        environment.world_options,
        environment.recording,
        (scenario.push, settings.world.is_command_clipped),
    )
    config = replace(environment.config, duration_s=timeline.maximum_duration_s)
    recording = TraceOnlyRecording(settings.worker_index)
    runner = EpisodeRunner(environment.stack, [driver], config, recording, hooks=hooks)
    world_values = parameters(cell, seed, environment.world_options) | scenario.world_overrides()
    evaluator_noise = (
        EvaluatorNoise(
            seed,
            angular_velocity_scale=driver.runtime.ang_vel_scale,
            joint_velocity_scale=driver.runtime.joint_vel_scale,
        )
        if environment.world_options.sensor_noise == "envsuite"
        else None
    )
    try:
        metadata = runner.run(
            seed, world_values, lambda: environment.scene_tag, evaluator_noise=evaluator_noise
        )
    finally:
        runner.restore()
    if not hooks.samples or any(metadata["mj_warnings"].values()):
        raise RuntimeError(f"invalid simulator rollout warnings: {metadata['mj_warnings']}")
    return run_result(hooks, metadata, world_values, settings.stance_clearance_m)
