"""Run one battery scenario through the S3 harness (collection runner + S3 recording)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from deep.data.collection.actuators import EpisodeActuator
from deep.data.collection.episode_hooks import ScriptComplete
from deep.data.collection.episode_runner import DriverRuntime, EpisodeRunner
from deep.data.collection.episode_world import EpisodeScene, EpisodeWorld
from deep.data.collection.evaluator_noise import EvaluatorNoise
from deep.s1.frame_layout import WHEEL_JOINTS
from deep.s3.harness.episode import (
    EpisodeEnvironment,
    EpisodeResult,
    ScriptedEpisode,
    TraceOnlyRecording,
    run_result,
)
from deep.s3.harness.run_options import (
    EpisodeRecordingOptions,
    apply_wheel_target_clip,
    restore_wheel_target_clip,
    save_wheel_target_bounds,
)
from deep.s3.harness.timeline import Phase
from deep.s3.harness.world_setup import WorldOptions, parameters
from deep.s4.battery.config import PushSpec, WheelCapModel, WorldSettings
from deep.s4.battery.scenarios import Scenario
from deep.s4.battery.timeline import ScheduledTimeline

if TYPE_CHECKING:
    from deep.data.collection.episode_world import MjData

PUSH_ANGLE_RAD = {"forward": 0.0, "sideways": np.pi / 2}  # relative to the heading at push start


@dataclass(frozen=True, kw_only=True)
class BatteryEpisodeSettings:
    """Per-policy settings shared by every scenario run."""

    world: WorldSettings
    command_ramp_m_s2: float | None
    stance_clearance_m: float
    worker_index: int = 0


def resolve_episode_wheel_cap(
    scenario: Scenario, world: WorldSettings
) -> tuple[float | None, WheelCapModel]:
    """Resolve per-episode ``(wheel_speed_cap_rad_s, wheel_cap_model)`` from scenario then world."""
    cap_rad_s = (
        scenario.wheel_speed_cap_rad_s
        if scenario.wheel_speed_cap_rad_s is not None
        else world.wheel_speed_cap_rad_s
    )
    cap_model = scenario.wheel_cap_model or world.wheel_cap_model
    return cap_rad_s, cap_model


class BatteryEpisode(ScriptedEpisode):
    """S3 scripted episode with a push given in newtons and an optional unclipped stick."""

    def __init__(
        self,
        timeline: ScheduledTimeline,
        driver: DriverRuntime,
        options: WorldOptions,
        recording: EpisodeRecordingOptions,
        scenario_world: tuple[PushSpec | None, bool] | tuple[PushSpec | None, bool, tuple],
    ) -> None:
        super().__init__(timeline, driver, options, recording)
        self.push, self.is_command_clipped = scenario_world[0], scenario_world[1]
        self.pending_pushes: list[PushSpec] = (
            list(scenario_world[2]) if len(scenario_world) > 2 else []
        )
        self.push_world: EpisodeWorld | None = None

    def bind(self, world: EpisodeWorld, actuator: EpisodeActuator) -> None:
        """Bind as S3 does, then schedule the push with the compiled robot mass."""
        super().bind(world, actuator)
        self.push_world = world
        if self.push is None:
            return
        self._schedule_push(self.push)

    def _schedule_push(self, push: PushSpec) -> None:
        world = self.push_world
        assert world is not None, "bind() schedules the first push"
        delta_speed_m_s = push.force_n * push.duration_s / world.scene.mass_kg
        world.scripted_push = (
            self.timeline.test_start_s + push.start_after_command_s,
            push.duration_s,
            delta_speed_m_s,
            PUSH_ANGLE_RAD[push.direction],
        )
        # Clear frozen push heading so each later push uses the heading at its own start.
        world._scripted_push_heading_rad = None

    def _advance_pushes(self, elapsed_s: float) -> None:
        """Swap in the next push once the current one has ended (D109 Q28 both pushes)."""
        if not self.pending_pushes or self.push_world is None:
            return
        current = self.push_world.scripted_push
        if current is None:
            return
        start_s, duration_s, _, _ = current
        if elapsed_s >= start_s + duration_s:
            self._schedule_push(self.pending_pushes.pop(0))

    def _lateral_command_m_s(self, elapsed_s: float, phase: Phase) -> float:
        if phase != Phase.TEST or not isinstance(self.timeline, ScheduledTimeline):
            return 0.0
        _, vy_m_s, _ = self.timeline.command_vector_at(elapsed_s - self.timeline.test_start_s)
        return vy_m_s

    def command(self, elapsed_s: float) -> NDArray[np.float64]:
        """Return the clipped stick (S3 behaviour) or the requested stick unclipped."""
        self._advance_pushes(elapsed_s)
        if self.is_command_clipped:
            values = super().command(elapsed_s)
            vy_m_s = self._lateral_command_m_s(elapsed_s, self.stick.phase)
            if vy_m_s != 0.0:
                lower, upper = self.driver.command_range
                values = np.array(values, dtype=np.float64, copy=True)
                values[1] = float(np.clip(vy_m_s, lower[1], upper[1]))
                self.command_values = values
            return values
        stick = self.timeline.tick(elapsed_s, 0.0, False)
        if stick is None:
            raise ScriptComplete
        self.stick = stick
        vy_m_s = self._lateral_command_m_s(elapsed_s, stick.phase)
        self.command_values = np.array([stick.speed_m_s, vy_m_s, stick.yaw_rad_s])
        return self.command_values


class WheelSpeedPeak:
    """Accumulate actual and motor-driven wheel speed peaks through the physics-step probe."""

    n = 1  # The evaluator expects a nonempty force array, unused by the battery.

    def __init__(self) -> None:
        self.peak_rad_s: float | None = None
        self.peak_motor_driven_rad_s: float | None = None
        self._dof_ids: list[int] = []
        self._dummy_force_n = np.zeros(self.n)

    def bind(self, scene: EpisodeScene) -> WheelSpeedPeak:
        """Resolve the four wheel velocity indices for the compiled scene."""
        self._dof_ids = [scene.index.dof_idx[index] for index in WHEEL_JOINTS]
        return self

    def read(self, _model: object, data: MjData) -> tuple[NDArray[np.float64], None, None]:
        """Record actual and motor-driven wheel speed peaks after each MuJoCo step."""
        wheel_vel_rad_s = np.asarray(data.qvel[self._dof_ids], dtype=np.float64)
        abs_vel_rad_s = np.abs(wheel_vel_rad_s)
        previous_rad_s = 0.0 if self.peak_rad_s is None else self.peak_rad_s
        self.peak_rad_s = float(np.maximum(previous_rad_s, abs_vel_rad_s.max()))
        actuator_torque_nm = getattr(data, "qfrc_actuator", None)
        if actuator_torque_nm is not None:
            wheel_torque_nm = np.asarray(actuator_torque_nm[self._dof_ids], dtype=np.float64)
            is_driving = (wheel_vel_rad_s * wheel_torque_nm) > 0.0
            previous_driven_rad_s = (
                0.0 if self.peak_motor_driven_rad_s is None else self.peak_motor_driven_rad_s
            )
            step_driven_rad_s = float(abs_vel_rad_s[is_driving].max()) if is_driving.any() else 0.0
            self.peak_motor_driven_rad_s = float(max(previous_driven_rad_s, step_driven_rad_s))
        return self._dummy_force_n, None, None


def run_battery_episode(
    environment: EpisodeEnvironment,
    scenario: Scenario,
    seed: int,
    settings: BatteryEpisodeSettings,
) -> EpisodeResult:
    """Run one scenario with the collection runner, applying and restoring any per-episode cap."""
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
        (scenario.push, settings.world.is_command_clipped, scenario.later_pushes),
    )
    config = replace(environment.config, duration_s=timeline.maximum_duration_s)
    recording = TraceOnlyRecording(settings.worker_index)
    wheel_speed = WheelSpeedPeak()
    runner = EpisodeRunner(
        environment.stack,
        [driver],
        config,
        recording,
        hooks=hooks,
        physics_probe_factory=wheel_speed.bind,
    )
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
    effective_cap_rad_s, effective_model = resolve_episode_wheel_cap(scenario, settings.world)
    previous_bounds_rad_s = None
    if effective_cap_rad_s is not None:
        previous_bounds_rad_s = save_wheel_target_bounds(driver.runtime)
        apply_wheel_target_clip(driver.runtime, effective_cap_rad_s)
    try:
        metadata = runner.run(
            seed, world_values, lambda: environment.scene_tag, evaluator_noise=evaluator_noise
        )
    finally:
        if previous_bounds_rad_s is not None:
            restore_wheel_target_clip(driver.runtime, previous_bounds_rad_s)
        runner.restore()
    if not hooks.samples or any(metadata["mj_warnings"].values()):
        raise RuntimeError(f"invalid simulator rollout warnings: {metadata['mj_warnings']}")
    record = {
        **metadata,
        "peak_wheel_speed_rad_s": wheel_speed.peak_rad_s,
        "physics_peak_wheel_speed_rad_s": wheel_speed.peak_rad_s,
        "physics_peak_motor_driven_wheel_speed_rad_s": wheel_speed.peak_motor_driven_rad_s,
        "wheel_speed_cap_rad_s": effective_cap_rad_s,
        "wheel_cap_model": effective_model,
    }
    return run_result(hooks, record, world_values, settings.stance_clearance_m)
