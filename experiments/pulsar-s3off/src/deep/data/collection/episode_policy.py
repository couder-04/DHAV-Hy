"""Wrap each evaluator policy tick with collection observations and actions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from numpy.typing import NDArray

from deep.data.collection.action_noise import OrnsteinUhlenbeckActionNoise
from deep.data.collection.actuators import EpisodeActuator
from deep.data.collection.config import CollectionConfig
from deep.data.collection.episode_hooks import EpisodeHooks
from deep.data.collection.episode_parts import DriverRange, RecordedTick
from deep.data.collection.episode_truth import EpisodeTruth
from deep.data.collection.episode_world import EpisodeScene, EpisodeWorld
from deep.data.collection.evaluator_noise import EvaluatorNoise
from deep.data.collection.excitation import ExcitingSegment, ExcitingSegments
from deep.data.collection.fall_context import FallContext
from deep.data.collection.sensor_wrapper import Delays, PolicyHistoryLayout, Sensors

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class DriverRuntime:
    """Hold one reusable organiser runtime and its original policy and command limits."""

    runtime: Any
    policy: Any
    command_range: DriverRange


class EpisodeRecording(Protocol):
    """Receive collection ticks and identify the scene worker."""

    @property
    def worker_index(self) -> int:
        """Return this writer’s scene worker ID."""
        ...

    def append(self, tick: RecordedTick) -> None:
        """Receive a tick of collection truth."""


@dataclass(frozen=True)
class PolicyObservation:
    """Policy frames (frame_width,) and joint torques (joint_count,) in Nm."""

    clean_frame: NDArray[np.floating]
    seen_frame: NDArray[np.floating]
    drive_command: NDArray[np.floating]
    joint_torque_nm: NDArray[np.float64]


class EpisodePolicy:
    """Handle the evaluator callback for a wrapped episode configured by its runner."""

    config: CollectionConfig
    recording: EpisodeRecording
    hooks: EpisodeHooks | None
    _torch: ModuleType
    _driver: DriverRuntime
    _world: EpisodeWorld
    _scene: EpisodeScene
    _actuator: EpisodeActuator | None
    _truth: EpisodeTruth
    _fall_context: FallContext | None
    _layout: PolicyHistoryLayout
    _sensors: Sensors
    _delays: Delays
    _evaluator_noise: EvaluatorNoise | None
    _history: NDArray[np.floating] | None
    _previous_action: NDArray[np.float32]
    _period_s: float
    _episode_index: int
    _tick_index: int
    _exciting_segments: ExcitingSegments | None
    _action_noise: OrnsteinUhlenbeckActionNoise | None
    _schedule: list[tuple[float, NDArray[np.floating], NDArray[np.floating]]]
    _bus_sag_end_factor: float

    def __call__(self, policy_input: torch.Tensor) -> torch.Tensor:
        """Run a batch-of-one floating policy input through the evaluator's call path."""
        return self._step(policy_input, self._driver.policy)

    def act_inference(self, policy_input: torch.Tensor) -> torch.Tensor:
        """Run a batch-of-one floating policy input through the inference method."""
        return self._step(policy_input, self._driver.policy.act_inference)

    _motor_change_ticks: tuple[int, ...] = ()

    def _step(
        self,
        policy_input: torch.Tensor,
        policy: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        if self._tick_index in self._motor_change_ticks:
            assert self._actuator is not None
            factor = self.config.motor_changes.motor_change_factor
            assert factor is not None
            event_index = self._motor_change_ticks.index(self._tick_index)
            self._actuator.set_motor_change(factor if event_index % 2 == 0 else 1.0)
        elapsed_s = self._tick_index * self._period_s
        exciting_segment = (
            self._exciting_segments.active(elapsed_s)
            if self._exciting_segments is not None
            else None
        )
        if exciting_segment is not None and self._world.is_probe_active(elapsed_s):
            exciting_segment = ExcitingSegment.NONE
        observation = self._observe_policy(policy_input, elapsed_s, exciting_segment)
        sent_action = self._driver_action(
            policy_input, policy, observation.seen_frame, observation.drive_command
        )
        self._apply_probe(elapsed_s, sent_action)
        action_noise = self._apply_round3_actions(sent_action, exciting_segment)
        has_recent_push = self._world.apply_forces(elapsed_s)
        # Truth uses the torque limits before the voltage and terrain update for the next tick.
        truth, velocity_world_m_s = self._truth.measure(
            elapsed_s, sent_action, self._previous_action, has_recent_push=has_recent_push
        )
        self._prepare_next_tick(observation.joint_torque_nm, velocity_world_m_s)
        tick = RecordedTick(
            seen_frame=observation.seen_frame,
            clean_frame=observation.clean_frame,
            sent_action=sent_action,
            truth=truth,
            elapsed_s=elapsed_s,
            episode_index=self._episode_index,
            exciting_segment=exciting_segment,
            action_noise_ou=action_noise,
        )
        return self._finish_tick(tick)

    def _observe_policy(
        self, policy_input: torch.Tensor, elapsed_s: float, exciting_segment: ExcitingSegment | None
    ) -> PolicyObservation:
        clean_frame = self._layout.newest(policy_input.numpy().reshape(-1))
        if clean_frame.shape[0] == 57:
            clean_frame = np.concatenate([clean_frame, np.zeros(3, np.float32)])
        command, drive_command = self._commands(elapsed_s, exciting_segment=exciting_segment)
        clean_frame[0:3] = self._clip_term("velocity_commands", command)
        clean_frame[41:57] = self._clip_term("last_action", self._previous_action)
        joint_torque_nm = self._scene.joint_torque_nm()
        noisy_frame = (
            self._sensors(clean_frame, joint_torque_nm)
            if self._evaluator_noise is None
            else self._evaluator_noise(clean_frame)
        )
        seen_frame = self._delays.frame(noisy_frame).copy()
        # Commands and sent actions are available directly to the controller.
        seen_frame[0:3], seen_frame[41:57] = clean_frame[0:3], clean_frame[41:57]
        return PolicyObservation(clean_frame, seen_frame, drive_command, joint_torque_nm)

    def _prepare_next_tick(
        self, joint_torque_nm: NDArray[np.float64], velocity_world_m_s: NDArray[np.float64]
    ) -> None:
        assert self._actuator is not None
        if self.config.is_carry_robot_values_enabled:
            self._bus_sag_end_factor = self._actuator.sag
        self._actuator.update_sag(joint_torque_nm, self._scene.joint_speed_rad_s())
        self._world.update_grip(
            velocity_world_m_s, self._period_s, next_tick_index=self._tick_index + 1
        )

    def _finish_tick(self, tick: RecordedTick) -> torch.Tensor:
        self.recording.append(tick)
        if self._fall_context is not None:
            scene = self._scene
            position_terrain_m = scene.terrain_rotation.T @ scene.data.xpos[scene.index.base_id]
            self._fall_context.record(tick, position_terrain_m)
        self._previous_action = tick.sent_action.copy()
        self._tick_index += 1
        applied_action = self._delays.action(tick.sent_action)
        if self.hooks is not None:
            self.hooks.record(tick, applied_action)
        shim = self._actuator.driver_shim if self._actuator is not None else None
        if shim is not None:
            scene = self._scene
            applied_action = shim.apply(
                applied_action,
                scene.joint_speed_rad_s(),
                joint_position_rad=scene.data.qpos[np.asarray(scene.index.qpos_idx)],
                # The command as recorded (velocity_commands term clip, m/s).
                command_speed_m_s=float(tick.clean_frame[0]),
            )
        return self._torch.tensor(applied_action).unsqueeze(0)

    def _apply_round3_actions(
        self, sent_action: NDArray[np.float32], exciting_segment: ExcitingSegment | None
    ) -> NDArray[np.float32] | None:
        if exciting_segment is not None:
            assert self._exciting_segments is not None
            self._exciting_segments.apply_action(exciting_segment, sent_action)
        if self._action_noise is None:
            return None
        action_noise = self._action_noise.step()
        sent_action += action_noise
        return action_noise

    def _driver_action(
        self,
        policy_input: torch.Tensor,
        policy: Callable[[torch.Tensor], torch.Tensor],
        seen_frame: NDArray[np.floating],
        drive_command: NDArray[np.floating],
    ) -> NDArray[np.float32]:
        driver_frame = seen_frame.copy()
        driver_frame[0:3] = self._clip_term(
            "velocity_commands", np.clip(drive_command, *self._driver.command_range)
        )
        driver_frame = driver_frame[: self._layout.frame_width]
        self._history = (
            np.tile(driver_frame, (self._layout.history_ticks, 1))
            if self._history is None
            else np.vstack([self._history[1:], driver_frame])
        )
        driver_input = self._torch.tensor(
            self._layout.rebuild(self._history), dtype=policy_input.dtype
        ).reshape(policy_input.shape)
        with self._torch.no_grad():
            action = policy(driver_input).squeeze(0).cpu().numpy().astype(np.float32)
        shim = self._actuator.driver_shim if self._actuator is not None else None
        clip = self._driver.runtime.raw_action_clip if shim is None else shim.raw_action_clip
        if clip is not None:
            action = np.clip(action, -clip, clip)
        return action

    def _apply_probe(self, elapsed_s: float, action: NDArray[np.float32]) -> None:
        probe_start_s = self._world.probe_start_s
        if probe_start_s is not None and probe_start_s + 1.0 <= elapsed_s < probe_start_s + 2.5:
            ramp = 6.0 * (elapsed_s - probe_start_s - 1.0) / 1.5
            action[[3, 7]], action[[11, 15]] = ramp, -ramp
        if probe_start_s is not None and probe_start_s + 2.6 <= elapsed_s < probe_start_s + 2.8:
            action[2] += 0.3

    def _clip_term(self, name: str, values: NDArray[np.floating]) -> NDArray[np.floating]:
        clip = self._driver.runtime.term_clips.get(name)
        return np.clip(values, clip[0], clip[1]) if clip is not None else values

    def _commands(
        self, elapsed_s: float, *, exciting_segment: ExcitingSegment | None = None
    ) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
        if self.hooks is not None:
            command = self.hooks.command(elapsed_s)
            return command, command
        command, drive_command = self._schedule[0][1], self._schedule[0][2]
        for start_s, scheduled_command, scheduled_drive_command in self._schedule:
            if start_s <= elapsed_s:
                command, drive_command = scheduled_command, scheduled_drive_command
        if self._world.is_probe_active(elapsed_s) or exciting_segment in (
            ExcitingSegment.HARD_BRAKE,
            ExcitingSegment.WHEEL_SPIN,
            ExcitingSegment.STANDSTILL,
        ):
            return np.zeros(3), np.zeros(3)
        return command, drive_command
