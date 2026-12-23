"""Run one organiser rollout and record the policy's observations, actions and truth."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
from types import FrameType
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from deep.data.collection.action_noise import OrnsteinUhlenbeckActionNoise
from deep.data.collection.actuators import EpisodeActuator
from deep.data.collection.config import CollectionConfig
from deep.data.collection.episode_parts import (
    DriverRange,
    EpisodeMetadata,
    EpisodeParts,
    RecordedTick,
)
from deep.data.collection.episode_plan import (
    action_noise_rng,
    command_rng,
    matched_episode_metadata,
)
from deep.data.collection.episode_truth import FALL_TILT_RAD, EpisodeTruth
from deep.data.collection.episode_world import EpisodeWorld, SimulationStack, prepare_scene
from deep.data.collection.excitation import ExcitingSegment, ExcitingSegments
from deep.data.collection.scene import scene_xml
from deep.data.collection.sensor_wrapper import Delays, PolicyHistoryLayout, Sensors, timing_on
from deep.s0 import physics
from deep.s0.commands import CommandSchedule

if TYPE_CHECKING:
    import torch

WARNING_NAMES = ("mjWARN_BADQACC", "mjWARN_BADQVEL", "mjWARN_BADQPOS", "mjWARN_CNSTRFULL")


# The class name is stored in part metadata on timeouts.
class EpisodeTimeout(Exception):  # noqa: N818
    """Stop a single episode when its wall-clock allowance expires."""


def raise_episode_timeout(signal_number: int, frame: FrameType | None) -> None:
    """Turn the worker's alarm signal into a recoverable episode failure."""
    raise EpisodeTimeout("episode ran past --episode-timeout")


@dataclass(frozen=True)
class DriverRuntime:
    """Hold one reusable organiser runtime and its original policy and command limits."""

    runtime: Any
    policy: Any
    command_range: DriverRange


class EpisodeRunner:
    """Manage one episode and act as the evaluator's wrapped driver policy."""

    def __init__(
        self,
        stack: SimulationStack,
        drivers: Sequence[DriverRuntime],
        config: CollectionConfig,
        recording: EpisodeParts,
    ) -> None:
        self.stack, self.drivers, self.config, self.recording = stack, drivers, config, recording
        self._actuator: EpisodeActuator | None = None
        self._history: NDArray[np.floating] | None = None
        self._previous_action = np.zeros(16, np.float32)
        self._tick_index = 0

    def run(
        self,
        episode_index: int,
        world_parameters: Mapping[str, float],
        scene_tag: Callable[[], str],
    ) -> EpisodeMetadata:
        """Set up and run a world, returning the metadata saved with its recorded rows."""
        import_module("mujoco")
        self._torch = import_module("torch")
        self._episode_index = episode_index
        self._setup(world_parameters, scene_tag)
        if self.config.is_raw:
            return self._run_raw()
        if self._parameters["start"] == 0 and not self.config.is_fixed_command:
            self._schedule = [(0.0, np.zeros(3), np.zeros(3))] + [
                (max(1.0, start_s), command, drive_command)
                for start_s, command, drive_command in self._schedule
            ]
        self._world = EpisodeWorld(
            self._scene, self._parameters, self._surface, self.config.duration_s, self._rng
        )
        self._configure_round3()
        assert self._actuator is not None
        self._truth = EpisodeTruth(
            self._world, self.stack.driver_api, self._actuator, self._delays, self._period_s
        )
        self._driver.runtime.policy = self
        try:
            self._rollout(self._schedule[0][2].astype(np.float32))
        finally:
            self.restore()
        return self._summary()

    def _setup(self, world_parameters: Mapping[str, float], scene_tag: Callable[[], str]) -> None:
        self._driver = self.drivers[int(world_parameters["driver"])]
        if hasattr(self._driver.policy, "reset"):
            self._driver.policy.reset()
        self._rng = np.random.default_rng(int(world_parameters["seed"]))
        self._parameters = timing_on(
            world_parameters, is_delay_always_enabled=self.config.is_delay_always_enabled
        )
        self._surface = physics.surface_properties(self._parameters)
        tag = scene_tag()
        worker_index = self.recording.worker_index
        scene_builder = self.stack.scene_builder
        xml, deck_height_m, self._spacing_by_field_m = scene_xml(
            scene_builder, self._parameters, self._surface, self._rng, f"s2_{worker_index:03d}"
        )
        # Cluster jobs can share the scene builder's output folder.
        scene_path = scene_builder.write_scene(xml, f"scene_s2_{tag}_w{worker_index:03d}.xml")
        self._scene = prepare_scene(
            self.stack, scene_path, self._parameters, self._surface, deck_height_m
        )
        runtime = self._driver.runtime
        self._actuator = EpisodeActuator(runtime, self._driver.policy, self._parameters)
        self._actuator.configure(self.stack.driver_api.POLICY_DT, self.config.actuator_model)
        self._period_s = runtime.policy_dt
        self._setup_policy_inputs()

    def _setup_policy_inputs(self) -> None:
        runtime = self._driver.runtime
        frame_width = runtime.num_one_step_obs
        is_term_major = runtime.history_layout == self.stack.driver_api.LAYOUT_TERM_MAJOR
        self._layout = PolicyHistoryLayout(
            history_ticks=runtime.num_obs_history // frame_width,
            frame_width=frame_width,
            is_term_major=is_term_major,
            has_pose_command=is_term_major and not self.config.is_raw and runtime.has_pose_cmd,
        )
        self._sensors = Sensors(self._parameters, self._rng, self._period_s)
        self._delays = Delays(self._parameters, self._rng, self._period_s)
        schedule = CommandSchedule(
            mode=self.config.command_mode,
            hold=self.config.hold,
            driver_range=self._driver.command_range,
        )
        rng = command_rng(self._parameters) if "episode_seed" in self._parameters else self._rng
        self._schedule = schedule.build(self._parameters, self.config.duration_s, rng)
        if self.config.is_fixed_command:
            self._schedule = self._schedule[:1]

    def _configure_round3(self) -> None:
        self._exciting_segments = (
            ExcitingSegments(self.config.exciting_segment_options, self.config.duration_s)
            if self.config.is_exciting_segments_enabled
            else None
        )
        self._action_noise = (
            OrnsteinUhlenbeckActionNoise(
                action_noise_rng(self._parameters),
                self._period_s,
                sigma=self.config.action_noise_ou_sigma,
                tau_s=self.config.action_noise_ou_tau_s,
            )
            if self.config.is_action_noise_ou_enabled
            else None
        )
        if self.config.patch_changes is not None:
            self._world.use_timed_patches(int(round(self.config.duration_s / self._period_s)))
        if self.config.is_carry_robot_values_enabled:
            assert self._actuator is not None
            self._bus_sag_start_factor = self._parameters.get(
                "initial_bus_sag_factor", self._actuator.sag
            )
            self._actuator.set_sag_factor(self._bus_sag_start_factor)
            self._bus_sag_end_factor = self._bus_sag_start_factor

    def restore(self) -> None:
        """Restore the runtime even when setup or the evaluator fails."""
        if self._actuator is not None:
            self._actuator.restore()

    def _rollout(self, initial_command: NDArray[np.float32]) -> None:
        scene = self._scene
        self.stack.evaluator.rollout(
            scene.model,
            scene.data,
            self._driver.runtime,
            scene.index,
            initial_command,
            self.config.duration_s,
            spawn_dz=scene.deck_height_m,
        )

    def _run_raw(self) -> EpisodeMetadata:
        self._driver.runtime.policy = self._driver.policy
        lower, upper = self._driver.command_range
        initial_command = np.clip(self._schedule[0][2], lower, upper).astype(np.float32)
        try:
            self._rollout(initial_command)
        finally:
            self.restore()
        scene = self._scene
        rotation = self.stack.driver_api._rot_from_quat(scene.data.xquat[scene.index.base_id])
        tilt_rad = float(np.arccos(np.clip(rotation[2, 2], -1, 1)))
        return {
            "episode": self._episode_index,
            "raw": True,
            "end_tilt_rad": tilt_rad,
            "fell": tilt_rad > FALL_TILT_RAD,
            "end_x_m": float(scene.data.xpos[scene.index.base_id][0]),
            "cmd": initial_command.tolist(),
            "period_s": self._period_s,
        }

    def __call__(self, policy_input: torch.Tensor) -> torch.Tensor:
        """Run a batch-of-one floating policy input through the evaluator's call path."""
        return self._step(policy_input, self._driver.policy)

    def act_inference(self, policy_input: torch.Tensor) -> torch.Tensor:
        """Run a batch-of-one floating policy input through the inference method."""
        return self._step(policy_input, self._driver.policy.act_inference)

    def _step(
        self,
        policy_input: torch.Tensor,
        policy: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        elapsed_s = self._tick_index * self._period_s
        clean_frame = self._layout.newest(policy_input.numpy().reshape(-1))
        if clean_frame.shape[0] == 57:
            clean_frame = np.concatenate([clean_frame, np.zeros(3, np.float32)])
        exciting_segment = (
            self._exciting_segments.active(elapsed_s)
            if self._exciting_segments is not None
            else None
        )
        if exciting_segment is not None and self._world.is_probe_active(elapsed_s):
            exciting_segment = ExcitingSegment.NONE
        command, drive_command = self._commands(elapsed_s, exciting_segment=exciting_segment)
        clean_frame[0:3] = self._clip_term("velocity_commands", command)
        clean_frame[41:57] = self._clip_term("last_action", self._previous_action)
        joint_torque_nm = self._scene.joint_torque_nm()
        seen_frame = self._delays.frame(self._sensors(clean_frame, joint_torque_nm)).copy()
        # Commands and sent actions are available directly to the controller.
        seen_frame[0:3], seen_frame[41:57] = clean_frame[0:3], clean_frame[41:57]
        sent_action = self._driver_action(policy_input, policy, seen_frame, drive_command)
        self._apply_probe(elapsed_s, sent_action)
        action_noise = self._apply_round3_actions(sent_action, exciting_segment)
        has_recent_push = self._world.apply_forces(elapsed_s)
        # Truth uses the torque limits before the voltage and terrain update for the next tick.
        truth, velocity_world_m_s = self._truth.measure(
            elapsed_s, sent_action, self._previous_action, has_recent_push=has_recent_push
        )
        assert self._actuator is not None
        if self.config.is_carry_robot_values_enabled:
            self._bus_sag_end_factor = self._actuator.sag
        self._actuator.update_sag(joint_torque_nm, self._scene.joint_speed_rad_s())
        self._world.update_grip(
            velocity_world_m_s, self._period_s, next_tick_index=self._tick_index + 1
        )
        self.recording.append(
            RecordedTick(
                seen_frame=seen_frame,
                clean_frame=clean_frame,
                sent_action=sent_action,
                truth=truth,
                elapsed_s=elapsed_s,
                episode_index=self._episode_index,
                exciting_segment=exciting_segment,
                action_noise_ou=action_noise,
            )
        )
        self._previous_action = sent_action.copy()
        self._tick_index += 1
        return self._torch.tensor(self._delays.action(sent_action)).unsqueeze(0)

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
        clip = self._driver.runtime.raw_action_clip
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

    def _summary(self) -> EpisodeMetadata:
        scene = self._scene
        warnings = {
            name: int(scene.data.warning[getattr(scene.mujoco_api.mjtWarning, name)].number)
            for name in WARNING_NAMES
        }
        metadata = {
            "episode": self._episode_index,
            "seed": int(self._parameters["seed"]),
            "bump_spacing_used": self._spacing_by_field_m.get("bump", 0.0),
            "turf_spacing_used": self._spacing_by_field_m.get("turf", 0.0),
            "deck_m": scene.deck_height_m,
            "mass_kg": scene.mass_kg,
            "ticks": self._tick_index,
            "ticks_expected": int(round(self.config.duration_s / self._period_s)),
            "period_s": self._period_s,
            "t_tilt": self._truth.first_tilt_s,
            "t_low_clearance": self._truth.first_low_clearance_s,
            "mj_warnings": warnings,
        }
        metadata.update(
            matched_episode_metadata(
                self._parameters,
                is_carry_robot_values_enabled=self.config.is_carry_robot_values_enabled,
            )
        )
        if self.config.is_carry_robot_values_enabled:
            metadata["bus_sag_start_factor"] = self._bus_sag_start_factor
            metadata["bus_sag_end_factor"] = self._bus_sag_end_factor
        return metadata
