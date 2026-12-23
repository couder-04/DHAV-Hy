"""Run one organiser rollout and record the policy's observations, actions and truth."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from importlib import import_module
from pathlib import Path
from types import FrameType

import numpy as np
from numpy.typing import NDArray

from deep.data.collection.action_noise import OrnsteinUhlenbeckActionNoise
from deep.data.collection.actuators import EpisodeActuator
from deep.data.collection.config import CollectionConfig
from deep.data.collection.damping_shim import DriverShim
from deep.data.collection.episode_hooks import EpisodeHooks, ScriptComplete
from deep.data.collection.episode_parts import EpisodeMetadata
from deep.data.collection.episode_plan import (
    action_noise_rng,
    command_rng,
    matched_episode_metadata,
)
from deep.data.collection.episode_policy import DriverRuntime as DriverRuntime  # noqa: PLC0414
from deep.data.collection.episode_policy import EpisodePolicy
from deep.data.collection.episode_policy import (
    EpisodeRecording as EpisodeRecording,  # noqa: PLC0414
)
from deep.data.collection.episode_truth import FALL_TILT_RAD, EpisodeTruth
from deep.data.collection.episode_world import (
    EpisodeScene,
    EpisodeWorld,
    SimulationStack,
    prepare_scene,
)
from deep.data.collection.evaluator_noise import EvaluatorNoise
from deep.data.collection.event_truth import EventTruthConfig
from deep.data.collection.excitation import ExcitingSegments
from deep.data.collection.fall_context import FallContext
from deep.data.collection.scene import scene_xml
from deep.data.collection.self_contact_truth import SelfContactTracker
from deep.data.collection.sensor_wrapper import Delays, PolicyHistoryLayout, Sensors, timing_on
from deep.s0 import physics
from deep.s0.commands import CommandSchedule
from deep.s3.metrics.self_contact import SelfContactProbe

WARNING_NAMES = ("mjWARN_BADQACC", "mjWARN_BADQVEL", "mjWARN_BADQPOS", "mjWARN_CNSTRFULL")


# The class name is stored in part metadata on timeouts.
class EpisodeTimeout(Exception):  # noqa: N818
    """Stop a single episode when its wall-clock allowance expires."""


def raise_episode_timeout(signal_number: int, frame: FrameType | None) -> None:
    """Turn the worker's alarm signal into a recoverable episode failure."""
    raise EpisodeTimeout("episode ran past --episode-timeout")


class EpisodeRunner(EpisodePolicy):
    """Manage one episode and act as the evaluator's wrapped driver policy."""

    def __init__(  # noqa: PLR0913
        self,
        stack: SimulationStack,
        drivers: Sequence[DriverRuntime],
        config: CollectionConfig,
        recording: EpisodeRecording,
        *,
        hooks: EpisodeHooks | None = None,
        physics_probe_factory: Callable[[EpisodeScene], object] | None = None,
    ) -> None:
        self.stack, self.drivers, self.config, self.recording = stack, drivers, config, recording
        self.hooks = hooks
        self.physics_probe_factory = physics_probe_factory
        self._actuator: EpisodeActuator | None = None
        self._evaluator_noise: EvaluatorNoise | None = None
        self._fall_context = None
        self._self_contact: SelfContactTracker | None = None
        self._history: NDArray[np.floating] | None = None
        self._previous_action = np.zeros(16, np.float32)
        self._tick_index = 0

    def run(
        self,
        episode_index: int,
        world_parameters: Mapping[str, float],
        scene_tag: Callable[[], str],
        *,
        evaluator_noise: EvaluatorNoise | None = None,
    ) -> EpisodeMetadata:
        """Set up and run a world, returning the metadata saved with its recorded rows."""
        import_module("mujoco")
        self._torch = import_module("torch")
        self._episode_index = episode_index
        self._evaluator_noise = evaluator_noise
        self._setup(world_parameters, scene_tag)
        if self.config.is_raw:
            return self._run_raw()
        if (
            self.hooks is None
            and self._parameters["start"] == 0
            and not self.config.is_fixed_command
        ):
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
        if self.config.event_truth != EventTruthConfig():
            # Old path untouched: event labels are configured only when an option is on.
            self._truth.configure_events(self.config.event_truth)
        if self.config.is_self_contact_label_enabled:
            # After configure_events: the self-contact columns follow the event columns.
            self._self_contact = self._self_contact_tracker()
            self._truth.configure_self_contact(self._self_contact)
        if self.hooks is not None:
            self.hooks.bind(self._world, self._actuator)
        self._driver.runtime.policy = self
        try:
            initial_command = (
                self._schedule[0][2].astype(np.float32)
                if self.hooks is None
                else np.zeros(3, np.float32)
            )
            self._rollout(initial_command)
        except ScriptComplete:
            if self.hooks is None:
                raise
        finally:
            self.restore()
        return self._summary()

    def _setup(self, world_parameters: Mapping[str, float], scene_tag: Callable[[], str]) -> None:
        self._driver = self.drivers[int(world_parameters["driver"])]
        if hasattr(self._driver.policy, "reset"):
            self._driver.policy.reset()
        self._rng = np.random.default_rng(int(world_parameters["seed"]))
        self._parameters = timing_on(
            world_parameters,
            is_delay_always_enabled=self.config.is_delay_always_enabled
            or bool(
                self.config.guaranteed_axis_shares
                and "delays" in self.config.guaranteed_axis_shares
            ),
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
        # Only collection configures shimmed drivers; the S3 harness binds its driver directly
        # and leaves driver_dirs empty, so the folder is looked up only when a shim is set.
        if self.config.driver_shim:
            driver_dir = Path(self.config.driver_dirs[int(world_parameters["driver"])])
            if (
                driver_dir.name in self.config.driver_shim
                or str(driver_dir) in self.config.driver_shim
            ):
                self._actuator.install_driver_shim(self.config.wheel_shim)
        self._period_s = runtime.policy_dt
        if self.config.motor_changes.mid_run_motor_share:
            self._motor_change_ticks = self.config.motor_changes.ticks(
                int(round(self.config.duration_s / self._period_s)), self._rng
            )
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
        if self.hooks is not None:
            return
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
        self._fall_context = (
            FallContext(self._period_s, self._parameters.get("plane_half_size_m", 0.0))
            if self.config.is_fall_context_recorded
            else None
        )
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

    def _self_contact_tracker(self) -> SelfContactTracker:
        scene = self._scene
        probe = SelfContactProbe(
            scene.mujoco_api,
            scene.model,
            scene.leg_geom_ids | set(scene.wheel_geom_ids),
            scene.index.base_id,
        )
        return SelfContactTracker(probe, self.config.self_contact_window_s)

    def _rollout(self, initial_command: NDArray[np.float32]) -> None:
        scene = self._scene
        evaluator = self.stack.evaluator
        reset_pose = (
            nullcontext()
            if self._evaluator_noise is None
            else self._evaluator_noise.jitter_at_reset(evaluator, scene)
        )
        # The evaluator reads its probe after every physics step; the old call passes none.
        probe: object | None = self._self_contact
        if self.physics_probe_factory is not None:
            if probe is not None:
                raise ValueError("the evaluator accepts one physics probe per rollout")
            probe = self.physics_probe_factory(scene)
        physics_probe = {} if probe is None else {"probe": probe}
        with reset_pose:
            evaluator.rollout(
                scene.model,
                scene.data,
                self._driver.runtime,
                scene.index,
                initial_command,
                self.config.duration_s,
                spawn_dz=scene.deck_height_m,
                **physics_probe,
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
        driver_shim = getattr(self._actuator, "driver_shim", None)
        if isinstance(driver_shim, DriverShim):
            metadata.update(driver_shim.metadata())
            metadata.update(driver_shim.saturation.metadata())
        elif self.config.driver_shim and self._actuator is not None:
            runtime = self._actuator.runtime
            metadata["driver_shim"] = False
            metadata["gain_set"] = {"kp": runtime.kp.tolist(), "kd": runtime.kd.tolist()}
        if self.config.motor_changes.mid_run_motor_share:
            metadata["motor_change_times_s"] = [
                tick * self._period_s for tick in self._motor_change_ticks
            ]
            metadata["motor_change_factor"] = self.config.motor_changes.motor_change_factor
        if self._self_contact is not None:
            metadata.update(self._self_contact.metadata())
        if self._evaluator_noise is not None:
            metadata["randomised"] = self._evaluator_noise.randomised()
        if self._fall_context is not None:
            metadata.update(self._fall_context.metadata())
        return metadata
