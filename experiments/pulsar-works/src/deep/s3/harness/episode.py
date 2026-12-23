"""Run one scripted S3 episode through the normal collection evaluator."""

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from deep.data.collection.actuators import EpisodeActuator
from deep.data.collection.config import CollectionConfig
from deep.data.collection.episode_hooks import ScriptComplete
from deep.data.collection.episode_parts import RecordedTick
from deep.data.collection.episode_runner import DriverRuntime, EpisodeRunner
from deep.data.collection.episode_truth import FALL_HEIGHT_M, FALL_TILT_RAD
from deep.data.collection.episode_world import EpisodeWorld, SimulationStack
from deep.data.collection.evaluator_noise import EvaluatorNoise
from deep.s2.targets import RECORDED_HEAD_NAMES, WHEEL_NAMES
from deep.s3.harness.command_wrapper import clip_stick
from deep.s3.harness.grid import Cell
from deep.s3.harness.run_options import EpisodeRecordingOptions
from deep.s3.harness.timeline import Phase, Stick, Timeline, Timing
from deep.s3.harness.trace import GeometryTrace
from deep.s3.harness.world_setup import ScriptedWorld, WorldOptions, parameters
from deep.s3.metrics.effort import effort_metrics
from deep.s3.metrics.gate import gate_derivatives, gate_metrics
from deep.s3.metrics.physics_rate_contact import PhysicsRateSelfContact
from deep.s3.metrics.self_contact import SelfContactProbe, self_contact_metrics
from deep.s3.metrics.smoothness import smoothness_metrics
from deep.s3.metrics.standstill import standstill_metrics
from deep.s3.metrics.torque_margin import margin_metrics, torque_ratio
from deep.s3.metrics.tracking import command_steps, tracking_metrics

DEFAULT_RECORDING = EpisodeRecordingOptions()
TRUTH_INDEX = {name: index for index, name in enumerate(RECORDED_HEAD_NAMES)}


@dataclass(frozen=True)
class EpisodeResult:
    """JSON-ready record and numeric compressed side-file arrays."""

    row: dict
    trace: dict[str, NDArray]


@dataclass(frozen=True)
class EpisodeEnvironment:
    """Shared runner inputs and S3 settings for one policy."""

    stack: SimulationStack
    driver: DriverRuntime
    config: CollectionConfig
    scene_tag: str
    timing: Timing
    world_options: WorldOptions
    recording: EpisodeRecordingOptions = DEFAULT_RECORDING


@dataclass(frozen=True)
class TraceOnlyRecording:
    """Supply a scene worker ID while the S3 hooks own recording."""

    worker_index: int

    def append(self, tick: RecordedTick) -> None:
        """Leave truth recording to the S3 hook."""


class ScriptedEpisode:
    """Bind a cell timeline to the runner and assemble per-tick trace arrays."""

    def __init__(
        self,
        timeline: Timeline,
        driver: DriverRuntime,
        options: WorldOptions,
        recording: EpisodeRecordingOptions = DEFAULT_RECORDING,
    ) -> None:
        self.timeline, self.driver, self.options = timeline, driver, options
        self.recording = recording
        self.stick = Stick(Phase.STAND)
        self.command_values = np.zeros(3)
        self.samples: list[dict] = []
        self.pairs: list[list[str]] = []
        self.self_contact_pairs: list[list[str]] = []
        self.self_clearance_pairs: list[str | None] = []
        self.self_contact: SelfContactProbe | None = None
        self.physics_contact: PhysicsRateSelfContact | None = None

    def bind(self, world: EpisodeWorld, actuator: EpisodeActuator) -> None:
        """Receive the collection world before the evaluator runs."""
        self.world, self.actuator = world, actuator
        self.script = ScriptedWorld(world, self.timeline, self.options)
        self.geometry = GeometryTrace(world.scene)
        if self.recording.is_self_contact_recorded:
            scene = world.scene
            self.self_contact = SelfContactProbe(
                scene.mujoco_api,
                scene.model,
                scene.leg_geom_ids | set(scene.wheel_geom_ids),
                scene.index.base_id,
            )
            if self.recording.is_self_contact_physics_rate:
                self.physics_contact = PhysicsRateSelfContact(self.self_contact)
                self.physics_contact.install()

    def close(self) -> None:
        """Remove the physics-step reader (a process-wide MuJoCo callback)."""
        if self.physics_contact is not None:
            self.physics_contact.close()

    def command(self, elapsed_s: float) -> NDArray[np.float64]:
        """Advance the script and return the actual clipped (3,) stick."""
        speed_m_s = 0.0
        if self.timeline.cell.test == "T2":
            scene = self.world.scene
            velocity = np.empty(6)
            scene.mujoco_api.mj_objectVelocity(
                scene.model,
                scene.data,
                scene.mujoco_api.mjtObj.mjOBJ_BODY,
                scene.index.base_id,
                velocity,
                0,
            )
            speed_m_s = float(np.linalg.norm(velocity[3:5]))
        stick = self.timeline.tick(elapsed_s, speed_m_s, self.script.patch_crossed(elapsed_s))
        if stick is None:
            raise ScriptComplete
        self.stick = stick
        lower, upper = self.driver.command_range
        self.command_values = clip_stick((stick.speed_m_s, 0.0, stick.yaw_rad_s), lower, upper)
        return self.command_values

    def record(self, tick: RecordedTick, applied_action: NDArray[np.floating]) -> None:
        """Capture collection truth and the compiled model's physical state at a policy tick."""
        scene = self.world.scene
        data, base_id = scene.data, scene.index.base_id
        rotation = self.geometry.scene.data.xmat[base_id].reshape(3, 3)
        pos_m = data.xpos[base_id].copy()
        body_rate_rad_s = rotation.T @ data.cvel[base_id, :3]
        height_m = float(tick.truth[TRUTH_INDEX["height"]])
        terrain_position_m = scene.terrain_rotation.T @ pos_m
        off_terrain = bool(np.max(np.abs(terrain_position_m[:2])) > self.options.plane_size_m / 2)
        peak_force_n, leg_pairs = self.geometry.contacts()
        leg_hit = bool(tick.truth[TRUTH_INDEX["leg_hit"]])
        is_fall = bool(tick.truth[TRUTH_INDEX["fall"]]) and not off_terrain
        tilt = float(np.arccos(np.clip(rotation[2, 2], -1, 1)))
        self.pairs.append(leg_pairs)
        self.samples.append(
            {
                "time_s": tick.elapsed_s,
                "phase": int(self.stick.phase),
                "requested_stick": (self.stick.speed_m_s, 0, self.stick.yaw_rad_s),
                "stick": self.command_values,
                "encoded_stick": tick.seen_frame[:3].copy(),
                "sent_action": tick.sent_action.copy(),
                "applied_action": applied_action.copy(),
                "position_m": pos_m,
                "base_quaternion": data.xquat[base_id].copy(),
                "rpy_rad": (
                    np.arctan2(rotation[2, 1], rotation[2, 2]),
                    np.arcsin(np.clip(-rotation[2, 0], -1, 1)),
                    np.arctan2(rotation[1, 0], rotation[0, 0]),
                ),
                "body_rate_rad_s": body_rate_rad_s,
                "motion": (
                    tick.truth[TRUTH_INDEX["vx_com"]],
                    tick.truth[TRUTH_INDEX["vy_com"]],
                    body_rate_rad_s[2],
                ),
                "velocity_world_m_s": self.world.velocity_world_m_s.copy(),
                "base_clearance_m": height_m if np.isfinite(height_m) else terrain_position_m[2],
                "grip": self.world.grip,
                "wheel_grip": scene.model.geom_friction[scene.wheel_geom_ids, 0],
                "slope_deg": tick.truth[TRUTH_INDEX["slope"]],
                "slip_m_s": [tick.truth[TRUTH_INDEX[f"slip_{wheel}"]] for wheel in WHEEL_NAMES],
                "fall": is_fall,
                "fall_tilt": is_fall and tilt > FALL_TILT_RAD,
                "fall_low_height": is_fall and height_m < FALL_HEIGHT_M,
                "leg_hit": leg_hit,
                "off_terrain": off_terrain,
                "contact_force_n": peak_force_n,
                **self.geometry.clearances(rotation),
                **self._joint_values(),
                **self._self_contact_values(data),
            }
        )

    def _self_contact_values(self, data: object) -> dict:
        if self.self_contact is None:
            return {}
        sample = self.self_contact.read(data)
        self.self_clearance_pairs.append(sample.min_clearance_pair)
        if self.physics_contact is None:
            self.self_contact_pairs.append(sample.pair_names)
            return {
                "self_contact_count": sample.contact_count,
                "self_contact_force_n": sample.max_normal_force_n,
                "self_clearance_m": sample.min_clearance_m,
            }
        # D109 Q20: count the physics steps since the last tick, not this instant.
        window = self.physics_contact.take()
        self.self_contact_pairs.append(window.pair_names)
        return {
            "self_contact_count": window.contact_step_count,
            "self_contact_force_n": window.max_normal_force_n,
            "self_clearance_m": sample.min_clearance_m,
            "physics_step_count": window.step_count,
        }

    def _joint_values(self) -> dict:
        scene = self.world.scene
        speed_rad_s, torque_nm = scene.joint_speed_rad_s(), scene.joint_torque_nm()
        return {
            "joint_position_rad": scene.data.qpos[np.asarray(scene.index.qpos_idx)],
            "joint_speed_rad_s": speed_rad_s,
            "joint_torque_nm": torque_nm,
            "nominal_torque_ratio": torque_ratio(
                torque_nm, self.actuator.nominal_limits(speed_rad_s)
            ),
            "lower_torque_ratio": torque_ratio(
                torque_nm,
                self.actuator.nominal_limits(speed_rad_s, kt_factor=0.7, voltage_factor=0.7),
            ),
        }

    def result(self, metadata: dict, stance_clearance_m: float) -> EpisodeResult:
        """Reduce the trace by phase and attach event times, outcomes and standstill spans."""
        if not self.samples:
            raise ValueError("rollout returned no ticks")
        trace = {
            key: np.asarray([sample[key] for sample in self.samples]) for key in self.samples[0]
        }
        period_s, mass_kg = metadata["period_s"], metadata["mass_kg"]
        self._validate_phases(trace, period_s)
        derivatives = gate_derivatives(trace, period_s)
        events = self._events(trace)
        phases = {}
        for phase in Phase:
            mask = trace["phase"] == phase
            if not mask.any():
                continue
            segment = {key: values[mask] for key, values in trace.items()}
            phase_events = [event for event in events if event["phase"] == phase.name.lower()]
            phase_derivatives = {
                name: values[mask[len(mask) - len(values) :]]
                for name, values in derivatives.items()
            }
            first_events: dict[str, float | list[str] | None] = {
                "fall_tilt": None,
                "fall_low_height": None,
                "leg_hit": None,
                "off_terrain": None,
                "leg_hit_pairs": [],
            }
            for event in reversed(phase_events):
                for cause in event.get("causes", [event["kind"]]):
                    first_events[cause] = event["time_s"]
                if event["kind"] == "leg_hit":
                    first_events["leg_hit_pairs"] = event["pairs"]
            phases[phase.name.lower()] = {
                "tick_count": int(mask.sum()),
                "events": first_events,
                "gate_breaches": [],
                "tracking": tracking_metrics(
                    segment,
                    period_s,
                    braking=phase == Phase.TEST and self.timeline.cell.test == "T2",
                ),
                "gate": gate_metrics(
                    segment, period_s, stance_clearance_m, derivatives=phase_derivatives
                ),
                "effort": effort_metrics(segment, mass_kg),
                "torque_margin": margin_metrics(segment),
            }
            if self.recording.is_smoothness_recorded:
                phases[phase.name.lower()]["smoothness"] = smoothness_metrics(segment, period_s)
        test_events = {event["kind"] for event in events if event["phase"] == "test"}
        onset_trace = trace | {
            kind: np.isin(
                np.arange(len(trace["phase"])),
                [event["tick_index"] for event in events if event["kind"] == kind],
            )
            for kind in ("fall", "leg_hit")
        }
        return EpisodeResult(
            {
                **metadata,
                "phases": phases,
                "events": events,
                "fall": "fall" in test_events,
                "leg_hit": "leg_hit" in test_events,
                "test_tail_s": self.timeline.timing.test_tail_s,
                "sensor_noise": self.options.sensor_noise,
                "patch_crossed_s": self.timeline.crossed_s,
                "off_terrain": bool(trace["off_terrain"].any()),
                "simulated_s": len(trace["time_s"]) * period_s,
                "standstill": standstill_metrics(
                    onset_trace, self.driver.runtime.default_joint_pos, period_s
                ),
                "command_steps": command_steps(trace),
                "stop_timeout": self.timeline.stop_timeout,
                "patch_timeout": self.timeline.patch_timeout,
                "seam_x_m": self.script.seam_x_m,
                **self._self_contact_row(trace),
            },
            trace,
        )

    def _self_contact_row(self, trace: dict) -> dict:
        """Add the self-contact gate field beside fall / leg_hit (it does not set the outcome)."""
        if "self_contact_count" not in trace:
            return {}
        metrics = self_contact_metrics(trace, self.self_contact_pairs, self.self_clearance_pairs)
        if self.physics_contact is None:
            return {
                "self_contact": metrics["test_self_contact_ticks"] > 0,
                "self_contact_metrics": metrics,
            }
        # D109 Q20: the organisers gate on the whole run at physics rate.
        metrics["physics_steps"] = int(trace["physics_step_count"].sum())
        return {
            "self_contact": metrics["self_contact_ticks"] > 0,
            "self_contact_gate": "physics_rate_whole_run",
            "self_contact_metrics": metrics,
        }

    def _validate_phases(self, trace: dict, period_s: float) -> None:
        expected = self.timeline.expected_ticks()
        phase_labels, times_s = trace["phase"], trace["time_s"]
        if not np.isclose(period_s, self.timeline.timing.period_s, rtol=0, atol=1e-9):
            raise ValueError(f"unexpected policy tick period: {period_s} s")
        if not np.allclose(times_s, np.arange(len(times_s)) * period_s, rtol=0, atol=1e-8):
            raise ValueError("rollout has missing or irregular ticks")
        if np.any(np.diff(phase_labels) < 0) or not np.isin(phase_labels, list(Phase)).all():
            raise ValueError("rollout has invalid phase order")
        for phase, expected_count in expected.items():
            actual_count = int(np.count_nonzero(phase_labels == phase))
            tolerance = 1 if phase == Phase.STANDSTILL and actual_count else 0
            if abs(actual_count - expected_count) > tolerance:
                raise ValueError(
                    f"rollout phase {phase.name.lower()} has {actual_count} ticks; "
                    f"expected {expected_count}"
                )

    def _events(self, trace: dict) -> list[dict]:
        events = []
        for kind in ("fall", "leg_hit", "off_terrain"):
            active = trace[kind]
            for index in np.flatnonzero(active & ~np.r_[False, active[:-1]]):
                event = {
                    "kind": kind,
                    "tick_index": int(index),
                    "phase": Phase(trace["phase"][index]).name.lower(),
                    "time_s": float(trace["time_s"][index]),
                }
                if kind == "fall":
                    event["causes"] = [
                        cause for cause in ("fall_tilt", "fall_low_height") if trace[cause][index]
                    ]
                if kind == "leg_hit":
                    event["pairs"] = self.pairs[index]
                events.append(event)
        return sorted(events, key=lambda event: event["time_s"])


def run_episode(
    environment: EpisodeEnvironment,
    cell: Cell,
    seed: int,
    worker_index: int,
    stance_clearance_m: float,
) -> EpisodeResult:
    """Reuse the collection runner with one policy, S3 world parameters and scripted hooks."""
    driver = environment.driver
    timeline = Timeline(cell, float(driver.command_range[1][0]), environment.timing)
    hooks = ScriptedEpisode(timeline, driver, environment.world_options, environment.recording)
    config = replace(environment.config, duration_s=timeline.maximum_duration_s)
    recording = TraceOnlyRecording(worker_index)
    runner = EpisodeRunner(environment.stack, [driver], config, recording, hooks=hooks)
    world_values = parameters(cell, seed, environment.world_options)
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
        hooks.close()
    if not hooks.samples or any(metadata["mj_warnings"].values()):
        raise RuntimeError(f"invalid simulator rollout warnings: {metadata['mj_warnings']}")
    return run_result(hooks, metadata, world_values, stance_clearance_m)


def run_result(
    hooks: ScriptedEpisode, metadata: dict, world_values: dict, stance_clearance_m: float
) -> EpisodeResult:
    """Build the episode row with the complete nominal and varied world values."""
    return hooks.result({**metadata, "world": world_values}, stance_clearance_m)
