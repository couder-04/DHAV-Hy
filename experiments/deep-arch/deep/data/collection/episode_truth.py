"""Measure per-tick physical targets for the recorded truth columns."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import ModuleType

import numpy as np
from numpy.typing import NDArray

from deep.data.collection.actuators import EpisodeActuator
from deep.data.collection.episode_world import EpisodeWorld
from deep.data.collection.event_truth import EventTruth, EventTruthConfig
from deep.data.collection.self_contact_truth import SELF_CONTACT_NAMES, SelfContactTracker
from deep.data.collection.sensor_wrapper import Delays
from deep.data.collection.terrain import DROP_EDGE_X_M, TERRAIN_GEOM_GROUP
from deep.s0.physics import GRAVITY_M_S2
from deep.s1.frame_layout import WHEEL_JOINTS
from deep.s2 import targets

FALL_TILT_RAD, FALL_HEIGHT_M = 1.0, 0.12
SLIP_THRESHOLD_M_S, ACTION_STEP_THRESHOLD = 0.3, 0.5


@dataclass(frozen=True)
class _GroundContact:
    wheel_contact: NDArray[np.float64]
    used_grip: NDArray[np.float64]
    sinkage_m: float
    leg_hit: float


@dataclass(frozen=True)
class _TorqueUsage:
    ratio: NDArray[np.floating]
    is_saturated: float
    headroom: float


@dataclass(frozen=True)
class _BodyMotion:
    rotation: NDArray[np.float64]
    velocity_body_m_s: NDArray[np.float64]
    velocity_world_m_s: NDArray[np.float64]
    height_m: float


@dataclass(frozen=True)
class _GroundMotion:
    vx_com_m_s: float
    vy_com_m_s: float
    slope_deg: float
    side_slope_deg: float
    has_fallen: bool


class EpisodeTruth:
    """Keep truth-related state across an episode's policy ticks."""

    def __init__(
        self,
        world: EpisodeWorld,
        driver_api: ModuleType,
        actuator: EpisodeActuator,
        delays: Delays,
        period_s: float,
    ) -> None:
        self.world, self.scene, self.driver_api = world, world.scene, driver_api
        self.actuator, self.delays, self.period_s = actuator, delays, period_s
        self.filtered_grip = self.grip_bound = self.motor_bound = 0.0
        self.first_slip_s: float | None = None
        self.first_tilt_s: float | None = None
        self.first_low_clearance_s: float | None = None
        self.last_drop_s = -math.inf
        self.is_past_drop: bool | None = None
        self.event_truth = EventTruth(EventTruthConfig(), self.world.grip)
        self.truth_names = targets.RECORDED_HEAD_NAMES
        self.self_contact: SelfContactTracker | None = None

    def configure_self_contact(self, tracker: SelfContactTracker) -> None:
        """Append the self-contact labels (Q10, option ``self_contact_label``)."""
        self.self_contact = tracker
        self.truth_names = [*self.truth_names, *SELF_CONTACT_NAMES]

    def configure_events(self, config: EventTruthConfig) -> None:
        """Enable the configured labels before measuring the first policy tick."""
        self.event_truth = EventTruth(config, self.world.grip)
        self.truth_names = [*targets.RECORDED_HEAD_NAMES, *config.extra_names()]

    def measure(
        self,
        elapsed_s: float,
        sent_action: NDArray[np.float32],
        previous_action: NDArray[np.float32],
        *,
        has_recent_push: bool,
    ) -> tuple[NDArray[np.float32], NDArray[np.float64]]:
        """Return the float32 truth row and the float64 world velocity (3,) in m/s."""
        motion = self._body_motion()
        contact = self._ground_contact()
        slip_m_s = self._wheel_slip_m_s()
        torque = self._torque_usage()
        self.filtered_grip = 0.9 * self.filtered_grip + 0.1 * float(contact.used_grip.max())
        self.grip_bound = max(self.grip_bound, self.filtered_grip)
        ground_motion = self._ground_motion(elapsed_s, motion)
        has_wheel_slip = (np.abs(slip_m_s) > SLIP_THRESHOLD_M_S) & (contact.wheel_contact > 0)
        if has_wheel_slip.any() and self.first_slip_s is None:
            self.first_slip_s = elapsed_s
        speed_m_s = float(np.linalg.norm(motion.velocity_world_m_s))
        row = {
            **self._motion_columns(motion, ground_motion, speed_m_s),
            **self._contact_columns(contact, slip_m_s, has_wheel_slip),
            **self._motor_columns(torque),
            **self.event_truth.push(self.world, elapsed_s, has_recent_push),
            **self.event_truth.drop(elapsed_s - self.last_drop_s, self.scene.deck_height_m),
            "probe_active": float(self.world.is_probe_active(elapsed_s)),
            "event_slip": float(has_wheel_slip.any()),
            "event_saturation": torque.is_saturated,
            "event_action_step": float(
                np.max(np.abs(sent_action - previous_action)) > ACTION_STEP_THRESHOLD
            ),
        }
        if self.event_truth.config.grip_change_heads:
            row.update(self.event_truth.grip_change(elapsed_s, self.world.grip))
        if self.self_contact is not None:
            row.update(self.self_contact.columns(self.scene.data))
        return (
            np.array([row[name] for name in self.truth_names], np.float32),
            motion.velocity_world_m_s,
        )

    def _body_motion(self) -> _BodyMotion:
        scene = self.scene
        base_id, data = scene.index.base_id, scene.data
        rotation = self.driver_api._rot_from_quat(data.xquat[base_id])
        velocity_body_m_s = self.driver_api.root_link_lin_vel_b(data, base_id, rotation)
        velocity = np.zeros(6)
        scene.mujoco_api.mj_objectVelocity(
            scene.model, data, scene.mujoco_api.mjtObj.mjOBJ_BODY, base_id, velocity, 0
        )
        velocity_world_m_s = velocity[3:].copy()
        ray_geom_id = np.zeros(1, np.int32)
        terrain_mask = np.zeros(6, np.uint8)
        terrain_mask[TERRAIN_GEOM_GROUP] = 1
        distance_m = scene.mujoco_api.mj_ray(
            scene.model,
            data,
            data.xpos[base_id].astype(np.float64),
            np.array([0.0, 0.0, -1.0]),
            terrain_mask,
            1,
            -1,
            ray_geom_id,
        )
        height_m = float(distance_m) if distance_m >= 0 else np.nan
        return _BodyMotion(rotation, velocity_body_m_s, velocity_world_m_s, height_m)

    def _ground_contact(self) -> _GroundContact:
        scene = self.scene
        wheel_contact, used_grip, penetration_m, leg_hit = np.zeros(4), np.zeros(4), [], 0.0
        contact_force = np.zeros(6)
        for contact_index in range(scene.data.ncon):
            contact = scene.data.contact[contact_index]
            first_geom_id, second_geom_id = int(contact.geom1), int(contact.geom2)
            if first_geom_id in scene.terrain_geom_ids:
                other_geom_id = second_geom_id
            elif second_geom_id in scene.terrain_geom_ids:
                other_geom_id = first_geom_id
            else:
                continue
            if other_geom_id in scene.wheel_geom_ids:
                wheel_index = scene.wheel_geom_ids.index(other_geom_id)
                wheel_contact[wheel_index] = 1.0
                scene.mujoco_api.mj_contactForce(
                    scene.model, scene.data, contact_index, contact_force
                )
                if abs(contact_force[0]) > 5.0:
                    used_grip[wheel_index] = max(
                        used_grip[wheel_index],
                        float(np.hypot(contact_force[1], contact_force[2]) / abs(contact_force[0])),
                    )
                penetration_m.append(max(0.0, -float(contact.dist)))
            elif other_geom_id in scene.leg_geom_ids:
                leg_hit = 1.0
        sinkage_m = float(np.mean(penetration_m)) if penetration_m else 0.0
        return _GroundContact(wheel_contact, used_grip, sinkage_m, leg_hit)

    def _wheel_slip_m_s(self) -> NDArray[np.float64]:
        scene = self.scene
        slip_m_s = []
        velocity = np.zeros(6)
        for joint_position, wheel_joint_id, wheel_body_id in zip(
            WHEEL_JOINTS, scene.wheel_joint_ids, scene.wheel_body_ids, strict=False
        ):
            scene.mujoco_api.mj_objectVelocity(
                scene.model,
                scene.data,
                scene.mujoco_api.mjtObj.mjOBJ_BODY,
                wheel_body_id,
                velocity,
                0,
            )
            forward = np.cross(scene.data.xaxis[wheel_joint_id], scene.terrain_normal)
            forward /= np.linalg.norm(forward) + 1e-9
            dof_index = scene.index.dof_idx[joint_position]
            slip_m_s.append(
                scene.data.qvel[dof_index] * scene.model.geom_size[scene.wheel_geom_ids[0], 0]
                - float(velocity[3:] @ forward)
            )
        return np.array(slip_m_s)

    def _torque_usage(self) -> _TorqueUsage:
        speed_rad_s, torque_nm = self.scene.joint_speed_rad_s(), self.scene.joint_torque_nm()
        lower_nm, upper_nm = self.actuator.runtime.actuator.limits(speed_rad_s)
        limit_nm = np.where(torque_nm >= 0, upper_nm, -lower_nm)
        # Near-zero limits give no usable ratio when the joint still applies torque.
        ratio = np.where(
            limit_nm > 1e-3,
            np.abs(torque_nm) / np.maximum(limit_nm, 1e-3),
            np.where(np.abs(torque_nm) > 1e-3, np.nan, 0.0),
        )
        is_over_limit = (limit_nm <= 1e-3) & (np.abs(torque_nm) > 1e-3)
        is_saturated = float(np.any(ratio > 0.98) or is_over_limit.any())
        nominal_lower_nm, nominal_upper_nm = self.actuator.nominal_limits(speed_rad_s)
        nominal_limit_nm = np.where(torque_nm >= 0, nominal_upper_nm, -nominal_lower_nm)
        has_usable_limit = nominal_limit_nm > 1.0
        if has_usable_limit.any():
            self.motor_bound = max(
                self.motor_bound,
                float(
                    np.max(np.abs(torque_nm[has_usable_limit]) / nominal_limit_nm[has_usable_limit])
                ),
            )
        headroom = (
            0.0
            if is_over_limit.any()
            else (float(np.nanmin(1 - ratio)) if np.isfinite(ratio).any() else np.nan)
        )
        return _TorqueUsage(ratio, is_saturated, headroom)

    def _ground_motion(self, elapsed_s: float, motion: _BodyMotion) -> _GroundMotion:
        scene = self.scene
        heading = motion.rotation[:, 0].copy()
        heading[2] = 0.0
        heading /= np.linalg.norm(heading) + 1e-9
        left = np.cross([0.0, 0.0, 1.0], heading)
        # The evaluator does not fill whole-robot CoM velocity by default.
        scene.mujoco_api.mj_subtreeVel(scene.model, scene.data)
        center_velocity_m_s = scene.data.subtree_linvel[scene.index.base_id].copy()
        normal = scene.terrain_normal
        slope_deg = np.degrees(np.arctan(-(normal @ heading) / normal[2]))
        side_slope_deg = np.degrees(np.arctan(-(normal @ left) / normal[2]))
        tilt_rad = float(np.arccos(np.clip(motion.rotation[2, 2], -1, 1)))
        is_tilted = tilt_rad > FALL_TILT_RAD
        is_low = motion.height_m == motion.height_m and motion.height_m < FALL_HEIGHT_M
        if self.first_tilt_s is None and is_tilted:
            self.first_tilt_s = elapsed_s
        if self.first_low_clearance_s is None and is_low:
            self.first_low_clearance_s = elapsed_s
        terrain_x_m = float(
            scene.terrain_rotation.T
            @ scene.data.xpos[scene.index.base_id]
            @ np.array([1.0, 0.0, 0.0])
        )
        if scene.deck_height_m > 0:
            is_past_drop = terrain_x_m > DROP_EDGE_X_M
            if self.is_past_drop is False and is_past_drop:
                self.last_drop_s = elapsed_s
            self.is_past_drop = is_past_drop
        return _GroundMotion(
            float(center_velocity_m_s @ heading),
            float(center_velocity_m_s @ left),
            slope_deg,
            side_slope_deg,
            is_tilted or is_low,
        )

    def _motion_columns(
        self, motion: _BodyMotion, ground: _GroundMotion, speed_m_s: float
    ) -> Mapping[str, float]:
        world, surface = self.world.world_parameters, self.world.surface
        return {
            "vx": motion.velocity_body_m_s[0],
            "vy": motion.velocity_body_m_s[1],
            "vz": motion.velocity_body_m_s[2],
            "height": motion.height_m,
            "vx_com": ground.vx_com_m_s,
            "vy_com": ground.vy_com_m_s,
            "payload": world["payload_kg"],
            "payload_z": world["payload_z"] if world["payload_kg"] > 0 else 0.0,
            "slope": ground.slope_deg,
            "side_slope": ground.side_slope_deg,
            "rolling": surface["c_r"],
            "stickiness": surface["stick_n"],
            "air_drag": world["air_cda"],
            "resistance": surface["c_r"]
            + 0.5 * 1.225 * world["air_cda"] * speed_m_s**2 / (self.scene.mass_kg * GRAVITY_M_S2),
            "fall": float(ground.has_fallen),
        }

    def _contact_columns(
        self, contact: _GroundContact, slip_m_s: NDArray[np.float64], has_slip: NDArray[np.bool_]
    ) -> Mapping[str, float]:
        return {
            **{
                f"contact_{wheel}": contact.wheel_contact[index]
                for index, wheel in enumerate(targets.WHEEL_NAMES)
            },
            **{f"slip_{wheel}": slip_m_s[index] for index, wheel in enumerate(targets.WHEEL_NAMES)},
            **{
                f"slip_flag_{wheel}": float(has_slip[index])
                for index, wheel in enumerate(targets.WHEEL_NAMES)
            },
            **{
                f"mu_used_{wheel}": contact.used_grip[index]
                for index, wheel in enumerate(targets.WHEEL_NAMES)
            },
            "grip": self.world.grip,
            "sinkage": contact.sinkage_m,
            "leg_hit": contact.leg_hit,
            "grip_bound": self.grip_bound,
            "grip_margin": self.world.grip - float(contact.used_grip.max()),
        }

    def _motor_columns(self, torque: _TorqueUsage) -> Mapping[str, float]:
        world = self.world.world_parameters
        return {
            "motor": world["kt"] * world["voltage"] * self.actuator.motor_change_factor,
            "cmd_delay_ms": self.delays.mean_command_delay_ms,
            "obs_delay_ms": self.delays.effective_observation_delay_ms,
            "tick_s": self.period_s,
            "bus_sag": self.actuator.sag,
            "battery_r": world["battery_r"],
            "saturated": torque.is_saturated,
            **{
                f"use_{joint}": torque.ratio[index]
                for index, joint in enumerate(targets.JOINT_NAMES)
            },
            "motor_bound": self.motor_bound,
            "torque_headroom": torque.headroom,
        }
