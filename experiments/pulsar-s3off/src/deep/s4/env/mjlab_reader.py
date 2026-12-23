"""Fill a `SimulatorReading` from one mjlab scene each policy tick (thin, GPU at run time).

Only array reading and index mapping live here; history and frames are in
`deep.s4.env.state_builder`. The objects passed in are the mjlab robot entity
(``scene["robot"]``) and the three contact sensors of `deep.s4.env.mjlab_config`; the
reader uses only their documented attributes, so CPU tests pass stand-ins with the same
names. Draft parts (marked in the docstrings) wait for a GPU check (REPORTS 30 Nov).
"""

from dataclasses import dataclass
from typing import Any, Protocol

import torch
from torch import Tensor

from deep.leg_actuators import DEFAULT_LEG_ACTUATOR_LAW, LegActuatorLaw
from deep.s0.physics import WHEEL_RADIUS_M
from deep.s2.targets import JOINT_NAMES, WHEEL_NAMES
from deep.s4.env.actuator_curves import joint_torque_limits_nm
from deep.s4.env.config import WheelSpeedCapModel
from deep.s4.env.state_builder import SimulatorReading, rotate_world_to_body, yaw_rad
from deep.s4.state import WHEEL_JOINT_INDICES, DeepakMk9Geometry

LEG_BODY_NAMES = tuple(
    f"{leg}_{part}_link" for leg in WHEEL_NAMES for part in ("hip", "thigh", "calf")
)
WHEEL_BODY_NAMES = tuple(f"{leg}_wheel" for leg in WHEEL_NAMES)
CALF_BODY_NAMES = tuple(f"{leg}_calf_link" for leg in WHEEL_NAMES)
WHEEL_GEOM_NAMES = tuple(f"{leg}_wheel_collision" for leg in WHEEL_NAMES)


class NamedSensor(Protocol):
    """An mjlab contact sensor: ``primary_names`` gives the slot order of its data."""

    primary_names: list[str]


def _slot_order(sensor: NamedSensor, wanted: tuple[str, ...]) -> list[int]:
    """Return the sensor slot of each wanted primary (names without an entity prefix)."""
    names = tuple(str(name).split("/")[-1] for name in sensor.primary_names)
    return _indices(names, wanted, "sensor primary")


class RobotEntity(Protocol):
    """The parts of an mjlab Entity the reader uses (``scene["robot"]``)."""

    joint_names: tuple[str, ...]
    body_names: tuple[str, ...]
    data: Any


@dataclass(frozen=True)
class ContactSensors:
    """The three mjlab contact sensors (objects with a ``.data`` ContactData)."""

    wheel_ground: Any
    leg_ground: Any
    self_contact: Any


def _indices(names: tuple[str, ...], wanted: tuple[str, ...], kind: str) -> list[int]:
    missing = [name for name in wanted if name not in names]
    if missing:
        raise ValueError(f"robot has no {kind} {missing}; found {list(names)}")
    return [names.index(name) for name in wanted]


class MjlabReader:
    """Read raw arrays of the robot and contact sensors into a `SimulatorReading`.

    Parameters
    ----------
    robot : mjlab Entity
        ``scene["robot"]``: needs ``joint_names``, ``body_names`` and ``data``.
    sensors : ContactSensors
        Wheel-ground (netforce), leg-ground (found, force), self-contact (found, force,
        dist; ``reduce="mindist"``) sensors.
    self_clearance_margin_m : float
        Contact margin of the self-contact sensor (m): with no self contact in range,
        the smallest self clearance is only known to be at least this.
    deepak_mk9 : bool
        Read per-wheel and per-pair inputs for the MK9 reward.
    scale_wheel_motor_limits : bool
        Apply the per-joint torque and voltage scales to the W-A wheel limits.
    """

    def __init__(  # noqa: PLR0913
        self,
        robot: RobotEntity,
        sensors: ContactSensors,
        self_clearance_margin_m: float,
        *,
        scale_wheel_motor_limits: bool = True,
        leg_actuator_law: LegActuatorLaw = DEFAULT_LEG_ACTUATOR_LAW,
        terrain_relative_calf_clearance: bool = False,
        body_xz_ipsilateral_clearance: bool = False,
        signed_touchdown_slip: bool = False,
        deepak_mk9: bool = False,
    ) -> None:
        self.robot = robot
        self.sensors = sensors
        self.margin_m = self_clearance_margin_m
        self.scale_wheel_motor_limits = scale_wheel_motor_limits
        self.leg_actuator_law: LegActuatorLaw = leg_actuator_law
        self.terrain_relative_calf_clearance = terrain_relative_calf_clearance
        self.body_xz_ipsilateral_clearance = body_xz_ipsilateral_clearance
        self.signed_touchdown_slip = signed_touchdown_slip
        policy_joint_names = tuple(f"{name}_joint" for name in JOINT_NAMES)
        self.joint_indices = _indices(tuple(robot.joint_names), policy_joint_names, "joint")
        body_names = tuple(robot.body_names)
        self.wheel_body_indices = _indices(body_names, WHEEL_BODY_NAMES, "body")
        self.calf_body_indices = _indices(body_names, CALF_BODY_NAMES, "body")
        self.deepak_mk9 = deepak_mk9
        if deepak_mk9:
            rear_hip_names = tuple(f"{leg}_hip_link" for leg in WHEEL_NAMES[2:])
            self.rear_hip_body_indices = _indices(body_names, rear_hip_names, "body")
        # Sensor slots follow the sensor's own primary order: map them by name to policy order.
        self.wheel_slots = _slot_order(sensors.wheel_ground, WHEEL_GEOM_NAMES)
        self.leg_slots = _slot_order(sensors.leg_ground, LEG_BODY_NAMES)

    def read(  # noqa: PLR0913
        self,
        torque_scale: Tensor,
        speed_scale: Tensor,
        *,
        wheel_radius_m: Tensor | float = WHEEL_RADIUS_M,
        wheel_cap_rad_s: Tensor | None = None,
        wheel_cap_model: WheelSpeedCapModel = "clip",
        wheel_cap_is_torque_line: Tensor | None = None,
        calf_terrain_height_m: Tensor | None = None,
    ) -> SimulatorReading:
        """Return this tick's reading; scales: float (num_envs, 16) motor kt / voltage factors."""
        data = self.robot.data
        joint_speed_rad_s = data.joint_vel[:, self.joint_indices]
        if wheel_cap_rad_s is not None and wheel_cap_is_torque_line is not None:
            clip_lower_nm, clip_upper_nm = joint_torque_limits_nm(
                joint_speed_rad_s,
                torque_scale,
                speed_scale,
                scale_wheel_motor_limits=self.scale_wheel_motor_limits,
                leg_actuator_law=self.leg_actuator_law,
                wheel_cap_rad_s=wheel_cap_rad_s,
                wheel_cap_model="clip",
            )
            line_lower_nm, line_upper_nm = joint_torque_limits_nm(
                joint_speed_rad_s,
                torque_scale,
                speed_scale,
                scale_wheel_motor_limits=self.scale_wheel_motor_limits,
                leg_actuator_law=self.leg_actuator_law,
                wheel_cap_rad_s=wheel_cap_rad_s,
                wheel_cap_model="torque_line",
            )
            is_line = wheel_cap_is_torque_line[:, None]
            lower_nm = torch.where(is_line, line_lower_nm, clip_lower_nm)
            upper_nm = torch.where(is_line, line_upper_nm, clip_upper_nm)
        else:
            lower_nm, upper_nm = joint_torque_limits_nm(
                joint_speed_rad_s,
                torque_scale,
                speed_scale,
                scale_wheel_motor_limits=self.scale_wheel_motor_limits,
                leg_actuator_law=self.leg_actuator_law,
                wheel_cap_rad_s=wheel_cap_rad_s,
                wheel_cap_model=wheel_cap_model,
            )
        wheels = self.sensors.wheel_ground.data
        geometry = (
            self._deepak_mk9_geometry(joint_speed_rad_s, wheel_radius_m, calf_terrain_height_m)
            if self.deepak_mk9
            else None
        )
        return SimulatorReading(
            base_quaternion_wxyz=data.root_link_quat_w,
            base_linear_velocity_world_m_s=data.root_link_lin_vel_w,
            base_angular_velocity_world_rad_s=data.root_link_ang_vel_w,
            # Flat plane only: height above z = 0 (rough terrain needs a terrain-height sensor).
            base_height_m=data.root_link_pos_w[:, 2],
            joint_positions_rad=data.joint_pos[:, self.joint_indices],
            joint_velocities_rad_s=joint_speed_rad_s,
            applied_torques_nm=data.qfrc_actuator[:, self.joint_indices],
            torque_lower_limits_nm=lower_nm,
            torque_upper_limits_nm=upper_nm,
            wheel_normal_force_n=torch.linalg.vector_norm(
                wheels.force[:, self.wheel_slots], dim=-1
            ),
            wheel_contact_slip_m_s=self._wheel_slip_m_s(joint_speed_rad_s, wheel_radius_m),
            leg_floor_force_n=torch.linalg.vector_norm(
                self.sensors.leg_ground.data.force[:, self.leg_slots], dim=-1
            ),
            **self._self_contact(),
            fk_clearances_m=self._fk_clearances_m(calf_terrain_height_m=calf_terrain_height_m),
            deepak_mk9_geometry=geometry,
            wheel_speed_cap_rad_s=(
                wheel_cap_rad_s.detach().clone() if wheel_cap_rad_s is not None else None
            ),
        )

    def _wheel_slip_m_s(self, joint_speed_rad_s: Tensor, wheel_radius_m: Tensor | float) -> Tensor:
        """Return per-wheel slip (m/s): unsigned | |omega r| - |v_xy| | or signed v_con_x."""
        if self.signed_touchdown_slip:
            return self._signed_wheel_slip_m_s(joint_speed_rad_s, wheel_radius_m)
        rim_speed_m_s = joint_speed_rad_s[:, list(WHEEL_JOINT_INDICES)].abs() * wheel_radius_m
        centre_velocity = self.robot.data.body_link_lin_vel_w[:, self.wheel_body_indices, :2]
        return (rim_speed_m_s - torch.linalg.vector_norm(centre_velocity, dim=-1)).abs()

    def _signed_wheel_slip_m_s(
        self, joint_speed_rad_s: Tensor, wheel_radius_m: Tensor | float
    ) -> Tensor:
        """Return signed body-X contact-patch velocity (v_hub + w x (0, 0, -R))_x (m/s).

        Positive values indicate braking slip (rim slower than hub forward motion);
        negative values indicate forward spinout (rim faster than hub motion).
        """
        data = self.robot.data
        hub_vel_w = data.body_link_lin_vel_w[:, self.wheel_body_indices]
        quaternion = data.root_link_quat_w
        if hasattr(data, "body_link_ang_vel_w"):
            hub_ang_vel_w = data.body_link_ang_vel_w[:, self.wheel_body_indices]
            radius = torch.as_tensor(wheel_radius_m, dtype=hub_vel_w.dtype, device=hub_vel_w.device)
            contact_offset = torch.zeros_like(hub_vel_w)
            contact_offset[..., 2] = -radius
            contact_vel_w = hub_vel_w + torch.cross(hub_ang_vel_w, contact_offset, dim=-1)
            contact_vel_b = torch.stack(
                [rotate_world_to_body(quaternion, contact_vel_w[:, i]) for i in range(4)],
                dim=1,
            )
            return contact_vel_b[..., 0]
        hub_vel_b = torch.stack(
            [rotate_world_to_body(quaternion, hub_vel_w[:, i]) for i in range(4)],
            dim=1,
        )
        wheel_omega_rad_s = joint_speed_rad_s[:, list(WHEEL_JOINT_INDICES)]
        return hub_vel_b[..., 0] - wheel_omega_rad_s * wheel_radius_m

    def _self_contact(self) -> dict[str, Tensor]:
        sensor = self.sensors.self_contact.data
        found = sensor.found[:, 0]
        has_pair = found > 0
        # mjlab dist is the signed distance (negative = penetration) of the closest pair within
        # the sensor margin: it is the clearance; only touching pairs (dist <= 0) are contacts.
        closest_m = sensor.dist[:, 0]
        is_touching = has_pair & (closest_m <= 0.0)
        # No pair within the margin: the clearance is at least the margin. With margin 0
        # (MULTICCD on, user 1 Dec: Warp allows no margin then) nothing short of contact is
        # seen, so report no near miss (inf) rather than a false 0 m.
        unseen_m = self.margin_m if self.margin_m > 0 else torch.inf
        clearance_m = torch.where(has_pair, closest_m, torch.full_like(closest_m, unseen_m))
        return {
            "self_contact_counts": torch.where(is_touching, found, 0).long(),
            "self_contact_max_force_n": torch.where(
                is_touching, torch.linalg.vector_norm(sensor.force[:, 0], dim=-1), 0.0
            ),
            "min_self_clearance_m": clearance_m,
        }

    def _deepak_mk9_geometry(
        self,
        joint_speed_rad_s: Tensor,
        wheel_radius_m: Tensor | float,
        calf_terrain_height_m: Tensor | None,
    ) -> DeepakMk9Geometry:
        data = self.robot.data
        quaternion = data.root_link_quat_w
        positions_m = data.body_link_pos_w
        wheel_positions_m = positions_m[:, self.wheel_body_indices]
        knee_m, same_side_m, left_right_m = self._fk_clearance_components_m(
            calf_terrain_height_m, project_same_side=False
        )
        rear_offsets_m = wheel_positions_m[:, 2:] - positions_m[:, self.rear_hip_body_indices]
        rear_forward_m = torch.stack(
            [
                rotate_world_to_body(quaternion, offset_m)[:, 0]
                for offset_m in rear_offsets_m.unbind(1)
            ],
            dim=1,
        )
        heading_rad = yaw_rad(quaternion)
        cosine, sine = heading_rad.cos()[:, None], heading_rad.sin()[:, None]
        wheel_velocity_m_s = data.body_link_lin_vel_w[:, self.wheel_body_indices, :2]
        wheel_x_m_s, wheel_y_m_s = wheel_velocity_m_s.unbind(dim=2)
        wheel_longitudinal_m_s = cosine * wheel_x_m_s + sine * wheel_y_m_s
        wheel_lateral_m_s = cosine * wheel_y_m_s - sine * wheel_x_m_s
        rim_speed_m_s = joint_speed_rad_s[:, list(WHEEL_JOINT_INDICES)] * wheel_radius_m
        return DeepakMk9Geometry(
            knee_m,
            same_side_m,
            left_right_m,
            rear_forward_m,
            wheel_longitudinal_m_s - rim_speed_m_s,
            wheel_lateral_m_s,
        )

    def _fk_clearances_m(self, *, calf_terrain_height_m: Tensor | None = None) -> Tensor:
        """Knee, same-side and left-right clearances (m), float (num_envs, 3).

        knee = lowest calf-link origin above terrain (or world z = 0 by default);
        same_side = smallest front-to-rear wheel-centre distance on one side (3D by default,
        or projected to the body-XZ sagittal plane when ``body_xz_ipsilateral_clearance`` is on);
        left_right = smallest left-to-right wheel-centre distance on one axle (FL, FR, RL, RR).
        """
        components_m = self._fk_clearance_components_m(
            calf_terrain_height_m if self.terrain_relative_calf_clearance else None,
            project_same_side=self.body_xz_ipsilateral_clearance,
        )
        knee_m, same_side_m, left_right_m = components_m
        return torch.stack(
            (
                knee_m.min(dim=1).values,
                same_side_m.min(dim=1).values,
                left_right_m.min(dim=1).values,
            ),
            dim=1,
        )

    def _fk_clearance_components_m(
        self, calf_terrain_height_m: Tensor | None, *, project_same_side: bool
    ) -> tuple[Tensor, Tensor, Tensor]:
        positions_m = self.robot.data.body_link_pos_w
        knee_clearances_m = positions_m[:, self.calf_body_indices, 2]
        if calf_terrain_height_m is not None:
            knee_clearances_m = knee_clearances_m - calf_terrain_height_m
        wheels_m = positions_m[:, self.wheel_body_indices]
        left_delta_m = wheels_m[:, 0] - wheels_m[:, 2]
        right_delta_m = wheels_m[:, 1] - wheels_m[:, 3]
        if project_same_side:
            quaternion = self.robot.data.root_link_quat_w
            left_delta_m = rotate_world_to_body(quaternion, left_delta_m)[:, (0, 2)]
            right_delta_m = rotate_world_to_body(quaternion, right_delta_m)[:, (0, 2)]
        same_side_m = torch.stack(
            (
                torch.linalg.vector_norm(left_delta_m, dim=-1),
                torch.linalg.vector_norm(right_delta_m, dim=-1),
            ),
            dim=1,
        )
        left_right_m = torch.stack(
            (
                torch.linalg.vector_norm(wheels_m[:, 0] - wheels_m[:, 1], dim=-1),
                torch.linalg.vector_norm(wheels_m[:, 2] - wheels_m[:, 3], dim=-1),
            ),
            dim=1,
        )
        return knee_clearances_m, same_side_m, left_right_m
