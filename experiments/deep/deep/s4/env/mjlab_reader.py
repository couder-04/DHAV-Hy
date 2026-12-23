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

from deep.s0.physics import WHEEL_RADIUS_M
from deep.s2.targets import JOINT_NAMES, WHEEL_NAMES
from deep.s4.env.actuator_curves import joint_torque_limits_nm
from deep.s4.env.state_builder import SimulatorReading
from deep.s4.state import WHEEL_JOINT_INDICES

LEG_BODY_NAMES = tuple(
    f"{leg}_{part}_link" for leg in WHEEL_NAMES for part in ("hip", "thigh", "calf")
)
WHEEL_BODY_NAMES = tuple(f"{leg}_wheel" for leg in WHEEL_NAMES)
CALF_BODY_NAMES = tuple(f"{leg}_calf_link" for leg in WHEEL_NAMES)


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
    """

    def __init__(
        self, robot: RobotEntity, sensors: ContactSensors, self_clearance_margin_m: float
    ) -> None:
        self.robot = robot
        self.sensors = sensors
        self.margin_m = self_clearance_margin_m
        policy_joint_names = tuple(f"{name}_joint" for name in JOINT_NAMES)
        self.joint_indices = _indices(tuple(robot.joint_names), policy_joint_names, "joint")
        body_names = tuple(robot.body_names)
        self.wheel_body_indices = _indices(body_names, WHEEL_BODY_NAMES, "body")
        self.calf_body_indices = _indices(body_names, CALF_BODY_NAMES, "body")

    def read(self, torque_scale: Tensor, speed_scale: Tensor) -> SimulatorReading:
        """Return this tick's reading; scales: float (num_envs, 16) motor kt / voltage factors."""
        data = self.robot.data
        joint_speed_rad_s = data.joint_vel[:, self.joint_indices]
        lower_nm, upper_nm = joint_torque_limits_nm(joint_speed_rad_s, torque_scale, speed_scale)
        wheels = self.sensors.wheel_ground.data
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
            wheel_normal_force_n=torch.linalg.vector_norm(wheels.force, dim=-1),
            wheel_contact_slip_m_s=self._wheel_slip_m_s(joint_speed_rad_s),
            leg_floor_force_n=torch.linalg.vector_norm(self.sensors.leg_ground.data.force, dim=-1),
            **self._self_contact(),
            fk_clearances_m=self._fk_clearances_m(),
        )

    def _wheel_slip_m_s(self, joint_speed_rad_s: Tensor) -> Tensor:
        """Return | |omega r| - |v_xy| | per wheel centre (m/s). Draft: no contact-point offset."""
        rim_speed_m_s = joint_speed_rad_s[:, list(WHEEL_JOINT_INDICES)].abs() * WHEEL_RADIUS_M
        centre_velocity = self.robot.data.body_link_lin_vel_w[:, self.wheel_body_indices, :2]
        return (rim_speed_m_s - torch.linalg.vector_norm(centre_velocity, dim=-1)).abs()

    def _self_contact(self) -> dict[str, Tensor]:
        sensor = self.sensors.self_contact.data
        found = sensor.found[:, 0]
        has_contact = found > 0
        # mjlab dist is the signed contact distance (negative = penetration) of the closest pair.
        clearance_m = torch.where(
            has_contact, sensor.dist[:, 0], torch.full_like(sensor.dist[:, 0], self.margin_m)
        )
        return {
            "self_contact_counts": torch.where(has_contact, found, 0).long(),
            "self_contact_max_force_n": torch.where(
                has_contact, torch.linalg.vector_norm(sensor.force[:, 0], dim=-1), 0.0
            ),
            "min_self_clearance_m": clearance_m,
        }

    def _fk_clearances_m(self) -> Tensor:
        """Knee, same-side and left-right clearances (m), float (num_envs, 3). Draft.

        knee = lowest calf-link origin above the flat plane; same_side = smallest front-to-rear
        wheel-centre distance on one side; left_right = smallest left-to-right wheel-centre
        distance on one axle (wheel order FL, FR, RL, RR). Which points page s4-st-spec C2
        means is a design question (REPORTS Q36).
        """
        positions = self.robot.data.body_link_pos_w
        knee_m = positions[:, self.calf_body_indices, 2].min(dim=1).values
        wheels = positions[:, self.wheel_body_indices]
        same_side_m = torch.minimum(
            torch.linalg.vector_norm(wheels[:, 0] - wheels[:, 2], dim=-1),
            torch.linalg.vector_norm(wheels[:, 1] - wheels[:, 3], dim=-1),
        )
        left_right_m = torch.minimum(
            torch.linalg.vector_norm(wheels[:, 0] - wheels[:, 1], dim=-1),
            torch.linalg.vector_norm(wheels[:, 2] - wheels[:, 3], dim=-1),
        )
        return torch.stack((knee_m, same_side_m, left_right_m), dim=1)
