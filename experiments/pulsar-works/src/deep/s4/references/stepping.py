"""Deepak's low-speed stepping reference for sideways steps and turning in place (D84).

From Pipeline page s4-st-deepak, section 3 (his mk9/stepgait.py, written here from the maths):
a diagonal trot (FL + RR, then FR + RL half a cycle later) at 1.6 Hz, swing 40 % of the
cycle, 6 cm foot lift, foot placement from vy and yaw, planar inverse kinematics.

Foot placement: in stance a foot is fixed on the ground while its hip moves with velocity
v_hip = (vx - wz y_i, vy + wz x_i) (rigid body, (x_i, y_i) = the foot's nominal body-frame
position). Over one stance of length T_st = (1 - swing) / f the foot therefore travels
d_i = v_hip T_st backwards relative to the hip: from +d_i / 2 at touchdown to -d_i / 2 at
lift-off; the swing brings it from -d_i / 2 back to +d_i / 2 while lifting
h sin(pi p), p the swing progress. The nominal foot is the forward kinematics of the deploy
stance (`deep.s2.features.kinematics`), so zero commands give the standing pose.

His load compensation (targets moved by tau / kp, scaled 1.2) is not applied: the prior
compares measured joint angles with q_ref, and a PD-target shift has no meaning there.
Angles are absolute joint angles (deploy stance thigh 0.65 / 0.87, calf -1.44 / -1.375 rad,
hip 0), in `gait_cycle.JOINT_NAMES` order.
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from deep.s2.baselines import CALF_REST_ANGLES_RAD, THIGH_LENGTH_M, THIGH_REST_ANGLES_RAD
from deep.s2.features.kinematics import (
    HIP_FORWARD_M,
    HIP_LATERAL_M,
    SIDE_SIGNS,
    THIGH_LATERAL_M,
    WHEEL_BELOW_CALF_M,
    WHEEL_LATERAL_M,
)

STEPPING_FREQUENCY_HZ = 1.6  # s4-st-deepak 3: diagonal trot at 1.6 Hz
SWING_FRACTION = 0.4  # s4-st-deepak 3: swing 40 % of the cycle
LIFT_HEIGHT_M = 0.06  # s4-st-deepak 3: 6 cm lift
# Diagonal trot (s4-st-deepak 3): FL + RR swing first, FR + RL half a cycle later.
LEG_CYCLE_OFFSETS = (0.0, 0.5, 0.5, 0.0)  # FL, FR, RL, RR, fraction of a cycle


@dataclass(frozen=True)
class SteppingGait:
    """Timing and lift of the stepping trot; defaults are Deepak's (s4-st-deepak 3)."""

    frequency_hz: float = STEPPING_FREQUENCY_HZ
    swing_fraction: float = SWING_FRACTION
    lift_height_m: float = LIFT_HEIGHT_M

    def __post_init__(self) -> None:
        """Reject timings without a stance or a swing."""
        if self.frequency_hz <= 0.0 or not 0.0 < self.swing_fraction < 1.0:
            raise ValueError("need a positive frequency and a swing fraction in (0, 1)")


def sagittal_foot_position_m(thigh_rad: Tensor, calf_rad: Tensor) -> tuple[Tensor, Tensor]:
    """Return (forward, up) of the wheel centre from the hip in the leg plane (m).

    Same convention as `deep.s2.features.kinematics`: absolute thigh and calf angles.
    """
    forward_m = -THIGH_LENGTH_M * torch.sin(thigh_rad) - WHEEL_BELOW_CALF_M * torch.sin(
        thigh_rad + calf_rad
    )
    up_m = -THIGH_LENGTH_M * torch.cos(thigh_rad) - WHEEL_BELOW_CALF_M * torch.cos(
        thigh_rad + calf_rad
    )
    return forward_m, up_m


def sagittal_inverse_kinematics(forward_m: Tensor, up_m: Tensor) -> tuple[Tensor, Tensor]:
    """Return (thigh, calf) absolute angles (rad) that put the wheel centre at (forward, up).

    Two-link solution, knee bent backwards (calf < 0) as in the deploy stance. With
    A = L1 + L2 cos c and B = L2 sin c: atan2(-x, -u) = t + atan2(B, A).
    """
    reach_squared = forward_m.square() + up_m.square()
    cosine = (reach_squared - THIGH_LENGTH_M**2 - WHEEL_BELOW_CALF_M**2) / (
        2.0 * THIGH_LENGTH_M * WHEEL_BELOW_CALF_M
    )
    calf_rad = -torch.acos(cosine.clamp(-1.0, 1.0))
    along = THIGH_LENGTH_M + WHEEL_BELOW_CALF_M * torch.cos(calf_rad)
    across = WHEEL_BELOW_CALF_M * torch.sin(calf_rad)
    thigh_rad = torch.atan2(-forward_m, -up_m) - torch.atan2(across, along)
    return thigh_rad, calf_rad


class SteppingReference(nn.Module):
    """Joint-angle targets of the stepping trot for given phases and commands."""

    nominal_forward_m: Tensor
    nominal_up_m: Tensor
    leg_lateral_m: Tensor
    foot_body_x_m: Tensor
    foot_body_y_m: Tensor
    leg_cycle_offsets: Tensor

    def __init__(self, gait: SteppingGait) -> None:
        super().__init__()
        self.gait = gait
        thigh_rest = torch.tensor(THIGH_REST_ANGLES_RAD, dtype=torch.float32)
        calf_rest = torch.tensor(CALF_REST_ANGLES_RAD, dtype=torch.float32)
        nominal_forward_m, nominal_up_m = sagittal_foot_position_m(thigh_rest, calf_rest)
        sides = torch.tensor(SIDE_SIGNS, dtype=torch.float32)
        # The hip joint rotates the point (side * lateral, up) of the leg plane about x.
        leg_lateral_m = sides * (THIGH_LATERAL_M + WHEEL_LATERAL_M)
        self.register_buffer("nominal_forward_m", nominal_forward_m)
        self.register_buffer("nominal_up_m", nominal_up_m)
        self.register_buffer("leg_lateral_m", leg_lateral_m)
        self.register_buffer("foot_body_x_m", torch.tensor(HIP_FORWARD_M) + nominal_forward_m)
        self.register_buffer("foot_body_y_m", sides * HIP_LATERAL_M + leg_lateral_m)
        self.register_buffer("leg_cycle_offsets", torch.tensor(LEG_CYCLE_OFFSETS))

    def stance_displacement_m(self, velocity_commands: Tensor) -> tuple[Tensor, Tensor]:
        """Return float (num_envs, 4) forward and lateral foot travel d_i per stance (m)."""
        if self.foot_body_x_m.device != velocity_commands.device:
            self.to(velocity_commands.device)
        stance_s = (1.0 - self.gait.swing_fraction) / self.gait.frequency_hz
        forward_m_s, lateral_m_s, yaw_rad_s = velocity_commands.float().unbind(dim=1)
        hip_forward_m_s = forward_m_s[:, None] - yaw_rad_s[:, None] * self.foot_body_y_m
        hip_lateral_m_s = lateral_m_s[:, None] + yaw_rad_s[:, None] * self.foot_body_x_m
        return hip_forward_m_s * stance_s, hip_lateral_m_s * stance_s

    def foot_offsets_m(
        self, phase_rad: Tensor, velocity_commands: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return float (num_envs, 4) forward, lateral and up foot offsets from nominal (m)."""
        if self.leg_cycle_offsets.device != phase_rad.device:
            self.to(phase_rad.device)
        swing = self.gait.swing_fraction
        leg_phase = torch.remainder(
            phase_rad.float()[:, None] / (2.0 * math.pi) + self.leg_cycle_offsets, 1.0
        )
        is_swing = leg_phase < swing
        swing_progress = (leg_phase / swing).clamp(0.0, 1.0)
        stance_progress = ((leg_phase - swing) / (1.0 - swing)).clamp(0.0, 1.0)
        # Fraction of d_i: -1/2 -> +1/2 in swing, +1/2 -> -1/2 in stance.
        travel = torch.where(is_swing, swing_progress - 0.5, 0.5 - stance_progress)
        lift_m = torch.where(
            is_swing, self.gait.lift_height_m * torch.sin(math.pi * swing_progress), 0.0
        )
        displacement_forward_m, displacement_lateral_m = self.stance_displacement_m(
            velocity_commands
        )
        return travel * displacement_forward_m, travel * displacement_lateral_m, lift_m

    def joint_angles_rad(self, phase_rad: Tensor, velocity_commands: Tensor) -> Tensor:
        """Return float32 (num_envs, 12) q_ref (rad), hip / thigh / knee of FL, FR, RL, RR.

        Parameters
        ----------
        phase_rad : Tensor
            float (num_envs,) trot phase in [0, 2 pi) (rad).
        velocity_commands : Tensor
            float (num_envs, 3) vx, vy (m/s), wz (rad/s).
        """
        forward_offset_m, lateral_offset_m, lift_m = self.foot_offsets_m(
            phase_rad, velocity_commands
        )
        target_lateral_m = self.leg_lateral_m + lateral_offset_m
        target_up_m = self.nominal_up_m + lift_m
        plane_up_m = -torch.sqrt(
            (target_lateral_m.square() + target_up_m.square() - self.leg_lateral_m.square()).clamp(
                min=1e-6
            )
        )
        hip_rad = torch.atan2(target_up_m, target_lateral_m) - torch.atan2(
            plane_up_m, self.leg_lateral_m.expand_as(plane_up_m)
        )
        hip_rad = torch.remainder(hip_rad + math.pi, 2.0 * math.pi) - math.pi
        thigh_rad, calf_rad = sagittal_inverse_kinematics(
            self.nominal_forward_m + forward_offset_m, plane_up_m
        )
        return torch.stack((hip_rad, thigh_rad, calf_rad), dim=2).reshape(-1, 12)
