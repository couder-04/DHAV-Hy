"""Lower bound of the torque available per joint group, R-c draft (D50, S3 design Q2 R-c).

tau_lb(w) = curve(|w|) x motor_lb x derating - friction_ub, then the smallest
over the four legs. ``motor_lb = mu - k sigma`` of S2's motor head (kt x
voltage factor). Derating and friction are required config: their sources and
ranges are still open in the design.
"""

import torch
from torch import Tensor, nn

from deep.s1.frame_layout import FRAME_SLICES, JOINT_SPEED_SCALE
from deep.s3.limiter import caps
from deep.s3.limiter.belief_layout import JOINT_GROUP_COLUMNS, gauss_column
from deep.s3.limiter.config import LimiterConfig


class TorqueAvailable(nn.Module):
    """Return the torque-available lower bound (N m), shape (batch, 4): hip, thigh, calf, wheel."""

    def __init__(self, config: LimiterConfig) -> None:
        super().__init__()
        margin = config.torque_margin
        self.register_buffer("derating", torch.tensor(margin.derating, dtype=torch.float32))
        self.register_buffer(
            "friction_upper_nm", torch.tensor(margin.friction_upper_nm, dtype=torch.float32)
        )
        self.motor_column = gauss_column("motor")
        self.motor_k = float(config.bounds.conformal_k[self.motor_column])
        self.hip_columns = list(JOINT_GROUP_COLUMNS["hip"])
        self.thigh_columns = list(JOINT_GROUP_COLUMNS["thigh"])
        self.calf_columns = list(JOINT_GROUP_COLUMNS["calf"])
        self.wheel_columns = list(JOINT_GROUP_COLUMNS["wheel"])
        self.joint_speed_start = FRAME_SLICES["joint_speeds"].start
        self.joint_speed_stop = FRAME_SLICES["joint_speeds"].stop
        self.joint_speed_scale = float(JOINT_SPEED_SCALE)

    def forward(self, gauss_mean: Tensor, gauss_sigma: Tensor, frame: Tensor) -> Tensor:
        """Compute the bound from S2's motor head and the S1 joint speeds.

        Parameters
        ----------
        gauss_mean, gauss_sigma : (batch, GAUSS_HEAD_COUNT) physical units.
        frame : (batch, 60) S1 frame; joint speeds are stored x JOINT_SPEED_SCALE.
        """
        joint_speed_rad_s = (
            frame[:, self.joint_speed_start : self.joint_speed_stop] / self.joint_speed_scale
        ).abs()
        motor_lb = (
            gauss_mean[:, self.motor_column] - self.motor_k * gauss_sigma[:, self.motor_column]
        ).clamp_min(0.0)
        group_torques_nm = (
            caps.leg_curve_nm(joint_speed_rad_s[:, self.hip_columns]),
            caps.leg_curve_nm(joint_speed_rad_s[:, self.thigh_columns]),
            caps.knee_curve_nm(joint_speed_rad_s[:, self.calf_columns]),
            caps.wheel_line_nm(joint_speed_rad_s[:, self.wheel_columns]),
        )
        # The weakest leg bounds the group: S4 must keep a margin on every leg.
        weakest_nm = torch.stack([torque.min(dim=1).values for torque in group_torques_nm], dim=1)
        available_nm = weakest_nm * motor_lb[:, None] * self.derating - self.friction_upper_nm
        return available_nm.clamp_min(0.0)
