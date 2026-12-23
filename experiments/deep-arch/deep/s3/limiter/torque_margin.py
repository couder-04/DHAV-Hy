"""Lower bound of the torque available per joint group, R-c draft (D50, S3 design Q2 R-c).

tau_lb(w) = curve(|w|) x motor_lb x derating - friction_ub, then the smallest
over the four legs. ``motor_lb = mu - k sigma`` of S2's motor head (kt x
voltage factor). Derating and friction are required config: their sources and
ranges are still open in the design.
"""

import torch
from torch import Tensor, nn

from deep.leg_actuators import EVALUATOR_HIP_THIGH_DC, EVALUATOR_KNEE_DC
from deep.s1.frame_layout import FRAME_SLICES, JOINT_SPEED_SCALE
from deep.s3.limiter import caps
from deep.s3.limiter.belief_layout import JOINT_GROUP_COLUMNS, gauss_column
from deep.s3.limiter.config import LimiterConfig


class TorqueAvailable(nn.Module):
    """Return the torque-available lower bound (N m), shape (batch, 4): hip, thigh, calf, wheel."""

    derating: Tensor
    friction_upper_nm: Tensor
    dc_stall_nm: Tensor
    dc_inv_no_load_s_rad: Tensor

    def __init__(self, config: LimiterConfig) -> None:
        super().__init__()
        margin = config.torque_margin
        self.use_evaluator_dc = config.leg_actuator_law == "evaluator_dc"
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
        wheel_no_load_rad_s = float(config.wheel_max_speed_rad_s or caps.WHEEL_NO_LOAD_RAD_S)
        self.wheel_line = (caps.WHEEL_STALL_NM, wheel_no_load_rad_s)
        self.register_buffer(
            "dc_stall_nm",
            torch.tensor(
                (
                    EVALUATOR_HIP_THIGH_DC[0],
                    EVALUATOR_HIP_THIGH_DC[0],
                    EVALUATOR_KNEE_DC[0],
                    caps.WHEEL_STALL_NM,
                ),
                dtype=torch.float32,
            ),
            persistent=False,
        )
        self.register_buffer(
            "dc_inv_no_load_s_rad",
            torch.tensor(
                (
                    1.0 / EVALUATOR_HIP_THIGH_DC[1],
                    1.0 / EVALUATOR_HIP_THIGH_DC[1],
                    1.0 / EVALUATOR_KNEE_DC[1],
                    1.0 / wheel_no_load_rad_s,
                ),
                dtype=torch.float32,
            ),
            persistent=False,
        )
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
        # Every actuator curve is monotonically non-increasing in |w|, so the
        # weakest leg in each (hip, thigh, calf, wheel) group is the fastest leg.
        fastest_rad_s = (
            frame[:, self.joint_speed_start : self.joint_speed_stop]
            .reshape(-1, 4, 4)
            .abs()
            .amax(dim=1)
            / self.joint_speed_scale
        )
        motor_lb = (
            gauss_mean[:, self.motor_column] - self.motor_k * gauss_sigma[:, self.motor_column]
        ).clamp_min(0.0)
        if self.use_evaluator_dc:
            weakest_nm = (
                self.dc_stall_nm * (1.0 - fastest_rad_s * self.dc_inv_no_load_s_rad)
            ).clamp_min(0.0)
        else:
            weakest_nm = torch.cat(
                (
                    caps.leg_curve_nm(fastest_rad_s[:, :2], use_evaluator_dc=False),
                    caps.knee_curve_nm(fastest_rad_s[:, 2:3], use_evaluator_dc=False),
                    caps.wheel_line_nm(fastest_rad_s[:, 3:4], self.wheel_line),
                ),
                dim=1,
            )
        available_nm = weakest_nm * motor_lb[:, None] * self.derating - self.friction_upper_nm
        return available_nm.clamp_min(0.0)
