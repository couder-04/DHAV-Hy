"""A5 reachable-speed and A6 torque-to-speed caps on vx_max (D109 Q17, B0 forms).

A5: the reachable speed is the declared vx_max (no ground / motor model yet).

A6: S2's ``torque_headroom`` (1 - max torque use, ratio) gives the share of the
wheel's dyno torque in use now, u = 1 - headroom_lb at the fastest wheel speed
w_now. Holding that torque need fixed, the cap is the wheel speed whose W-A
line torque (D37) still leaves ``margin``:

    tau_line(w_cap) (1 - margin) = u tau_line(w_now),   vx_cap = w_cap r_wheel.

So headroom_lb = margin holds the current speed, less lowers the cap below it,
more raises it. B0 approximation: the need is taken as speed-independent and
the headroom (over all joints) is applied to the wheel line.
"""

import torch
from torch import Tensor, nn

from deep.s1.frame_layout import FRAME_SLICES, JOINT_SPEED_SCALE
from deep.s3.limiter import caps
from deep.s3.limiter.belief_layout import JOINT_GROUP_COLUMNS, gauss_column
from deep.s3.limiter.config import B0Formulas


class ReachableSpeedCap(nn.Module):
    """A5 (D109 Q17): clamp vx_max to the declared vx_max."""

    def __init__(self, declared_vx_max_m_s: float) -> None:
        super().__init__()
        self.declared_vx_max_m_s = float(declared_vx_max_m_s)

    def forward(self, vx_max_m_s: Tensor) -> Tensor:
        """Return min(vx_max, declared vx_max), shape (batch,), m/s."""
        return vx_max_m_s.clamp_max(self.declared_vx_max_m_s)


class TorqueHeadroomSpeedCap(nn.Module):
    """A6 (D109 Q17): vx cap from the W-A wheel line and S2's torque_headroom lower bound."""

    def __init__(
        self,
        b0: B0Formulas,
        headroom_k: float,
        wheel_max_speed_rad_s: float = caps.WHEEL_NO_LOAD_RAD_S,
    ) -> None:
        super().__init__()
        self.margin = float(b0.torque_headroom_margin)
        self.wheel_radius_m = float(b0.wheel_radius_m)
        self.speed_cap_floor_m_s = float(b0.torque_speed_cap_floor_m_s)
        self.bypass_torque_speed_cap = bool(b0.bypass_torque_speed_cap)
        self.headroom_k = float(headroom_k)
        self.headroom_column = gauss_column("torque_headroom")
        self.wheel_columns = list(JOINT_GROUP_COLUMNS["wheel"])
        self.joint_speed_start = FRAME_SLICES["joint_speeds"].start
        self.joint_speed_stop = FRAME_SLICES["joint_speeds"].stop
        self.wheel_speed_start = self.joint_speed_start + self.wheel_columns[0]
        self.wheel_speed_stride = self.wheel_columns[1] - self.wheel_columns[0]
        self.joint_speed_scale = float(JOINT_SPEED_SCALE)
        self.wheel_stall_nm = float(caps.WHEEL_STALL_NM)
        self.no_load_rad_s = float(wheel_max_speed_rad_s)
        self.wheel_line = (caps.WHEEL_STALL_NM, self.no_load_rad_s)

    def speed_cap_m_s(self, gauss_mean: Tensor, gauss_sigma: Tensor, frame: Tensor) -> Tensor:
        """Return vx_cap (m/s), shape (batch,).

        Parameters
        ----------
        gauss_mean, gauss_sigma : (batch, GAUSS_HEAD_COUNT) physical units.
        frame : (batch, 60) S1 frame; joint speeds are stored x JOINT_SPEED_SCALE.
        """
        # Wheel speeds sit at a fixed stride (3, 7, 11, 15) inside the 16 joint speeds.
        wheel_speed_scaled = frame[
            :, self.wheel_speed_start : self.joint_speed_stop : self.wheel_speed_stride
        ]
        fastest_wheel_rad_s = wheel_speed_scaled.abs().amax(dim=1) / self.joint_speed_scale
        headroom_lb = (
            gauss_mean[:, self.headroom_column]
            - self.headroom_k * gauss_sigma[:, self.headroom_column]
        )
        torque_use = (1.0 - headroom_lb).clamp(0.0, 1.0)
        wheel_torque_nm = (
            self.wheel_stall_nm * (1.0 - fastest_wheel_rad_s / self.no_load_rad_s)
        ).clamp_min(0.0)
        target_torque_nm = torque_use * wheel_torque_nm / (1.0 - self.margin)
        cap_rad_s = (self.no_load_rad_s * (1.0 - target_torque_nm / self.wheel_stall_nm)).clamp(
            0.0, self.no_load_rad_s
        )
        cap_m_s = cap_rad_s * self.wheel_radius_m
        if self.speed_cap_floor_m_s > 0.0:
            cap_m_s = cap_m_s.clamp_min(self.speed_cap_floor_m_s)
        return cap_m_s

    def forward(
        self, vx_max_m_s: Tensor, gauss_mean: Tensor, gauss_sigma: Tensor, frame: Tensor
    ) -> Tensor:
        """Return min(vx_max, vx_cap), shape (batch,), m/s."""
        if self.bypass_torque_speed_cap:
            return vx_max_m_s
        return torch.minimum(vx_max_m_s, self.speed_cap_m_s(gauss_mean, gauss_sigma, frame))
