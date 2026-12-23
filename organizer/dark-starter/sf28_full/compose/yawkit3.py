"""TorchScript-compatible yaw, heading-hold, and standstill IMU calibration wrapper for 360-d policies.

Expects 6 frames x 60 observations in term-major oldest-first order:
  [0:18]    velocity_commands (6 x 3: vx, vy, wz; newest at 15:18)
  [18:36]   base_ang_vel * 0.25 (6 x 3; newest at 33:36)
  [36:54]   projected_gravity (6 x 3; newest at 51:54)
  [54:150]  joint_pos_rel (6 x 16; newest at 134:150)
  [150:246] joint_vel_rel * 0.05 (6 x 16; newest at 230:246)
  [246:342] last_action (6 x 16; newest at 326:342)
  [342:360] pose_commands (6 x 3; newest at 357:360)

Assumption: the robot starts standing on level ground so that true projected gravity during the initial
standstill window is (0, 0, -1). Until the initial standstill window completes, sensor observations
pass through unchanged.
"""
from __future__ import annotations

import math

import torch
from torch import nn


class YawKit3(nn.Module):
    """TorchScript wrapper with SpinGain, standstill gyro/tilt calibration, and heading hold."""

    def __init__(
        self,
        inner: nn.Module,
        spin_enable: bool = True,
        bias_enable: bool = True,
        hold_enable: bool = True,
        gyro_cal_enable: bool = True,
        tilt_cal_enable: bool = True,
        spin_gain: float = 1.3,
        spin_v0: float = 0.2,
        spin_v1: float = 0.4,
        wz_max: float = 0.5,
        kp: float = 2.0,
        ki: float = 0.5,
        hold_max: float = 0.6,
        wz_deadband: float = 0.02,
        v_hold_min: float = 0.5,
        slew_up: float = 5.0,
        slew_dn: float = 3.0,
        dt: float = 0.02,
        bias_cmd_eps: float = 0.02,
        bias_dq_eps: float = 0.35,
        bias_hold_s: float = 1.0,
        bias_alpha: float = 0.02,
        tilt_max_deg: float = 5.0,
        gyro_scale: float = 0.25,
        jvel_scale: float = 0.05,
        hold_slew: float = 1e9,
        hold_tau: float = 0.0,
        psi_max: float = 1e9,
        psi_leak: float = 0.0,
        hold_v_ref: float = 0.0,
        hold_kd: float = 0.0,
        debug_steps: int = 0,
        still_legs_only: bool = True,
        still_gyro_max: float = 0.3,
        bias_skip_s: float = 0.0,
        integrate_always: bool = True,
    ) -> None:
        super().__init__()
        self.inner = inner

        # Feature enable flags and tunable gains (stored on self for TorchScript)
        self.spin_enable: bool = bool(spin_enable)
        self.bias_enable: bool = bool(bias_enable)
        self.hold_enable: bool = bool(hold_enable)
        self.gyro_cal_enable: bool = bool(gyro_cal_enable)
        self.tilt_cal_enable: bool = bool(tilt_cal_enable)

        self.spin_gain: float = float(spin_gain)
        self.spin_v0: float = float(spin_v0)
        self.spin_v1: float = float(spin_v1)
        self.wz_max: float = float(wz_max)

        self.kp: float = float(kp)
        self.ki: float = float(ki)
        self.hold_max: float = float(hold_max)
        self.wz_deadband: float = float(wz_deadband)
        self.v_hold_min: float = float(v_hold_min)
        self.slew_up: float = float(slew_up)
        self.slew_dn: float = float(slew_dn)
        self.dt: float = float(dt)
        self.hold_slew: float = float(hold_slew)      # max change of the hold command per second
        self.hold_tau: float = float(hold_tau)        # low-pass time constant of the hold command (s), 0 = off
        self.psi_max: float = float(psi_max)          # clamp of the integrated heading error (rad)
        self.psi_leak: float = float(psi_leak)        # leak rate of psi and its integral (1/s)
        self.hold_v_ref: float = float(hold_v_ref)    # gain schedule: gains scaled by min(1, hold_v_ref / v_ref); 0 = off
        self.hold_kd: float = float(hold_kd)          # yaw-rate damping term (wz command per rad/s of measured yaw rate)
        self.debug_steps: int = int(debug_steps)
        self.still_legs_only: bool = bool(still_legs_only)   # stillness test ignores wheel speeds (wheels may creep at standstill)
        self.still_gyro_max: float = float(still_gyro_max)
        self.integrate_always: bool = bool(integrate_always)   # integrate heading from the end of calibration (not only while running)
        self.bias_skip_steps: int = int(round(float(bias_skip_s) / float(dt)))   # settling time skipped before the window

        self.bias_cmd_eps: float = float(bias_cmd_eps)
        self.bias_dq_eps: float = float(bias_dq_eps)
        self.bias_hold_steps: int = max(1, int(round(float(bias_hold_s) / float(dt))))
        self.bias_alpha: float = float(bias_alpha)
        self.tilt_max_rad: float = math.radians(float(tilt_max_deg))

        self.gyro_scale: float = float(gyro_scale)
        self.jvel_scale: float = float(jvel_scale)
        self.grav_denom_min: float = 0.25
        self.reset_eps: float = 1e-6

        # Mutable state buffers (survive TorchScript save/load and reset cleanly)
        self.register_buffer("wz_prev", torch.zeros(1))
        self.register_buffer("dbg", torch.zeros(max(1, int(debug_steps)), 17))
        self.register_buffer("dbg_n", torch.zeros(1))
        self.register_buffer("primed", torch.zeros(1))
        self.register_buffer("v_ref", torch.zeros(1))
        self.register_buffer("psi", torch.zeros(1))
        self.register_buffer("psi_i", torch.zeros(1))
        self.register_buffer("still_steps", torch.zeros(1))
        self.register_buffer("bias_primed", torch.zeros(1))
        self.register_buffer("bias_sum", torch.zeros(3))
        self.register_buffer("gyro_bias", torch.zeros(3))
        self.register_buffer("tilt_primed", torch.zeros(1))
        self.register_buffer("grav_sum", torch.zeros(3))
        self.register_buffer("R_cal", torch.eye(3))

    def _reset_local(self) -> None:
        self.primed.zero_()
        self.v_ref.zero_()
        self.psi.zero_()
        self.psi_i.zero_()
        self.wz_prev.zero_()
        self.still_steps.zero_()
        self.bias_primed.zero_()
        self.bias_sum.zero_()
        self.gyro_bias.zero_()
        self.tilt_primed.zero_()
        self.grav_sum.zero_()
        self.R_cal.copy_(torch.eye(3, dtype=self.R_cal.dtype, device=self.R_cal.device))

    @torch.jit.export
    def reset(self) -> None:
        self._reset_local()

    def _log(self, on: float, rate: float, wz_out: float, dqm: float, cmx: float, gx: float, gy: float, gz: float) -> None:
        if self.debug_steps > 0:
            n = int(self.dbg_n[0])
            if n < self.debug_steps:
                row = self.dbg[n]
                row[0] = self.still_steps[0] + 1000.0 * self.bias_primed[0] + 1e6 * self.tilt_primed[0]
                row[1] = self.gyro_bias[0]
                row[2] = self.gyro_bias[1]
                row[3] = self.gyro_bias[2]
                row[4] = self.R_cal[2, 0]
                row[5] = self.R_cal[2, 1]
                row[6] = self.psi[0]
                row[7] = self.psi_i[0]
                row[8] = wz_out
                row[9] = on
                row[10] = rate
                row[11] = self.v_ref[0]
                row[12] = dqm
                row[13] = cmx
                row[14] = gx
                row[15] = gy
                row[16] = gz
                self.dbg_n.add_(1.0)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if (
            not self.spin_enable
            and not self.bias_enable
            and not self.hold_enable
            and not self.gyro_cal_enable
            and not self.tilt_cal_enable
        ):
            return self.inner(obs)

        squeeze = obs.dim() == 1
        obs2 = obs.reshape(1, 360)

        # Reset state on first call or zero last-action frame (episode boundary)
        if bool(self.primed[0] < 0.5) or bool(obs2[0, 326:342].abs().max() < self.reset_eps):
            self._reset_local()
            self.primed.fill_(1.0)

        x = obs2.clone()
        raw_cmd = obs2[0, 15:18]
        vx_cmd = raw_cmd[0]
        wz_cmd = raw_cmd[2]

        # 1. SpinGain: low-speed wz boost fading from spin_v0 to spin_v1, clamped to +-wz_max
        if self.spin_enable:
            span = max(self.spin_v1 - self.spin_v0, 1e-6)
            u = min(1.0, max(0.0, (float(torch.abs(vx_cmd)) - self.spin_v0) / span))
            g = self.spin_gain + (1.0 - self.spin_gain) * u
            wz_scaled = torch.clamp(x[0, 2:18:3] * g, -self.wz_max, self.wz_max)
            x[0, 2:18:3] = wz_scaled

        # 2. Standstill gyro-bias and IMU tilt calibration (assumes robot starts on level ground)
        if self.bias_enable or self.tilt_cal_enable:
            gyro = obs2[0, 33:36] / self.gyro_scale
            grav = obs2[0, 51:54]
            dq = obs2[0, 230:246] / self.jvel_scale
            if self.still_legs_only:
                dq_m = dq.reshape(4, 4)[:, 0:3].abs().mean()
                still = (
                    bool(raw_cmd.abs().max() < self.bias_cmd_eps)
                    and bool(dq_m < self.bias_dq_eps)
                    and bool(gyro.abs().max() < self.still_gyro_max)
                )
            else:
                still = bool(raw_cmd.abs().max() < self.bias_cmd_eps) and bool(dq.abs().mean() < self.bias_dq_eps)
            if still:
                self.still_steps.add_(1.0)
                n_hold = float(self.bias_hold_steps)
                n_skip = float(self.bias_skip_steps)
                n_end = n_hold + n_skip
                n_now = self.still_steps[0]
                if bool(n_now <= n_end):
                    if bool(n_now > n_skip):
                        if self.bias_enable:
                            self.bias_sum.add_(gyro)
                        if self.tilt_cal_enable:
                            self.grav_sum.add_(grav)
                    if bool(n_now >= n_end):
                        if self.bias_enable:
                            win_mean = self.bias_sum / n_hold
                            if bool(self.bias_primed[0] < 0.5):
                                self.gyro_bias.copy_(win_mean)
                                self.bias_primed.fill_(1.0)
                            else:
                                a_win = min(1.0, self.bias_alpha * n_hold)
                                self.gyro_bias.copy_((1.0 - a_win) * self.gyro_bias + a_win * win_mean)
                        if self.tilt_cal_enable and bool(self.tilt_primed[0] < 0.5):
                            g_m = self.grav_sum / n_hold
                            g_norm = g_m.norm()
                            if bool(g_norm > 1e-6):
                                g_u = g_m / g_norm
                                gx = g_u[0]
                                gy = g_u[1]
                                gz = g_u[2]
                                roll = torch.clamp(
                                    torch.atan2(gy, torch.sqrt(gx * gx + gz * gz)),
                                    -self.tilt_max_rad,
                                    self.tilt_max_rad,
                                )
                                pitch = torch.clamp(
                                    torch.atan2(-gx, -gz),
                                    -self.tilt_max_rad,
                                    self.tilt_max_rad,
                                )
                                cr = torch.cos(-roll)
                                sr = torch.sin(-roll)
                                cp = torch.cos(-pitch)
                                sp = torch.sin(-pitch)
                                r_mat = torch.zeros((3, 3), dtype=g_u.dtype, device=g_u.device)
                                r_mat[0, 0] = cp
                                r_mat[0, 2] = sp
                                r_mat[1, 0] = sr * sp
                                r_mat[1, 1] = cr
                                r_mat[1, 2] = -sr * cp
                                r_mat[2, 0] = -cr * sp
                                r_mat[2, 1] = sr
                                r_mat[2, 2] = cr * cp
                                self.R_cal.copy_(r_mat)
                            self.tilt_primed.fill_(1.0)
                else:
                    if self.bias_enable:
                        self.gyro_bias.copy_((1.0 - self.bias_alpha) * self.gyro_bias + self.bias_alpha * gyro)
            else:
                self.still_steps.zero_()
                self.bias_sum.zero_()
                self.grav_sum.zero_()

        # 3. Apply calibrated gyro bias subtraction & tilt rotation to all 6 observation frames
        apply_bias = self.bias_enable and self.gyro_cal_enable and bool(self.bias_primed[0] > 0.5)
        apply_tilt = self.tilt_cal_enable and bool(self.tilt_primed[0] > 0.5)
        if apply_bias or apply_tilt:
            g6 = x[0, 18:36].reshape(6, 3) / self.gyro_scale
            if apply_bias:
                g6 = g6 - self.gyro_bias.unsqueeze(0)
            if apply_tilt:
                g6 = torch.matmul(g6, self.R_cal.t())
            x[0, 18:36] = (g6 * self.gyro_scale).reshape(-1)
        if apply_tilt:
            p6 = x[0, 36:54].reshape(6, 3)
            p6 = torch.matmul(p6, self.R_cal.t())
            x[0, 36:54] = p6.reshape(-1)

        dbg_on = 0.0
        dbg_rate = 0.0
        dbg_wz = 0.0
        # 4. Gravity-compensated heading hold PI using calibrated gyro & gravity
        if self.hold_enable:
            dv = torch.clamp(vx_cmd - self.v_ref[0], -self.slew_dn * self.dt, self.slew_up * self.dt)
            self.v_ref.add_(dv)
            quiet = bool(torch.abs(wz_cmd) < self.wz_deadband)
            on_h = quiet and (bool(self.v_ref[0] > self.v_hold_min) or bool(torch.abs(x[0, 16]) > 0.15))   # also hold heading while strafing
            cal_ok = bool(self.bias_primed[0] > 0.5) or not self.bias_enable
            integ = on_h or (quiet and self.integrate_always and cal_ok)
            if integ:
                w_cal = obs2[0, 33:36] / self.gyro_scale - self.gyro_bias
                g_cal = obs2[0, 51:54]
                if apply_tilt:
                    w_cal = torch.matmul(self.R_cal, w_cal)
                    g_cal = torch.matmul(self.R_cal, g_cal)
                wy = w_cal[1]
                wz_g = w_cal[2]
                gy = g_cal[1]
                gz = g_cal[2]
                denom = torch.clamp(gy * gy + gz * gz, min=self.grav_denom_min)
                rate = -(wy * gy + wz_g * gz) / denom
                lk = 1.0 - self.psi_leak * self.dt
                self.psi.copy_(torch.clamp(self.psi * lk + rate * self.dt, -self.psi_max, self.psi_max))
                dbg_rate = float(rate)
            else:
                self.psi.zero_()
                self.psi_i.zero_()
            if on_h:
                if self.ki > 0.0:
                    lk2 = 1.0 - self.psi_leak * self.dt
                    lim_i = self.hold_max / self.ki
                    self.psi_i.copy_(torch.clamp(self.psi_i * lk2 + self.psi * self.dt, -lim_i, lim_i))
                sc = 1.0
                if self.hold_v_ref > 0.0:
                    sc = min(1.0, self.hold_v_ref / max(float(self.v_ref[0]), 1e-3))
                wz_raw = -sc * (self.kp * self.psi[0] + self.ki * self.psi_i[0]) - self.hold_kd * dbg_rate
                wz_raw = torch.clamp(wz_raw, -self.hold_max, self.hold_max)
                step_lim = self.hold_slew * self.dt
                wz_hold = self.wz_prev[0] + torch.clamp(wz_raw - self.wz_prev[0], -step_lim, step_lim)
                if self.hold_tau > 0.0:
                    a_lp = self.dt / (self.hold_tau + self.dt)
                    wz_hold = self.wz_prev[0] + a_lp * (wz_hold - self.wz_prev[0])
                self.wz_prev.fill_(float(wz_hold))
                x[0, 2:18:3] = torch.zeros_like(x[0, 2:18:3]) + wz_hold     # replace stick noise inside the deadband
                dbg_on = 1.0
                dbg_wz = float(wz_hold)
            else:
                self.psi_i.zero_()
                self.wz_prev.zero_()

        self._log(dbg_on, dbg_rate, dbg_wz, float((obs2[0, 230:246] / self.jvel_scale).abs().mean()), float(raw_cmd.abs().max()), float(obs2[0, 33]) / self.gyro_scale, float(obs2[0, 34]) / self.gyro_scale, float(obs2[0, 35]) / self.gyro_scale)
        out = self.inner(x.reshape(obs.shape))
        return out.reshape(16) if squeeze else out


class YawKit3WithReset(YawKit3):
    """YawKit3 variant forwarding explicit reset() calls to inner policies that expose reset()."""

    @torch.jit.export
    def reset(self) -> None:
        self._reset_local()
        self.inner.reset()


def wrap_policy(inner: nn.Module, **kwargs) -> YawKit3:
    """Wrap an inner policy module in YawKit3 (forwarding reset() if present)."""
    cls = YawKit3WithReset if hasattr(inner, "reset") else YawKit3
    return cls(inner, **kwargs)
