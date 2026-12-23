"""Runtime physics guards for blind 50 Hz TorchScript deployment.

Combines deadbanded stillness IMU calibration, pitch/roll-modulated forward command
slew (BP2 ACS style), disturbance-muted PID yaw-hold steering, and an analytical
planar forward-kinematics ipsilateral self-collision barrier.
"""

import math

import torch
from torch import Tensor, nn

from deep.s4.env.config import (
    HIP_ACTION_SCALE_RAD,
    THIGH_CALF_ACTION_SCALE_RAD,
    WHEEL_ACTION_SCALE_RAD_S,
)

DEFAULT_LEG_ACTION_BOUND = 10.3476

DEFAULT_JOINT_POSITIONS_RAD = (
    0.1,
    0.65,
    -1.33,
    0.0,
    -0.1,
    0.65,
    -1.33,
    0.0,
    0.1,
    0.87,
    -1.33,
    0.0,
    -0.1,
    0.87,
    -1.33,
    0.0,
)

# Planar leg geometry from dhav1w.xml (m): hip X offset +/-0.2235, thigh 0.25, calf-wheel 0.2209.
HIP_X_OFFSET_M = 0.2235
THIGH_LENGTH_M = 0.25
CALF_WHEEL_LENGTH_M = 0.2209
IPSI_LEG_PAIRS = ((1, 2, 9, 10), (5, 6, 13, 14))


def _ipsi_wheel_dist(  # noqa: PLR0913, PLR0917
    q_tgt: Tensor,
    th_f: int,
    cf_f: int,
    th_r: int,
    cf_r: int,
    hip_x_offset_m: float,
    thigh_length_m: float,
    calf_wheel_length_m: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compute ipsilateral wheel separation ``dist`` and planar coordinates."""
    qt_f = q_tgt[:, th_f]
    qc_f = q_tgt[:, cf_f]
    qt_r = q_tgt[:, th_r]
    qc_r = q_tgt[:, cf_r]
    x_f = (
        hip_x_offset_m
        - thigh_length_m * torch.sin(qt_f)
        - calf_wheel_length_m * torch.sin(qt_f + qc_f)
    )
    z_f = -thigh_length_m * torch.cos(qt_f) - calf_wheel_length_m * torch.cos(qt_f + qc_f)
    x_r = (
        -hip_x_offset_m
        - thigh_length_m * torch.sin(qt_r)
        - calf_wheel_length_m * torch.sin(qt_r + qc_r)
    )
    z_r = -thigh_length_m * torch.cos(qt_r) - calf_wheel_length_m * torch.cos(qt_r + qc_r)
    dx = x_f - x_r
    dz = z_f - z_r
    dist = torch.sqrt(dx.square() + dz.square() + 1e-8)
    return dist, x_f, z_f, x_r, z_r


def planar_fk_clearance_loss(
    actions: Tensor,
    default_joint_pos: Tensor,
    action_scales: Tensor,
    target_m: float = 0.22,
) -> Tensor:
    """Quadratic penalty when predicted ipsilateral wheel clearance < ``target_m``."""
    q_tgt = default_joint_pos + action_scales * actions
    penalty = actions.new_zeros(())
    for th_f, cf_f, th_r, cf_r in IPSI_LEG_PAIRS:
        dist, _, _, _, _ = _ipsi_wheel_dist(
            q_tgt,
            th_f,
            cf_f,
            th_r,
            cf_r,
            HIP_X_OFFSET_M,
            THIGH_LENGTH_M,
            CALF_WHEEL_LENGTH_M,
        )
        penalty = penalty + torch.relu(target_m - dist).square().mean()
    return 0.5 * penalty


class RuntimeGuards(nn.Module):
    """Stateful TorchScript-safe runtime conditioning and action safety filter."""

    vx_eff: Tensor
    vx_primed: Tensor
    vx_hist: Tensor
    yk_psi: Tensor
    yk_psi_i: Tensor
    yk_wz_prev: Tensor
    yk_active_steps: Tensor
    yk_wz_hist: Tensor
    yk_still_steps: Tensor
    yk_bias_sum: Tensor
    yk_grav_sum: Tensor
    yk_gyro_bias: Tensor
    yk_r_cal: Tensor
    yk_bias_primed: Tensor
    yk_tilt_primed: Tensor
    hold_idle: Tensor
    hold_cnt: Tensor
    hold_drift: Tensor
    hold_integ: Tensor
    hold_w: Tensor
    hold_on: Tensor
    default_joint_pos: Tensor
    action_scales: Tensor

    def __init__(  # noqa: PLR0913, PLR0915
        self,
        history_ticks: int = 6,
        *,
        enable_imu_cal: bool = True,
        enable_command_slew: bool = False,
        enable_yaw_keeper: bool = True,
        enable_fk_barrier: bool = True,
        enable_hill_hold: bool = False,
        min_tilt_cal_rad: float = 0.05,
        vx_min_m_s: float = 1.8,
        gx_mute: float = 0.30,
        gy_mute: float = 0.22,
        dvx_up_per_tick: float = 0.20,
        dvx_down_per_tick: float = 0.16,
        yaw_keeper_kp: float = 2.2,
        yaw_keeper_ki: float = 0.85,
        yaw_keeper_kd: float = 0.12,
        yaw_keeper_wmax_roll: float = 0.30,
        yaw_keeper_wmax_gallop: float = 0.50,
        yaw_keeper_slew_per_tick: float = 0.025,
        fk_min_ipsi_m: float = 0.190,
        leg_action_bound: float = DEFAULT_LEG_ACTION_BOUND,
        calf_action_min: float = 0.0,
        calf_action_max: float = 0.0,
    ) -> None:
        super().__init__()
        if history_ticks < 1:
            raise ValueError("history_ticks must be at least 1")
        self.history_ticks = int(history_ticks)
        self.enable_imu_cal = bool(enable_imu_cal)
        self.enable_command_slew = bool(enable_command_slew)
        self.enable_yaw_keeper = bool(enable_yaw_keeper)
        self.enable_fk_barrier = bool(enable_fk_barrier)
        self.enable_hill_hold = bool(enable_hill_hold)
        self.calf_action_min = float(calf_action_min)
        self.calf_action_max = float(calf_action_max)
        self.min_tilt_cal_rad = float(min_tilt_cal_rad)
        self.vx_min_m_s = float(vx_min_m_s)
        self.gx_mute = float(gx_mute)
        self.gy_mute = float(gy_mute)
        self.dvx_up_per_tick = float(dvx_up_per_tick)
        self.dvx_down_per_tick = float(dvx_down_per_tick)
        self.yaw_keeper_kp = float(yaw_keeper_kp)
        self.yaw_keeper_ki = float(yaw_keeper_ki)
        self.yaw_keeper_kd = float(yaw_keeper_kd)
        self.yaw_keeper_wmax_roll = float(yaw_keeper_wmax_roll)
        self.yaw_keeper_wmax_gallop = float(yaw_keeper_wmax_gallop)
        self.yaw_keeper_slew_per_tick = float(yaw_keeper_slew_per_tick)
        self.fk_min_ipsi_m = float(fk_min_ipsi_m)
        self.leg_action_bound = float(leg_action_bound)
        self.hip_x_offset_m = float(HIP_X_OFFSET_M)
        self.thigh_length_m = float(THIGH_LENGTH_M)
        self.calf_wheel_length_m = float(CALF_WHEEL_LENGTH_M)
        self.thigh_calf_scale_rad = float(THIGH_CALF_ACTION_SCALE_RAD)

        self.register_buffer("vx_eff", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("vx_primed", torch.zeros((), dtype=torch.bool))
        self.register_buffer("vx_hist", torch.zeros(history_ticks, dtype=torch.float32))

        self.register_buffer("yk_psi", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("yk_psi_i", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("yk_wz_prev", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("yk_active_steps", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("yk_wz_hist", torch.zeros(history_ticks, dtype=torch.float32))

        self.register_buffer("yk_still_steps", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("yk_bias_sum", torch.zeros(3, dtype=torch.float32))
        self.register_buffer("yk_grav_sum", torch.zeros(3, dtype=torch.float32))
        self.register_buffer("yk_gyro_bias", torch.zeros(3, dtype=torch.float32))
        self.register_buffer("yk_r_cal", torch.eye(3, dtype=torch.float32))
        self.register_buffer("yk_bias_primed", torch.zeros((), dtype=torch.bool))
        self.register_buffer("yk_tilt_primed", torch.zeros((), dtype=torch.bool))
        self.register_buffer("hold_idle", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("hold_cnt", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("hold_drift", torch.zeros(4, dtype=torch.float32))
        self.register_buffer("hold_integ", torch.zeros(4, dtype=torch.float32))
        self.register_buffer("hold_w", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("hold_on", torch.zeros((), dtype=torch.bool))

        self.register_buffer(
            "default_joint_pos",
            torch.tensor(DEFAULT_JOINT_POSITIONS_RAD, dtype=torch.float32),
        )
        leg_block = (
            HIP_ACTION_SCALE_RAD,
            THIGH_CALF_ACTION_SCALE_RAD,
            THIGH_CALF_ACTION_SCALE_RAD,
            WHEEL_ACTION_SCALE_RAD_S,
        )
        self.register_buffer(
            "action_scales",
            torch.tensor(leg_block * 4, dtype=torch.float32),
        )

    @torch.jit.export
    def reset(self) -> None:
        """Reset command slew, heading-hold integrator, and IMU calibration state."""
        self.vx_eff.zero_()
        self.vx_primed.fill_(False)
        self.vx_hist.zero_()
        self.yk_psi.zero_()
        self.yk_psi_i.zero_()
        self.yk_wz_prev.zero_()
        self.yk_active_steps.zero_()
        self.yk_wz_hist.zero_()
        self.yk_still_steps.zero_()
        self.yk_bias_sum.zero_()
        self.yk_grav_sum.zero_()
        self.yk_gyro_bias.zero_()
        self.yk_r_cal.zero_()
        self.yk_r_cal[0, 0] = 1.0
        self.yk_r_cal[1, 1] = 1.0
        self.yk_r_cal[2, 2] = 1.0
        self.yk_bias_primed.fill_(False)
        self.yk_tilt_primed.fill_(False)
        self.hold_idle.zero_()
        self.hold_cnt.zero_()
        self.hold_drift.zero_()
        self.hold_integ.zero_()
        self.hold_w.zero_()
        self.hold_on.fill_(False)

    def _prime_imu_calibration(self, newest: Tensor) -> None:
        if bool(self.yk_bias_primed):
            return
        vx_cmd = float(newest[0].item())
        vy_cmd = float(newest[1].item())
        wz_cmd = float(newest[2].item())
        wx_raw = float(newest[3].item()) * 4.0
        wy_raw = float(newest[4].item()) * 4.0
        wz_raw = float(newest[5].item()) * 4.0
        is_still = (
            abs(vx_cmd) < 0.05
            and abs(vy_cmd) < 0.05
            and abs(wz_cmd) < 0.05
            and abs(wx_raw) < 0.35
            and abs(wy_raw) < 0.35
            and abs(wz_raw) < 0.35
        )
        if not is_still:
            self.yk_still_steps.zero_()
            self.yk_bias_sum.zero_()
            self.yk_grav_sum.zero_()
            return
        steps = float(self.yk_still_steps[0].item()) + 1.0
        self.yk_still_steps.fill_(steps)
        if 25.0 < steps <= 75.0:
            self.yk_bias_sum.add_(newest[3:6].detach() * 4.0)
            self.yk_grav_sum.add_(newest[6:9].detach())
        if steps >= 75.0:
            mean_bias = self.yk_bias_sum / 50.0
            clean_bias = torch.where(mean_bias.abs() > 0.04, mean_bias, torch.zeros_like(mean_bias))
            self.yk_gyro_bias.copy_(clean_bias.detach())
            self.yk_bias_primed.fill_(True)
            gm = self.yk_grav_sum / 50.0
            gm0 = float(gm[0].item())
            gm1 = float(gm[1].item())
            gm2 = float(gm[2].item())
            norm = math.sqrt(gm0 * gm0 + gm1 * gm1 + gm2 * gm2)
            if norm > 0.5 and gm2 < -0.5:
                ux, uy, uz = gm0 / norm, gm1 / norm, gm2 / norm
                xy = math.sqrt(ux * ux + uz * uz)
                tilt = math.atan2(math.sqrt(ux * ux + uy * uy), -uz)
                if self.min_tilt_cal_rad < tilt < 0.18 and xy > 1e-4:
                    sx, cx = uy, xy
                    sy, cy = -ux / xy, -uz / xy
                    self.yk_r_cal[0, 0] = cy
                    self.yk_r_cal[0, 1] = 0.0
                    self.yk_r_cal[0, 2] = -sy
                    self.yk_r_cal[1, 0] = sy * sx
                    self.yk_r_cal[1, 1] = cx
                    self.yk_r_cal[1, 2] = cy * sx
                    self.yk_r_cal[2, 0] = sy * cx
                    self.yk_r_cal[2, 1] = -sx
                    self.yk_r_cal[2, 2] = cy * cx
                    self.yk_tilt_primed.fill_(True)

    def _apply_imu_cal(self, out: Tensor, newest: Tensor) -> None:
        self._prime_imu_calibration(newest)
        if bool(self.yk_bias_primed):
            out[:, :, 3:6] = out[:, :, 3:6] - self.yk_gyro_bias * 0.25
        if bool(self.yk_tilt_primed):
            r_cal_t = self.yk_r_cal.t()
            out[:, :, 3:6] = torch.matmul(out[:, :, 3:6], r_cal_t)
            out[:, :, 6:9] = torch.matmul(out[:, :, 6:9], r_cal_t)

    def _apply_command_slew(self, out: Tensor, vx_raw: float, gx_c: float, gy_c: float) -> float:
        if not bool(self.vx_primed):
            self.vx_eff.fill_(vx_raw)
            self.vx_hist.fill_(vx_raw)
            self.vx_primed.fill_(True)
            vx_used = vx_raw
        else:
            prev_vx = float(self.vx_eff[0].item())
            if vx_raw < prev_vx:
                step_dn = 0.08 if abs(gx_c) > 0.16 else self.dvx_down_per_tick
                vx_used = max(vx_raw, prev_vx - step_dn)
            else:
                step_up = 0.06 if (abs(gy_c) > 0.14 or abs(gx_c) > 0.18) else self.dvx_up_per_tick
                vx_used = min(vx_raw, prev_vx + step_up)
            self.vx_eff.fill_(vx_used)
            if self.history_ticks > 1:
                shifted = torch.roll(self.vx_hist, -1, 0)
                shifted[-1] = vx_used
                self.vx_hist.copy_(shifted.detach())
            else:
                self.vx_hist[0] = vx_used
        out[:, :, 0] = self.vx_hist.unsqueeze(0)
        return vx_used

    def _apply_yaw_keeper(self, out: Tensor, vx_used: float, vy_cmd: float, wz_cmd: float) -> None:
        cal_last = out[0, -1]
        gx_c = float(cal_last[6].item())
        gy_c = float(cal_last[7].item())
        gz_c = float(cal_last[8].item())
        wy_c = float(cal_last[4].item()) * 4.0
        wz_c = float(cal_last[5].item()) * 4.0
        denom = max(0.25, gy_c * gy_c + gz_c * gz_c)
        rate_yaw = -(wy_c * gy_c + wz_c * gz_c) / denom
        quiet = abs(wz_cmd) < 0.08
        moving = abs(vx_used) >= self.vx_min_m_s or abs(vy_cmd) > 0.15
        if not (quiet and moving):
            self.yk_psi.zero_()
            self.yk_psi_i.zero_()
            self.yk_wz_prev.zero_()
            self.yk_active_steps.zero_()
            self.yk_wz_hist.zero_()
            return
        if abs(gx_c) > self.gx_mute or abs(gy_c) > self.gy_mute:
            self.yk_psi.fill_(float(self.yk_psi[0].item()) * 0.90)
            self.yk_psi_i.zero_()
            wz_target = 0.0
        else:
            active = float(self.yk_active_steps[0].item()) + 1.0
            self.yk_active_steps.fill_(active)
            ramp = min(1.0, active / 40.0)
            psi = max(-0.35, min(0.35, float(self.yk_psi[0].item()) + rate_yaw * 0.02))
            psi_i = max(-1.0, min(1.0, float(self.yk_psi_i[0].item()) + psi * 0.02))
            self.yk_psi.fill_(psi)
            self.yk_psi_i.fill_(psi_i)
            lim = self.yaw_keeper_wmax_roll if abs(vx_used) < 4.5 else self.yaw_keeper_wmax_gallop
            raw_target = -(
                self.yaw_keeper_kp * psi
                + self.yaw_keeper_ki * psi_i
                + self.yaw_keeper_kd * rate_yaw
            )
            wz_target = ramp * max(-lim, min(lim, raw_target))
        wz_prev = float(self.yk_wz_prev[0].item())
        slew = self.yaw_keeper_slew_per_tick
        wz_hold = wz_prev + max(-slew, min(slew, wz_target - wz_prev))
        self.yk_wz_prev.fill_(wz_hold)
        if self.history_ticks > 1:
            shifted_w = torch.roll(self.yk_wz_hist, -1, 0)
            shifted_w[-1] = wz_hold
            self.yk_wz_hist.copy_(shifted_w.detach())
        else:
            self.yk_wz_hist[0] = wz_hold
        out[:, :, 2] = self.yk_wz_hist.unsqueeze(0)

    @torch.jit.export
    def condition_frames(self, frames: Tensor) -> Tensor:
        """Return conditioned copy of float32 ``(batch, H, 60)`` frames."""
        if not (self.enable_imu_cal or self.enable_command_slew or self.enable_yaw_keeper):
            return frames
        out = frames.clone()
        if self.enable_imu_cal:
            self._apply_imu_cal(out, out[0, -1])
        cal_last = out[0, -1]
        vx_raw = float(cal_last[0].item())
        vy_cmd = float(cal_last[1].item())
        wz_cmd = float(cal_last[2].item())
        gx_c = float(cal_last[6].item())
        gy_c = float(cal_last[7].item())
        vx_used = (
            self._apply_command_slew(out, vx_raw, gx_c, gy_c)
            if self.enable_command_slew
            else vx_raw
        )
        if self.enable_yaw_keeper:
            self._apply_yaw_keeper(out, vx_used, vy_cmd, wz_cmd)
        return out

    @torch.jit.export
    def filter_actions(self, actions: Tensor) -> Tensor:
        """Enforce ipsilateral planar wheel-to-wheel clearance and calf action limits."""
        has_calf_min = self.calf_action_min < 0.0
        has_calf_max = self.calf_action_max > 0.0
        if not self.enable_fk_barrier and not has_calf_min and not has_calf_max:
            return actions
        filtered = actions.clone()
        if self.enable_fk_barrier:
            for th_f, cf_f, th_r, cf_r in ((1, 2, 9, 10), (5, 6, 13, 14)):
                for _ in range(2):
                    q_tgt = self.default_joint_pos + self.action_scales * filtered
                    dist, x_f, z_f, x_r, z_r = _ipsi_wheel_dist(
                        q_tgt,
                        th_f,
                        cf_f,
                        th_r,
                        cf_r,
                        self.hip_x_offset_m,
                        self.thigh_length_m,
                        self.calf_wheel_length_m,
                    )
                    dx = x_f - x_r
                    dz = z_f - z_r
                    deficit = (self.fk_min_ipsi_m - dist).clamp(min=0.0)
                    if not bool((deficit > 0.0).any()):
                        break
                    g_f = (dx * z_f + dz * (self.hip_x_offset_m - x_f)) / dist
                    g_r = (-dx * z_r + dz * (x_r + self.hip_x_offset_m)) / dist
                    norm2 = (g_f.square() + g_r.square()).clamp(min=1e-4)
                    step_scale = (deficit / norm2).clamp(max=0.6)
                    dq_f = (step_scale * g_f).clamp(-0.35, 0.35) / self.thigh_calf_scale_rad
                    dq_r = (step_scale * g_r).clamp(-0.35, 0.35) / self.thigh_calf_scale_rad
                    filtered[:, th_f] = (filtered[:, th_f] + dq_f).clamp(
                        -self.leg_action_bound, self.leg_action_bound
                    )
                    filtered[:, th_r] = (filtered[:, th_r] + dq_r).clamp(
                        -self.leg_action_bound, self.leg_action_bound
                    )
        if has_calf_min or has_calf_max:
            for idx in (2, 6, 10, 14):
                if has_calf_min:
                    filtered[:, idx] = filtered[:, idx].clamp_min(self.calf_action_min)
                if has_calf_max:
                    filtered[:, idx] = filtered[:, idx].clamp_max(self.calf_action_max)
        return filtered

    @torch.jit.export
    def apply_hill_hold(self, frames: Tensor, act: Tensor) -> Tensor:
        """Apply pure-scalar wheel encoder PI hill-hold at zero twist command on slopes."""
        if not self.enable_hill_hold or act.shape[0] != 1:
            return act
        c = frames[0, -1]
        vx_c = float(c[0].item())
        vy_c = float(c[1].item())
        wz_c = float(c[2].item())
        zero_cmd = abs(vx_c) < 0.05 and abs(vy_c) < 0.05 and abs(wz_c) < 0.05
        if zero_cmd:
            self.hold_idle.fill_(float(self.hold_idle[0].item()) + 1.0)
        else:
            self.hold_idle.zero_()
        dq_w = torch.stack((c[28], c[32], c[36], c[40])) * 20.0
        if float(dq_w.abs().mean().item()) < 2.5:
            self.hold_cnt.fill_(float(self.hold_cnt[0].item()) + 1.0)
        else:
            self.hold_cnt.zero_()
        slope_est = abs(float(c[6].item()))
        if (
            zero_cmd
            and slope_est > 0.12
            and float(self.hold_idle[0].item()) >= 10.0
            and (bool(self.hold_on) or float(self.hold_cnt[0].item()) >= 10.0)
        ):
            self.hold_on.fill_(True)
            drift = (self.hold_drift + dq_w * 0.02).clamp(-0.5, 0.5)
            integ = (self.hold_integ + drift * 0.02).clamp(-0.5, 0.5)
            self.hold_drift.copy_(drift.detach())
            self.hold_integ.copy_(integ.detach())
            a_w = (-3.0 * drift - 0.3 * integ).clamp(-4.0, 4.0)
            hw = min(1.0, float(self.hold_w[0].item()) + 0.1)
            self.hold_w.fill_(hw)
            out = act.clone()
            out[0, 3] = (1.0 - hw) * out[0, 3] + hw * a_w[0]
            out[0, 7] = (1.0 - hw) * out[0, 7] + hw * a_w[1]
            out[0, 11] = (1.0 - hw) * out[0, 11] + hw * a_w[2]
            out[0, 15] = (1.0 - hw) * out[0, 15] + hw * a_w[3]
            return out
        self.hold_on.fill_(False)
        self.hold_w.zero_()
        self.hold_drift.zero_()
        self.hold_integ.zero_()
        return act
