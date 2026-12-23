"""The exported policy: evaluator input history -> S2 -> S3 limiter -> actor -> 16 actions."""

import math

import torch
from torch import Tensor, nn

from deep.s1.frame_layout import FRAME_SIZE
from deep.s3.limiter.belief_layout import LimiterBeliefView
from deep.s3.limiter.contract import S3_OUTPUT_SIZE

# Organisers' deploy.yaml history layouts (their evaluator, read-only reference).
TERM_MAJOR_LAYOUT = "term_major_oldest_first"
STEP_MAJOR_LAYOUT = "step_major_newest_first"
# Widths of the 60-d frame's terms: command, body rate, gravity, joint pos, joint vel,
# last action, pose command (deep.s1.frame_layout.FRAME_SLICES order).
FRAME_TERM_WIDTHS = (3, 3, 3, 16, 16, 16, 3)


def history_frames(
    observation: Tensor, history_ticks: int, is_term_major: bool, term_widths: list[int]
) -> Tensor:
    """Return float32 (batch, history_ticks, 60) frames, oldest first.

    ``observation`` is float32 (batch, history_ticks * 60) as the evaluator
    passes it: step-major newest first, or term-major oldest first (each
    term's ticks oldest to newest, terms in frame order); ``term_widths``
    are the frame's term widths (``FRAME_TERM_WIDTHS``, summing to 60).
    """
    batch_size = observation.shape[0]
    if not is_term_major:
        return observation.reshape(batch_size, history_ticks, -1).flip(1)
    blocks = []
    start = 0
    for width in term_widths:
        stop = start + width * history_ticks
        blocks.append(observation[:, start:stop].reshape(batch_size, history_ticks, width))
        start = stop
    return torch.cat(blocks, dim=2)


class PipelinePolicy(nn.Module):
    """S2 + S3 + actor behind the evaluator's ``policy(obs)`` call (batch 1, stateful).

    State (S2 memory, limiter governor) lives in the parts' buffers. The
    limiter reads the S2 belief vector through ``LimiterBeliefView`` built
    from the S2 network's ``spike_values`` buffer.
    ``reset()`` clears it; with ``is_reset_on_backfilled_history`` the policy
    also resets when a new frame fills every history slot, which is how
    the evaluator primes the history after its own reset; with
    ``is_reset_on_first_call`` (D109 Q31) the first call after loading resets
    too (``has_run`` is saved False with the file).
    """

    has_run: Tensor
    previous_frame: Tensor

    def __init__(  # noqa: PLR0913
        self,
        parts: tuple[nn.Module, nn.Module, nn.Module],
        history_ticks: int,
        history_layout: str,
        *,
        is_reset_on_backfilled_history: bool,
        is_reset_on_first_call: bool = False,
        actor_observation_clip: float | None = None,
        is_s3_off: bool = False,
    ) -> None:
        super().__init__()
        if sum(FRAME_TERM_WIDTHS) != FRAME_SIZE:
            raise ValueError("frame term widths must cover the 60-d frame")
        if history_layout not in (TERM_MAJOR_LAYOUT, STEP_MAJOR_LAYOUT):
            raise ValueError(f"unknown history layout {history_layout!r}")
        if is_reset_on_backfilled_history and history_ticks < 2:
            raise ValueError("backfill detection needs at least 2 history ticks")
        self.s2_network, self.limiter, self.actor = parts
        spike_values = getattr(self.s2_network, "spike_values", None)
        if not isinstance(spike_values, Tensor):
            raise ValueError("the S2 network needs a spike_values buffer (two-part head values)")
        self.belief_view = LimiterBeliefView(spike_values)
        self.history_ticks = history_ticks
        self.is_term_major = history_layout == TERM_MAJOR_LAYOUT
        self.is_reset_on_backfilled_history = is_reset_on_backfilled_history
        self.is_reset_on_first_call = is_reset_on_first_call
        self.register_buffer("has_run", torch.zeros((), dtype=torch.bool))
        self.register_buffer("previous_frame", spike_values.new_zeros((1, FRAME_SIZE)))
        self.term_widths = list(FRAME_TERM_WIDTHS)
        if actor_observation_clip is not None and actor_observation_clip <= 0.0:
            raise ValueError("actor_observation_clip must be positive")
        # S3 removal arm: must match training (`RobotEnvironmentConfig.is_s3_off`).
        self.is_s3_off: bool = is_s3_off
        self.actor_observation_clip: float = (
            0.0 if actor_observation_clip is None else float(actor_observation_clip)
        )

    @torch.jit.export
    def reset(self) -> None:
        """Clear the S2 and limiter state."""
        self.s2_network.reset()
        self.limiter.reset(None)

    def actor_input(self, frames: Tensor) -> Tensor:
        """Return float32 (batch, ACTOR_INPUT_SIZE): newest frame, S2 belief, S3 vector."""
        belief, ensemble_spread = self.s2_network(frames)
        frame = frames[:, -1]
        contract = self.limiter(frame[:, 0:3], self.belief_view(belief), ensemble_spread, frame)
        if self.is_s3_off:
            contract = torch.zeros_like(contract)
        inputs = torch.cat((frame, belief, contract), dim=1)
        if self.actor_observation_clip > 0.0:
            inputs = inputs.clamp(-self.actor_observation_clip, self.actor_observation_clip)
        return inputs

    def forward(self, observation: Tensor) -> Tensor:
        """Return float32 (batch, 16) actions for float32 (batch, history_ticks * 60) input."""
        frames = history_frames(
            observation, self.history_ticks, self.is_term_major, self.term_widths
        )
        first_call = not bool(self.has_run)
        newest_frame = frames[:, -1]
        # A rolling history with at least two slots still contains the preceding frame.
        is_backfilled = (
            self.is_reset_on_backfilled_history
            and (first_call or not torch.equal(newest_frame, self.previous_frame))
            and bool((frames == frames[:, :1]).all())
        )
        if (self.is_reset_on_first_call and first_call) or is_backfilled:
            self.reset()
        if self.is_reset_on_backfilled_history:
            self.previous_frame.copy_(newest_frame.detach())
        self.has_run.fill_(True)
        return self.actor(self.actor_input(frames))


class S3OffPipelinePolicy(nn.Module):
    """S2 + actor policy without any S3 limiter: 37 zero contract inputs (5 Dec decision)."""

    has_run: Tensor
    previous_frame: Tensor
    yk_psi: Tensor
    yk_psi_i: Tensor
    yk_wz_prev: Tensor
    yk_active_steps: Tensor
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

    def __init__(  # noqa: PLR0913
        self,
        parts: tuple[nn.Module, nn.Module],
        history_ticks: int,
        history_layout: str,
        *,
        is_reset_on_backfilled_history: bool,
        is_reset_on_first_call: bool = False,
        actor_observation_clip: float | None = None,
        enable_yaw_keeper: bool = False,
        yaw_keeper_kp: float = 2.2,
        yaw_keeper_ki: float = 0.85,
        yaw_keeper_kd: float = 0.12,
        yaw_keeper_wmax_roll: float = 0.35,
        yaw_keeper_wmax_gallop: float = 0.50,
        yaw_keeper_slew_per_tick: float = 0.025,
        calf_action_min: float | None = None,
        calf_action_max: float | None = None,
    ) -> None:
        super().__init__()
        if sum(FRAME_TERM_WIDTHS) != FRAME_SIZE:
            raise ValueError("frame term widths must cover the 60-d frame")
        if history_layout not in (TERM_MAJOR_LAYOUT, STEP_MAJOR_LAYOUT):
            raise ValueError(f"unknown history layout {history_layout!r}")
        if is_reset_on_backfilled_history and history_ticks < 2:
            raise ValueError("backfill detection needs at least 2 history ticks")
        if actor_observation_clip is not None and actor_observation_clip <= 0.0:
            raise ValueError("actor_observation_clip must be positive")
        self.s2_network, self.actor = parts
        self.history_ticks = history_ticks
        self.is_term_major = history_layout == TERM_MAJOR_LAYOUT
        self.is_reset_on_backfilled_history = is_reset_on_backfilled_history
        self.is_reset_on_first_call = is_reset_on_first_call
        self.s3_contract_size = S3_OUTPUT_SIZE
        self.term_widths = list(FRAME_TERM_WIDTHS)
        self.actor_observation_clip: float = (
            0.0 if actor_observation_clip is None else float(actor_observation_clip)
        )
        self.enable_yaw_keeper: bool = enable_yaw_keeper
        self.yaw_keeper_kp: float = float(yaw_keeper_kp)
        self.yaw_keeper_ki: float = float(yaw_keeper_ki)
        self.yaw_keeper_kd: float = float(yaw_keeper_kd)
        self.yaw_keeper_wmax_roll: float = float(yaw_keeper_wmax_roll)
        self.yaw_keeper_wmax_gallop: float = float(yaw_keeper_wmax_gallop)
        self.yaw_keeper_slew_per_tick: float = float(yaw_keeper_slew_per_tick)
        self.has_calf_min: bool = calf_action_min is not None
        self.calf_action_min: float = 0.0 if calf_action_min is None else float(calf_action_min)
        self.has_calf_max: bool = calf_action_max is not None
        self.calf_action_max: float = 0.0 if calf_action_max is None else float(calf_action_max)
        reference = next(
            iter((*self.s2_network.buffers(), *self.s2_network.parameters())),
            torch.zeros((), dtype=torch.float32),
        )
        device = reference.device
        self.register_buffer("has_run", torch.zeros((), dtype=torch.bool, device=device))
        self.register_buffer(
            "previous_frame",
            torch.zeros((1, FRAME_SIZE), dtype=torch.float32, device=device),
        )
        self.register_buffer("yk_psi", torch.zeros(1, dtype=torch.float32, device=device))
        self.register_buffer("yk_psi_i", torch.zeros(1, dtype=torch.float32, device=device))
        self.register_buffer("yk_wz_prev", torch.zeros(1, dtype=torch.float32, device=device))
        self.register_buffer("yk_active_steps", torch.zeros(1, dtype=torch.float32, device=device))
        self.register_buffer("yk_still_steps", torch.zeros(1, dtype=torch.float32, device=device))
        self.register_buffer("yk_bias_sum", torch.zeros(3, dtype=torch.float32, device=device))
        self.register_buffer("yk_grav_sum", torch.zeros(3, dtype=torch.float32, device=device))
        self.register_buffer("yk_gyro_bias", torch.zeros(3, dtype=torch.float32, device=device))
        self.register_buffer("yk_r_cal", torch.eye(3, dtype=torch.float32, device=device))
        self.register_buffer("yk_bias_primed", torch.zeros((), dtype=torch.bool, device=device))
        self.register_buffer("yk_tilt_primed", torch.zeros((), dtype=torch.bool, device=device))
        self.register_buffer("hold_idle", torch.zeros(1, dtype=torch.float32, device=device))
        self.register_buffer("hold_cnt", torch.zeros(1, dtype=torch.float32, device=device))
        self.register_buffer("hold_drift", torch.zeros(4, dtype=torch.float32, device=device))
        self.register_buffer("hold_integ", torch.zeros(4, dtype=torch.float32, device=device))
        self.register_buffer("hold_w", torch.zeros(1, dtype=torch.float32, device=device))
        self.register_buffer("hold_on", torch.zeros((), dtype=torch.bool, device=device))

    @torch.jit.export
    def reset(self) -> None:
        """Clear the S2 and optional yaw-keeper state."""
        self.s2_network.reset()
        self.yk_psi.zero_()
        self.yk_psi_i.zero_()
        self.yk_wz_prev.zero_()
        self.yk_active_steps.zero_()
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
        """Estimate static gyro bias and small IMU mounting tilt during initial standstill."""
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
                # Only calibrate genuine mounting tilt (2.9 deg < tilt < 10 deg).
                if 0.05 < tilt < 0.18 and xy > 1e-4:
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

    def _apply_yaw_keeper(self, frames: Tensor) -> Tensor:
        """Apply stillness IMU calibration and slew-limited PID heading-hold steering."""
        calibrated = frames.clone()
        newest = calibrated[0, -1]
        self._prime_imu_calibration(newest)
        if bool(self.yk_bias_primed):
            calibrated[:, :, 3:6] = calibrated[:, :, 3:6] - self.yk_gyro_bias * 0.25
        if bool(self.yk_tilt_primed):
            r_cal_t = self.yk_r_cal.t()
            calibrated[:, :, 3:6] = torch.matmul(calibrated[:, :, 3:6], r_cal_t)
            calibrated[:, :, 6:9] = torch.matmul(calibrated[:, :, 6:9], r_cal_t)

        cal_last = calibrated[0, -1]
        vx_cmd = float(cal_last[0].item())
        vy_cmd = float(cal_last[1].item())
        wz_cmd = float(cal_last[2].item())
        wy_c = float(cal_last[4].item()) * 4.0
        wz_c = float(cal_last[5].item()) * 4.0
        gx_c = float(cal_last[6].item())
        gy_c = float(cal_last[7].item())
        gz_c = float(cal_last[8].item())
        denom = max(0.25, gy_c * gy_c + gz_c * gz_c)
        rate_yaw = -(wy_c * gy_c + wz_c * gz_c) / denom

        quiet = abs(wz_cmd) < 0.08
        moving = abs(vx_cmd) >= 1.8 or abs(vy_cmd) > 0.15
        if quiet and moving:
            if abs(gx_c) > 0.55 or abs(gy_c) > 0.35:
                self.yk_psi.fill_(float(self.yk_psi[0].item()) * 0.85)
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
                lim = (
                    self.yaw_keeper_wmax_roll if abs(vx_cmd) < 4.5 else self.yaw_keeper_wmax_gallop
                )
                wz_target = ramp * max(
                    -lim,
                    min(
                        lim,
                        -(
                            self.yaw_keeper_kp * psi
                            + self.yaw_keeper_ki * psi_i
                            + self.yaw_keeper_kd * rate_yaw
                        ),
                    ),
                )
            wz_prev = float(self.yk_wz_prev[0].item())
            slew = self.yaw_keeper_slew_per_tick
            wz_hold = wz_prev + max(-slew, min(slew, wz_target - wz_prev))
            self.yk_wz_prev.fill_(wz_hold)
            calibrated[:, :, 2] = wz_hold
        else:
            self.yk_psi.zero_()
            self.yk_psi_i.zero_()
            self.yk_wz_prev.zero_()
            self.yk_active_steps.zero_()
        return calibrated

    def actor_input(self, frames: Tensor) -> Tensor:
        """Return float32 (batch, ACTOR_INPUT_SIZE): newest frame, S2 belief, zero S3 vector."""
        belief, _ = self.s2_network(frames)
        frame = frames[:, -1]
        contract = frame.new_zeros((frame.shape[0], self.s3_contract_size))
        inputs = torch.cat((frame, belief, contract), dim=1)
        if self.actor_observation_clip > 0.0:
            inputs = inputs.clamp(-self.actor_observation_clip, self.actor_observation_clip)
        return inputs

    def forward(self, observation: Tensor) -> Tensor:
        """Return float32 (batch, 16) actions for float32 (batch, history_ticks * 60) input."""
        frames = history_frames(
            observation, self.history_ticks, self.is_term_major, self.term_widths
        )
        first_call = not bool(self.has_run)
        newest_frame = frames[:, -1]
        is_backfilled = (
            self.is_reset_on_backfilled_history
            and (first_call or not torch.equal(newest_frame, self.previous_frame))
            and bool((frames == frames[:, :1]).all())
        )
        if (self.is_reset_on_first_call and first_call) or is_backfilled:
            self.reset()
        if self.is_reset_on_backfilled_history:
            self.previous_frame.copy_(newest_frame.detach())
        self.has_run.fill_(True)
        if self.enable_yaw_keeper:
            frames = self._apply_yaw_keeper(frames)
        act = self.actor(self.actor_input(frames))
        if self.has_calf_min or self.has_calf_max:
            act = act.clone()
            for idx in (2, 6, 10, 14):
                if self.has_calf_min:
                    act[:, idx] = act[:, idx].clamp_min(self.calf_action_min)
                if self.has_calf_max:
                    act[:, idx] = act[:, idx].clamp_max(self.calf_action_max)
        if self.enable_yaw_keeper and act.shape[0] == 1:
            act = self._apply_hill_hold(frames, act)
        return act

    def _apply_hill_hold(self, frames: Tensor, act: Tensor) -> Tensor:
        """Apply pure-scalar wheel encoder PI hill-hold at zero twist command on slopes."""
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
