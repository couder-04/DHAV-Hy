"""The S3 limiter: stick + S2 belief + S1 frame -> the contract vector, every tick (D42).

Order inside one tick:

1. widen sigma by the S2 ensemble spread (D49): sigma_eff = sigma + spread, or
   sqrt(sigma^2 + spread^2) with ``b0`` (D109 Q18, law of total variance);
2. update safe mode (D49) and the push hold (A7);
3. caps now from the careful bounds (D38, A2, A3, R-b), then A5 / A6 pass-throughs;
4. target = stick clamped to the declared range only (A8), deadband to 0 (A4),
   then clamped to the caps;
5. risk selection (D34): the largest of ``candidate_count`` scaled targets
   lambda x target, lambda in [0, 1], whose p_fall mean + spread <= eps;
6. A1 governor toward the target, vx rate limited by a_accel / a_brake;
7. p_fall at the governed u, then the contract vector.
"""

from typing import Optional

import torch
from torch import Tensor, nn

from deep.s3.limiter.belief_layout import bern_column, gauss_column
from deep.s3.limiter.caps import WHEEL_NO_LOAD_RAD_S
from deep.s3.limiter.config import LimiterConfig
from deep.s3.limiter.contract import S3_OUTPUT_SIZE
from deep.s3.limiter.envelope import CapEnvelope
from deep.s3.limiter.governor import JerkLimitedGovernor
from deep.s3.limiter.holds import PushHold, StandDeadband
from deep.s3.limiter.placeholders import (
    HeldHorizonCaps,
    ReachableSpeedPassThrough,
    TorqueMarginSpeedPassThrough,
    UnscoredModes,
)
from deep.s3.limiter.safe_mode import SafeMode
from deep.s3.limiter.speed_caps import ReachableSpeedCap, TorqueHeadroomSpeedCap
from deep.s3.limiter.torque_margin import TorqueAvailable
from deep.s3.risk.network import NoRiskHead


class S3Limiter(nn.Module):
    """Run S3 for a fixed batch of environments; state lives in registered buffers.

    ``risk_head`` is a ``RiskEnsemble`` or None; with None the p_fall slots are 0,
    the risk selection keeps the full target, and ``has_risk_head`` is False.
    """

    candidate_scales: Tensor
    governor_accel_max: Tensor
    last_risk_upper: Tensor

    def __init__(
        self, config: LimiterConfig, batch_size: int, risk_head: Optional[nn.Module] = None
    ) -> None:
        super().__init__()
        tick_s = float(config.governor.tick_s)
        self.leg_actuator_law: str = config.leg_actuator_law
        self.wheel_max_speed_rad_s = float(config.wheel_max_speed_rad_s or WHEEL_NO_LOAD_RAD_S)
        risk_budget = float(config.risk_selection.risk_budget_per_s)
        self.has_risk_head = risk_head is not None
        self.risk_head = risk_head if risk_head is not None else NoRiskHead()
        self.risk_budget = risk_budget
        self.use_largest_admissible = config.risk_selection.use_largest_admissible
        self.use_directional_rate_limits = config.governor.use_directional_rate_limits
        self.output_size = S3_OUTPUT_SIZE
        self.register_buffer(
            "candidate_scales", torch.linspace(0.0, 1.0, config.risk_selection.candidate_count)
        )
        self.register_buffer(
            "governor_accel_max", torch.tensor(config.governor.accel_max, dtype=torch.float32)
        )
        self.declared_low = [
            float(config.declared.vx_min_m_s),
            -float(config.declared.vy_max_m_s),
            -float(config.declared.wz_max_rad_s),
        ]
        self.declared_high = [
            float(config.declared.vx_max_m_s),
            float(config.declared.vy_max_m_s),
            float(config.declared.wz_max_rad_s),
        ]
        self.push_column = bern_column("push_recent")
        self.envelope = CapEnvelope(config)
        self.torque_available = TorqueAvailable(config)
        self._init_speed_caps(config)
        self.horizon_caps = HeldHorizonCaps()
        self.mode_scores = UnscoredModes()
        self.stand = StandDeadband(config.stand)
        self.push_hold = PushHold(config.push_hold, batch_size, tick_s)
        self.safe_mode = SafeMode(
            config.safe_mode, batch_size, tick_s=tick_s, risk_budget=risk_budget
        )
        self.governor = JerkLimitedGovernor(config.governor, batch_size)
        self.register_buffer("last_risk_upper", torch.zeros(batch_size))

    def _init_speed_caps(self, config: LimiterConfig) -> None:
        # D109 Q17 A5 / A6 and Q18; without b0 the pass-throughs keep the older limiter.
        b0 = config.b0
        self.use_root_sum_square_spread = b0 is not None and b0.use_root_sum_square_spread
        if b0 is not None and b0.use_reachable_speed_cap:
            self.reachable_speed = ReachableSpeedCap(config.declared.vx_max_m_s)
        else:
            self.reachable_speed = ReachableSpeedPassThrough()
        if b0 is not None and b0.use_torque_speed_cap:
            headroom_k = config.bounds.conformal_k[gauss_column("torque_headroom")]
            self.torque_margin_speed = TorqueHeadroomSpeedCap(
                b0, headroom_k, self.wheel_max_speed_rad_s
            )
        else:
            self.torque_margin_speed = TorqueMarginSpeedPassThrough()

    def _widen_sigma(self, gauss_sigma: Tensor, ensemble_spread: Tensor) -> Tensor:
        if self.use_root_sum_square_spread:
            return torch.sqrt(gauss_sigma.square() + ensemble_spread.square())
        return gauss_sigma + ensemble_spread

    @torch.jit.export
    def reset(self, is_reset: Optional[Tensor] = None) -> None:
        """Restore the initial state for all environments or where ``is_reset`` (batch,) is true."""
        self.governor.reset(is_reset)
        self.push_hold.reset(is_reset)
        self.safe_mode.reset(is_reset)
        if is_reset is None:
            self.last_risk_upper.zero_()
        else:
            self.last_risk_upper.masked_fill_(is_reset, 0.0)

    def _target(self, command: Tensor, caps_now: Tensor) -> tuple[Tensor, Tensor]:
        low = torch.tensor(self.declared_low, dtype=command.dtype, device=command.device)
        high = torch.tensor(self.declared_high, dtype=command.dtype, device=command.device)
        declared = torch.maximum(torch.minimum(command, high), low)
        target, is_standing = self.stand(declared)
        vx = torch.maximum(torch.minimum(target[:, 0], caps_now[:, 0]), caps_now[:, 1])
        vy = torch.maximum(torch.minimum(target[:, 1], caps_now[:, 2]), -caps_now[:, 2])
        wz = torch.maximum(torch.minimum(target[:, 2], caps_now[:, 3]), -caps_now[:, 3])
        return torch.stack((vx, vy, wz), dim=1), is_standing

    def _select_by_risk(self, features: Tensor, target: Tensor) -> Tensor:
        if not self.has_risk_head:
            return target
        batch_size, candidate_count = target.shape[0], self.candidate_scales.shape[0]
        candidates = self.candidate_scales[None, :, None] * target[:, None, :]
        repeated = features[:, None, :].expand(batch_size, candidate_count, features.shape[1])
        mean, spread = self.risk_head(
            repeated.reshape(-1, features.shape[1]), candidates.reshape(-1, 3)
        )
        is_admissible = (mean + spread).reshape(batch_size, candidate_count) <= self.risk_budget
        # Standstill is always the fallback.
        is_admissible = torch.cat(
            (torch.ones_like(is_admissible[:, :1]), is_admissible[:, 1:]), dim=1
        )
        if self.use_largest_admissible:
            # The ensemble mean plus spread need not be monotone.
            indices = torch.arange(candidate_count, device=target.device)
            chosen = (indices * is_admissible).amax(dim=1)
        else:
            prefix = torch.cumprod(is_admissible.to(torch.int64), dim=1)
            chosen = prefix.sum(dim=1) - 1
        return candidates[torch.arange(batch_size, device=target.device), chosen]

    def _accel_limit(self, target: Tensor, caps_now: Tensor) -> Tensor:
        previous_vx = self.governor.command[:, 0]
        is_speeding_up = (target[:, 0] - previous_vx) * torch.sign(previous_vx) > 0
        is_speeding_up = is_speeding_up | (previous_vx == 0)
        vx_physics = torch.where(is_speeding_up, caps_now[:, 5], caps_now[:, 4])
        limit = self.governor_accel_max[None, :].expand(target.shape[0], 3).clone()
        limit[:, 0] = torch.minimum(limit[:, 0], vx_physics)
        return limit

    def _govern(
        self, target: Tensor, caps_now: Tensor, period_s: Optional[Tensor] = None
    ) -> Tensor:
        if not self.use_directional_rate_limits:
            return self.governor(target, self._accel_limit(target, caps_now), period_s=period_s)
        previous_vx = self.governor.command[:, 0]
        is_forward = (previous_vx > 0) | ((previous_vx == 0) & (target[:, 0] >= 0))
        brake, accel = caps_now[:, 4], caps_now[:, 5]
        limit = self.governor_accel_max
        upper_vx = torch.minimum(limit[0], torch.where(is_forward, accel, brake))
        lower_vx = -torch.minimum(limit[0], torch.where(is_forward, brake, accel))
        lateral_limits = limit[None, 1:].expand(target.shape[0], 2)
        upper = torch.cat((upper_vx[:, None], lateral_limits), dim=1)
        lower = torch.cat((lower_vx[:, None], -lateral_limits), dim=1)
        return self.governor(target, upper, lower, period_s)

    @torch.jit.export
    def forward_with_period(
        self,
        command: Tensor,
        belief: tuple[Tensor, Tensor, Tensor],
        ensemble_spread: Tensor,
        frame: Tensor,
        period_s: Tensor,
    ) -> Tensor:
        """Apply the contract using float (batch,) periods in seconds."""
        return self.forward(command, belief, ensemble_spread, frame, period_s)

    def forward(
        self,
        command: Tensor,
        belief: tuple[Tensor, Tensor, Tensor],
        ensemble_spread: Tensor,
        frame: Tensor,
        period_s: Optional[Tensor] = None,
    ) -> Tensor:
        """Return the S3 contract vector, float tensor (batch, 37).

        Parameters
        ----------
        command : (batch, 3) stick c (m/s, m/s, rad/s), frame columns 0-2.
        belief : (gauss_mean, gauss_sigma, bern_probability) in physical units,
            shapes (batch, GAUSS_HEAD_COUNT) x2 and (batch, BERN_HEAD_COUNT).
        ensemble_spread : (batch, GAUSS_HEAD_COUNT) S2 ensemble spread (zeros for one member).
        frame : (batch, 60) S1 frame.
        """
        gauss_mean, gauss_sigma, bern_probability = belief
        sigma = self._widen_sigma(gauss_sigma, ensemble_spread)
        is_safe = self.safe_mode(ensemble_spread, self.last_risk_upper, period_s)
        is_push_hold = self.push_hold(bern_probability[:, self.push_column], period_s)
        caps_now = self.envelope(
            (gauss_mean, sigma), frame, self.governor.command, (is_safe, is_push_hold)
        )
        vx_max = self.torque_margin_speed(
            self.reachable_speed(caps_now[:, 0]), gauss_mean, sigma, frame
        )
        caps_now = torch.cat((vx_max[:, None], caps_now[:, 1:]), dim=1)
        features = torch.cat((gauss_mean, sigma, bern_probability), dim=1)
        target, is_standing = self._target(command, caps_now)
        target = self._select_by_risk(features, target)
        governed = self._govern(target, caps_now, period_s)
        p_fall, p_fall_spread = self.risk_head(features, governed)
        self.last_risk_upper.copy_(p_fall + p_fall_spread)
        caps_half_s, caps_one_s = self.horizon_caps(caps_now[:, :6])
        flags = torch.stack((is_standing, is_push_hold), dim=1).to(command.dtype)
        output = torch.cat(
            (
                governed,
                caps_now,
                self.torque_available(gauss_mean, sigma, frame),
                caps_half_s,
                caps_one_s,
                torch.stack((p_fall, p_fall_spread), dim=1),
                command - governed,
                flags,
                self.mode_scores(command),
                is_safe.to(command.dtype)[:, None],
            ),
            dim=1,
        )
        assert output.shape[1] == self.output_size
        return output
