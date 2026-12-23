#!/usr/bin/env python3
"""Fastpath-native, flat TorchScript runtime for unified multi-gait deployment.

Components (all TorchScript-scriptable, single-thread CPU friendly, zero RL std tensors):
  - SharedEstimatorFast : 25-frame ring + 3-EMA + scalar standstill gyro/tilt calibration,
                          runs ONCE per step -> 46-d context [mu(15), sigma(11), z(16), cal(4)].
  - FiLMExpertFast      : direct F.linear / F.elu FiLM-conditioned 3-hidden-layer MLP
                          supporting arbitrary (h0, h1, h2) without MirrorAvg duplication.
  - ResidualSprintFast  : frozen base sprint net + bounded residual MLP over (obs, ctx, a_base)
                          clamped to +-delta_max.
  - GaitSwitcherFast    : pure scalar-float state machine implementing (a) Manual Base Switcher
                          and (b) optional Bounded Residual RL Switcher (64->32->3 over 36-d summary)
                          with unbreakable safety masks, slew-limited cross-fade, and lazy >0.02 execution.
  - UnifiedFastPolicy   : top-level (1, 360) -> (1, 16) module with auto-reset when last_action == 0.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

HIST_LEN: int = 25
PROPRIO_DIM: int = 54
EMA_TAUS_S: tuple[float, float, float] = (0.5, 2.0, 8.0)
POLICY_DT: float = 0.02
EMA_ALPHAS: tuple[float, float, float] = tuple(1.0 - math.exp(-POLICY_DT / tau) for tau in EMA_TAUS_S)
EMA_DIM: int = len(EMA_TAUS_S) * PROPRIO_DIM  # 162

TARGET_DIM: int = 15
N_CONT: int = 11
LATENT_DIM: int = 16
CAL_DIM: int = 4
CTX_DIM: int = TARGET_DIM + N_CONT + LATENT_DIM + CAL_DIM  # 46
SWITCHER_IN_DIM: int = TARGET_DIM + LATENT_DIM + 3 + 2  # 36: mu(15) + z(16) + cmd(3) + w[1:3](2)

LOG_UNC_MIN: float = -3.0
LOG_UNC_MAX: float = 1.5

GAIT_GENERAL: int = 0
GAIT_STAIRS: int = 1
GAIT_SPRINT: int = 2

DEFAULT_Q_16: tuple[float, ...] = (
    0.0,
    0.65,
    -1.44,
    0.0,
    0.0,
    0.65,
    -1.44,
    0.0,
    0.0,
    0.87,
    -1.37528,
    0.0,
    0.0,
    0.87,
    -1.37528,
    0.0,
)
HIP_XYZ: tuple[tuple[float, float, float], ...] = (
    (0.2235, 0.0535, 0.0),
    (0.2235, -0.0535, 0.0),
    (-0.2235, 0.0535, 0.0),
    (-0.2235, -0.0535, 0.0),
)
SIDE_SIGN: tuple[float, float, float, float] = (1.0, -1.0, 1.0, -1.0)


class SharedEstimatorFast(nn.Module):
    """Shared multi-scale proprioceptive estimator running ONCE per policy step.

    Scalar-float standstill calibration state (S, len 15):
      0     : primed (0/1)
      1     : still_steps
      2..4  : bias_sum (gyro x, y, z)
      5..7  : gyro_bias (x, y, z)
      8     : bias_primed (0/1)
      9     : psi_hold
      10..12: grav_sum (x, y, z)
      13..14: tilt_bias (roll_rad, pitch_rad)
    """

    def __init__(
        self,
        hist_len: int = HIST_LEN,
        hidden_ch: int = 48,
        latent_dim: int = LATENT_DIM,
        dt: float = POLICY_DT,
    ) -> None:
        super().__init__()
        self.hist_len = int(hist_len)
        self.proprio_dim = int(PROPRIO_DIM)
        self.feat_dim = int(PROPRIO_DIM + 16)
        self.hidden_ch = int(hidden_ch)
        self.ema_dim = int(EMA_DIM)
        self.latent_dim = int(latent_dim)
        self.cal_dim = int(CAL_DIM)
        self.dt = float(dt)
        self.log_unc_min = float(LOG_UNC_MIN)
        self.log_unc_max = float(LOG_UNC_MAX)

        self.register_buffer("q0", torch.tensor(DEFAULT_Q_16, dtype=torch.float32))
        self.register_buffer("hip", torch.tensor(HIP_XYZ, dtype=torch.float32))
        self.register_buffer("side", torch.tensor(SIDE_SIGN, dtype=torch.float32))
        alphas = torch.tensor(EMA_ALPHAS, dtype=torch.float32).view(1, 3, 1)
        self.register_buffer("alphas", alphas)
        self.register_buffer("one_minus_alphas", 1.0 - alphas)

        # Fast TCN stream (54 proprio + 4 rim speeds + 12 FK wheel xyz = 70)
        in_ch = PROPRIO_DIM + 16
        self.conv1 = nn.Conv1d(in_ch, hidden_ch, kernel_size=3, padding=1, dilation=1)
        self.conv2 = nn.Conv1d(hidden_ch, hidden_ch, kernel_size=3, padding=2, dilation=2)
        self.conv3 = nn.Conv1d(hidden_ch, hidden_ch, kernel_size=3, padding=4, dilation=4)
        self.fc_fast = nn.Linear(hidden_ch * 2, 48)

        # Slow 3-EMA stream
        self.slow_fc1 = nn.Linear(EMA_DIM, 48)
        self.slow_fc2 = nn.Linear(48, 32)

        # Joint trunk & heads (head_log_unc maps cleanly from head_log_std without "std" in param names)
        self.trunk = nn.Linear(48 + 32, 64)
        self.head_mu = nn.Linear(64, TARGET_DIM)
        self.head_log_unc = nn.Linear(64, N_CONT)
        self.head_latent = nn.Linear(64, latent_dim)

        # Runtime state buffers (pre-featurized (1, 70, 25) ring avoids 25-frame FK per step)
        self.register_buffer("ring_feat", torch.zeros(1, self.feat_dim, self.hist_len))
        self.register_buffer("ema", torch.zeros(1, 3, PROPRIO_DIM))
        self.register_buffer("S", torch.zeros(15))
        self.register_buffer("last_mu", torch.zeros(TARGET_DIM))
        self.register_buffer("last_sigma", torch.ones(N_CONT))
        self.register_buffer("last_ctx", torch.zeros(CTX_DIM))

    def load_estimator_state_dict(self, state_dict: Dict[str, torch.Tensor], strict: bool = True) -> None:
        """Load weights from a MultiScaleEstimator state_dict (remapping head_log_std -> head_log_unc)."""
        mapped: Dict[str, torch.Tensor] = {}
        for k, v in state_dict.items():
            nk = k.replace("head_log_std.", "head_log_unc.")
            mapped[nk] = v
        own = self.state_dict()
        for k in ("alphas", "one_minus_alphas", "ring_feat", "ema", "S", "last_mu", "last_sigma", "last_ctx"):
            if k not in mapped and k in own:
                mapped[k] = own[k]
        self.load_state_dict(mapped, strict=strict)

    @torch.jit.export
    def reset(self) -> None:
        self.ring_feat.zero_()
        self.ema.zero_()
        self.S.zero_()
        self.last_mu.zero_()
        self.last_sigma.fill_(1.0)
        self.last_ctx.zero_()

    @torch.jit.export
    def get_estimate(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.last_mu.clone(), self.last_sigma.clone()

    def _add_physics_features(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q_rel = x[:, :, 6:22]
        dq_scaled = x[:, :, 22:38]
        v_rim = dq_scaled[:, :, 3::4] * 1.72
        q = (q_rel + self.q0.view(1, 1, 16)).reshape(B, T, 4, 4)
        ch = torch.cos(q[..., 0])
        sh = torch.sin(q[..., 0])
        a1 = q[..., 1]
        a2 = q[..., 1] + q[..., 2]
        yl = self.side.view(1, 1, 4) * (0.0982 + 0.046)
        xl = -0.25 * torch.sin(a1) - 0.2209 * torch.sin(a2)
        zl = -0.25 * torch.cos(a1) - 0.2209 * torch.cos(a2)
        px = self.hip[:, 0].view(1, 1, 4) + xl
        py = self.hip[:, 1].view(1, 1, 4) + ch * yl - sh * zl
        pz = self.hip[:, 2].view(1, 1, 4) + sh * yl + ch * zl
        fk = torch.stack((px, py, pz), dim=-1).reshape(B, T, 12)
        return torch.cat((x, v_rim, fk), dim=-1)

    def _encode_feat(
        self, feat_b70t: torch.Tensor, ema_162: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b1 = self.conv1.bias
        h = F.conv1d(feat_b70t, self.conv1.weight, None, 1, 1, 1, 1)
        if b1 is not None:
            h = h + b1.view(1, self.hidden_ch, 1)
        h = F.elu(h, 1.0, False)

        b2 = self.conv2.bias
        h2 = F.conv1d(h, self.conv2.weight, None, 1, 2, 2, 1)
        if b2 is not None:
            h2 = h2 + b2.view(1, self.hidden_ch, 1)
        h = F.elu(h2, 1.0, False) + h

        b3 = self.conv3.bias
        h3 = F.conv1d(h, self.conv3.weight, None, 1, 4, 4, 1)
        if b3 is not None:
            h3 = h3 + b3.view(1, self.hidden_ch, 1)
        h = F.elu(h3, 1.0, False) + h

        pooled = torch.cat((h[:, :, -1], h.mean(dim=-1)), dim=-1)
        f_fast = F.elu(self.fc_fast(pooled), 1.0, False)

        f_slow = F.elu(self.slow_fc2(F.elu(self.slow_fc1(ema_162), 1.0, False)), 1.0, False)
        tr = F.elu(self.trunk(torch.cat((f_fast, f_slow), dim=-1)), 1.0, False)

        mu_raw = self.head_mu(tr)
        log_unc = torch.clamp(self.head_log_unc(tr), self.log_unc_min, self.log_unc_max)
        z = F.normalize(self.head_latent(tr), dim=-1)
        return mu_raw, log_unc, z

    def _encode(
        self, hist_bt54: torch.Tensor, ema_162: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self._add_physics_features(hist_bt54).transpose(1, 2)
        return self._encode_feat(feat, ema_162)

    def step_scalars(self, obs2: torch.Tensor, xs: List[float]) -> torch.Tensor:
        """Update estimator ring/EMAs/calibration ONCE and return 46-d ctx (1, 46)."""
        flat = obs2.reshape(-1)
        frame = torch.cat((flat[33:36], flat[51:54], flat[134:150], flat[230:246], flat[326:342]), dim=0)
        feat1 = self._add_physics_features(frame.view(1, 1, self.proprio_dim)).transpose(1, 2)

        S: List[float] = self.S.tolist()
        if S[0] < 0.5:
            self.ring_feat.copy_(feat1.expand(1, self.feat_dim, self.hist_len))
            self.ema.copy_(frame.view(1, 1, self.proprio_dim).expand(1, 3, self.proprio_dim))
            S[0] = 1.0
        else:
            self.ring_feat.copy_(torch.cat((self.ring_feat[:, :, 1:], feat1), dim=2))
            self.ema.mul_(self.one_minus_alphas).add_(frame.view(1, 1, self.proprio_dim) * self.alphas)

        # Scalar standstill gyro + tilt calibration matching estimator.py contract
        c0 = xs[15]
        c1 = xs[16]
        c2 = xs[17]
        gx_w = xs[33] / 0.25
        gy_w = xs[34] / 0.25
        gz_w = xs[35] / 0.25
        g0 = xs[51]
        g1 = xs[52]
        g2 = xs[53]

        dq_leg_sum = 0.0
        for i in range(4):
            base_idx = 230 + 4 * i
            dq_leg_sum = dq_leg_sum + abs(xs[base_idx]) + abs(xs[base_idx + 1]) + abs(xs[base_idx + 2])
        dq_leg_mean = (dq_leg_sum / 0.05) / 12.0

        cmd_abs_max = max(abs(c0), max(abs(c1), abs(c2)))
        gyro_abs_max = max(abs(gx_w), max(abs(gy_w), abs(gz_w)))
        still = (cmd_abs_max < 0.02) and (dq_leg_mean < 0.35) and (gyro_abs_max < 0.30)

        if still:
            S[1] = S[1] + 1.0
            n_now = S[1]
            if 10.0 < n_now <= 60.0:
                S[2] = S[2] + gx_w
                S[3] = S[3] + gy_w
                S[4] = S[4] + gz_w
                S[10] = S[10] + g0
                S[11] = S[11] + g1
                S[12] = S[12] + g2
            if n_now >= 60.0:
                if S[8] < 0.5:
                    S[5] = S[2] / 50.0
                    S[6] = S[3] / 50.0
                    S[7] = S[4] / 50.0
                    S[8] = 1.0
                    # Standstill tilt calibration (stored in S[13:15])
                    gm0 = S[10] / 50.0
                    gm1 = S[11] / 50.0
                    gm2 = S[12] / 50.0
                    gn = math.sqrt(gm0 * gm0 + gm1 * gm1 + gm2 * gm2)
                    if gn > 1e-6:
                        ug0 = gm0 / gn
                        ug1 = gm1 / gn
                        ug2 = gm2 / gn
                        gxy = math.sqrt(ug0 * ug0 + ug1 * ug1)
                        if gxy < 0.08:
                            S[13] = max(-0.15, min(0.15, math.atan2(ug1, math.sqrt(ug0 * ug0 + ug2 * ug2))))
                            S[14] = max(-0.15, min(0.15, math.atan2(-ug0, -ug2)))
                else:
                    S[5] = 0.98 * S[5] + 0.02 * gx_w
                    S[6] = 0.98 * S[6] + 0.02 * gy_w
                    S[7] = 0.98 * S[7] + 0.02 * gz_w
        else:
            S[1] = 0.0
            S[2] = 0.0
            S[3] = 0.0
            S[4] = 0.0
            S[10] = 0.0
            S[11] = 0.0
            S[12] = 0.0

        bias_ok = S[8] > 0.5
        w_cal_y = (gy_w - S[6]) if bias_ok else gy_w
        w_cal_z = (gz_w - S[7]) if bias_ok else gz_w

        moving_straight = (abs(c2) < 0.02) and ((abs(c0) > 0.30) or (abs(c1) > 0.15))
        if moving_straight:
            denom = max(0.25, g1 * g1 + g2 * g2)
            yaw_rate = -(w_cal_y * g1 + w_cal_z * g2) / denom
            lk = 1.0 if bias_ok else 0.99
            S[9] = max(-1.5, min(1.5, S[9] * lk + yaw_rate * self.dt))
        else:
            S[9] = 0.0

        self.S.copy_(torch.tensor(S, dtype=torch.float32, device=obs2.device))

        cal_valid = 1.0 if bias_ok else 0.0
        gbz_norm = (S[7] / 0.05) if bias_ok else 0.0
        cal_ctx = torch.tensor(
            [[cal_valid, gbz_norm, S[9], w_cal_z / 4.0]],
            dtype=obs2.dtype,
            device=obs2.device,
        )

        mu_raw, log_unc, z_lat = self._encode_feat(self.ring_feat, self.ema.reshape(1, self.ema_dim))
        mu = torch.cat((mu_raw[:, 0:3], torch.sigmoid(mu_raw[:, 3:7]), mu_raw[:, 7:15]), dim=-1)
        sigma = torch.exp(torch.clamp(log_unc, self.log_unc_min, self.log_unc_max))
        self.last_mu.copy_(mu[0])
        self.last_sigma.copy_(sigma[0])
        ctx = torch.cat((mu, sigma, z_lat, cal_ctx), dim=-1)
        self.last_ctx.copy_(ctx[0])
        return ctx

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        obs2 = obs.reshape(1, 360)
        xs: List[float] = obs2.reshape(-1).tolist()
        return self.step_scalars(obs2, xs)


class FiLMExpertFast(nn.Module):
    """Direct F.linear / F.elu FiLM-conditioned 3-hidden-layer MLP (no MirrorAvg duplication)."""

    def __init__(
        self,
        hidden_dims: Sequence[int] = (256, 256, 128),
        obs_dim: int = 360,
        ctx_dim: int = CTX_DIM,
        out_dim: int = 16,
        init_film_zero: bool = True,
    ) -> None:
        super().__init__()
        if len(hidden_dims) != 3:
            raise ValueError(f"FiLMExpertFast requires 3 hidden dims, got {hidden_dims}")
        h0, h1, h2 = int(hidden_dims[0]), int(hidden_dims[1]), int(hidden_dims[2])
        self.hidden_dims = (h0, h1, h2)
        self.obs_dim = int(obs_dim)
        self.ctx_dim = int(ctx_dim)
        self.out_dim = int(out_dim)

        self.W0 = nn.Parameter(torch.empty(h0, self.obs_dim))
        self.b0 = nn.Parameter(torch.zeros(h0))
        self.W1 = nn.Parameter(torch.empty(h1, h0))
        self.b1 = nn.Parameter(torch.zeros(h1))
        self.W2 = nn.Parameter(torch.empty(h2, h1))
        self.b2 = nn.Parameter(torch.zeros(h2))
        self.W3 = nn.Parameter(torch.empty(self.out_dim, h2))
        self.b3 = nn.Parameter(torch.zeros(self.out_dim))

        self.F1_W = nn.Parameter(torch.zeros(2 * h0, self.ctx_dim))
        self.F1_b = nn.Parameter(torch.zeros(2 * h0))
        self.F2_W = nn.Parameter(torch.zeros(2 * h1, self.ctx_dim))
        self.F2_b = nn.Parameter(torch.zeros(2 * h1))

        for w in (self.W0, self.W1, self.W2, self.W3):
            nn.init.orthogonal_(w, gain=1.0)
        if not init_film_zero:
            nn.init.normal_(self.F1_W, std=0.02)
            nn.init.normal_(self.F2_W, std=0.02)

    @torch.jit.export
    def reset(self) -> None:
        pass

    def forward(self, obs: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        h = F.elu(F.linear(obs, self.W0, self.b0), 1.0, False)
        g1, b1 = F.linear(ctx, self.F1_W, self.F1_b).chunk(2, dim=-1)
        h = h * (1.0 + g1) + b1
        h = F.elu(F.linear(h, self.W1, self.b1), 1.0, False)
        g2, b2 = F.linear(ctx, self.F2_W, self.F2_b).chunk(2, dim=-1)
        h = h * (1.0 + g2) + b2
        h = F.elu(F.linear(h, self.W2, self.b2), 1.0, False)
        return F.linear(h, self.W3, self.b3)


class BaseObsOnlyAdapter(nn.Module):
    """Wraps a 1-arg obs->act frozen base net to match the (obs, ctx)->act expert interface."""

    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.net = net

    @torch.jit.export
    def reset(self) -> None:
        if hasattr(self.net, "reset"):
            self.net.reset()

    def forward(self, obs: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class StairsObsCmdAdapter(nn.Module):
    """Wraps a 2-arg (obs, cmd)->act stair net to match the (obs, ctx)->act expert interface."""

    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.net = net

    @torch.jit.export
    def reset(self) -> None:
        if hasattr(self.net, "reset"):
            self.net.reset()

    def forward(self, obs: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        obs2 = obs.reshape(1, 360)
        cmd = obs2[:, 15:18]
        return self.net(obs2, cmd)


class ZeroExpertFast(nn.Module):
    """Disabled zero-parameter expert stub for single-gait Gate 1 exports."""

    @torch.jit.export
    def reset(self) -> None:
        pass

    def forward(self, obs: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        obs2 = obs.reshape(-1, 360)
        return torch.zeros((obs2.shape[0], 16), dtype=obs.dtype, device=obs.device)


class ResidualSprintFast(nn.Module):
    """Frozen base sprint net + lightweight bounded residual MLP taking (obs, ctx, a_base)."""

    def __init__(
        self,
        base_net: nn.Module,
        obs_dim: int = 360,
        ctx_dim: int = CTX_DIM,
        act_dim: int = 16,
        res_hidden: Sequence[int] = (128, 64),
        delta_max: float = 0.5,
        freeze_base: bool = True,
        init_res_zero: bool = True,
    ) -> None:
        super().__init__()
        if len(res_hidden) != 2:
            raise ValueError(f"ResidualSprintFast requires 2 residual hidden dims, got {res_hidden}")
        self.base_net = base_net
        self.obs_dim = int(obs_dim)
        self.ctx_dim = int(ctx_dim)
        self.act_dim = int(act_dim)
        self.delta_max = float(delta_max)

        if freeze_base:
            for p in self.base_net.parameters():
                p.requires_grad_(False)

        in_dim = self.obs_dim + self.ctx_dim + self.act_dim
        r0, r1 = int(res_hidden[0]), int(res_hidden[1])
        self.res_W0 = nn.Parameter(torch.empty(r0, in_dim))
        self.res_b0 = nn.Parameter(torch.zeros(r0))
        self.res_W1 = nn.Parameter(torch.empty(r1, r0))
        self.res_b1 = nn.Parameter(torch.zeros(r1))
        self.res_W2 = nn.Parameter(torch.empty(self.act_dim, r1))
        self.res_b2 = nn.Parameter(torch.zeros(self.act_dim))

        nn.init.orthogonal_(self.res_W0, gain=1.0)
        nn.init.orthogonal_(self.res_W1, gain=1.0)
        if init_res_zero:
            nn.init.zeros_(self.res_W2)
        else:
            nn.init.orthogonal_(self.res_W2, gain=0.05)

    @torch.jit.export
    def reset(self) -> None:
        self.base_net.reset()

    def forward(self, obs: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        a_base = self.base_net(obs, ctx)
        inp = torch.cat((obs, ctx, a_base), dim=-1)
        h = F.elu(F.linear(inp, self.res_W0, self.res_b0), 1.0, False)
        h = F.elu(F.linear(h, self.res_W1, self.res_b1), 1.0, False)
        delta = torch.clamp(F.linear(h, self.res_W2, self.res_b2), -self.delta_max, self.delta_max)
        return a_base + delta


class GaitSwitcherFast(nn.Module):
    """3-gait switcher (0=General, 1=Stairs, 2=Sprint) with pure scalar-float state.

    Implements:
      (a) Manual Base Switcher:
          - General -> Sprint strictly gated on (v_est >= 6.5 and cmd_vx >= 7.5) + smooth + not braking
          - Sprint -> General immediate downshift on rough, brake, or v_est < 5.8
          - Stairs strictly requires |v_est| < 2.2 (with pitch/blocked entry and flat exit)
      (b) Optional Bounded Residual RL Switcher (64->32->3 MLP over 36-d summary):
          - Hard safety shield: RL can NEVER engage Sprint when v_est < 6.0 (or rough/brake)
            and can NEVER engage Stairs when |v_est| > 2.5
      (c) Slew-limited smooth cross-fade + lazy execution threshold (w_k > 0.02).

    Scalar state buffer S (len 12):
      0: primed, 1..3: w[0..2], 4: gy_ema, 5: r_ema,
      6: sprint_up_cnt, 7: stair_pitch_cnt, 8: stair_flat_cnt,
      9: cur_gait (0/1/2), 10: stair_blocked_cnt, 11: step_cnt
    """

    def __init__(
        self,
        use_rl_switcher: bool = False,
        # Manual Sprint thresholds
        v_sprint_enter: float = 6.5,
        cmd_sprint_enter: float = 7.5,
        v_sprint_exit: float = 5.8,
        n_up_sprint: float = 1.0,
        brake_cmd_thr: float = 6.0,
        brake_dv_thr: float = 2.0,
        # Manual Stairs thresholds
        v_stairs_max: float = 2.2,
        cmd_stairs_max: float = 3.0,
        stair_pitch_trig: float = 0.15,
        stair_pitch_n: float = 3.0,
        stair_blocked_n: float = 15.0,
        stair_flat_n: float = 50.0,
        # Roughness detector thresholds
        alpha_gy: float = 0.04,
        alpha_r: float = 0.15,
        gy_n: float = 0.08,
        wx_n: float = 0.90,
        r_on: float = 1.0,
        r_emerg: float = 1.8,
        # RL safety shield thresholds
        rl_sprint_v_min: float = 6.0,
        rl_stairs_v_max: float = 2.5,
        rl_logit_bound: float = 3.0,
        prior_gain: float = 2.5,
        beta: float = 2.0,
        init_rl_zero: bool = True,
        # Cross-fade & lazy execution
        slew_up: float = 0.10,
        slew_dn: float = 0.20,
        w_eps: float = 0.02,
    ) -> None:
        super().__init__()
        self.use_rl_switcher = bool(use_rl_switcher)
        self.v_sprint_enter = float(v_sprint_enter)
        self.cmd_sprint_enter = float(cmd_sprint_enter)
        self.v_sprint_exit = float(v_sprint_exit)
        self.n_up_sprint = float(n_up_sprint)
        self.brake_cmd_thr = float(brake_cmd_thr)
        self.brake_dv_thr = float(brake_dv_thr)

        self.v_stairs_max = float(v_stairs_max)
        self.cmd_stairs_max = float(cmd_stairs_max)
        self.stair_pitch_trig = float(stair_pitch_trig)
        self.stair_pitch_n = float(stair_pitch_n)
        self.stair_blocked_n = float(stair_blocked_n)
        self.stair_flat_n = float(stair_flat_n)

        self.alpha_gy = float(alpha_gy)
        self.alpha_r = float(alpha_r)
        self.gy_n = float(gy_n)
        self.wx_n = float(wx_n)
        self.r_on = float(r_on)
        self.r_emerg = float(r_emerg)

        self.rl_sprint_v_min = float(rl_sprint_v_min)
        self.rl_stairs_v_max = float(rl_stairs_v_max)
        self.rl_logit_bound = float(rl_logit_bound)
        self.prior_gain = float(prior_gain)
        self.beta = float(beta)

        self.slew_up = float(slew_up)
        self.slew_dn = float(slew_dn)
        self.w_eps = float(w_eps)

        # Compact 36-d -> 64 -> 32 -> 3 RL switcher MLP
        self.rl_W0 = nn.Parameter(torch.empty(64, SWITCHER_IN_DIM))
        self.rl_b0 = nn.Parameter(torch.zeros(64))
        self.rl_W1 = nn.Parameter(torch.empty(32, 64))
        self.rl_b1 = nn.Parameter(torch.zeros(32))
        self.rl_W2 = nn.Parameter(torch.empty(3, 32))
        self.rl_b2 = nn.Parameter(torch.zeros(3))
        nn.init.orthogonal_(self.rl_W0, gain=1.0)
        nn.init.orthogonal_(self.rl_W1, gain=1.0)
        if init_rl_zero:
            nn.init.zeros_(self.rl_W2)
        else:
            nn.init.orthogonal_(self.rl_W2, gain=0.1)

        init_s = [0.0] * 12
        init_s[1] = 1.0  # General starts active
        self.s_init: List[float] = init_s
        self.register_buffer("S", torch.tensor(init_s, dtype=torch.float32))
        self.register_buffer("w_exec", torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32))

    @torch.jit.export
    def reset(self) -> None:
        self.S.copy_(torch.tensor(self.s_init, dtype=torch.float32, device=self.S.device))
        self.w_exec.copy_(torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32, device=self.w_exec.device))

    @torch.jit.export
    def build_switcher_input(self, obs_cmd: torch.Tensor, ctx: torch.Tensor, w_cur: torch.Tensor) -> torch.Tensor:
        """Build 36-d summary [mu(15), z(16), cmd(3), w[1:3](2)]."""
        return torch.cat((ctx[:, 0:15], ctx[:, 26:42], obs_cmd[:, 0:3], w_cur[:, 1:3]), dim=-1)

    def step_scalars(self, xs: List[float], ctx: torch.Tensor) -> Tuple[float, float, float]:
        """Compute updated lazy execution weights (w_general, w_stairs, w_sprint)."""
        ctx_l: List[float] = ctx.reshape(-1).tolist()
        v_est = ctx_l[0]
        cmd_vx = xs[15]
        cmd_vy = xs[16]
        cmd_wz = xs[17]
        wx = xs[33] / 0.25
        gx = xs[51]
        gy = xs[52]

        S: List[float] = self.S.tolist()
        if S[0] < 0.5:
            S[0] = 1.0
            S[1] = 1.0
            S[2] = 0.0
            S[3] = 0.0
            S[4] = gy
            S[5] = 0.0
            S[6] = 0.0
            S[7] = 0.0
            S[8] = 0.0
            S[9] = 0.0
            S[10] = 0.0
            S[11] = 0.0
        else:
            S[4] = S[4] + self.alpha_gy * (gy - S[4])
        S[11] = S[11] + 1.0

        dgy = gy - S[4]
        r_inst = max(abs(dgy) / self.gy_n, abs(wx) / self.wx_n)
        r_ema = S[5] + self.alpha_r * (r_inst - S[5])
        S[5] = r_ema

        is_rough = (r_ema > self.r_on) or (r_inst > self.r_emerg)
        is_brake = (cmd_vx < self.brake_cmd_thr) or ((v_est - cmd_vx) > self.brake_dv_thr)

        # (a) Manual Base Switcher
        can_enter_sprint = (
            (v_est >= self.v_sprint_enter) and (cmd_vx >= self.cmd_sprint_enter) and (not is_rough) and (not is_brake)
        )
        must_exit_sprint = is_rough or is_brake or (v_est < self.v_sprint_exit)

        can_stairs = (abs(v_est) < self.v_stairs_max) and (abs(cmd_vx) < self.cmd_stairs_max)
        if can_stairs and (abs(gx) > self.stair_pitch_trig) and (abs(cmd_vx) > 0.2):
            S[7] = S[7] + 1.0
        else:
            S[7] = 0.0
        if can_stairs and (abs(cmd_vx) > 0.3) and (abs(v_est) < 0.25):
            S[10] = S[10] + 1.0
        else:
            S[10] = 0.0
        if (abs(gx) < 0.06) and (abs(gy) < 0.06):
            S[8] = S[8] + 1.0
        else:
            S[8] = 0.0

        cur_gait = int(S[9] + 0.5)
        base_gait = 0
        if cur_gait == 2:
            if must_exit_sprint:
                base_gait = 0
                S[6] = 0.0
            else:
                base_gait = 2
        elif cur_gait == 1:
            if (not can_stairs) or (S[8] >= self.stair_flat_n):
                base_gait = 0
            else:
                base_gait = 1
        else:
            if can_enter_sprint:
                S[6] = S[6] + 1.0
                if S[6] >= self.n_up_sprint:
                    base_gait = 2
                else:
                    base_gait = 0
            else:
                S[6] = 0.0
                if can_stairs and ((S[7] >= self.stair_pitch_n) or (S[10] >= self.stair_blocked_n)):
                    base_gait = 1
                else:
                    base_gait = 0
        S[9] = float(base_gait)

        # Target weights
        w_tgt0 = 1.0 if base_gait == 0 else 0.0
        w_tgt1 = 1.0 if base_gait == 1 else 0.0
        w_tgt2 = 1.0 if base_gait == 2 else 0.0

        if self.use_rl_switcher:
            # Build 36-d summary [mu(15), z(16), cmd(3), w[1:3](2)]
            sw_vec: List[float] = []
            for i in range(15):
                sw_vec.append(ctx_l[i])
            for i in range(26, 42):
                sw_vec.append(ctx_l[i])
            sw_vec.append(cmd_vx)
            sw_vec.append(cmd_vy)
            sw_vec.append(cmd_wz)
            sw_vec.append(S[2])
            sw_vec.append(S[3])
            sw_in = torch.tensor([sw_vec], dtype=ctx.dtype, device=ctx.device)

            h = F.elu(F.linear(sw_in, self.rl_W0, self.rl_b0), 1.0, False)
            h = F.elu(F.linear(h, self.rl_W1, self.rl_b1), 1.0, False)
            rl_out = F.linear(h, self.rl_W2, self.rl_b2)
            rl_l: List[float] = rl_out.reshape(-1).tolist()

            b = self.rl_logit_bound
            l0 = (self.prior_gain if base_gait == 0 else 0.0) + max(-b, min(b, rl_l[0]))
            l1 = (self.prior_gain if base_gait == 1 else 0.0) + max(-b, min(b, rl_l[1]))
            l2 = (self.prior_gain if base_gait == 2 else 0.0) + max(-b, min(b, rl_l[2]))

            # Hard safety shield (unbreakable in both logit and weight space)
            stairs_allowed = abs(v_est) <= self.rl_stairs_v_max
            sprint_allowed = (v_est >= self.rl_sprint_v_min) and (not is_rough) and (not is_brake)
            if not stairs_allowed:
                l1 = -1e9
            if not sprint_allowed:
                l2 = -1e9

            m = max(l0, max(l1, l2))
            e0 = math.exp(self.beta * (l0 - m))
            e1 = math.exp(self.beta * (l1 - m)) if stairs_allowed else 0.0
            e2 = math.exp(self.beta * (l2 - m)) if sprint_allowed else 0.0
            es = e0 + e1 + e2
            if es <= 1e-9:
                w_tgt0, w_tgt1, w_tgt2 = 1.0, 0.0, 0.0
            else:
                w_tgt0 = e0 / es
                w_tgt1 = e1 / es
                w_tgt2 = e2 / es

        # Slew-limited smooth cross-fade
        w0_cur = S[1]
        w1_cur = S[2]
        w2_cur = S[3]

        d0 = w_tgt0 - w0_cur
        d1 = w_tgt1 - w1_cur
        d2 = w_tgt2 - w2_cur
        s0 = self.slew_up if d0 >= 0.0 else self.slew_dn
        s1 = self.slew_up if d1 >= 0.0 else self.slew_dn
        s2 = self.slew_up if d2 >= 0.0 else self.slew_dn

        w0_new = max(0.0, min(1.0, w0_cur + max(-s0, min(s0, d0))))
        w1_new = max(0.0, min(1.0, w1_cur + max(-s1, min(s1, d1))))
        w2_new = max(0.0, min(1.0, w2_cur + max(-s2, min(s2, d2))))

        # Enforce hard safety cap on weights as well when never allowed
        if v_est < self.rl_sprint_v_min and w2_cur <= 1e-6:
            w2_new = 0.0
        if abs(v_est) > self.rl_stairs_v_max and w1_cur <= 1e-6:
            w1_new = 0.0

        ws = w0_new + w1_new + w2_new
        if ws <= 1e-9:
            w0_new, w1_new, w2_new = 1.0, 0.0, 0.0
        else:
            w0_new /= ws
            w1_new /= ws
            w2_new /= ws

        S[1] = w0_new
        S[2] = w1_new
        S[3] = w2_new
        self.S.copy_(torch.tensor(S, dtype=torch.float32, device=ctx.device))

        # Lazy execution mask: zero entries <= w_eps, enforce at most 2 active nets, and renormalize
        we0 = w0_new if w0_new > self.w_eps else 0.0
        we1 = w1_new if w1_new > self.w_eps else 0.0
        we2 = w2_new if w2_new > self.w_eps else 0.0
        if (we0 > 0.0) and (we1 > 0.0) and (we2 > 0.0):
            if (we0 <= we1) and (we0 <= we2):
                we0 = 0.0
            elif we1 <= we2:
                we1 = 0.0
            else:
                we2 = 0.0
        wes = we0 + we1 + we2
        if wes <= 1e-9:
            we0, we1, we2 = 1.0, 0.0, 0.0
        else:
            we0 /= wes
            we1 /= wes
            we2 /= wes

        self.w_exec.copy_(torch.tensor([we0, we1, we2], dtype=torch.float32, device=ctx.device))
        return (we0, we1, we2)

    def forward(self, obs: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        xs: List[float] = obs.reshape(-1).tolist()
        w0, w1, w2 = self.step_scalars(xs, ctx)
        return torch.tensor([w0, w1, w2], dtype=ctx.dtype, device=ctx.device)


class UnifiedFastPolicy(nn.Module):
    """Flat fastpath deploy module: (1, 360) -> (1, 16) with shared estimator & lazy 3-gait routing."""

    def __init__(
        self,
        estimator: SharedEstimatorFast,
        switcher: GaitSwitcherFast,
        general: FiLMExpertFast,
        stairs: nn.Module,
        sprint: nn.Module,
    ) -> None:
        super().__init__()
        self.estimator = estimator
        self.switcher = switcher
        self.general = general
        self.stairs = stairs
        self.sprint = sprint

    @torch.jit.export
    def reset(self) -> None:
        self.estimator.reset()
        self.switcher.reset()
        self.general.reset()
        self.stairs.reset()
        self.sprint.reset()

    @torch.jit.export
    def get_estimate(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.estimator.get_estimate()

    @torch.jit.export
    def get_weights(self) -> torch.Tensor:
        return self.switcher.w_exec.clone()

    @torch.jit.export
    def get_gait(self) -> int:
        w = self.switcher.w_exec
        return int(torch.argmax(w).item())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        squeeze = obs.dim() == 1
        obs2 = obs.reshape(1, 360)
        xs: List[float] = obs2.reshape(-1).tolist()

        # Auto-reset when newest last_action frame is zero
        la_max = 0.0
        for i in range(326, 342):
            v = abs(xs[i])
            if v > la_max:
                la_max = v
        if la_max < 1e-6:
            self.reset()

        # 1. Shared estimator runs ONCE
        ctx = self.estimator.step_scalars(obs2, xs)

        # 2. Switcher selects active gait weights
        w0, w1, w2 = self.switcher.step_scalars(xs, ctx)

        # 3. Lazy expert execution (only experts with w_k > 0.02 run)
        r0 = w0 > 0.02
        r1 = w1 > 0.02
        r2 = w2 > 0.02

        if r0 and (not r1) and (not r2):
            out = self.general(obs2, ctx)
        elif r1 and (not r0) and (not r2):
            out = self.stairs(obs2, ctx)
        elif r2 and (not r0) and (not r1):
            out = self.sprint(obs2, ctx)
        else:
            out = torch.zeros((1, 16), dtype=obs2.dtype, device=obs2.device)
            if r0:
                out = out + w0 * self.general(obs2, ctx)
            if r1:
                out = out + w1 * self.stairs(obs2, ctx)
            if r2:
                out = out + w2 * self.sprint(obs2, ctx)

        if squeeze:
            return out.reshape(16)
        return out
