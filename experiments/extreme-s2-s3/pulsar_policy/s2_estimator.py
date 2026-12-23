"""Upgraded Stage 2 ("Feel the world") estimator:
- Causal IMU + FK + wheel-center ESIKF + Generalized Momentum Observer (GMO) analytical backbone
  (Zeng et al. arXiv:2609.13779, Wei et al. arXiv:2610.26550)
- Neural causal TCN+GRU residual predicting per-wheel slip covariances, compact explicit safety
  estimates (with sigma uncertainties), rare-event probabilities, and a 16-D SwAV/predictive latent
  (HIMLoco arXiv:2312.11460, DreamWaQ arXiv:2301.10602)
- beta-NLL training loss (beta=0.5, Seitzer et al. arXiv:2203.09168)
- BAS/CTS fusion interpolation helper for on-policy co-adaptation (arXiv:2501.04276)

Pure PyTorch and TorchScript-scriptable, with exact streaming == batch parity.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .contracts import (
    ACTION_SCALE_LIST,
    DEFAULT_JOINT_POS_LIST,
    DT,
    GRAVITY,
    KD_LOCKED_LIST,
    KP_LOCKED_LIST,
    MASS,
    R_WHEEL,
    WHEEL_NOLOAD,
    leg_fk_wheels,
    mujica_torque_bounds,
)

# Compact explicit S2 heads (14 Gaussians + 7 Bernoullis)
S2_GAUSS_NAMES: Tuple[str, ...] = (
    "vx_com", "vy_com", "vz", "height",
    "slip_FL", "slip_FR", "slip_RL", "slip_RR",
    "grip_lb", "payload", "slope", "side_slope",
    "torque_headroom", "push_mag",
)
S2_BERN_NAMES: Tuple[str, ...] = (
    "contact_FL", "contact_FR", "contact_RL", "contact_RR",
    "push_recent", "fall_h05", "fall_h10",
)
S2_SIGMA_FLOOR: Tuple[float, ...] = (
    0.01, 0.01, 0.01, 0.002,
    0.01, 0.01, 0.01, 0.01,
    0.005, 0.05, 0.1, 0.1,
    0.005, 0.05,
)
S2_LATENT_DIM: int = 16
PHYS_FEAT_DIM: int = 23


def beta_nll_loss(
    mu: Tensor,
    sigma: Tensor,
    target: Tensor,
    beta: float = 0.5,
    mask: Optional[Tensor] = None,
) -> Tensor:
    """Seitzer et al. (ICLR 2022, arXiv:2203.09168) beta-NLL loss.

    Weights standard Gaussian NLL by stop_grad(sigma^(2*beta)) so poorly predicted /
    off-nominal samples keep strong mean gradients instead of collapsing via 1/sigma^2.
    """
    safe_sigma = sigma.clamp_min(1e-4)
    sq_err = (target - mu) ** 2
    nll = 0.5 * (sq_err / (safe_sigma ** 2) + 2.0 * torch.log(safe_sigma))
    weight = (safe_sigma.detach()) ** (2.0 * beta)
    loss = weight * nll
    if mask is not None:
        m_bool = mask > 0.5 if mask.dtype != torch.bool else mask
        loss = torch.where(m_bool, loss, torch.zeros_like(loss))
        m = m_bool.to(loss.dtype)
        return loss.sum() / m.sum().clamp_min(1.0)
    return loss.mean()


def swav_predictive_loss(
    latent_z: Tensor,
    next_obs_pred: Tensor,
    next_obs_true: Tensor,
    prototypes: Tensor,
    temp: float = 0.1,
    mask: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor]:
    """HIMLoco-style SwAV prototype consistency + next-frame reconstruction loss."""
    pred_err = F.smooth_l1_loss(next_obs_pred, next_obs_true, reduction="none").mean(dim=-1)
    z_norm = F.normalize(latent_z, dim=-1)
    p_norm = F.normalize(prototypes, dim=-1)
    logits = torch.matmul(z_norm, p_norm.t()) / temp
    # Sinkhorn-lite balanced target on detached batch logits (1 iteration suffices for stability)
    with torch.no_grad():
        q = torch.exp(logits - logits.max(dim=-1, keepdim=True).values)
        q = q / q.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        q = q / q.mean(dim=0, keepdim=True).clamp_min(1e-6)
        q = q / q.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    swav_ce = -(q * F.log_softmax(logits, dim=-1)).sum(dim=-1)
    if mask is not None:
        m = mask.to(pred_err.dtype).reshape(-1)
        recon = (pred_err.reshape(-1) * m).sum() / m.sum().clamp_min(1.0)
        swav = (swav_ce.reshape(-1) * m).sum() / m.sum().clamp_min(1.0)
        return recon, swav
    return pred_err.mean(), swav_ce.mean()


def fuse_belief(s2_est: Tensor, priv_true: Tensor, alpha: float) -> Tensor:
    """BAS on-policy belief interpolation (arXiv:2501.04276): alpha*true + (1-alpha)*est."""
    return float(alpha) * priv_true + (1.0 - float(alpha)) * s2_est


@torch.jit.script
def _esikf_gmo_scan(
    v_wheel_body: Tensor,
    gyro: Tensor,
    exp_ax: Tensor,
    exp_ay: Tensor,
    res_wz: Tensor,
    dt: float,
    leak_keep: float,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Fast TorchScript causal scan for ESIKF v_next, v_spread, and GMO residual."""
    b, t, _, _ = v_wheel_body.shape
    v_est = torch.zeros(b, 3, device=v_wheel_body.device, dtype=v_wheel_body.dtype)
    gmo_imp = torch.zeros(b, 3, device=v_wheel_body.device, dtype=v_wheel_body.dtype)
    v_meas_all = v_wheel_body.mean(dim=2)  # (B, T, 3)
    v_spread_all = torch.sqrt(((v_wheel_body - v_meas_all.unsqueeze(2)) ** 2).mean(dim=2) + 1e-6)
    k_gain_all = 0.55 / (1.0 + 0.5 * v_spread_all)

    v_list: List[Tensor] = []
    g_list: List[Tensor] = []
    for idx in range(t):
        coriolis = torch.cross(gyro[:, idx], v_est, dim=-1)
        v_pred = (v_est - coriolis * dt) * leak_keep
        v_next = (v_pred + k_gain_all[:, idx] * (v_meas_all[:, idx] - v_pred)).clamp(-25.0, 25.0)
        flag = 1.0 if idx > 0 else 0.0
        dv_dt = ((v_next - v_est) / dt) * flag
        raw_gmo = torch.stack(
            [dv_dt[:, 0] - exp_ax[:, idx], dv_dt[:, 1] - exp_ay[:, idx], res_wz[:, idx]],
            dim=-1,
        ).clamp(-30.0, 30.0)
        gmo_imp = 0.70 * gmo_imp + 0.30 * raw_gmo
        v_est = v_next
        v_list.append(v_est)
        g_list.append(gmo_imp)
    return torch.stack(v_list, dim=1), v_spread_all, torch.stack(g_list, dim=1)


class ESIKF_GMO_Backbone(nn.Module):
    """Causal analytical IMU + FK + wheel-center ESIKF & Generalized Momentum Observer.

    State tuple (all float32):
      v_est: (B, 3) filtered body velocity [vx, vy, vz]
      prev_wheel_pos: (B, 4, 3) previous wheel positions in body frame for leg velocity
      prev_v_est: (B, 3) previous filtered velocity for GMO acceleration residual
      gmo_imp: (B, 3) filtered external disturbance residual [fx/m, fy/m, tau_z/Iz]
      init_flag: (B, 1) 0.0 on first tick, 1.0 afterwards
    """

    def __init__(self, dt: float = DT, tau_leak: float = 2.0) -> None:
        super().__init__()
        self.dt = float(dt)
        self.leak_keep = math.exp(-self.dt / float(tau_leak))
        self.r_wheel = float(R_WHEEL)
        self.mass = float(MASS)
        self.gravity = float(GRAVITY)
        self.register_buffer("default_q", torch.tensor(DEFAULT_JOINT_POS_LIST, dtype=torch.float32))
        self.register_buffer("act_scale", torch.tensor(ACTION_SCALE_LIST, dtype=torch.float32))
        self.register_buffer("kp", torch.tensor(KP_LOCKED_LIST, dtype=torch.float32))
        self.register_buffer("kd", torch.tensor(KD_LOCKED_LIST, dtype=torch.float32))

    def zero_state(self, batch_size: int, device: torch.device) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        return (
            torch.zeros(batch_size, 3, device=device, dtype=torch.float32),
            torch.zeros(batch_size, 4, 3, device=device, dtype=torch.float32),
            torch.zeros(batch_size, 3, device=device, dtype=torch.float32),
            torch.zeros(batch_size, 3, device=device, dtype=torch.float32),
            torch.zeros(batch_size, 1, device=device, dtype=torch.float32),
        )

    def step(
        self,
        obs_t: Tensor,
        state: Tuple[Tensor, Tensor, Tensor, Tensor, Tensor],
        wheel_log_r: Optional[Tensor] = None,
        reset_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]]:
        """Process one 60-dim frame (B, 60) -> (phys_feat (B, 23), next_state)."""
        phys_feat, _, next_state = self.step_with_wheels(obs_t, state, wheel_log_r=wheel_log_r, reset_mask=reset_mask)
        return phys_feat, next_state

    def step_with_wheels(
        self,
        obs_t: Tensor,
        state: Tuple[Tensor, Tensor, Tensor, Tensor, Tensor],
        wheel_log_r: Optional[Tensor] = None,
        reset_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]]:
        """Process one 60-dim frame -> (phys_feat (B, 23), v_wheel_body (B, 4, 3), next_state)."""
        obs_f = torch.nan_to_num(obs_t.float(), nan=0.0, posinf=100.0, neginf=-100.0).clamp(-100.0, 100.0)
        v_est, prev_wpos, prev_v, gmo_imp, init_flag = state

        if reset_mask is not None:
            keep = 1.0 - reset_mask.float().view(-1, 1)
            v_est = v_est * keep
            prev_wpos = prev_wpos * keep.unsqueeze(-1)
            prev_v = prev_v * keep
            gmo_imp = gmo_imp * keep
            init_flag = init_flag * keep

        gyro = obs_f[:, 3:6] / 0.25
        grav_raw = obs_f[:, 6:9]
        grav_norm = torch.linalg.vector_norm(grav_raw, dim=-1, keepdim=True)
        safe_grav = torch.zeros_like(grav_raw)
        safe_grav[:, 2] = -1.0
        grav = torch.where(grav_norm < 1e-4, safe_grav, grav_raw / grav_norm.clamp_min(1e-4))
        q_rel = obs_f[:, 9:25]
        qdot = obs_f[:, 25:41] / 0.05
        last_act = obs_f[:, 41:57]

        q_full = self.default_q + q_rel
        wheel_pos, min_clear = leg_fk_wheels(q_full)  # (B, 4, 3), (B, 1)

        # Leg-induced wheel axle velocity in body frame (zeroed on tick 0)
        v_axle = ((wheel_pos - prev_wpos) / self.dt) * init_flag.unsqueeze(-1)
        v_axle = v_axle.clamp(-5.0, 5.0)

        w_wheel = qdot[:, 3::4]  # (B, 4)
        rim_x = w_wheel * self.r_wheel  # (B, 4)
        v_rim = torch.stack([rim_x, torch.zeros_like(rim_x), torch.zeros_like(rim_x)], dim=-1)

        omega_cross_p = torch.cross(gyro.unsqueeze(1).expand_as(wheel_pos), wheel_pos, dim=-1)
        v_wheel_body = (v_rim - omega_cross_p - v_axle).clamp(-25.0, 25.0)  # (B, 4, 3)

        if wheel_log_r is None:
            w_inv_r = torch.ones_like(w_wheel) * 0.25
        else:
            log_r = wheel_log_r.float().clamp(-6.0, 6.0)
            w_inv_r = F.softmax(-log_r, dim=-1)

        v_meas = (v_wheel_body * w_inv_r.unsqueeze(-1)).sum(dim=1)  # (B, 3)
        coriolis = torch.cross(gyro, v_est, dim=-1)
        v_pred = (v_est - coriolis * self.dt) * self.leak_keep
        v_spread = torch.sqrt(((v_wheel_body - v_meas.unsqueeze(1)) ** 2).mean(dim=1) + 1e-6)
        k_gain = 0.55 / (1.0 + 0.5 * v_spread)
        v_next = (v_pred + k_gain * (v_meas - v_pred)).clamp(-25.0, 25.0)

        q_target = self.default_q + self.act_scale * last_act
        tau_leg_pd = self.kp * (q_target - q_full) - self.kd * qdot
        wheel_target = (self.act_scale * last_act)[:, 3::4]
        tau_w_pd = self.kd[3::4] * (wheel_target - w_wheel)
        tau_pd = tau_leg_pd.clone()
        tau_pd[:, 3::4] = tau_w_pd

        tau_bounds = mujica_torque_bounds(q_full, qdot).clamp_min(0.2)
        tau_clipped = torch.clamp(tau_pd, -tau_bounds, tau_bounds)
        tau_use = tau_pd.abs() / tau_bounds
        tau_use_mean = tau_use.mean(dim=-1, keepdim=True)
        tau_use_max = tau_use.max(dim=-1, keepdim=True).values

        f_wheel = tau_clipped[:, 3::4] / self.r_wheel  # (B, 4)

        dv_dt = ((v_next - v_est) / self.dt) * init_flag
        expected_ax = f_wheel.sum(dim=-1) / self.mass + self.gravity * grav[:, 0]
        expected_ay = self.gravity * grav[:, 1]
        res_ax = dv_dt[:, 0] - expected_ax
        res_ay = dv_dt[:, 1] - expected_ay
        res_wz = (gyro[:, 2] - (w_wheel[:, 1] + w_wheel[:, 3] - w_wheel[:, 0] - w_wheel[:, 2]) * self.r_wheel / 0.3952)
        raw_gmo = torch.stack([res_ax, res_ay, res_wz], dim=-1).clamp(-30.0, 30.0)
        gmo_next = 0.70 * gmo_imp + 0.30 * raw_gmo

        v_axle_ground_x = v_next[:, 0:1] + (omega_cross_p[..., 0] + v_axle[..., 0])
        slip_raw = (rim_x - v_axle_ground_x).clamp(-25.0, 25.0)

        height_fk = torch.median(-wheel_pos[..., 2], dim=-1, keepdim=True).values + self.r_wheel
        pitch = -torch.asin(grav[:, 0:1].clamp(-0.999, 0.999))
        roll_zero = (grav[:, 1:2].abs() + grav[:, 2:3].abs()) < 1e-4
        roll_den = torch.where(roll_zero, torch.ones_like(grav[:, 2:3]), -grav[:, 2:3])
        roll = torch.atan2(grav[:, 1:2], roll_den)

        phys_feat = torch.cat(
            [
                v_next,            # 3
                v_spread,          # 3
                slip_raw,          # 4
                height_fk,         # 1
                min_clear,         # 1
                pitch,             # 1
                roll,              # 1
                gmo_next,          # 3
                f_wheel / 100.0,   # 4
                tau_use_mean,      # 1
                tau_use_max,       # 1
            ],
            dim=-1,
        )
        phys_feat = torch.nan_to_num(phys_feat, nan=0.0, posinf=100.0, neginf=-100.0).clamp(-100.0, 100.0)
        next_state = (v_next, wheel_pos, v_est, gmo_next, torch.ones_like(init_flag))
        return phys_feat, v_wheel_body, next_state

    @torch.jit.ignore
    def forward_seq_with_wheels(self, obs_seq: Tensor) -> Tuple[Tensor, Tensor]:
        """Vectorized kinematics + JIT scan over (B, T, 60) -> (phys (B, T, 23), v_wheel_body (B, T, 4, 3))."""
        b, t, _ = obs_seq.shape
        obs_f = torch.nan_to_num(obs_seq.float(), nan=0.0, posinf=100.0, neginf=-100.0).clamp(-100.0, 100.0)
        flat = obs_f.reshape(b * t, 60)

        gyro = flat[:, 3:6] / 0.25
        grav_raw = flat[:, 6:9]
        grav_norm = torch.linalg.vector_norm(grav_raw, dim=-1, keepdim=True)
        safe_grav = torch.zeros_like(grav_raw)
        safe_grav[:, 2] = -1.0
        grav = torch.where(grav_norm < 1e-4, safe_grav, grav_raw / grav_norm.clamp_min(1e-4))
        q_rel = flat[:, 9:25]
        qdot = flat[:, 25:41] / 0.05
        last_act = flat[:, 41:57]

        q_full = self.default_q + q_rel
        wheel_pos_f, min_clear_f = leg_fk_wheels(q_full)
        wheel_pos = wheel_pos_f.reshape(b, t, 4, 3)

        v_axle = torch.zeros_like(wheel_pos)
        if t > 1:
            v_axle[:, 1:] = ((wheel_pos[:, 1:] - wheel_pos[:, :-1]) / self.dt).clamp(-5.0, 5.0)
        v_axle_f = v_axle.reshape(b * t, 4, 3)

        w_wheel_f = qdot[:, 3::4]
        rim_x_f = w_wheel_f * self.r_wheel
        v_rim_f = torch.stack([rim_x_f, torch.zeros_like(rim_x_f), torch.zeros_like(rim_x_f)], dim=-1)
        omega_cross_p_f = torch.cross(gyro.unsqueeze(1).expand_as(wheel_pos_f), wheel_pos_f, dim=-1)
        v_wheel_body = (v_rim_f - omega_cross_p_f - v_axle_f).clamp(-25.0, 25.0).reshape(b, t, 4, 3)

        q_target = self.default_q + self.act_scale * last_act
        tau_leg_pd = self.kp * (q_target - q_full) - self.kd * qdot
        wheel_target = (self.act_scale * last_act)[:, 3::4]
        tau_w_pd = self.kd[3::4] * (wheel_target - w_wheel_f)
        tau_pd = tau_leg_pd.clone()
        tau_pd[:, 3::4] = tau_w_pd

        tau_bounds = mujica_torque_bounds(q_full, qdot).clamp_min(0.2)
        tau_clipped = torch.clamp(tau_pd, -tau_bounds, tau_bounds)
        tau_use = tau_pd.abs() / tau_bounds
        tau_use_mean = tau_use.mean(dim=-1, keepdim=True).reshape(b, t, 1)
        tau_use_max = tau_use.max(dim=-1, keepdim=True).values.reshape(b, t, 1)

        f_wheel = (tau_clipped[:, 3::4] / self.r_wheel).reshape(b, t, 4)
        grav_bt = grav.reshape(b, t, 3)
        gyro_bt = gyro.reshape(b, t, 3)
        w_wheel_bt = w_wheel_f.reshape(b, t, 4)

        exp_ax = f_wheel.sum(dim=-1) / self.mass + self.gravity * grav_bt[:, :, 0]
        exp_ay = self.gravity * grav_bt[:, :, 1]
        res_wz = gyro_bt[:, :, 2] - (
            w_wheel_bt[:, :, 1] + w_wheel_bt[:, :, 3] - w_wheel_bt[:, :, 0] - w_wheel_bt[:, :, 2]
        ) * self.r_wheel / 0.3952

        v_next, v_spread, gmo_next = _esikf_gmo_scan(
            v_wheel_body, gyro_bt, exp_ax, exp_ay, res_wz, self.dt, self.leak_keep
        )

        omega_cross_x = omega_cross_p_f[..., 0].reshape(b, t, 4)
        v_axle_ground_x = v_next[:, :, 0:1] + omega_cross_x + v_axle[..., 0]
        slip_raw = (rim_x_f.reshape(b, t, 4) - v_axle_ground_x).clamp(-25.0, 25.0)

        height_fk = (torch.median(-wheel_pos_f[..., 2], dim=-1, keepdim=True).values + self.r_wheel).reshape(b, t, 1)
        pitch = (-torch.asin(grav[:, 0:1].clamp(-0.999, 0.999))).reshape(b, t, 1)
        roll_zero = (grav[:, 1:2].abs() + grav[:, 2:3].abs()) < 1e-4
        roll_den = torch.where(roll_zero, torch.ones_like(grav[:, 2:3]), -grav[:, 2:3])
        roll = torch.atan2(grav[:, 1:2], roll_den).reshape(b, t, 1)

        phys_feat = torch.cat(
            [
                v_next,
                v_spread,
                slip_raw,
                height_fk,
                min_clear_f.reshape(b, t, 1),
                pitch,
                roll,
                gmo_next,
                f_wheel / 100.0,
                tau_use_mean,
                tau_use_max,
            ],
            dim=-1,
        )
        phys_feat = torch.nan_to_num(phys_feat, nan=0.0, posinf=100.0, neginf=-100.0).clamp(-100.0, 100.0)
        return phys_feat, v_wheel_body

    @torch.jit.ignore
    def forward_seq(
        self,
        obs_seq: Tensor,
        wheel_log_r_seq: Optional[Tensor] = None,
    ) -> Tensor:
        """Run exact sequential ESIKF+GMO over (B, T, 60) -> (B, T, 23)."""
        phys_feat, _ = self.forward_seq_with_wheels(obs_seq)
        return phys_feat


class CausalConv1dBlock(nn.Module):
    """Streaming-exact causal dilated 1D conv block."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.norm = nn.LayerNorm(channels)

    def zero_state(self, batch_size: int, device: torch.device) -> Tensor:
        return torch.zeros(batch_size, self.conv.in_channels, self.pad, device=device, dtype=torch.float32)

    def forward(self, x: Tensor) -> Tensor:
        y = self.conv(F.pad(x.transpose(1, 2), (self.pad, 0))).transpose(1, 2)
        return self.norm(x + F.silu(y))

    def step(self, x: Tensor, buf: Tensor) -> Tuple[Tensor, Tensor]:
        w = torch.cat([buf, x.unsqueeze(-1)], dim=-1)
        y = self.conv(w)[..., 0]
        return self.norm(x + F.silu(y)), w[..., 1:]


class PhysicsResidualS2(nn.Module):
    """Upgraded S2 causal world/state/uncertainty/latent estimator (~120k params).

    Architecture:
      1. Analytical ESIKF+GMO backbone (with learned wheel-slip log-variances)
      2. Causal dilated TCN (receptive field 15 ticks = 0.30 s) + GRU slow state (with leak)
      3. Compact explicit Gaussian heads (mu, sigma >= SIGMA_FLOOR) + Bernoulli event heads
      4. 16-D SwAV / next-frame predictive latent z_t
    """

    def __init__(
        self,
        hidden_dim: int = 96,
        latent_dim: int = S2_LATENT_DIM,
        num_prototypes: int = 32,
        tau_leak: float = 0.0,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.latent_dim = int(latent_dim)
        self.n_gauss = len(S2_GAUSS_NAMES)
        self.n_bern = len(S2_BERN_NAMES)
        self.state_leak = 1.0 if tau_leak <= 0.0 else math.exp(-DT / float(tau_leak))

        self.backbone = ESIKF_GMO_Backbone(dt=DT, tau_leak=2.0)
        in_dim = 60 + PHYS_FEAT_DIM
        self.register_buffer("in_mean", torch.zeros(in_dim))
        self.register_buffer("in_std", torch.ones(in_dim))
        self.register_buffer("sigma_floor", torch.tensor(S2_SIGMA_FLOOR, dtype=torch.float32))

        self.stem = nn.Linear(in_dim, hidden_dim)
        self.tcn1 = CausalConv1dBlock(hidden_dim, kernel_size=3, dilation=1)
        self.tcn2 = CausalConv1dBlock(hidden_dim, kernel_size=3, dilation=2)
        self.tcn3 = CausalConv1dBlock(hidden_dim, kernel_size=3, dilation=4)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)

        # Residual heads
        self.head_mu = nn.Linear(hidden_dim, self.n_gauss)
        self.head_logsig = nn.Linear(hidden_dim, self.n_gauss)
        self.head_bern = nn.Linear(hidden_dim, self.n_bern)
        self.head_wheel_r = nn.Linear(hidden_dim, 4)
        self.head_latent = nn.Linear(hidden_dim, latent_dim)
        self.prototypes = nn.Parameter(torch.randn(num_prototypes, latent_dim) * 0.1)
        self.next_obs_decoder = nn.Sequential(
            nn.Linear(latent_dim + 16 + 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 41),  # predicts next [gyro, grav, q_rel, qdot] (41 dims)
        )

    def _norm_input(self, obs: Tensor, phys: Tensor) -> Tensor:
        obs_c = torch.nan_to_num(obs.float(), nan=0.0, posinf=100.0, neginf=-100.0).clamp(-100.0, 100.0)
        phys_c = torch.nan_to_num(phys.float(), nan=0.0, posinf=100.0, neginf=-100.0).clamp(-100.0, 100.0)
        x = torch.cat([obs_c, phys_c], dim=-1)
        return torch.nan_to_num((x - self.in_mean) / self.in_std.clamp_min(1e-2), nan=0.0).clamp(-10.0, 10.0)

    def _decode_heads(self, h: Tensor, phys: Tensor, v_wheel_body: Optional[Tensor] = None) -> Dict[str, Tensor]:
        # Analytical residual anchors for v_com (phys 0..3), height (phys 10), slip (phys 6..10)
        mu_raw = self.head_mu(h)
        wheel_log_r = self.head_wheel_r(h).clamp(-5.0, 5.0)
        anchor = torch.zeros_like(mu_raw)
        if v_wheel_body is not None:
            w_inv_r = F.softmax(-wheel_log_r, dim=-1).unsqueeze(-1)
            v_adapt = (v_wheel_body * w_inv_r).sum(dim=-2)
            anchor[..., 0:2] = 0.5 * phys[..., 0:2] + 0.5 * v_adapt[..., 0:2]
        else:
            anchor[..., 0:2] = phys[..., 0:2]      # v_esikf (vx, vy)
        anchor[..., 3] = phys[..., 10]             # height_fk
        anchor[..., 4:8] = phys[..., 6:10]         # slip_raw
        mu = anchor + mu_raw

        logsig = self.head_logsig(h).clamp(-7.0, 4.0)
        sigma = torch.maximum(torch.exp(logsig), self.sigma_floor)
        logit = self.head_bern(h)
        probs = torch.sigmoid(logit)
        latent_z = torch.tanh(self.head_latent(h))
        return {
            "mu": mu,
            "sigma": sigma,
            "logit": logit,
            "probs": probs,
            "wheel_log_r": wheel_log_r,
            "latent_z": latent_z,
            "phys": phys,
        }

    def zero_state(
        self, batch_size: int, device: torch.device
    ) -> Tuple[
        Tuple[Tensor, Tensor, Tensor, Tensor, Tensor],
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
    ]:
        return (
            self.backbone.zero_state(batch_size, device),
            self.tcn1.zero_state(batch_size, device),
            self.tcn2.zero_state(batch_size, device),
            self.tcn3.zero_state(batch_size, device),
            torch.zeros(1, batch_size, self.hidden_dim, device=device, dtype=torch.float32),
            torch.zeros(batch_size, 4, device=device, dtype=torch.float32),
        )

    def step(
        self,
        obs_t: Tensor,
        state: Tuple[
            Tuple[Tensor, Tensor, Tensor, Tensor, Tensor],
            Tensor,
            Tensor,
            Tensor,
            Tensor,
            Tensor,
        ],
        reset_mask: Optional[Tensor] = None,
    ) -> Tuple[
        Dict[str, Tensor],
        Tuple[
            Tuple[Tensor, Tensor, Tensor, Tensor, Tensor],
            Tensor,
            Tensor,
            Tensor,
            Tensor,
            Tensor,
        ],
    ]:
        """Causal streaming single-tick update (B, 60) -> (out_dict, next_state)."""
        bb_st, b1, b2, b3, gru_h, prev_wr = state
        if reset_mask is not None:
            keep = 1.0 - reset_mask.float().view(-1, 1)
            b1 = b1 * keep.unsqueeze(-1)
            b2 = b2 * keep.unsqueeze(-1)
            b3 = b3 * keep.unsqueeze(-1)
            gru_h = gru_h * keep.unsqueeze(0)
            prev_wr = prev_wr * keep

        # Apply gentle exponential leak to GRU memory for no-reset bounded drift
        gru_h = gru_h * self.state_leak

        phys, v_wb, next_bb = self.backbone.step_with_wheels(obs_t, bb_st, wheel_log_r=None, reset_mask=reset_mask)
        x = self._norm_input(obs_t.float(), phys)
        h = F.silu(self.stem(x))
        h, nb1 = self.tcn1.step(h, b1)
        h, nb2 = self.tcn2.step(h, b2)
        h, nb3 = self.tcn3.step(h, b3)
        gru_out, next_gru = self.gru(h.unsqueeze(1), gru_h)
        h_final = gru_out.squeeze(1)

        out = self._decode_heads(h_final, phys, v_wb)
        next_state = (next_bb, nb1, nb2, nb3, next_gru, out["wheel_log_r"])
        return out, next_state

    @torch.jit.ignore
    def forward(self, obs_seq: Tensor) -> Dict[str, Tensor]:
        """Vectorized batch forward over (B, T, 60) matching step() tick-by-tick to <1e-5."""
        if self.state_leak < 1.0 - 1e-6:
            b, t, _ = obs_seq.shape
            state = self.zero_state(b, obs_seq.device)
            outs: List[Dict[str, Tensor]] = []
            for idx in range(t):
                o, state = self.step(obs_seq[:, idx], state)
                outs.append(o)
            keys = ("mu", "sigma", "logit", "probs", "wheel_log_r", "latent_z", "phys")
            return {k: torch.stack([o[k] for o in outs], dim=1) for k in keys}

        with torch.no_grad():
            phys, v_wb = self.backbone.forward_seq_with_wheels(obs_seq)
        x = self._norm_input(obs_seq, phys)
        h = F.silu(self.stem(x))
        h = self.tcn1(h)
        h = self.tcn2(h)
        h = self.tcn3(h)
        h_final, _ = self.gru(h)
        return self._decode_heads(h_final, phys, v_wb)

    def predict_next_obs(self, latent_z: Tensor, act: Tensor, v_est: Tensor) -> Tensor:
        return self.next_obs_decoder(torch.cat([latent_z, act, v_est], dim=-1))

    def pack_for_s4(self, out: Dict[str, Tensor]) -> Tensor:
        """Compact S2 representation passed downstream to S3/S4: mu(14)+sigma(14)+probs(7)+z(16) = 51."""
        return torch.cat([out["mu"], out["sigma"], out["probs"], out["latent_z"]], dim=-1)
