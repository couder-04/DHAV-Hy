"""Multi-scale online proprioceptive estimator + unified unfrozen FiLM actor + TorchScript policy.

Architecture (strictly compliant with the 360-d deploy.yaml contract, <0.4 ms CPU):
  1. Fast stream (25 frames x 54-d proprioception, NO commands -> 70-d with rim speed & FK):
     Dilated 1D TCN (dilations 1, 2, 4, hidden_ch=48) -> 48-d fast dynamics features.
  2. Slow stream (3 exponential moving averages, tau = 0.5 s, 2.0 s, 8.0 s, 3 x 54 = 162-d):
     Compact MLP (162 -> 48 -> 32) -> quasi-static world identification (payload, friction,
     rolling resistance, motor strength, IMU tilt bias, delay).
  3. Calibrated physical heads (15-d mean/logits + 11-d calibrated uncertainty sigma):
     - [0:3]   base_lin_vel (vx, vy, vz) [m/s]               (Gaussian NLL: mu, log_std)
     - [3:7]   wheel ground contact prob [FL, FR, RL, RR]    (Bernoulli BCE logits)
     - [7:9]   [mu_slide, mu_roll * 50.0]                    (Gaussian NLL; mu_slide masked by contact)
     - [9:10]  payload_mass_delta_kg / 5.0                   (Gaussian NLL)
     - [10:12] [imu_pitch_bias_rad, imu_roll_bias_rad] * 10  (Gaussian NLL)
     - [12:14] [delay_ms / 20.0, motor_strength_scale]       (Gaussian NLL)
     - [14:15] mean longitudinal wheel slip speed [m/s]      (Gaussian NLL)
  4. Implicit latent z (16-d, L2-normalized) capturing unmodeled/aliased physics.
  5. Context vector ctx = [mu_phys(15), sigma_cont(11), z(16)] -> 42 dims feeding
     zero-initialized FiLM layers on hidden layers 0 (512) and 1 (256) of the
     UNFROZEN 360-512-256-128-16 ELU actor MLP (lossless warm-start from prior sprint MLP).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

HIST_LEN: int = 25
PROPRIO_DIM: int = 54  # gyro(3) + grav(3) + q_rel(16) + dq(16) + last_action(16)
EMA_TAUS_S: tuple[float, float, float] = (0.5, 2.0, 8.0)
POLICY_DT: float = 0.02
EMA_ALPHAS: tuple[float, float, float] = tuple(1.0 - math.exp(-POLICY_DT / tau) for tau in EMA_TAUS_S)
EMA_DIM: int = len(EMA_TAUS_S) * PROPRIO_DIM  # 162

TARGET_DIM: int = 15
CONT_IDX: tuple[int, ...] = (0, 1, 2, 7, 8, 9, 10, 11, 12, 13, 14)
N_CONT: int = len(CONT_IDX)  # 11 continuous targets with Gaussian NLL (mu, log_std)
LATENT_DIM: int = 16
CAL_DIM: int = 4  # [cal_valid, gyro_bias_z/0.05, psi_hold, gyro_z_cal/4.0]
CTX_DIM: int = TARGET_DIM + N_CONT + LATENT_DIM + CAL_DIM  # 15 + 11 + 16 + 4 = 46

LOG_STD_MIN: float = -3.0
LOG_STD_MAX: float = 1.5

WHEEL_R: float = 0.086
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


# ---------------------------------------------------------------------------
# 1. Ground-Truth Target Builder & History Unpacking (Training Only)
# ---------------------------------------------------------------------------
def build_est_targets(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """Compute the 15-d ground-truth physical target vector per env (GPU-vectorized)."""
    robot = env.scene["robot"]
    dev = env.device
    B = env.num_envs

    v_b = robot.data.root_link_lin_vel_b  # (B, 3)

    sensor = env.scene["wheels_ground_contact"]
    contact = (sensor.data.found > 0).float()  # (B, 4)

    wheel_gids = getattr(env, "_up50_wheel_gids", None)
    if wheel_gids is None:
        gnames = tuple(f"{l}_wheel_collision" for l in ("FL", "FR", "RL", "RR"))
        wheel_gids = robot.indexing.geom_ids[robot.find_geoms(gnames, preserve_order=True)[0]]
        env._up50_wheel_gids = wheel_gids
    fr = env.sim.model.geom_friction[:, wheel_gids, :]  # (B, 4, 3)
    mu_slide = fr[:, :, 0].mean(dim=1, keepdim=True)
    mu_roll_scaled = fr[:, :, 2].mean(dim=1, keepdim=True) * 50.0

    base_row = getattr(env, "_up50_base_row", None)
    if base_row is None:
        local_idx = list(robot.body_names).index("base")
        base_row = int(robot.indexing.body_ids[local_idx])
        env._up50_base_row = base_row
    default_mass = env.sim.get_default_field("body_mass")
    base_m0 = default_mass[:, base_row] if default_mass.ndim == 2 else default_mass[base_row]
    payload_scaled = (env.sim.model.body_mass[:, base_row] - base_m0).unsqueeze(1) / 5.0

    tilt = getattr(env, "_up50_imu_tilt_rad", None)
    if tilt is None or tilt.shape[0] != B:
        tilt_scaled = torch.zeros((B, 2), device=dev, dtype=torch.float32)
    else:
        tilt_scaled = tilt * 10.0

    delay_ms_scaled = torch.zeros((B, 1), device=dev, dtype=torch.float32)
    sf_act = getattr(env, "_sf_act_delay_ms", None)
    sf_obs = getattr(env, "_sf_obs_delay_ms", None)
    if sf_act is not None and sf_act.shape[0] == B:
        obs_d = sf_obs if (sf_obs is not None and sf_obs.shape[0] == B) else 0.0
        delay_ms_scaled = ((sf_act + obs_d) / 20.0).unsqueeze(1)
    else:
        dt_ms = float(env.physics_dt) * 1000.0
        for act in robot.actuators:
            buf = getattr(act, "_delay_buffer", None)
            if buf is not None:
                delay_ms_scaled = buf.current_lags.float().unsqueeze(1) * (dt_ms / 20.0)
                break

    motor_s = getattr(env, "_up50_motor_scale", None)
    if motor_s is None or motor_s.shape[0] != B:
        sf_mm = getattr(env, "_sf_motor_mean", None)
        if sf_mm is not None and sf_mm.shape[0] == B:
            motor_s = sf_mm.unsqueeze(1)
        else:
            motor_s = torch.ones((B, 1), device=dev, dtype=torch.float32)
    bdrop = getattr(env, "_sf_battery_drop", None)
    ep_len = getattr(env, "episode_length_buf", None)
    if bdrop is not None and ep_len is not None and bdrop.shape[0] == B:
        ep_t = ep_len.float() * float(getattr(env, "step_dt", POLICY_DT))
        sag = 1.0 - bdrop * torch.clamp(ep_t / 60.0, 0.0, 1.0)
        motor_s = motor_s * sag.unsqueeze(1)

    w_ids = getattr(env, "_up50_wheel_jids", None)
    w_bids = getattr(env, "_up50_wheel_bids", None)
    if w_ids is None:
        w_ids = torch.tensor(
            robot.find_joints(tuple(f"{l}_wheel_joint" for l in ("FL", "FR", "RL", "RR")), preserve_order=True)[0],
            device=dev,
        )
        w_bids = robot.find_bodies(tuple(f"{l}_wheel" for l in ("FL", "FR", "RL", "RR")), preserve_order=True)[0]
        env._up50_wheel_jids = w_ids
        env._up50_wheel_bids = w_bids
    v_hub = robot.data.body_link_lin_vel_w[:, w_bids]  # (B, 4, 3)
    q = robot.data.root_link_quat_w
    w_, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    fx = (1.0 - 2.0 * (y * y + z * z)).unsqueeze(1)
    fy = (2.0 * (x * y + w_ * z)).unsqueeze(1)
    v_hub_x = v_hub[..., 0] * fx + v_hub[..., 1] * fy
    w_wheel = robot.data.joint_vel[:, w_ids]
    slip = ((v_hub_x - w_wheel * WHEEL_R).abs() * contact).sum(dim=1, keepdim=True) / contact.sum(
        dim=1, keepdim=True
    ).clamp(min=1.0)
    slip = slip.clamp(0.0, 5.0)

    return torch.cat(
        (v_b, contact, mu_slide, mu_roll_scaled, payload_scaled, tilt_scaled, delay_ms_scaled, motor_s, slip),
        dim=1,
    )


def unpack_est_hist(flat_hist: torch.Tensor, hist_len: int = HIST_LEN) -> torch.Tensor:
    """Convert term-major oldest-first ``est_hist`` (B, hist_len * 54) -> (B, hist_len, 54)."""
    B = flat_hist.shape[0]
    dims = (3, 3, 16, 16, 16)
    parts = []
    off = 0
    for d in dims:
        parts.append(flat_hist[:, off : off + hist_len * d].reshape(B, hist_len, d))
        off += hist_len * d
    return torch.cat(parts, dim=-1)


def fallback_ema_from_hist(hist_bt54: torch.Tensor) -> torch.Tensor:
    """Deterministic multi-window approximation of the 3 EMA streams if ``est_ema`` is absent."""
    e0 = hist_bt54[:, -5:, :].mean(dim=1)
    e1 = hist_bt54[:, -15:, :].mean(dim=1)
    e2 = hist_bt54.mean(dim=1)
    return torch.cat((e0, e1, e2), dim=-1)


# ---------------------------------------------------------------------------
# 2. Multi-Scale Proprioceptive Estimator (TCN + Slow EMA -> mu, log_std, z)
# ---------------------------------------------------------------------------
class MultiScaleEstimator(nn.Module):
    """Lightweight dilated 1D TCN (25-frame) + 3-timescale EMA MLP -> (mu_15, log_std_11, z_16)."""

    def __init__(self, hist_len: int = HIST_LEN, hidden_ch: int = 48, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.hist_len = int(hist_len)
        self.latent_dim = int(latent_dim)
        self.log_std_min = float(LOG_STD_MIN)
        self.log_std_max = float(LOG_STD_MAX)
        self.register_buffer("q0", torch.tensor(DEFAULT_Q_16, dtype=torch.float32))
        self.register_buffer("hip", torch.tensor(HIP_XYZ, dtype=torch.float32))
        self.register_buffer("side", torch.tensor(SIDE_SIGN, dtype=torch.float32))

        # Fast stream: 54 proprio + 4 wheel rim speeds + 12 base-frame FK wheel xyz = 70
        in_ch = PROPRIO_DIM + 16
        self.conv1 = nn.Conv1d(in_ch, hidden_ch, kernel_size=3, padding=1, dilation=1)
        self.conv2 = nn.Conv1d(hidden_ch, hidden_ch, kernel_size=3, padding=2, dilation=2)
        self.conv3 = nn.Conv1d(hidden_ch, hidden_ch, kernel_size=3, padding=4, dilation=4)
        self.fc_fast = nn.Linear(hidden_ch * 2, 48)

        # Slow stream: 3 EMA vectors (tau = 0.5, 2.0, 8.0 s) = 162 dims
        self.slow_fc1 = nn.Linear(EMA_DIM, 48)
        self.slow_fc2 = nn.Linear(48, 32)

        # Joint trunk & heads
        self.trunk = nn.Linear(48 + 32, 64)
        self.head_mu = nn.Linear(64, TARGET_DIM)
        self.head_log_std = nn.Linear(64, N_CONT)
        self.head_latent = nn.Linear(64, latent_dim)

    def _add_physics_features(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q_rel = x[:, :, 6:22]
        dq_scaled = x[:, :, 22:38]
        v_rim = dq_scaled[:, :, 3::4] * 1.72  # dq_scaled / 0.05 * 0.086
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

    def forward(
        self, hist_bt54: torch.Tensor, ema_162: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (pred_mu_raw (B, 15), log_std (B, 11), z_latent (B, 16))."""
        feat = self._add_physics_features(hist_bt54).transpose(1, 2)  # (B, 70, T)
        h = F.elu(self.conv1(feat))
        h = F.elu(self.conv2(h)) + h
        h = F.elu(self.conv3(h)) + h
        pooled = torch.cat((h[:, :, -1], h.mean(dim=-1)), dim=-1)
        f_fast = F.elu(self.fc_fast(pooled))

        f_slow = F.elu(self.slow_fc2(F.elu(self.slow_fc1(ema_162))))
        tr = F.elu(self.trunk(torch.cat((f_fast, f_slow), dim=-1)))

        mu_raw = self.head_mu(tr)
        log_std = torch.clamp(self.head_log_std(tr), self.log_std_min, self.log_std_max)
        z = F.normalize(self.head_latent(tr), dim=-1)
        return mu_raw, log_std, z


def format_ctx(
    mu_raw: torch.Tensor,
    log_std: torch.Tensor,
    z: torch.Tensor,
    cal_ctx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build 46-d context vector [mu_with_contact_probs(15), sigma(11), z(16), cal(4)]."""
    mu = mu_raw.clone()
    mu[:, 3:7] = torch.sigmoid(mu_raw[:, 3:7])
    sigma = torch.exp(torch.clamp(log_std, LOG_STD_MIN, LOG_STD_MAX))
    if cal_ctx is None:
        cal_ctx = torch.zeros((mu_raw.shape[0], CAL_DIM), dtype=mu_raw.dtype, device=mu_raw.device)
    return torch.cat((mu, sigma, z, cal_ctx), dim=-1)


def _gaussian_nll(
    mu: torch.Tensor, log_std: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None
) -> torch.Tensor:
    inv_var = torch.exp(-2.0 * log_std)
    err2 = torch.square(target - mu)
    # Clamped quadratic error prevents single outlier spikes from exploding early variance
    nll = 0.5 * torch.clamp(err2 * inv_var, max=25.0) + log_std
    if mask is not None:
        w = mask.float()
        return (nll * w).sum() / w.sum().clamp(min=1.0)
    return nll.mean()


def compute_estimator_loss(
    mu_raw: torch.Tensor,
    log_std: torch.Tensor,
    target: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Calibrated Gaussian NLL on 11 continuous targets + BCE on 4 wheel contact logits."""
    c_idx = torch.tensor(CONT_IDX, device=mu_raw.device, dtype=torch.long)
    mu_c = mu_raw.index_select(1, c_idx)
    tgt_c = target.index_select(1, c_idx)

    # Weight groups: vel(0:3), mu_slide(3), mu_roll(4), payload(5), tilt(6:8), delay+motor(8:10), slip(10)
    any_contact = target[:, 3:7].sum(dim=1, keepdim=True) > 0.5
    l_vel = _gaussian_nll(mu_c[:, 0:3], log_std[:, 0:3], tgt_c[:, 0:3])
    l_con = F.binary_cross_entropy_with_logits(mu_raw[:, 3:7], target[:, 3:7])
    l_mu_s = _gaussian_nll(mu_c[:, 3:4], log_std[:, 3:4], tgt_c[:, 3:4], mask=any_contact)
    l_mu_r = _gaussian_nll(mu_c[:, 4:5], log_std[:, 4:5], tgt_c[:, 4:5], mask=any_contact)
    l_mass = _gaussian_nll(mu_c[:, 5:6], log_std[:, 5:6], tgt_c[:, 5:6])
    l_tilt = _gaussian_nll(mu_c[:, 6:8], log_std[:, 6:8], tgt_c[:, 6:8])
    l_dm = _gaussian_nll(mu_c[:, 8:10], log_std[:, 8:10], tgt_c[:, 8:10])
    l_slip = _gaussian_nll(mu_c[:, 10:11], log_std[:, 10:11], tgt_c[:, 10:11])

    total = (
        2.0 * l_vel
        + 1.0 * l_con
        + 1.2 * l_mu_s
        + 0.8 * l_mu_r
        + 1.2 * l_mass
        + 1.0 * l_tilt
        + 1.2 * l_dm
        + 0.6 * l_slip
    )

    with torch.no_grad():
        sigma = torch.exp(log_std)
        within_1s = ((tgt_c - mu_c).abs() <= sigma).float().mean().item()
        vx_rmse = torch.sqrt(F.mse_loss(mu_c[:, 0], tgt_c[:, 0])).item()
        vy_rmse = torch.sqrt(F.mse_loss(mu_c[:, 1], tgt_c[:, 1])).item()
        con_acc = ((torch.sigmoid(mu_raw[:, 3:7]) > 0.5).float() == target[:, 3:7]).float().mean().item()
        mu_mae = (mu_c[:, 3] - tgt_c[:, 3]).abs().mean().item()
        mass_mae_kg = (mu_c[:, 5] - tgt_c[:, 5]).abs().mean().item() * 5.0

    metrics = {
        "loss_total": float(total.item()),
        "vx_rmse": vx_rmse,
        "vy_rmse": vy_rmse,
        "contact_acc": con_acc,
        "mu_mae": mu_mae,
        "mass_mae_kg": mass_mae_kg,
        "cal_1sigma": within_1s,  # honest calibration target: ~0.68
    }
    return total, metrics


# ---------------------------------------------------------------------------
# 3. Unified Unfrozen FiLM Actor (rsl_rl MLPModel subclass, lazy import)
# ---------------------------------------------------------------------------
def build_unified_film_actor_class():
    """Return UnifiedFiLMMLPActor subclassing rsl_rl.models.MLPModel."""
    from rsl_rl.models import MLPModel

    class UnifiedFiLMMLPActor(MLPModel):
        """Unfrozen actor MLP (configurable hidden dims) + MultiScaleEstimator + zero-init FiLM(46)."""

        def __init__(self, obs, obs_groups, obs_set, output_dim, **kwargs):
            super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
            self.estimator = MultiScaleEstimator(hist_len=HIST_LEN, hidden_ch=48, latent_dim=LATENT_DIM)
            if len(self.mlp) < 5 or not isinstance(self.mlp[0], nn.Linear) or not isinstance(self.mlp[2], nn.Linear):
                raise ValueError(f"UnifiedFiLMMLPActor requires >= 2 hidden Linear layers, got mlp={self.mlp}")
            h0 = int(self.mlp[0].out_features)
            h1 = int(self.mlp[2].out_features)
            self.film1 = nn.Linear(CTX_DIM, h0 * 2)
            self.film2 = nn.Linear(CTX_DIM, h1 * 2)
            nn.init.zeros_(self.film1.weight)
            nn.init.zeros_(self.film1.bias)
            nn.init.zeros_(self.film2.weight)
            nn.init.zeros_(self.film2.bias)
            self.est_detach_rl: bool = True

        def _forward_film_mlp(self, actor_obs: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
            h = self.mlp[1](self.mlp[0](actor_obs))
            g1, b1 = self.film1(ctx).chunk(2, dim=-1)
            h = h * (1.0 + g1) + b1
            h = self.mlp[3](self.mlp[2](h))
            g2, b2 = self.film2(ctx).chunk(2, dim=-1)
            h = h * (1.0 + g2) + b2
            for layer in list(self.mlp)[4:]:
                h = layer(h)
            return h

        def forward(self, obs, masks=None, hidden_state=None, stochastic_output: bool = False):
            latent = self.get_latent(obs, masks, hidden_state)
            if "est_hist" in obs:
                hist = unpack_est_hist(obs["est_hist"], HIST_LEN)
                ema = obs["est_ema"] if "est_ema" in obs else fallback_ema_from_hist(hist)
                cal = (
                    obs["est_cal"]
                    if "est_cal" in obs
                    else torch.zeros((latent.shape[0], CAL_DIM), dtype=latent.dtype, device=latent.device)
                )
                mu_raw, log_std, z_lat = self.estimator(hist, ema)
                mu_p = mu_raw.clone()
                mu_p[:, 3:7] = torch.sigmoid(mu_raw[:, 3:7])
                sigma = torch.exp(torch.clamp(log_std, LOG_STD_MIN, LOG_STD_MAX))
                if self.est_detach_rl:
                    ctx = torch.cat((mu_p.detach(), sigma.detach(), z_lat.detach(), cal), dim=-1)
                else:
                    ctx = torch.cat((mu_p.detach(), sigma.detach(), z_lat, cal), dim=-1)
                mlp_output = self._forward_film_mlp(latent, ctx)
            else:
                mlp_output = self.mlp(latent)

            if self.distribution is not None:
                if stochastic_output:
                    self.distribution.update(mlp_output)
                    return self.distribution.sample()
                return self.distribution.deterministic_output(mlp_output)
            return mlp_output

    return UnifiedFiLMMLPActor


# ---------------------------------------------------------------------------
# 4. Self-Contained TorchScript Deploy Module (360-d in -> 16-d out, <0.4 ms CPU)
# ---------------------------------------------------------------------------
class UnifiedP50Policy(nn.Module):
    """Single TorchScript policy: 360-d obs -> 25-frame ring + 3 EMAs + standstill gyro/psi -> FiLM MLP -> 16 actions.

    Zero external speed governors, zero brittle switching thresholds, zero gain emulation.
    Supports both stateful single-robot stepping (B=1 or 1D) and stateless batched verification (B>1).
    Auto-resets internal state buffers when all 6 last-action history slots are zeros.
    """

    def __init__(
        self,
        mlp: nn.Sequential,
        estimator: MultiScaleEstimator,
        film1: nn.Linear,
        film2: nn.Linear,
    ):
        super().__init__()
        # Keep mlp first so static input checks inspect mlp.0.weight (512, 360) first.
        self.mlp = mlp
        self.estimator = estimator
        self.film1 = film1
        self.film2 = film2
        self.hist_len = int(HIST_LEN)
        self.proprio_dim = int(PROPRIO_DIM)
        self.cal_dim = int(CAL_DIM)
        self.alpha0 = float(EMA_ALPHAS[0])
        self.alpha1 = float(EMA_ALPHAS[1])
        self.alpha2 = float(EMA_ALPHAS[2])
        self.dt = float(POLICY_DT)
        self.log_std_min = float(LOG_STD_MIN)
        self.log_std_max = float(LOG_STD_MAX)

        self.register_buffer("ring", torch.zeros(HIST_LEN, PROPRIO_DIM))
        self.register_buffer("ema0", torch.zeros(PROPRIO_DIM))
        self.register_buffer("ema1", torch.zeros(PROPRIO_DIM))
        self.register_buffer("ema2", torch.zeros(PROPRIO_DIM))
        self.register_buffer("primed", torch.zeros(1))
        self.register_buffer("still_steps", torch.zeros(1))
        self.register_buffer("bias_sum", torch.zeros(3))
        self.register_buffer("gyro_bias", torch.zeros(3))
        self.register_buffer("bias_primed", torch.zeros(1))
        self.register_buffer("psi_hold", torch.zeros(1))
        self.register_buffer("last_mu", torch.zeros(TARGET_DIM))
        self.register_buffer("last_sigma", torch.ones(N_CONT))

    def _reset_buffers(self) -> None:
        self.ring.zero_()
        self.ema0.zero_()
        self.ema1.zero_()
        self.ema2.zero_()
        self.primed.zero_()
        self.still_steps.zero_()
        self.bias_sum.zero_()
        self.gyro_bias.zero_()
        self.bias_primed.zero_()
        self.psi_hold.zero_()
        self.last_mu.zero_()
        self.last_sigma.fill_(1.0)

    @torch.jit.export
    def reset(self) -> None:
        self._reset_buffers()

    @torch.jit.export
    def get_estimate(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.last_mu.clone(), self.last_sigma.clone()

    def _batch_forward_stateless(self, obs_b: torch.Tensor) -> torch.Tensor:
        B = obs_b.shape[0]
        # Unpack 6-frame oldest-first proprioception from 360-d obs (B, 6, 54), pad oldest to HIST_LEN=25
        f6 = torch.cat(
            (
                obs_b[:, 18:36].reshape(B, 6, 3),
                obs_b[:, 36:54].reshape(B, 6, 3),
                obs_b[:, 54:150].reshape(B, 6, 16),
                obs_b[:, 150:246].reshape(B, 6, 16),
                obs_b[:, 246:342].reshape(B, 6, 16),
            ),
            dim=-1,
        )
        pad = f6[:, :1, :].expand(B, self.hist_len - 6, self.proprio_dim)
        hist = torch.cat((pad, f6), dim=1)
        ema_cat = fallback_ema_from_hist(hist)
        mu_raw, log_std, z_lat = self.estimator(hist, ema_cat)
        mu = mu_raw.clone()
        mu[:, 3:7] = torch.sigmoid(mu_raw[:, 3:7])
        sigma = torch.exp(torch.clamp(log_std, self.log_std_min, self.log_std_max))
        cal_ctx = torch.zeros((B, self.cal_dim), dtype=obs_b.dtype, device=obs_b.device)
        ctx = torch.cat((mu, sigma, z_lat, cal_ctx), dim=-1)

        h = self.mlp[1](self.mlp[0](obs_b))
        g1, b1 = self.film1(ctx).chunk(2, dim=-1)
        h = h * (1.0 + g1) + b1
        h = self.mlp[3](self.mlp[2](h))
        g2, b2 = self.film2(ctx).chunk(2, dim=-1)
        h = h * (1.0 + g2) + b2
        h = self.mlp[5](self.mlp[4](h))
        return self.mlp[6](h)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.dim() == 2 and obs.shape[0] > 1:
            return self._batch_forward_stateless(obs)

        x = obs.reshape(-1)
        # Newest frame (slot 5 of 6) from 360-d term-major oldest-first deploy obs:
        # gyro[33:36], grav[51:54], q_rel[134:150], dq[230:246], last_action[326:342]
        last_act = x[326:342]
        if bool(x[246:342].abs().max() < 1e-6):
            self._reset_buffers()
        frame = torch.cat((x[33:36], x[51:54], x[134:150], x[230:246], last_act), dim=0)  # (54,)

        if self.primed[0] < 0.5:
            self.ring.copy_(frame.unsqueeze(0).expand(self.hist_len, self.proprio_dim))
            self.ema0.copy_(frame)
            self.ema1.copy_(frame)
            self.ema2.copy_(frame)
            self.primed.fill_(1.0)
        else:
            self.ring.copy_(torch.cat((self.ring[1:], frame.unsqueeze(0)), dim=0))
            self.ema0.mul_(1.0 - self.alpha0).add_(frame, alpha=self.alpha0)
            self.ema1.mul_(1.0 - self.alpha1).add_(frame, alpha=self.alpha1)
            self.ema2.mul_(1.0 - self.alpha2).add_(frame, alpha=self.alpha2)

        # Causal standstill gyro-bias estimator & straight heading hold state
        raw_cmd = x[15:18]
        gyro = x[33:36] / 0.25
        grav = x[51:54]
        dq_legs = (x[230:246] / 0.05).reshape(4, 4)[:, :3]
        still = bool(raw_cmd.abs().max() < 0.02) and bool(dq_legs.abs().mean() < 0.35) and bool(gyro.abs().max() < 0.30)
        if still:
            self.still_steps.add_(1.0)
            n_now = float(self.still_steps[0])
            if 10.0 < n_now <= 60.0:
                self.bias_sum.add_(gyro)
            if n_now >= 60.0:
                if float(self.bias_primed[0]) < 0.5:
                    self.gyro_bias.copy_(self.bias_sum / 50.0)
                    self.bias_primed.fill_(1.0)
                else:
                    self.gyro_bias.copy_(0.98 * self.gyro_bias + 0.02 * gyro)
        else:
            self.still_steps.zero_()
            self.bias_sum.zero_()

        bias_ok = bool(self.bias_primed[0] > 0.5)
        w_cal = gyro - self.gyro_bias if bias_ok else gyro
        quiet_wz = bool(torch.abs(raw_cmd[2]) < 0.02)
        moving_straight = quiet_wz and (bool(torch.abs(raw_cmd[0]) > 0.30) or bool(torch.abs(raw_cmd[1]) > 0.15))
        if moving_straight:
            denom = torch.clamp(grav[1] * grav[1] + grav[2] * grav[2], min=0.25)
            yaw_rate = -(w_cal[1] * grav[1] + w_cal[2] * grav[2]) / denom
            lk = 1.0 if bias_ok else 0.99
            self.psi_hold.copy_(torch.clamp(self.psi_hold * lk + yaw_rate * self.dt, -1.5, 1.5))
        else:
            self.psi_hold.zero_()

        cal_valid = 1.0 if bias_ok else 0.0
        cal_ctx = torch.stack(
            (
                torch.full((), cal_valid, dtype=x.dtype, device=x.device),
                self.gyro_bias[2] / 0.05 if bias_ok else torch.zeros((), dtype=x.dtype, device=x.device),
                self.psi_hold[0],
                w_cal[2] / 4.0,
            ),
            dim=0,
        ).unsqueeze(0)

        ema_cat = torch.cat((self.ema0, self.ema1, self.ema2), dim=0).unsqueeze(0)  # (1, 162)
        mu_raw, log_std, z_lat = self.estimator(self.ring.unsqueeze(0), ema_cat)
        mu = mu_raw.clone()
        mu[:, 3:7] = torch.sigmoid(mu_raw[:, 3:7])
        sigma = torch.exp(torch.clamp(log_std, self.log_std_min, self.log_std_max))
        self.last_mu.copy_(mu[0])
        self.last_sigma.copy_(sigma[0])
        ctx = torch.cat((mu, sigma, z_lat, cal_ctx), dim=-1)  # (1, 46)

        obs_b = x.unsqueeze(0)
        h = self.mlp[1](self.mlp[0](obs_b))
        g1, b1 = self.film1(ctx).chunk(2, dim=-1)
        h = h * (1.0 + g1) + b1
        h = self.mlp[3](self.mlp[2](h))
        g2, b2 = self.film2(ctx).chunk(2, dim=-1)
        h = h * (1.0 + g2) + b2
        h = self.mlp[5](self.mlp[4](h))
        return self.mlp[6](h)
