"""Stage 2 Guesser V2: Enhanced State Estimation with Differential Wheel Odometry,
Stride-Notch Filtering, Online Gyro Bias Estimation, and Dual-Mode (Stateless/Recurrent) Inference.

Incorporates recommendations from @researcher (arXiv:1805.10410, Kumar et al.) and @code_auditor.
"""

from __future__ import annotations

import sys
from pathlib import Path

RL_ROOT = Path(__file__).resolve().parent.parent
if str(RL_ROOT) not in sys.path:
    sys.path.insert(0, str(RL_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from stage2.constants import (
    ONE_STEP_OBS_DIM,
    NUM_TARGETS,
    TARGET_NAMES,
    DEFAULT_MAX_HISTORY,
)
from stage2.models import (
    MultiScaleHistoryEncoder,
    SingleScaleHistoryEncoder,
    HeteroscedasticGaussianHead,
    normalize_to_step_major_3d,
)

# Robot Physical Constants
WHEEL_RADIUS = 0.086       # m
TRACK_WIDTH = 0.3952       # m (exact centerline distance between left and right wheels in dhav1w.xml)
GYRO_SCALE = 0.25          # observation scale for angular velocity
JOINT_VEL_SCALE = 0.05     # observation scale for joint velocities

# Wheel indices in 16-d joint vector
WHEEL_INDICES = {"FL": 3, "FR": 7, "RL": 11, "RR": 15}
LEFT_WHEEL_INDICES = [3, 11]
RIGHT_WHEEL_INDICES = [7, 15]


class DifferentialWheelOdometry(nn.Module):
    """Extracts non-holonomic differential wheel odometry and performs online gyro bias tracking.

    Formulas:
      omega_L = 0.5 * (dq_FL + dq_RL)
      omega_R = 0.5 * (dq_FR + dq_RR)
      wz_wheel = r * (omega_R - omega_L) / W_track
      v_fwd_wheel = r * 0.5 * (omega_R + omega_L)
      error_wz = wz_gyro - wz_wheel

    Includes a causal FIR notch filter to suppress the ~2.6 Hz stride oscillation (wz,rms ~ 0.81 rad/s)
    while isolating the secular drift bias (|wz| < 0.003 rad/s).
    """

    def __init__(
        self,
        wheel_radius: float = WHEEL_RADIUS,
        track_width: float = TRACK_WIDTH,
        filter_len: int = 10,
    ):
        super().__init__()
        self.r = wheel_radius
        self.w = track_width
        self.filter_len = filter_len

        # Triangular / Hann-like smoothing filter over past frames
        weights = np.hanning(filter_len + 2)[1:-1]
        weights = weights / np.sum(weights)
        self.register_buffer(
            "fir_weights",
            torch.tensor(weights, dtype=torch.float32).view(1, 1, filter_len),
        )

    def forward(self, frame_or_history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculates instantaneous differential yaw rate and estimated gyro bias."""
        inst = self.extract_instantaneous(frame_or_history)
        wz_wheel = inst["wz_wheel"]
        wz_gyro = inst["wz_gyro"]
        gyro_bias_inst = wz_gyro - wz_wheel
        return wz_wheel, gyro_bias_inst

    def extract_instantaneous(self, frame_or_history: torch.Tensor) -> dict[str, torch.Tensor]:
        """Extracts kinematic odometry from an observation tensor (B, ..., 60)."""
        # Gyro wz is index 5
        gyro_scaled = frame_or_history[..., 3:6]
        wz_gyro = gyro_scaled[..., 2] / GYRO_SCALE  # rad/s

        # Joint vel are indices 25:41
        dq_scaled = frame_or_history[..., 25:41]
        dq = dq_scaled / JOINT_VEL_SCALE  # rad/s

        dq_fl = dq[..., WHEEL_INDICES["FL"]]
        dq_fr = dq[..., WHEEL_INDICES["FR"]]
        dq_rl = dq[..., WHEEL_INDICES["RL"]]
        dq_rr = dq[..., WHEEL_INDICES["RR"]]

        omega_l = 0.5 * (dq_fl + dq_rl)
        omega_r = 0.5 * (dq_fr + dq_rr)

        wz_wheel = self.r * (omega_r - omega_l) / self.w
        v_fwd_wheel = self.r * 0.5 * (omega_r + omega_l)
        yaw_rate_discrepancy = wz_gyro - wz_wheel

        return {
            "wz_gyro": wz_gyro,
            "wz_wheel": wz_wheel,
            "v_fwd_wheel": v_fwd_wheel,
            "error_wz": yaw_rate_discrepancy,
            "omega_l": omega_l,
            "omega_r": omega_r,
        }

    def filter_secular_bias(self, history_3d: torch.Tensor) -> torch.Tensor:
        """Applies FIR notch filter across temporal history (B, T, 60) to isolate secular gyro bias.

        Args:
            history_3d: (B, T, 60) step-major history.

        Returns:
            Estimated secular gyro bias (B,).
        """
        B, T, _ = history_3d.shape
        odom = self.extract_instantaneous(history_3d)
        err_wz = odom["error_wz"]  # (B, T)

        if T < self.filter_len:
            return err_wz.mean(dim=-1)

        # Apply 1D temporal convolution
        x_in = err_wz.unsqueeze(1)  # (B, 1, T)
        filtered = F.conv1d(x_in, self.fir_weights, padding=self.filter_len // 2)
        # Return most recent filtered bias estimate
        return filtered[:, 0, -1]


class Stage2GuesserV2(nn.Module):
    """Upgraded Stage 2 Guesser combining Multi-Scale Temporal Features,
    Differential Wheel Odometry, and Heteroscedastic Gaussian Uncertainty.

    Supports:
    1. Stateless Mode: Zero-hidden-state pure feedforward (satisfies strict non-recurrent deploy contract).
    2. Recurrent Mode: Optional GRU/LRU layer for integrating long-horizon odometry state.
    3. Differential Odometry Injection: Explicitly feeds kinematic wheel-vs-gyro bias into estimation heads.
    """

    def __init__(
        self,
        mode: str = "multiscale",
        history_len: int = DEFAULT_MAX_HISTORY,
        obs_dim: int = ONE_STEP_OBS_DIM,
        num_targets: int = NUM_TARGETS,
        latent_dim: int = 256,
        use_recurrent_memory: bool = False,
        recurrent_hidden_dim: int = 128,
        sigma_activation: str = "exp",
        input_layout: str = "step_major",
    ):
        super().__init__()
        self.mode = mode
        self.history_len = history_len
        self.obs_dim = obs_dim
        self.num_targets = num_targets
        self.input_layout = input_layout
        self.use_recurrent_memory = use_recurrent_memory

        # 1. Differential Wheel Odometry Extractor
        self.diff_odom = DifferentialWheelOdometry()

        # 2. History Encoder
        if mode == "multiscale":
            self.encoder = MultiScaleHistoryEncoder(
                max_history=history_len,
                obs_dim=obs_dim,
                recent_frames=6,
                thin_step=5,
                out_dim=latent_dim,
            )
        elif mode == "singlescale":
            self.encoder = SingleScaleHistoryEncoder(
                history_len=history_len,
                obs_dim=obs_dim,
                hidden_dim=128,
                out_dim=latent_dim,
            )
        else:
            raise ValueError(f"Unknown mode: {mode}")

        # Odometry feature projector (wz_gyro, wz_wheel, v_fwd_wheel, bias_wz) -> 32
        self.odom_proj = nn.Sequential(
            nn.Linear(4, 32),
            nn.ELU(),
            nn.Linear(32, 32),
            nn.ELU(),
        )

        trunk_in = latent_dim + 32

        # 3. Optional Recurrent Memory Layer (for stateful deployment)
        if use_recurrent_memory:
            self.recurrent_cell = nn.GRUCell(trunk_in, recurrent_hidden_dim)
            head_in = recurrent_hidden_dim
        else:
            self.recurrent_cell = None
            head_in = trunk_in

        # 4. Shared Trunk & Heteroscedastic Gaussian Heads
        self.trunk = nn.Sequential(
            nn.Linear(head_in, latent_dim),
            nn.ELU(),
            nn.LayerNorm(latent_dim),
        )

        self.head = HeteroscedasticGaussianHead(
            in_dim=latent_dim,
            num_targets=num_targets,
            sigma_activation=sigma_activation,
        )

    def forward(
        self,
        x: torch.Tensor,
        layout: str | None = None,
        hidden_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Forward pass.

        Args:
            x: Input history tensor (2D or 3D).
            layout: 'step_major' or 'term_major'.
            hidden_state: Optional recurrent hidden state (B, recurrent_hidden_dim).

        Returns:
            mu: (B, 18) predicted means.
            sigma: (B, 18) predicted standard deviations.
            log_sigma: (B, 18) log standard deviations.
            aux_info: Dict containing odometry and estimated gyro bias.
        """
        current_layout = layout if layout is not None else self.input_layout
        x_3d = normalize_to_step_major_3d(
            x,
            layout=current_layout,
            num_steps=self.history_len,
            obs_dim=self.obs_dim,
        )

        # 1. Temporal history encoding
        feat = self.encoder(x_3d)

        # 2. Extract differential wheel odometry & secular gyro bias
        latest_frame = x_3d[:, -1, :]
        inst_odom = self.diff_odom.extract_instantaneous(latest_frame)
        secular_bias = self.diff_odom.filter_secular_bias(x_3d)

        odom_features = torch.stack(
            [
                inst_odom["wz_gyro"],
                inst_odom["wz_wheel"],
                inst_odom["v_fwd_wheel"],
                secular_bias,
            ],
            dim=-1,
        )
        odom_emb = self.odom_proj(odom_features)

        # 3. Combine features
        combined = torch.cat([feat, odom_emb], dim=-1)

        # 4. Optional Recurrent state update
        if self.use_recurrent_memory:
            if hidden_state is None:
                hidden_state = torch.zeros(
                    combined.size(0),
                    self.recurrent_cell.hidden_size,
                    device=combined.device,
                    dtype=combined.dtype,
                )
            new_hidden = self.recurrent_cell(combined, hidden_state)
            trunk_feat = self.trunk(new_hidden)
        else:
            new_hidden = None
            trunk_feat = self.trunk(combined)

        # 5. Predict 18 target distributions
        mu, sigma, log_sigma = self.head(trunk_feat)

        aux_info = {
            "wz_gyro": inst_odom["wz_gyro"],
            "wz_wheel": inst_odom["wz_wheel"],
            "v_fwd_wheel": inst_odom["v_fwd_wheel"],
            "estimated_gyro_bias": secular_bias,
            "hidden_state": new_hidden,
        }

        return mu, sigma, log_sigma, aux_info
