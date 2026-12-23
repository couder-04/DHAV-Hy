"""Stage 2 Guesser Architecture with Multi-Scale History Encoder and Heteroscedastic Gaussian Heads.

Requirements satisfied:
1. History encoder taking past frames of 60 numbers.
   - Multi-scale history: raw recent frames (6, 25, 50), thinned every 5th out to 50, and slow running averages.
   - Step-major and term-major layouts supported.
2. Heteroscedastic Gaussian heads:
   - Predict mean mu_k and log_sigma_k for all 18 true target values.
   - Clamped exp or softplus activation ensuring positive, stable sigma_k.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
from pathlib import Path
RL_ROOT = Path(__file__).resolve().parent.parent
if str(RL_ROOT) not in sys.path:
    sys.path.insert(0, str(RL_ROOT))

from stage2.constants import (
    ONE_STEP_OBS_DIM,
    NUM_TARGETS,
    DEFAULT_MAX_HISTORY,
    TARGET_NAMES,
)


def convert_history_layout(
    x: torch.Tensor,
    from_layout: str,
    to_layout: str,
    num_steps: int,
    obs_dim: int = ONE_STEP_OBS_DIM,
) -> torch.Tensor:
    """Converts history tensor between 'step_major' and 'term_major' layouts.

    Layout definitions:
      - 'step_major': Timestep is outer / major dimension.
        3D: (B, T, D)
        2D: (B, T * D) where frames are concatenated [frame_0, frame_1, ..., frame_{T-1}]
      - 'term_major': Feature term is outer / major dimension.
        3D: (B, D, T)
        2D: (B, D * T) where features across all timesteps are concatenated [feat_0(0..T-1), feat_1(0..T-1), ...]

    Args:
        x: Tensor of shape (B, T, D), (B, D, T), (B, T * D), or (B, D * T).
        from_layout: 'step_major' or 'term_major'.
        to_layout: 'step_major' or 'term_major'.
        num_steps: T (number of history steps).
        obs_dim: D (observation dimension, default 60).

    Returns:
        Converted tensor in target layout (matches input dimension rank 2D or 3D).
    """
    if from_layout not in ("step_major", "term_major"):
        raise ValueError(f"Unknown from_layout: {from_layout}")
    if to_layout not in ("step_major", "term_major"):
        raise ValueError(f"Unknown to_layout: {to_layout}")

    is_2d = x.dim() == 2
    batch_size = x.shape[0]

    # First, convert into canonical (B, T, D) representation
    if from_layout == "step_major":
        if is_2d:
            canonical = x.view(batch_size, num_steps, obs_dim)
        else:
            canonical = x  # already (B, T, D)
    else:  # from_layout == 'term_major'
        if is_2d:
            # (B, D * T) -> (B, D, T) -> transpose to (B, T, D)
            canonical = x.view(batch_size, obs_dim, num_steps).transpose(1, 2)
        else:
            canonical = x.transpose(1, 2)

    # Now convert from canonical (B, T, D) to target layout
    if to_layout == "step_major":
        return canonical.reshape(batch_size, num_steps * obs_dim) if is_2d else canonical
    else:  # to_layout == 'term_major'
        term_major_3d = canonical.transpose(1, 2)  # (B, D, T)
        return term_major_3d.reshape(batch_size, obs_dim * num_steps) if is_2d else term_major_3d


def normalize_to_step_major_3d(
    x: torch.Tensor,
    layout: str,
    num_steps: int | None = None,
    obs_dim: int = ONE_STEP_OBS_DIM,
) -> torch.Tensor:
    """Helper to convert any input into 3D step-major format (B, T, D)."""
    if x.dim() == 2:
        total_dim = x.shape[1]
        if num_steps is None:
            if total_dim % obs_dim != 0:
                raise ValueError(f"Input feature dim {total_dim} not divisible by obs_dim {obs_dim}")
            num_steps = total_dim // obs_dim

        if layout == "step_major":
            return x.view(x.shape[0], num_steps, obs_dim)
        elif layout == "term_major":
            return x.view(x.shape[0], obs_dim, num_steps).transpose(1, 2)
        else:
            raise ValueError(f"Unknown layout: {layout}")
    elif x.dim() == 3:
        if layout == "step_major":
            return x
        elif layout == "term_major":
            return x.transpose(1, 2)
        else:
            raise ValueError(f"Unknown layout: {layout}")
    else:
        raise ValueError(f"Expected 2D or 3D tensor, got {x.dim()}D")


class SingleScaleHistoryEncoder(nn.Module):
    """Encodes a fixed history depth (e.g. 6, 25, or 50 frames) using Conv1D + MLP.

    Input: (B, T, D) or (B, D, T) or flattened (B, T*D).
    Output: Latent feature vector (B, out_dim).
    """

    def __init__(
        self,
        history_len: int,
        obs_dim: int = ONE_STEP_OBS_DIM,
        hidden_dim: int = 128,
        out_dim: int = 256,
    ):
        super().__init__()
        self.history_len = history_len
        self.obs_dim = obs_dim

        # 1D Temporal Convolution along time axis (channels = obs_dim)
        self.conv = nn.Sequential(
            nn.Conv1d(obs_dim, 64, kernel_size=3, padding=1),
            nn.ELU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.ELU(),
            nn.AdaptiveAvgPool1d(min(8, history_len)),
        )
        conv_out_dim = 64 * min(8, history_len)
        self.mlp = nn.Sequential(
            nn.Linear(conv_out_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, out_dim),
            nn.ELU(),
        )

    def forward(self, x_step_major_3d: torch.Tensor) -> torch.Tensor:
        # x_step_major_3d: (B, T, D)
        # Permute to (B, D, T) for Conv1D
        x_conv = x_step_major_3d.transpose(1, 2)
        feat = self.conv(x_conv)
        flat = feat.flatten(start_dim=1)
        return self.mlp(flat)


class MultiScaleHistoryEncoder(nn.Module):
    """Multi-scale history encoder fusing:
    1. Raw recent frames: recent window (e.g. 6 frames).
    2. Thinned history: every 5th frame sampled out of the 50-frame window (10 frames).
    3. Slow running averages: multi-horizon temporal averages (e.g. 10, 25, 50 frames).

    This captures fast high-frequency dynamics (slips, foot contacts) alongside
    slow steady-state physical properties (mass payload, friction grip, slope, motor degradation).
    """

    def __init__(
        self,
        max_history: int = DEFAULT_MAX_HISTORY,
        obs_dim: int = ONE_STEP_OBS_DIM,
        recent_frames: int = 6,
        thin_step: int = 5,
        out_dim: int = 256,
    ):
        super().__init__()
        self.max_history = max_history
        self.obs_dim = obs_dim
        self.recent_frames = recent_frames
        self.thin_step = thin_step

        # 1. Recent raw branch
        self.recent_encoder = nn.Sequential(
            nn.Conv1d(obs_dim, 64, kernel_size=3, padding=1),
            nn.ELU(),
            nn.Conv1d(64, 32, kernel_size=3, padding=1),
            nn.ELU(),
            nn.Flatten(),
            nn.Linear(32 * recent_frames, 128),
            nn.ELU(),
        )

        # 2. Thinned frames branch (every 5th frame out to 50 -> 10 frames)
        self.num_thinned = max_history // thin_step
        self.thinned_encoder = nn.Sequential(
            nn.Conv1d(obs_dim, 64, kernel_size=3, padding=1),
            nn.ELU(),
            nn.Conv1d(64, 32, kernel_size=3, padding=1),
            nn.ELU(),
            nn.Flatten(),
            nn.Linear(32 * self.num_thinned, 128),
            nn.ELU(),
        )

        # 3. Slow running averages branch
        # We compute running averages over 3 horizons: 10 frames, 25 frames, 50 frames
        # Plus running standard deviation to capture observation noise/jitter
        self.stat_dim = obs_dim * 4  # 3 means + 1 std
        self.stat_encoder = nn.Sequential(
            nn.Linear(self.stat_dim, 128),
            nn.ELU(),
            nn.Linear(128, 64),
            nn.ELU(),
        )

        # Fusion trunk
        fusion_in = 128 + 128 + 64
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, out_dim),
            nn.ELU(),
            nn.LayerNorm(out_dim),
        )

    def forward(self, x_step_major_3d: torch.Tensor) -> torch.Tensor:
        # x_step_major_3d: (B, T, D) with T >= max_history (or padded)
        t = x_step_major_3d.shape[1]
        if t < self.max_history:
            # Pad with repeating oldest frame if sequence is shorter than max_history
            pad_len = self.max_history - t
            oldest_pad = x_step_major_3d[:, :1, :].repeat(1, pad_len, 1)
            x_step_major_3d = torch.cat([oldest_pad, x_step_major_3d], dim=1)

        # 1. Raw recent frames (last recent_frames)
        recent = x_step_major_3d[:, -self.recent_frames:, :]  # (B, 6, D)
        recent_feat = self.recent_encoder(recent.transpose(1, 2))

        # 2. Thinned frames: sample every 5th out to 50 (last 50 frames)
        window = x_step_major_3d[:, -self.max_history:, :]  # (B, 50, D)
        thinned = window[:, ::self.thin_step, :]  # (B, 10, D)
        thinned_feat = self.thinned_encoder(thinned.transpose(1, 2))

        # 3. Slow running averages: 10-step mean, 25-step mean, 50-step mean, 50-step std
        mean_10 = torch.mean(window[:, -10:, :], dim=1)
        mean_25 = torch.mean(window[:, -25:, :], dim=1)
        mean_50 = torch.mean(window, dim=1)
        std_50 = torch.std(window, dim=1, unbiased=False) + 1e-6
        stat_vec = torch.cat([mean_10, mean_25, mean_50, std_50], dim=-1)
        stat_feat = self.stat_encoder(stat_vec)

        # Fusion
        fused = torch.cat([recent_feat, thinned_feat, stat_feat], dim=-1)
        return self.fusion(fused)


class HeteroscedasticGaussianHead(nn.Module):
    """Predicts mean mu_k and log_sigma_k / sigma_k for K targets.

    Ensures positive, stable sigma_k through clamping with either 'exp' or 'softplus'.
    """

    def __init__(
        self,
        in_dim: int,
        num_targets: int = NUM_TARGETS,
        sigma_activation: str = "exp",
        min_log_sigma: float = -6.0,
        max_log_sigma: float = 3.0,
        eps: float = 1e-4,
    ):
        super().__init__()
        self.num_targets = num_targets
        self.sigma_activation = sigma_activation
        self.min_log_sigma = min_log_sigma
        self.max_log_sigma = max_log_sigma
        self.eps = eps

        # Separate heads for mu and sigma to prevent cross-gradient interference
        self.mu_head = nn.Sequential(
            nn.Linear(in_dim, in_dim // 2),
            nn.ELU(),
            nn.Linear(in_dim // 2, num_targets),
        )
        self.sigma_head = nn.Sequential(
            nn.Linear(in_dim, in_dim // 2),
            nn.ELU(),
            nn.Linear(in_dim // 2, num_targets),
        )

        # Initialize sigma head bias to roughly log(sigma)=0 (sigma=1)
        nn.init.zeros_(self.sigma_head[-1].bias)

    def forward(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            feat: Latent features (B, in_dim).

        Returns:
            mu: Mean predictions (B, num_targets).
            sigma: Standard deviation (B, num_targets) > 0.
            log_sigma: Log standard deviation (B, num_targets).
        """
        mu = self.mu_head(feat)
        raw_sigma = self.sigma_head(feat)

        if self.sigma_activation == "exp":
            log_sigma = torch.clamp(raw_sigma, min=self.min_log_sigma, max=self.max_log_sigma)
            sigma = torch.exp(log_sigma)
        elif self.sigma_activation == "softplus":
            clamped_raw = torch.clamp(raw_sigma, min=-10.0, max=10.0)
            sigma = F.softplus(clamped_raw) + self.eps
            log_sigma = torch.log(sigma)
        else:
            raise ValueError(f"Unknown sigma_activation: {self.sigma_activation}")

        return mu, sigma, log_sigma


class Stage2Guesser(nn.Module):
    """Complete Stage 2 Guesser Model.

    Supports:
    - Single-scale history (depths 6, 25, 50 for ablation studies).
    - Multi-scale history (raw 6, thinned 10, slow running averages).
    - Step-major and term-major layouts seamlessly.
    - Full 18-target heteroscedastic Gaussian prediction (mu, sigma, log_sigma).
    """

    def __init__(
        self,
        mode: str = "multiscale",
        history_len: int = DEFAULT_MAX_HISTORY,
        obs_dim: int = ONE_STEP_OBS_DIM,
        num_targets: int = NUM_TARGETS,
        latent_dim: int = 256,
        sigma_activation: str = "exp",
        input_layout: str = "step_major",
    ):
        super().__init__()
        self.mode = mode
        self.history_len = history_len
        self.obs_dim = obs_dim
        self.num_targets = num_targets
        self.input_layout = input_layout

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
            raise ValueError(f"Unknown mode: {mode} (choose 'multiscale' or 'singlescale')")

        self.head = HeteroscedasticGaussianHead(
            in_dim=latent_dim,
            num_targets=num_targets,
            sigma_activation=sigma_activation,
        )

    def forward(
        self,
        x: torch.Tensor,
        layout: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: Input history tensor. Can be 2D (B, T*D) or 3D (B, T, D) / (B, D, T).
            layout: Optional override for input layout ('step_major' or 'term_major').

        Returns:
            mu: (B, 18) predicted means.
            sigma: (B, 18) predicted standard deviations.
            log_sigma: (B, 18) log standard deviations.
        """
        current_layout = layout if layout is not None else self.input_layout
        x_3d = normalize_to_step_major_3d(
            x,
            layout=current_layout,
            num_steps=self.history_len,
            obs_dim=self.obs_dim,
        )
        feat = self.encoder(x_3d)
        return self.head(feat)

    @torch.no_grad()
    def predict(
        self,
        x: torch.Tensor,
        layout: str | None = None,
    ) -> dict[str, torch.Tensor]:
        """Convenience method returning predictions as a dictionary."""
        self.eval()
        mu, sigma, log_sigma = self.forward(x, layout=layout)
        return {
            "mu": mu,
            "sigma": sigma,
            "log_sigma": log_sigma,
            "lower_68": mu - sigma,
            "upper_68": mu + sigma,
        }
