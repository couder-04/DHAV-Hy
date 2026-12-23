"""Gaussian NLL loss and evaluation metrics for Stage 2 Guesser.

Loss definition:
  sum_k [ (y_k - mu_k)^2 / (2 * sigma_k^2) + log(sigma_k) ]

Metrics:
  - Root Mean Squared Error (RMSE)
  - Mean Absolute Error (MAE)
  - Coefficient of determination (R^2)
  - 1-sigma empirical coverage (~68% calibration check)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import numpy as np


def gaussian_nll_loss(
    mu: torch.Tensor,
    sigma: torch.Tensor,
    target: torch.Tensor,
    log_sigma: torch.Tensor | None = None,
    reduction: str = "mean",
    target_reduction: str = "sum",
) -> torch.Tensor:
    """Computes Gaussian Negative Log-Likelihood loss for heteroscedastic regression.

    L_i = sum_k [ (y_{i,k} - mu_{i,k})^2 / (2 * sigma_{i,k}^2) + log(sigma_{i,k}) ]

    Args:
        mu: Predicted mean tensor of shape (B, K) or (B, ..., K).
        sigma: Predicted standard deviation tensor of shape (B, K) or (B, ..., K) (> 0).
        target: Ground truth target tensor of shape (B, K) or (B, ..., K).
        log_sigma: Optional precomputed log(sigma) for increased numerical stability.
        reduction: 'mean' (average over batch dimension), 'sum', or 'none'.
        target_reduction: 'sum' (sum over targets k, matching specification) or 'mean'.

    Returns:
        Scalar loss tensor if reduction in ['mean', 'sum'], else tensor of shape (B,).
    """
    if log_sigma is None:
        log_sigma = torch.log(sigma)

    # Numerically stable formulation: (y - mu)^2 / (2 * sigma^2) = 0.5 * (y - mu)^2 * exp(-2 * log_sigma)
    sq_err = (target - mu) ** 2
    per_element_nll = 0.5 * sq_err * torch.exp(-2.0 * log_sigma) + log_sigma

    if target_reduction == "sum":
        sample_nll = per_element_nll.sum(dim=-1)
    elif target_reduction == "mean":
        sample_nll = per_element_nll.mean(dim=-1)
    elif target_reduction == "none":
        return per_element_nll
    else:
        raise ValueError(f"Unknown target_reduction: {target_reduction}")

    if reduction == "mean":
        return sample_nll.mean()
    elif reduction == "sum":
        return sample_nll.sum()
    elif reduction == "none":
        return sample_nll
    else:
        raise ValueError(f"Unknown reduction: {reduction}")


class GaussianNLLLoss(nn.Module):
    """PyTorch loss module wrapping heteroscedastic Gaussian NLL loss."""

    def __init__(self, reduction: str = "mean", target_reduction: str = "sum"):
        super().__init__()
        self.reduction = reduction
        self.target_reduction = target_reduction

    def forward(
        self,
        mu: torch.Tensor,
        sigma: torch.Tensor,
        target: torch.Tensor,
        log_sigma: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return gaussian_nll_loss(
            mu=mu,
            sigma=sigma,
            target=target,
            log_sigma=log_sigma,
            reduction=self.reduction,
            target_reduction=self.target_reduction,
        )


@torch.no_grad()
def compute_metrics(
    mu: torch.Tensor | np.ndarray,
    sigma: torch.Tensor | np.ndarray,
    target: torch.Tensor | np.ndarray,
    target_names: list[str] | None = None,
) -> dict[str, dict[str, float]]:
    """Computes RMSE, MAE, R^2, and empirical 1-sigma coverage (68% calibration check).

    Args:
        mu: Predicted mean, shape (N, K).
        sigma: Predicted std, shape (N, K).
        target: True labels, shape (N, K).
        target_names: Optional list of K target names.

    Returns:
        Dictionary mapping target_name -> dict(rmse, mae, r2, coverage_68).
    """
    if isinstance(mu, torch.Tensor):
        mu = mu.detach().cpu().numpy()
    if isinstance(sigma, torch.Tensor):
        sigma = sigma.detach().cpu().numpy()
    if isinstance(target, torch.Tensor):
        target = target.detach().cpu().numpy()

    n_samples, n_targets = target.shape
    if target_names is None:
        target_names = [f"target_{i}" for i in range(n_targets)]

    metrics: dict[str, dict[str, float]] = {}

    for k, name in enumerate(target_names):
        y_true = target[:, k]
        y_pred = mu[:, k]
        s_pred = sigma[:, k]

        diff = y_true - y_pred
        rmse = float(np.sqrt(np.mean(diff ** 2)))
        mae = float(np.mean(np.abs(diff)))

        # R^2 calculation
        ss_res = float(np.sum(diff ** 2))
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        if ss_tot > 1e-12:
            r2 = float(1.0 - (ss_res / ss_tot))
        else:
            r2 = 1.0 if ss_res < 1e-12 else 0.0

        # 68% coverage check: proportion of y_true in [mu - sigma, mu + sigma]
        in_band = (y_true >= (y_pred - s_pred)) & (y_true <= (y_pred + s_pred))
        coverage_68 = float(np.mean(in_band.astype(np.float64)) * 100.0)

        metrics[name] = {
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
            "coverage_68": coverage_68,
        }

    return metrics
