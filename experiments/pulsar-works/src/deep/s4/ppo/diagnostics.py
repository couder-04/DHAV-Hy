"""Summaries for JSON logging of PPO updates."""

from math import ceil, floor, isfinite

import torch
from torch import Tensor

from deep.s4.commands.bands import SPEED_BAND_NAMES


def _linear_quantile(ordered: Tensor, quantile: float) -> float | None:
    """Return one linearly interpolated quantile from a non-empty sorted 1-D tensor."""
    rank = quantile * (ordered.numel() - 1)
    lower = float(ordered[floor(rank)])
    upper = float(ordered[ceil(rank)])
    value = lower if floor(rank) == ceil(rank) else lower + (upper - lower) * (rank % 1)
    return value if isfinite(value) else None


def kl_percentiles(samples: list[Tensor]) -> dict[str, float | None]:
    """Return linearly interpolated KL percentiles across the pre-step minibatch samples."""
    quantiles = {"kl_p50": 0.5, "kl_p90": 0.9, "kl_p99": 0.99, "kl_max": 1.0}
    if not samples:
        return dict.fromkeys(quantiles)
    ordered = torch.cat(samples).sort().values
    ranks = [quantile * (ordered.numel() - 1) for quantile in quantiles.values()]
    indices = [index for rank in ranks for index in (floor(rank), ceil(rank))]
    bounds = ordered[indices].reshape(-1, 2).tolist()
    values = {}
    for name, rank, (lower, upper) in zip(quantiles, ranks, bounds, strict=True):
        value = lower if floor(rank) == ceil(rank) else lower + (upper - lower) * (rank % 1)
        values[name] = value if isfinite(value) else None
    return values


def speed_diagnostics(
    achieved_vx_samples: list[Tensor],
    raw_stick_vx_samples: list[Tensor],
    band_index_samples: list[Tensor],
    *,
    band_names: tuple[str, ...] = SPEED_BAND_NAMES,
) -> dict[str, object]:
    """Return achieved forward speed summaries and raw-stick speed tracking MAE.

    Parameters
    ----------
    achieved_vx_samples : list[Tensor]
        Per-tick float32 (num_envs,) achieved body-frame forward speeds (m/s).
    raw_stick_vx_samples : list[Tensor]
        Per-tick float32 (num_envs,) raw joystick forward commands before S3 limiting (m/s).
    band_index_samples : list[Tensor]
        Per-tick int64 (num_envs,) D77 speed band indices.
    band_names : tuple[str, ...]
        Names matching each band index.
    """
    empty_bands: dict[str, float | None] = dict.fromkeys(band_names)
    if not achieved_vx_samples:
        return {
            "achieved_vx_mean_m_s": None,
            "achieved_vx_p95_m_s": None,
            "achieved_vx_p99_m_s": None,
            "achieved_vx_max_m_s": None,
            "raw_stick_speed_mae_m_s": None,
            "raw_stick_speed_tracking_mae_m_s": empty_bands,
        }
    achieved = torch.cat(achieved_vx_samples).float()
    raw_stick = torch.cat(raw_stick_vx_samples).float()
    bands = torch.cat(band_index_samples).long()
    is_finite = torch.isfinite(achieved) & torch.isfinite(raw_stick)
    if not bool(is_finite.any()):
        return {
            "achieved_vx_mean_m_s": None,
            "achieved_vx_p95_m_s": None,
            "achieved_vx_p99_m_s": None,
            "achieved_vx_max_m_s": None,
            "raw_stick_speed_mae_m_s": None,
            "raw_stick_speed_tracking_mae_m_s": empty_bands,
        }
    valid_achieved = achieved[is_finite]
    valid_error = (valid_achieved - raw_stick[is_finite]).abs()
    valid_bands = bands[is_finite]
    ordered = valid_achieved.sort().values
    per_band: dict[str, float | None] = {}
    for band_index, name in enumerate(band_names):
        band_errors = valid_error[valid_bands == band_index]
        per_band[name] = float(band_errors.mean()) if band_errors.numel() > 0 else None
    return {
        "achieved_vx_mean_m_s": float(valid_achieved.mean()),
        "achieved_vx_p95_m_s": _linear_quantile(ordered, 0.95),
        # Top speed: the highest robot-tick forward speed of the update and its 99th percentile.
        "achieved_vx_p99_m_s": _linear_quantile(ordered, 0.99),
        "achieved_vx_max_m_s": _linear_quantile(ordered, 1.0),
        "raw_stick_speed_mae_m_s": float(valid_error.mean()),
        "raw_stick_speed_tracking_mae_m_s": per_band,
    }


def term_advantage_diagnostics(
    term_advantages: Tensor,
    signed_weights: Tensor,
    mixed_advantages: Tensor,
    term_names: tuple[str, ...],
) -> tuple[dict[str, float], dict[str, float]]:
    """Return per-term advantage variance share and cosine with the mixed advantage.

    Parameters
    ----------
    term_advantages : Tensor
        float (tick_count, num_envs, term_count) per-term GAE advantages.
    signed_weights : Tensor
        float (term_count,) signed weights (+w_k for rewards, -lambda_j for costs).
    mixed_advantages : Tensor
        float (tick_count, num_envs) normalized mixed advantages used in the policy loss.
    term_names : tuple[str, ...]
        Registry names matching the last axis of ``term_advantages``.

    Returns
    -------
    tuple[dict[str, float], dict[str, float]]
        ``(term_advantage_share, term_advantage_cosine)`` keyed by term name.
    """
    with torch.no_grad():
        flat_terms = term_advantages.detach().reshape(-1, len(term_names)).float()
        weighted = flat_terms * signed_weights.detach().to(flat_terms)
        stds = weighted.std(dim=0, correction=0)
        total_std = stds.sum()
        shares = torch.where(
            total_std > 0.0, stds / total_std.clamp_min(1e-12), torch.zeros_like(stds)
        )
        flat_mixed = mixed_advantages.detach().reshape(-1).float()
        mixed_norm = torch.linalg.vector_norm(flat_mixed)
        term_norms = torch.linalg.vector_norm(weighted, dim=0)
        denominator = term_norms * mixed_norm
        dots = (weighted * flat_mixed[:, None]).sum(dim=0)
        cosines = torch.where(
            denominator > 0.0,
            (dots / denominator.clamp_min(1e-12)).clamp(-1.0, 1.0),
            torch.zeros_like(dots),
        )
    return (
        dict(zip(term_names, shares.tolist(), strict=True)),
        dict(zip(term_names, cosines.tolist(), strict=True)),
    )


def environment_health_diagnostics(
    base_height_samples_m: list[Tensor],
    contact_tick_count: Tensor | None,
    contact_total_count: int,
) -> dict[str, float | None]:
    """Return terrain-relative base-height percentiles (m) and contact tick share."""
    diagnostics: dict[str, float | None] = {}
    if base_height_samples_m:
        heights = torch.cat(base_height_samples_m).float()
        finite = heights[torch.isfinite(heights)]
        if finite.numel() > 0:
            ordered = finite.sort().values
            diagnostics["base_height_p05_m"] = _linear_quantile(ordered, 0.05)
            diagnostics["base_height_p50_m"] = _linear_quantile(ordered, 0.50)
        else:
            diagnostics["base_height_p05_m"] = None
            diagnostics["base_height_p50_m"] = None
    if contact_tick_count is not None and contact_total_count > 0:
        diagnostics["contact_tick_share"] = float(contact_tick_count) / contact_total_count
    return diagnostics
