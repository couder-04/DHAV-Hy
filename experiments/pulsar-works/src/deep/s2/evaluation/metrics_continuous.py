"""Scores for continuous predictions and episode response times."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats

from deep.s2.evaluation.calibration import calibration_curve, kl_hist_vs_normal
from deep.s2.evaluation.rows import finite_rows

Z68, Z95 = 1.0, 1.959964


@dataclass(frozen=True)
class SettlingThresholds:
    """Target-unit tolerances for jumps and recovery."""

    error_tolerance: float
    jump_threshold: float


def continuous(
    truths: np.ndarray,
    means: np.ndarray,
    sigmas: np.ndarray,
    prior: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Score one amount guess and its uncertainty.

    Parameters
    ----------
    truths, means, sigmas : np.ndarray
        Floating (sample_count,) vectors in the target's physical units.
    prior : tuple of float, optional
        Mean and standard deviation of training labels in those units.
    """
    is_observed = finite_rows(truths, means, sigmas)
    truths, means, sigmas = (
        truths[is_observed],
        means[is_observed],
        np.maximum(sigmas[is_observed], 1e-9),
    )
    if len(truths) < 3:
        return {"n": int(len(truths))}
    errors = means - truths
    truth_variance = truths.var()
    standardized_errors = errors / sigmas
    absolute_errors = np.abs(errors)
    scores = {
        "n": int(len(truths)),
        "rmse": float(np.sqrt((errors**2).mean())),
        "mae": float(absolute_errors.mean()),
        "bias": float(errors.mean()),
        "r2": float(1 - (errors**2).mean() / truth_variance) if truth_variance > 1e-12 else None,
        "pearson": (
            float(np.corrcoef(truths, means)[0, 1])
            if truth_variance > 1e-12 and means.std() > 1e-12
            else None
        ),
        "spearman": (
            float(stats.spearmanr(truths, means)[0])  # pyright: ignore[reportArgumentType]
            if truth_variance > 1e-12 and means.std() > 1e-12
            else None
        ),
        "err_p50": float(np.percentile(absolute_errors, 50)),
        "err_p90": float(np.percentile(absolute_errors, 90)),
        "err_p99": float(np.percentile(absolute_errors, 99)),
        "err_max": float(absolute_errors.max()),
        "nll": float(
            np.mean(0.5 * standardized_errors**2 + np.log(sigmas) + 0.5 * np.log(2 * np.pi))
        ),
        "z_mean": float(standardized_errors.mean()),
        "z_var": float(standardized_errors.var()),
        "cover_1sigma": float(np.mean(np.abs(standardized_errors) <= Z68)),
        "cover_2sigma": float(np.mean(np.abs(standardized_errors) <= Z95)),
        "crps": float(np.mean(crps_gauss(truths, means, sigmas))),
        "sharpness": float(sigmas.mean()),
        "calib_c": float(np.sqrt(np.mean(standardized_errors**2))),
        "kl_z_vs_normal": kl_hist_vs_normal(standardized_errors),
        "wasserstein_mu_vs_y": float(stats.wasserstein_distance(means, truths)),
        "calibration_curve": calibration_curve(standardized_errors),
    }
    if prior is not None:
        prior_mean, prior_sigma = prior
        prior_sigma = max(prior_sigma, 1e-9)
        relative_entropy = (
            np.log(prior_sigma / sigmas)
            + (sigmas**2 + (means - prior_mean) ** 2) / (2 * prior_sigma**2)
            - 0.5
        )
        scores["kl_posterior_vs_prior"] = float(
            relative_entropy.mean()
        )  # information gained, nats per sample
    return scores


def crps_gauss(truths: np.ndarray, means: np.ndarray, sigmas: np.ndarray) -> np.ndarray:
    """Return Gaussian CRPS for each floating sample, in target units."""
    standardized_residual = (truths - means) / sigmas
    return sigmas * (
        standardized_residual * (2 * stats.norm.cdf(standardized_residual) - 1)
        + 2 * stats.norm.pdf(standardized_residual)
        - 1 / np.sqrt(np.pi)
    )


def settle_time(
    truths: np.ndarray,
    means: np.ndarray,
    times_s: np.ndarray,
    episode_ids: np.ndarray,
    options: SettlingThresholds,
) -> dict[str, int | float | None]:
    """Measure elapsed seconds from a truth jump until prediction recovers.

    Truths and means are floating (sample_count,) vectors in target
    units. Each row has a floating time in seconds and an integer
    episode ID.
    """
    delays_s = []
    error_tolerance, jump_threshold = options.error_tolerance, options.jump_threshold
    for episode_id in np.unique(episode_ids):
        is_episode = episode_ids == episode_id
        episode_truths, episode_means, episode_times_s = (
            truths[is_episode],
            means[is_episode],
            times_s[is_episode],
        )
        for jump_index in np.flatnonzero(np.abs(np.diff(episode_truths)) > jump_threshold) + 1:
            settled_offsets = np.flatnonzero(
                np.abs(episode_means[jump_index:] - episode_truths[jump_index:]) < error_tolerance
            )
            delays_s.append(
                float(
                    episode_times_s[jump_index + settled_offsets[0]] - episode_times_s[jump_index]
                )
                if len(settled_offsets)
                else np.nan
            )
    delays_s = np.array(delays_s)
    return {
        "changes": int(len(delays_s)),
        "settled": int(np.sum(np.isfinite(delays_s))),
        "median_s": float(np.nanmedian(delays_s)) if np.isfinite(delays_s).any() else None,
        "p90_s": float(np.nanpercentile(delays_s, 90)) if np.isfinite(delays_s).any() else None,
    }


def detection_delay(
    truths: np.ndarray,
    probabilities: np.ndarray,
    times_s: np.ndarray,
    episode_ids: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, int | float | None]:
    """Measure seconds to first threshold crossing in each positive event.

    Truths and probabilities are boolean or floating (sample_count,)
    vectors. Floating times in seconds and integer episode IDs align
    with the same rows.
    """
    delays_s, miss_count = [], 0
    for episode_id in np.unique(episode_ids):
        is_episode = episode_ids == episode_id
        is_positive, episode_probabilities, episode_times_s = (
            truths[is_episode] > 0.5,
            probabilities[is_episode],
            times_s[is_episode],
        )
        starts = np.flatnonzero(is_positive & ~np.r_[False, is_positive[:-1]])
        for start_index in starts:
            end_index = (
                start_index + np.argmax(~is_positive[start_index:])
                if (~is_positive[start_index:]).any()
                else len(is_positive)
            )
            hit_offsets = np.flatnonzero(episode_probabilities[start_index:end_index] >= threshold)
            if len(hit_offsets):
                delays_s.append(
                    float(
                        episode_times_s[start_index + hit_offsets[0]] - episode_times_s[start_index]
                    )
                )
            else:
                miss_count += 1
    return {
        "events": len(delays_s) + miss_count,
        "missed": miss_count,
        "median_s": float(np.median(delays_s)) if delays_s else None,
    }


def lag(
    truths: np.ndarray, means: np.ndarray, episode_ids: np.ndarray, max_lag_ticks: int = 25
) -> dict[str, int | float | None]:
    """Find the lag in ticks that maximizes correlation of changes.

    Floating truths and means share target units and (sample_count,)
    shape with the integer episode IDs.
    """
    best_lags_ticks = []
    for episode_id in np.unique(episode_ids):
        is_valid = (
            (episode_ids == episode_id) & np.isfinite(truths) & np.isfinite(means)
        )  # labels may be NaN (undefined use_*)
        truth_changes, mean_changes = np.diff(truths[is_valid]), np.diff(means[is_valid])
        if (
            len(truth_changes) < 2 * max_lag_ticks
            or truth_changes.std() < 1e-12
            or mean_changes.std() < 1e-12
        ):
            continue
        correlations = [
            np.corrcoef(truth_changes[: len(truth_changes) - lag_ticks], mean_changes[lag_ticks:])[
                0, 1
            ]
            for lag_ticks in range(max_lag_ticks)
        ]
        if np.all(np.isnan(correlations)):
            continue
        best_lags_ticks.append(int(np.nanargmax(correlations)))
    return {
        "episodes": len(best_lags_ticks),
        "median_ticks": float(np.median(best_lags_ticks)) if best_lags_ticks else None,
    }


def r2(truths: np.ndarray, means: np.ndarray) -> float | None:
    """Return R² for finite pairs of floating truths and means."""
    is_observed = finite_rows(truths, means)
    truths, means = truths[is_observed], means[is_observed]
    truth_variance = truths.var()
    return (
        float(1 - ((means - truths) ** 2).mean() / truth_variance)
        if truth_variance > 1e-12
        else None
    )


def r2_se_formula(r2_value: float, episode_count: int) -> float:
    """Approximate the standard error of R² from the episode count."""
    return float(np.sqrt(4 * r2_value * (1 - r2_value) ** 2 / episode_count))
