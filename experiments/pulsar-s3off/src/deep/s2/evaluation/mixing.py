"""Dependence, distribution shift and episode bootstrap statistics."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class MixingColumns:
    """Names of the columns in the aligned error and truth matrices."""

    guess_names: Sequence[str]
    truth_names: Sequence[str]


def mutual_info(first_values: np.ndarray, second_values: np.ndarray, bin_count: int = 20) -> float:
    """Measure mutual information in nats on quantile histogram bins.

    Inputs are aligned floating (sample_count,) vectors.
    """
    first_edges = np.unique(np.quantile(first_values, np.linspace(0, 1, bin_count + 1)))
    second_edges = np.unique(np.quantile(second_values, np.linspace(0, 1, bin_count + 1)))
    if len(first_edges) < 3 or len(second_edges) < 3:
        return 0.0
    counts, _, _ = np.histogram2d(first_values, second_values, bins=[first_edges, second_edges])
    joint_mass = counts / counts.sum()
    first_mass, second_mass = joint_mass.sum(1, keepdims=True), joint_mass.sum(0, keepdims=True)
    has_mass = joint_mass > 0
    return float(
        np.sum(
            joint_mass[has_mass]
            * np.log(joint_mass[has_mass] / (first_mass @ second_mass)[has_mass])
        )
    )


def mixing(
    errors: np.ndarray,
    truths: np.ndarray,
    columns: MixingColumns,
    *,
    max_rows: int = 200000,
    seed: int = 0,
) -> dict[str, Any]:
    """Measure dependence between errors and true world parameters.

    Errors and truths are floating arrays (sample_count, guess_count)
    and (sample_count, truth_count), in the associated target units.
    Columns identifies the guess and world parameter names in order.
    """
    guess_names, truth_names = columns.guess_names, columns.truth_names
    is_observed = np.all(np.isfinite(errors), 1) & np.all(np.isfinite(truths), 1)
    errors, truths = errors[is_observed], truths[is_observed]
    if len(errors) > max_rows:
        selected_rows = np.random.default_rng(seed).choice(len(errors), max_rows, replace=False)
        errors, truths = errors[selected_rows], truths[selected_rows]
    scores = {
        "n": int(len(errors)),
        "names": guess_names,
        "truth_names": truth_names,
        "error_cov": np.cov(errors, rowvar=False).tolist(),
        "error_corr": _correlation_matrix(errors).tolist(),
        "truth_corr": _correlation_matrix(truths).tolist(),
    }
    partial_correlations, mutual_information = {}, {}
    for guess_index, guess_name in enumerate(guess_names):
        partial_correlations[guess_name], mutual_information[guess_name] = {}, {}
        for truth_index, truth_name in enumerate(truth_names):
            partial_correlations[guess_name][truth_name] = partial_corr(
                errors[:, guess_index],
                truths[:, truth_index],
                np.delete(truths, truth_index, axis=1),
            )
            mutual_information[guess_name][truth_name] = mutual_info(
                truths[:, truth_index], errors[:, guess_index]
            )
    scores["partial_corr_error_vs_truth"], scores["mutual_info_error_vs_truth"] = (
        partial_correlations,
        mutual_information,
    )
    return scores


def _correlation_matrix(values: np.ndarray) -> np.ndarray:
    scales = values.std(0)
    scales[scales < 1e-12] = np.inf
    standardized_values = (values - values.mean(0)) / scales
    return (standardized_values.T @ standardized_values) / len(values)


def partial_corr(
    first_values: np.ndarray, second_values: np.ndarray, controls: np.ndarray
) -> float | None:
    """Correlate two vectors after regressing out the control columns.

    Inputs are floating (sample_count,) vectors and a floating design
    of shape (sample_count, control_count).
    """
    design = np.c_[np.ones(len(first_values)), controls]
    first_residuals = first_values - design @ np.linalg.lstsq(design, first_values, rcond=None)[0]
    second_residuals = (
        second_values - design @ np.linalg.lstsq(design, second_values, rcond=None)[0]
    )
    if first_residuals.std() < 1e-12 or second_residuals.std() < 1e-12:
        return None
    return float(np.corrcoef(first_residuals, second_residuals)[0, 1])


def mahalanobis(errors: np.ndarray, sigmas: np.ndarray | None = None) -> dict[str, int | float]:
    """Summarize squared Mahalanobis distances against chi-square cutoffs.

    Errors and optional sigmas are floating (sample_count, head_count)
    arrays in target units. With sigmas omitted, use the empirical
    error covariance.
    """
    is_observed = np.all(np.isfinite(errors), 1)
    errors = errors[is_observed]
    head_count = errors.shape[1]
    if sigmas is None:
        precision_matrix = np.linalg.pinv(np.cov(errors, rowvar=False))
        squared_distances = np.einsum("ni,ij,nj->n", errors, precision_matrix, errors)
    else:
        squared_distances = np.sum((errors / np.maximum(sigmas[is_observed], 1e-9)) ** 2, 1)
    cutoff_68, cutoff_95 = stats.chi2.ppf(0.68, head_count), stats.chi2.ppf(0.95, head_count)
    return {
        "K": head_count,
        "mean_d2": float(squared_distances.mean()),
        "expected_mean": head_count,
        "inside_68": float(np.mean(squared_distances <= cutoff_68)),
        "inside_95": float(np.mean(squared_distances <= cutoff_95)),
    }


def shift(
    reference_features: np.ndarray,
    shifted_features: np.ndarray,
    bin_count: int = 30,
    max_columns: int = 2000,
) -> dict[str, float | int]:
    """Measure histogram Jensen-Shannon and KL shifts in nats.

    Inputs are floating (sample_count, feature_count) arrays aligned
    by feature. Sample counts may differ.
    """
    js_divergences, kl_divergences = [], []
    for column_index in range(min(reference_features.shape[1], max_columns)):
        reference, shifted = reference_features[:, column_index], shifted_features[:, column_index]
        lower, upper = np.nanpercentile(np.r_[reference, shifted], [0.5, 99.5])
        if upper - lower < 1e-12:
            continue
        reference_mass, _ = np.histogram(reference, bin_count, (lower, upper))
        shifted_mass, _ = np.histogram(shifted, bin_count, (lower, upper))
        reference_mass, shifted_mass = (reference_mass + 1e-6) / (
            reference_mass.sum() + 1e-6 * bin_count
        ), (shifted_mass + 1e-6) / (shifted_mass.sum() + 1e-6 * bin_count)
        mixture_mass = 0.5 * (reference_mass + shifted_mass)
        js_divergences.append(
            0.5 * np.sum(reference_mass * np.log(reference_mass / mixture_mass))
            + 0.5 * np.sum(shifted_mass * np.log(shifted_mass / mixture_mass))
        )
        kl_divergences.append(np.sum(shifted_mass * np.log(shifted_mass / reference_mass)))
    js_divergences, kl_divergences = np.array(js_divergences), np.array(kl_divergences)
    return {
        "js_mean": float(js_divergences.mean()),
        "js_max": float(js_divergences.max()),
        "kl_mean": float(kl_divergences.mean()),
        "kl_max": float(kl_divergences.max()),
        "columns": int(len(js_divergences)),
    }


def bootstrap(
    statistic: Callable[[np.ndarray], float | None],
    episode_ids: np.ndarray,
    draw_count: int = 200,
    seed: int = 0,
) -> dict[str, Any]:
    """Resample whole episodes and report the estimate, SE and 95% CI.

    Each integer ID identifies the episode of one sample. The
    statistic accepts integer row indices in resampled episode order.
    """
    unique_ids = np.unique(episode_ids)
    episode_rows = {
        episode_id: np.flatnonzero(episode_ids == episode_id) for episode_id in unique_ids
    }
    rng = np.random.default_rng(seed)
    estimate = statistic(np.arange(len(episode_ids)))
    estimates = []
    for _ in range(draw_count):
        sampled_ids = rng.choice(unique_ids, len(unique_ids), replace=True)
        value = statistic(np.concatenate([episode_rows[episode_id] for episode_id in sampled_ids]))
        if value is not None and np.isfinite(value):
            estimates.append(value)
    estimates = np.array(estimates)
    if not len(estimates) or estimate is None:
        return {
            "est": estimate,
            "se": None,
            "lo": None,
            "hi": None,
            "episodes": int(len(unique_ids)),
        }
    return {
        "est": float(estimate),
        "se": float(estimates.std()),
        "lo": float(np.percentile(estimates, 2.5)),
        "hi": float(np.percentile(estimates, 97.5)),
        "episodes": int(len(unique_ids)),
    }
