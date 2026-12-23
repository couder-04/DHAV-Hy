"""Paired score differences and episode-bootstrap win rules."""

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from deep.s2.evaluation.rows import Predictions, heads_of_kind

SCORES = ("nll_gain", "r2", "logloss")


class ComparisonRows(Protocol):
    """Aligned truths and episode IDs in the declared head order."""

    Y: np.ndarray
    epi: np.ndarray
    guesses: list[str]
    kinds: list[str]


@dataclass(frozen=True)
class EpisodeResamples:
    """Episode index by sample and multiplicities by draw and episode."""

    indices: np.ndarray
    count: int
    resample_counts: np.ndarray


def compare_predictions(
    candidate: Predictions,
    reference: Predictions,
    bundle: ComparisonRows,
    draw_count: int = 200,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare predictions on the same rows using paired episode bootstrap.

    Candidate and reference hold floating means and sigmas of shape
    (sample_count, continuous_count) in physical units and unitless
    probabilities of shape (sample_count, binary_count). Positive score
    differences favor the candidate. A win requires more than two SEs.
    """
    continuous_heads = heads_of_kind(bundle.kinds, "gauss")
    binary_heads = heads_of_kind(bundle.kinds, "bern")
    episode_ids = np.asarray(bundle.epi)
    unique_episodes, episode_indices = np.unique(episode_ids, return_inverse=True)
    rng = np.random.default_rng(
        seed
    )  # Match the draws used by bootstrap: whole episodes, with replacement
    resample_counts = (
        np.stack(
            [
                np.bincount(
                    rng.choice(len(unique_episodes), len(unique_episodes), replace=True),
                    minlength=len(unique_episodes),
                )
                for _ in range(draw_count)
            ]
        )
        if draw_count
        else np.zeros((0, len(unique_episodes)))
    )
    episodes = EpisodeResamples(episode_indices, len(unique_episodes), resample_counts)
    by_head, skipped = {}, []
    for prediction_index, head_index in enumerate(continuous_heads):
        name, truths = bundle.guesses[head_index], np.asarray(bundle.Y[:, head_index], float)
        has_truth = np.isfinite(truths)
        candidate_mean, reference_mean = _prediction_column(
            candidate, "mu", prediction_index, has_truth, name
        ), _prediction_column(reference, "mu", prediction_index, has_truth, name)
        scores = {
            "kind": "gauss",
            "rows": int(has_truth.sum()),
            "episodes": int(len(np.unique(episode_ids[has_truth]))),
        }
        if "sigma" in candidate and "sigma" in reference:
            candidate_sigma, reference_sigma = _prediction_column(
                candidate, "sigma", prediction_index, has_truth, name
            ), _prediction_column(reference, "sigma", prediction_index, has_truth, name)
            if (candidate_sigma[has_truth] <= 0).any() or (reference_sigma[has_truth] <= 0).any():
                raise ValueError(f"{name}: sigma <= 0")
            candidate_nll = 0.5 * (
                (truths - candidate_mean) / np.where(has_truth, candidate_sigma, 1)
            ) ** 2 + np.log(
                np.where(has_truth, candidate_sigma, 1)
            )  # + 0.5 ln 2pi cancels
            reference_nll = 0.5 * (
                (truths - reference_mean) / np.where(has_truth, reference_sigma, 1)
            ) ** 2 + np.log(np.where(has_truth, reference_sigma, 1))
            scores["nll_gain"] = _loss_difference(
                reference_nll,
                candidate_nll,
                has_truth,
                episodes,
                reported_offset=0.5 * np.log(2 * np.pi),
            )
        else:
            skipped.append((name, "nll_gain"))
        scores["r2"] = _r2_difference(truths, candidate_mean, reference_mean, has_truth, episodes)
        by_head[name] = scores
    if "p" in candidate and "p" in reference:
        for prediction_index, head_index in enumerate(binary_heads):
            name, truths = bundle.guesses[head_index], np.asarray(bundle.Y[:, head_index], float)
            has_truth = np.isfinite(truths)
            candidate_probability, reference_probability = _prediction_column(
                candidate, "p", prediction_index, has_truth, name
            ), _prediction_column(reference, "p", prediction_index, has_truth, name)
            if (
                (candidate_probability[has_truth] < 0)
                | (candidate_probability[has_truth] > 1)
                | (reference_probability[has_truth] < 0)
                | (reference_probability[has_truth] > 1)
            ).any():
                raise ValueError(f"{name}: p outside [0, 1]")
            is_positive = truths > 0.5
            scores = {
                "kind": "bern",
                "rows": int(has_truth.sum()),
                "episodes": int(len(np.unique(episode_ids[has_truth]))),
            }
            scores["logloss"] = _loss_difference(
                _binary_loss(reference_probability, is_positive),
                _binary_loss(candidate_probability, is_positive),
                has_truth,
                episodes,
            )
            by_head[name] = scores
    else:
        skipped += [(bundle.guesses[head_index], "logloss") for head_index in binary_heads]
    tallies = {
        score: {
            verdict: sum(
                head[score]["verdict"] == verdict for head in by_head.values() if score in head
            )
            for verdict in ("A", "tie", "B")
        }
        for score in SCORES
    }
    legacy = {
        name: value["r2"] for name, value in by_head.items() if "r2" in value
    }  # The paired plot reads the original R² schema.
    return {
        "per_head": by_head,
        "tallies": tallies,
        "skipped": skipped,
        "bootstrap": {"B": int(draw_count), "seed": seed},
        "per_guess": legacy,
        "tally": tallies["r2"],
    }


def _prediction_column(
    predictions: Predictions, key: str, prediction_index: int, has_truth: np.ndarray, name: str
) -> np.ndarray:
    values = np.asarray(predictions[key][:, prediction_index], float)
    if not np.isfinite(values[has_truth]).all():
        raise ValueError(
            f"{name}: non-finite {key} on {int((~np.isfinite(values[has_truth])).sum())} rows"
            " with a truth"
        )
    return values


def _verdict(estimate: float | None, standard_error: float | None) -> str:
    if estimate is None or standard_error is None:
        return "tie"
    return (
        "A"
        if estimate > 2 * standard_error + 1e-12
        else "B" if estimate < -2 * standard_error - 1e-12 else "tie"
    )


def _bootstrap_result(
    estimate: float | None, estimates: np.ndarray, scored_episodes: int, scored_rows: int
) -> dict[str, Any]:
    estimates = estimates[np.isfinite(estimates)]
    # One episode: every resample holds the same episode, so SE = 0 by construction. That is not
    # evidence, so there is no SE and the result is a tie.
    if estimate is None or not np.isfinite(estimate) or not len(estimates) or scored_episodes < 2:
        return {
            "est": None if estimate is None or not np.isfinite(estimate) else float(estimate),
            "se": None,
            "lo": None,
            "hi": None,
            "episodes": scored_episodes,
            "rows": scored_rows,
            "verdict": "tie",
        }
    standard_error = float(estimates.std())
    return {
        "est": float(estimate),
        "se": standard_error,
        "lo": float(np.percentile(estimates, 2.5)),
        "hi": float(np.percentile(estimates, 97.5)),
        "episodes": scored_episodes,
        "rows": scored_rows,
        "verdict": _verdict(float(estimate), standard_error),
    }


def _loss_difference(
    reference_loss: np.ndarray,
    candidate_loss: np.ndarray,
    has_truth: np.ndarray,
    episodes: EpisodeResamples,
    reported_offset: float = 0.0,
) -> dict[str, Any]:
    loss_difference = np.where(has_truth, reference_loss - candidate_loss, 0.0)
    episode_sums, episode_rows = np.bincount(
        episodes.indices, loss_difference, episodes.count
    ), np.bincount(episodes.indices, has_truth.astype(float), episodes.count)
    estimate = episode_sums.sum() / episode_rows.sum() if episode_rows.sum() else None
    with np.errstate(invalid="ignore", divide="ignore"):
        estimates = (episodes.resample_counts @ episode_sums) / (
            episodes.resample_counts @ episode_rows
        )
    result = _bootstrap_result(
        estimate, estimates, int((episode_rows > 0).sum()), int(episode_rows.sum())
    )
    result["a"], result["b"] = [
        (
            float(np.where(has_truth, loss, 0).sum() / episode_rows.sum() + reported_offset)
            if episode_rows.sum()
            else None
        )
        for loss in (candidate_loss, reference_loss)
    ]
    return result


def _r2_difference(
    truths: np.ndarray,
    candidate_mean: np.ndarray,
    reference_mean: np.ndarray,
    has_truth: np.ndarray,
    episodes: EpisodeResamples,
) -> dict[str, Any]:
    centered_truths = np.where(
        has_truth, truths - (truths[has_truth].mean() if has_truth.any() else 0.0), 0.0
    )
    weights = has_truth.astype(float)
    sums = [
        np.bincount(episodes.indices, values, episodes.count)
        for values in (
            weights,
            centered_truths,
            centered_truths**2,
            np.where(has_truth, (candidate_mean - truths) ** 2, 0),
            np.where(has_truth, (reference_mean - truths) ** 2, 0),
        )
    ]
    episode_totals = np.stack(sums)  # (5, episodes)

    def r2_scores(
        totals: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:  # t: (5, ...) -> R2_A, R2_B (NaN where var too small)
        with np.errstate(invalid="ignore", divide="ignore"):
            variance = totals[2] / totals[0] - (totals[1] / totals[0]) ** 2
            has_variance = variance > 1e-12
            return np.where(has_variance, 1 - totals[3] / totals[0] / variance, np.nan), np.where(
                has_variance, 1 - totals[4] / totals[0] / variance, np.nan
            )

    candidate_r2, reference_r2 = r2_scores(episode_totals.sum(1))
    estimate = (
        float(candidate_r2 - reference_r2) if np.isfinite(candidate_r2 - reference_r2) else None
    )
    candidate_resamples, reference_resamples = r2_scores(
        episode_totals @ episodes.resample_counts.T
    )
    result = _bootstrap_result(
        estimate,
        candidate_resamples - reference_resamples,
        int((sums[0] > 0).sum()),
        int(sums[0].sum()),
    )
    result["a"], result["b"] = [
        float(value) if np.isfinite(value) else None for value in (candidate_r2, reference_r2)
    ]
    return result


def _binary_loss(probabilities: np.ndarray, is_positive: np.ndarray) -> np.ndarray:
    return -np.log(
        np.where(
            is_positive,
            np.clip(probabilities, 1e-7, 1 - 1e-7),
            1 - np.clip(probabilities, 1e-7, 1 - 1e-7),
        )
    )
