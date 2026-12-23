"""Classification and calibration scores for binary predictions."""

import numpy as np
from scipy import stats

from deep.s2.evaluation.rows import finite_rows


def roc_auc_score(truths: np.ndarray, probabilities: np.ndarray) -> np.floating:
    """Return rank-based ROC AUC for aligned labels and scores.

    Boolean truths and floating scores have shape (sample_count,).
    Tied scores contribute half.
    """
    truths = np.asarray(truths, bool)
    ranks = stats.rankdata(probabilities)
    positive_count, negative_count = truths.sum(), (~truths).sum()
    return (ranks[truths].sum() - positive_count * (positive_count + 1) / 2) / (
        positive_count * negative_count
    )


def average_precision_score(truths: np.ndarray, probabilities: np.ndarray) -> float:
    """Average precision at the rank of each positive sample.

    Boolean truths and floating scores have shape (sample_count,).
    """
    truths = np.asarray(truths, bool)[np.argsort(-np.asarray(probabilities), kind="stable")]
    cumulative_hits = np.cumsum(truths)
    return float(np.mean(cumulative_hits[truths] / (np.flatnonzero(truths) + 1)))


def binary(
    truths: np.ndarray, probabilities: np.ndarray, threshold: float = 0.5, bin_count: int = 10
) -> dict[str, float | int | None]:
    """Score the classification and calibration of a binary guess.

    Truths and probabilities are boolean or floating (sample_count,)
    vectors. Non-finite pairs are excluded.
    """
    is_observed = finite_rows(truths, probabilities)
    truths, probabilities = truths[is_observed] > 0.5, np.clip(
        probabilities[is_observed], 1e-7, 1 - 1e-7
    )
    if len(truths) < 3:
        return {"n": int(len(truths))}
    is_predicted_positive = probabilities >= threshold
    true_positives, false_positives = int(np.sum(is_predicted_positive & truths)), int(
        np.sum(is_predicted_positive & ~truths)
    )
    false_negatives, true_negatives = int(np.sum(~is_predicted_positive & truths)), int(
        np.sum(~is_predicted_positive & ~truths)
    )
    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives
        else None
    )
    recall = (
        true_positives / (true_positives + false_negatives)
        if true_positives + false_negatives
        else None
    )
    has_both_classes = truths.any() and (~truths).any()
    bin_edges = np.linspace(0, 1, bin_count + 1)
    bin_indices = np.clip(np.digitize(probabilities, bin_edges) - 1, 0, bin_count - 1)
    expected_calibration_error = sum(
        abs(
            probabilities[bin_indices == bin_index].mean() - truths[bin_indices == bin_index].mean()
        )
        * np.mean(bin_indices == bin_index)
        for bin_index in range(bin_count)
        if np.any(bin_indices == bin_index)
    )
    return {
        "n": int(len(truths)),
        "base_rate": float(truths.mean()),
        "tp": true_positives,
        "fp": false_positives,
        "fn": false_negatives,
        "tn": true_negatives,
        "accuracy": float((true_positives + true_negatives) / len(truths)),
        "precision": precision,
        "recall": recall,
        "f1": (2 * precision * recall / (precision + recall)) if precision and recall else None,
        "false_alarm": (
            false_positives / (false_positives + true_negatives)
            if false_positives + true_negatives
            else None
        ),
        "roc_auc": float(roc_auc_score(truths, probabilities)) if has_both_classes else None,
        "pr_auc": (
            float(average_precision_score(truths, probabilities)) if has_both_classes else None
        ),
        "brier": float(np.mean((probabilities - truths) ** 2)),
        "logloss": float(
            -np.mean(truths * np.log(probabilities) + (~truths) * np.log(1 - probabilities))
        ),
        "ece": float(expected_calibration_error),
    }
