"""Accumulate per-fold moments without loading full feature matrices."""

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class HeadMoments:
    """Mean and covariance of float64 features and labels for one head."""

    feature_means: np.ndarray
    feature_covariance: np.ndarray
    label_covariance: np.ndarray
    label_mean: float
    label_variance: float


class FoldMoments:
    """Sums over the rows of one fold.

    n, sum x and x'x over ALL rows, and per guess the part of the rows with no label.
    """

    def __init__(self, feature_count: int, head_count: int) -> None:
        self.row_count, self.feature_sums, self.feature_products = (
            0,
            np.zeros(feature_count),
            np.zeros((feature_count, feature_count)),
        )
        self.label_counts, self.label_sums, self.label_squares, self.feature_label_products = (
            np.zeros(head_count),
            np.zeros(head_count),
            np.zeros(head_count),
            np.zeros((feature_count, head_count)),
        )
        self.missing: dict[int, list[Any]] = (
            {}
        )  # guess -> [n, sum x, x'x] over its rows with no label

    def add(self, features: np.ndarray, truths: np.ndarray) -> None:
        """Add aligned float64 features and labels from this fold."""
        has_truth = np.isfinite(truths)
        filled_truths = np.where(has_truth, truths, 0.0)
        self.row_count += len(features)
        self.feature_sums += features.sum(0)
        self.feature_products += features.T @ features
        self.label_counts += has_truth.sum(0)
        self.label_sums += filled_truths.sum(0)
        self.label_squares += (filled_truths * filled_truths).sum(0)
        self.feature_label_products += features.T @ filled_truths
        is_missing = ~has_truth
        heads = np.flatnonzero(is_missing.any(0))
        seen: dict[bytes, tuple[int, np.ndarray, np.ndarray]] = {}
        for head_index in heads:  # guesses with the same missing rows share one product
            key = np.packbits(is_missing[:, head_index]).tobytes()
            if key not in seen:
                missing_features = features[is_missing[:, head_index]]
                seen[key] = (
                    len(missing_features),
                    missing_features.sum(0),
                    missing_features.T @ missing_features,
                )
            missing = self.missing.setdefault(int(head_index), [0, 0.0, 0.0])
            missing_count, missing_sums, missing_products = seen[key]
            missing[0] += missing_count
            missing[1] = missing[1] + missing_sums
            missing[2] = missing[2] + missing_products

    def __iadd__(self, other: "FoldMoments") -> "FoldMoments":
        """Add another fold's sums into this one, in place."""
        self.row_count += other.row_count
        self.feature_sums = self.feature_sums + other.feature_sums
        self.feature_products = self.feature_products + other.feature_products
        self.label_counts, self.label_sums, self.label_squares, self.feature_label_products = (
            self.label_counts + other.label_counts,
            self.label_sums + other.label_sums,
            self.label_squares + other.label_squares,
            self.feature_label_products + other.feature_label_products,
        )
        for head_index, (row_count, feature_sums, feature_products) in other.missing.items():
            missing = self.missing.setdefault(head_index, [0, 0.0, 0.0])
            missing[0] += row_count
            missing[1] = missing[1] + feature_sums
            missing[2] = missing[2] + feature_products
        return self

    def for_head(self, head_index: int) -> HeadMoments:
        """n, mean x, cov x, cov(x, y), mean y, var y over the rows where guess k has a label."""
        row_count, feature_sums, feature_products = (
            self.row_count,
            self.feature_sums,
            self.feature_products,
        )
        if head_index in self.missing:
            missing_count, missing_sums, missing_products = self.missing[head_index]
            row_count, feature_sums, feature_products = (
                row_count - missing_count,
                feature_sums - missing_sums,
                feature_products - missing_products,
            )
        row_count = max(row_count, 1)
        feature_means, label_mean = feature_sums / row_count, self.label_sums[head_index] / max(
            self.label_counts[head_index], 1
        )
        feature_covariance = feature_products / row_count - np.outer(feature_means, feature_means)
        label_covariance = (
            self.feature_label_products[:, head_index] / row_count - feature_means * label_mean
        )
        label_variance = max(
            self.label_squares[head_index] / max(self.label_counts[head_index], 1)
            - label_mean * label_mean,
            0.0,
        )
        return HeadMoments(
            feature_means, feature_covariance, label_covariance, label_mean, label_variance
        )
