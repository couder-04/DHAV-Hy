"""Accumulate and solve streamed ridge normal equations over a lambda grid."""

import hashlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
from scipy.linalg import eigh
from scipy.linalg.blas import get_blas_funcs

from deep.standard_report.episode_source import Episode
from deep.standard_report.ridge_features import GAUSS, TRAIN_STRIDE, FeatureBatch

LAMBDAS = np.array([1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6])
SYMMETRIC_RANK_UPDATE = cast("Callable[..., np.ndarray]", get_blas_funcs("syrk", dtype=np.float64))


@dataclass(frozen=True)
class MaskGroup:
    """Gaussian columns sharing one finite-label mask and train count."""

    columns: tuple[int, ...]
    is_subtracting_missing: bool
    count: int


class MaskGroups:
    """Find Gaussian heads with identical supervision on stride-4 train rows."""

    def __init__(self) -> None:
        self.digests = [hashlib.sha256() for _ in GAUSS]
        self.counts = np.zeros(len(GAUSS), np.int64)
        self.rows = 0

    def update(self, episode: Episode, labels: np.ndarray) -> None:
        """Hash each head's mask and count its finite labels during the scaler pass."""
        stride_labels = labels[::TRAIN_STRIDE, GAUSS][episode.is_supervised[::TRAIN_STRIDE]]
        is_finite = np.isfinite(stride_labels)
        self.rows += len(is_finite)
        self.counts += is_finite.sum(0)
        for digest, mask in zip(self.digests, is_finite.T, strict=True):
            digest.update(np.packbits(mask))

    def groups(self) -> list[MaskGroup]:
        """Group heads with labels; subtract missing rows from the total when that is cheaper."""
        grouped: dict[bytes, list[int]] = {}
        for index, digest in enumerate(self.digests):
            if self.counts[index]:
                grouped.setdefault(digest.digest(), []).append(index)
        return [
            MaskGroup(
                tuple(columns),
                2 * self.counts[columns[0]] > self.rows,
                int(self.counts[columns[0]]),
            )
            for columns in grouped.values()
        ]


@dataclass
class NormalEquations:
    """Lower-triangular float64 Gram matrices per mask group and cross-products.

    Attributes
    ----------
    total : ndarray
        (width, width) Gram of all rows (used by subtracting groups).
    grams : ndarray
        (width, width, group_count) Gram per mask group.
    cross : ndarray
        (width, gauss_head_count) features^T labels with missing labels as 0.
    """

    groups: list[MaskGroup]
    total: np.ndarray
    grams: np.ndarray
    cross: np.ndarray

    @classmethod
    def empty(cls, groups: list[MaskGroup], width: int) -> "NormalEquations":
        """Allocate zeroed equations for ``width`` features including the intercept."""
        return cls(
            groups,
            np.zeros((width, width), order="F"),
            np.zeros((width, width, len(groups)), order="F"),
            np.zeros((width, len(GAUSS))),
        )

    def update(self, features: np.ndarray, labels: np.ndarray) -> None:
        """Add one batch with one symmetric rank-k update per distinct mask."""
        matrix = np.asarray(features.T, dtype=np.float64, order="F")
        if any(group.is_subtracting_missing for group in self.groups):
            self.total = SYMMETRIC_RANK_UPDATE(
                1.0, matrix, beta=1.0, c=self.total, lower=1, overwrite_c=1
            )
        gaussian = labels[:, GAUSS].astype(np.float64)
        for index, group in enumerate(self.groups):
            is_known = np.isfinite(gaussian[:, group.columns[0]])
            restricted = matrix[:, ~is_known if group.is_subtracting_missing else is_known]
            if restricted.shape[1]:
                self.grams[:, :, index] = SYMMETRIC_RANK_UPDATE(
                    1.0, restricted, beta=1.0, c=self.grams[:, :, index], lower=1, overwrite_c=1
                )
            for column in group.columns:
                if not np.array_equal(is_known, np.isfinite(gaussian[:, column])):
                    raise ValueError("Gaussian heads in the same mask group have different rows")
            self.cross[:, group.columns] += matrix @ np.nan_to_num(
                gaussian[:, group.columns], nan=0.0, posinf=0.0, neginf=0.0
            )

    def save(self, prefix: Path) -> Path:
        """Write the arrays next to ``prefix`` for a later reduction; return ``prefix``."""
        np.save(prefix.with_suffix(".total.npy"), self.total)
        np.save(prefix.with_suffix(".gram.npy"), self.grams)
        np.save(prefix.with_suffix(".cross.npy"), self.cross)
        return prefix

    def add(self, prefix: Path) -> None:
        """Add one worker's saved arrays (memory-mapped)."""
        self.total += np.load(prefix.with_suffix(".total.npy"), mmap_mode="r")
        self.grams += np.load(prefix.with_suffix(".gram.npy"), mmap_mode="r")
        self.cross += np.load(prefix.with_suffix(".cross.npy"), mmap_mode="r")


def fit_grid(equations: NormalEquations) -> np.ndarray:
    """Solve sum-of-squares ridge with an unpenalized intercept for every lambda.

    Returns
    -------
    ndarray
        Float64 (width, gauss_head_count, lambda_count) weights, NaN for heads
        without train labels.
    """
    width = len(equations.total)
    coefficients = np.full((width, len(GAUSS), len(LAMBDAS)), np.nan)
    for index, group in enumerate(equations.groups):
        gram = equations.grams[:, :, index]
        if group.is_subtracting_missing:
            gram = equations.total - gram
        feature_mean = gram[-1, :-1] / group.count
        label_mean = equations.cross[-1, group.columns] / group.count
        centered_gram = gram[:-1, :-1] - group.count * np.outer(feature_mean, feature_mean)
        centered_cross = equations.cross[:-1, group.columns] - group.count * np.outer(
            feature_mean, label_mean
        )
        eigenvalues, vectors = eigh(centered_gram, lower=True, check_finite=False)
        projected = vectors.T @ centered_cross
        penalties = np.maximum(eigenvalues, 0)[:, None, None] + LAMBDAS[None, None, :]
        weights = projected[:, :, None] / penalties
        weights = (vectors @ weights.reshape(width - 1, -1)).reshape(
            width - 1, len(group.columns), -1
        )
        coefficients[:-1, group.columns, :] = weights
        coefficients[-1, group.columns, :] = label_mean[:, None] - np.einsum(
            "i,ijk->jk", feature_mean, weights
        )
    return coefficients


def tune(
    grid: np.ndarray, validation_batches: Iterable[FeatureBatch]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pick per-head lambda by val_fit MSE.

    Returns
    -------
    tuple of ndarray
        Float32 (width, gauss_head_count) picked weights, (gauss_head_count,)
        val_fit RMS, val_fit counts and picked lambda (NaN without rows).
    """
    width, head_count, lambda_count = grid.shape
    squared_error = np.zeros((head_count, lambda_count))
    counts = np.zeros(head_count, np.int64)
    flat_grid = np.ascontiguousarray(grid.reshape(width, -1), dtype=np.float32)
    for features, labels in validation_batches:
        truth = labels[:, GAUSS]
        predictions = (features @ flat_grid).reshape(-1, head_count, lambda_count)
        is_observed = np.isfinite(truth) & np.isfinite(predictions[:, :, 0])
        errors = np.where(is_observed[:, :, None], predictions - truth[:, :, None], 0)
        squared_error += np.square(errors.astype(np.float64)).sum(0)
        counts += is_observed.sum(0)
    best = squared_error.argmin(1)
    indices = np.arange(head_count)
    with np.errstate(invalid="ignore", divide="ignore"):
        rms = np.sqrt(squared_error[indices, best] / counts)
    picked = grid[:, indices, best].astype(np.float32)
    picked[:, counts == 0] = np.nan
    return picked, rms, counts, np.where(counts > 0, LAMBDAS[best], np.nan)
