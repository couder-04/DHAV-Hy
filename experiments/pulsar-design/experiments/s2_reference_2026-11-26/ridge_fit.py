"""Accumulate and solve streamed ridge normal equations."""

import hashlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
from scipy.linalg import eigh
from scipy.linalg.blas import get_blas_funcs

from reference_data import Episode
from ridge_features import GAUSS, TRAIN_STRIDE

LAMBDAS = np.array([1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6])
SYMMETRIC_RANK_UPDATE = cast("Callable[..., np.ndarray]", get_blas_funcs("syrk", dtype=np.float64))


class MaskGroups:
    """Identify Gaussian heads with identical supervision on stride-4 train rows."""

    def __init__(self) -> None:
        self.digests = [hashlib.sha256() for _ in GAUSS]
        self.counts = np.zeros(len(GAUSS), np.int64)
        self.rows = 0

    def update(self, episode: Episode, labels: np.ndarray) -> None:
        """Hash head masks and count finite labels during the scaler pass."""
        valid = np.isfinite(labels[::TRAIN_STRIDE, GAUSS][episode.mask[::TRAIN_STRIDE]])
        self.rows += len(valid)
        self.counts += valid.sum(0)
        for digest, mask in zip(self.digests, valid.T, strict=True):
            digest.update(np.packbits(mask))

    def groups(self) -> list["MaskGroup"]:
        """Group active heads and mark when subtracting missing rows is cheaper."""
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


@dataclass(frozen=True)
class MaskGroup:
    """Gaussian columns sharing an identical finite mask and train count."""

    columns: tuple[int, ...]
    subtract_missing: bool
    count: int


@dataclass
class NormalEquations:
    """Working lower-triangular Gram matrices and cross-products."""

    groups: list[MaskGroup]
    total: np.ndarray
    grams: np.ndarray
    cross: np.ndarray

    @classmethod
    def empty(cls, groups: list[MaskGroup], width: int) -> "NormalEquations":
        """Allocate one Gram per mask plus the common complete-row Gram."""
        return cls(
            groups,
            np.zeros((width, width), order="F"),
            np.zeros((width, width, len(groups)), order="F"),
            np.zeros((width, len(GAUSS))),
        )

    def update(self, features: np.ndarray, labels: np.ndarray) -> None:
        """Use one symmetric rank-k update per distinct finite mask."""
        matrix = np.asarray(features.T, dtype=np.float64, order="F")
        if any(group.subtract_missing for group in self.groups):
            self.total = SYMMETRIC_RANK_UPDATE(
                1.0, matrix, beta=1.0, c=self.total, lower=1, overwrite_c=1
            )
        gaussian = labels[:, GAUSS].astype(np.float64)
        for index, group in enumerate(self.groups):
            known = np.isfinite(gaussian[:, group.columns[0]])
            restricted = matrix[:, ~known if group.subtract_missing else known]
            if restricted.shape[1]:
                gram = self.grams[:, :, index]
                self.grams[:, :, index] = SYMMETRIC_RANK_UPDATE(
                    1.0, restricted, beta=1.0, c=gram, lower=1, overwrite_c=1
                )
            for column in group.columns:
                if not np.array_equal(known, np.isfinite(gaussian[:, column])):
                    raise ValueError("Gaussian heads in the same mask group have different rows")
            self.cross[:, group.columns] += matrix @ np.nan_to_num(
                gaussian[:, group.columns], nan=0.0, posinf=0.0, neginf=0.0
            )

    def save(self, prefix: Path) -> Path:
        """Write bounded intermediate Gram and cross-product arrays for reduction."""
        np.save(prefix.with_suffix(".total.npy"), self.total)
        np.save(prefix.with_suffix(".gram.npy"), self.grams)
        np.save(prefix.with_suffix(".cross.npy"), self.cross)
        return prefix

    def add(self, prefix: Path) -> None:
        """Sum one worker's moments without deserializing its full result into memory."""
        self.total += np.load(prefix.with_suffix(".total.npy"), mmap_mode="r")
        self.grams += np.load(prefix.with_suffix(".gram.npy"), mmap_mode="r")
        self.cross += np.load(prefix.with_suffix(".cross.npy"), mmap_mode="r")


def fit_grid(equations: NormalEquations) -> np.ndarray:
    """Solve sum-of-squares ridge with an unpenalized intercept.

    Returns
    -------
    ndarray
        Float64 weights of shape (features including intercept, Gaussian
        heads, lambda values). Heads without train labels have NaN weights.
    """
    width = len(equations.total)
    coefficients = np.full((width, len(GAUSS), len(LAMBDAS)), np.nan)
    for index, group in enumerate(equations.groups):
        gram = equations.grams[:, :, index]
        if group.subtract_missing:
            gram = equations.total - gram
        mean = gram[-1, :-1] / group.count
        label_mean = equations.cross[-1, group.columns] / group.count
        centered_gram = gram[:-1, :-1] - group.count * np.outer(mean, mean)
        centered_cross = equations.cross[:-1, group.columns] - group.count * np.outer(
            mean, label_mean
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
            "i,ijk->jk", mean, weights
        )
    return coefficients


def tune(
    grid: np.ndarray, validation_batches: Iterable[tuple[np.ndarray, np.ndarray]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Select per-head lambda by val_fit MSE and return its RMS and support."""
    width, heads, lambda_count = grid.shape
    squared = np.zeros((heads, lambda_count))
    counts = np.zeros(heads, np.int64)
    flat_grid = np.ascontiguousarray(grid.reshape(width, -1), dtype=np.float32)
    for features, labels in validation_batches:
        truth = labels[:, GAUSS]
        predictions = (features @ flat_grid).reshape(-1, heads, lambda_count)
        observed = np.isfinite(truth) & np.isfinite(predictions[:, :, 0])
        errors = np.where(observed[:, :, None], predictions - truth[:, :, None], 0).astype(
            np.float64
        )
        squared += np.square(errors).sum(0)
        counts += observed.sum(0)
    best = squared.argmin(1)
    indices = np.arange(heads)
    with np.errstate(invalid="ignore", divide="ignore"):
        rms = np.sqrt(squared[indices, best] / counts)
    picked = grid[:, indices, best].astype(np.float32)
    picked[:, counts == 0] = np.nan
    return picked, rms, counts, np.where(counts > 0, LAMBDAS[best], np.nan)
