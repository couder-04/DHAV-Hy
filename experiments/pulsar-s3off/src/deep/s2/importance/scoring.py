"""Cross-fit feature group importance by episode."""

from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from deep.s2.importance.fitting import (
    PROBABILITY_CLIP,
    fit_platt,
    fit_ridge,
    histogram_information,
    quantile_edges,
)
from deep.s2.importance.moments import FoldMoments

LOG_TWO_PI = float(np.log(2 * np.pi))


@dataclass(frozen=True)
class ImportanceDataset:
    """Features and labels aligned by row, with head kinds and episode IDs.

    Features and labels are floating arrays of shape (row_count, feature_count)
    and (row_count, head_count). Labels are in target units or binary. Episode
    IDs are integers with shape (row_count,).
    """

    features: np.ndarray
    labels: np.ndarray
    kinds: Sequence[str]
    episode_ids: np.ndarray


@dataclass(frozen=True)
class ImportanceSelection:
    """Optional episode and row filters and the names used in the report."""

    episode_ids: Collection[int] | None = None
    row_mask: np.ndarray | None = None
    guess_names: Sequence[str] | None = None
    base_group: str | None = None
    include_all: bool = True


@dataclass(frozen=True)
class ImportanceOptions:
    """Ridge, histogram and cross-fitting settings."""

    regularization: float = 1e-2
    bin_count: int = 16
    fold_count: int = 2
    chunk_rows: int = 1 << 15
    max_fit_rows: int = 200_000
    seed: int = 0

    @classmethod
    def from_dict(cls, settings: Mapping[str, Any]) -> "ImportanceOptions":
        """Read the keys stored in an importance report's config."""
        return cls(
            regularization=settings.get("lam", 1e-2),
            bin_count=settings.get("bins", 16),
            fold_count=settings.get("folds", 2),
            chunk_rows=settings.get("chunk", 1 << 15),
            max_fit_rows=settings.get("max_fit_rows", 200_000),
            seed=settings.get("seed", 0),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize with the original report config keys."""
        return {
            "lam": self.regularization,
            "bins": self.bin_count,
            "folds": self.fold_count,
            "chunk": self.chunk_rows,
            "max_fit_rows": self.max_fit_rows,
            "seed": self.seed,
        }


@dataclass(frozen=True)
class _FoldRows:
    indices: np.ndarray
    folds: np.ndarray
    episode_count: int
    chunk_rows: int

    def chunks(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        for start in range(0, len(self.indices), self.chunk_rows):
            yield self.indices[start : start + self.chunk_rows], self.folds[
                start : start + self.chunk_rows
            ]


@dataclass(frozen=True)
class _FoldFit:
    weights: np.ndarray
    offsets: np.ndarray
    residual_variances: np.ndarray
    priors: np.ndarray
    calibration: list[tuple[float, float, float, float] | None]
    score_edges: list[np.ndarray]
    label_edges: list[np.ndarray]


DEFAULT_SELECTION = ImportanceSelection()
DEFAULT_OPTIONS = ImportanceOptions()


def folds_of(episode_ids: np.ndarray, fold_count: int = 2, seed: int = 0) -> dict[int, int]:
    """Assign integer episode IDs to folds after a seeded shuffle."""
    unique_episodes = np.unique(np.asarray(episode_ids))
    shuffled_positions = np.random.default_rng(seed).permutation(len(unique_episodes))
    return dict(
        zip(
            unique_episodes.tolist(),
            (np.argsort(shuffled_positions) % fold_count).tolist(),
            strict=False,
        )
    )


def score_importance(
    data: ImportanceDataset,
    groups: Mapping[str, Sequence[int] | np.ndarray],
    selection: ImportanceSelection = DEFAULT_SELECTION,
    options: ImportanceOptions = DEFAULT_OPTIONS,
) -> dict[str, Any]:
    """Measure cross-fitted ridge and mutual information gains in nats per row.

    Groups map names to feature column indices. The baseline is the prior or
    the selected base group. Missing labels are excluded for each head.
    """
    rows = _select_folds(data.episode_ids, selection, options)
    guess_names = (
        list(selection.guess_names)
        if selection.guess_names is not None
        else [f"y{head_index}" for head_index in range(data.labels.shape[1])]
    )
    columns_by_group = {
        group: np.asarray(columns, dtype=np.int64) for group, columns in groups.items()
    }
    if selection.include_all:
        columns_by_group["all"] = np.unique(np.concatenate(list(columns_by_group.values())))
    base_group = selection.base_group
    order = ([base_group] if base_group else []) + [
        group for group in columns_by_group if group != base_group
    ]
    result: dict[str, Any] = {
        "guesses": guess_names,
        "kinds": list(data.kinds),
        "base": base_group,
        "groups": {},
        "rows": {},
        "episodes": rows.episode_count,
        "config": options.to_dict(),
    }
    rng = np.random.default_rng(options.seed + 1)
    baseline = None
    for group in order:
        own_columns = columns_by_group[group]
        columns = (
            np.unique(np.concatenate([columns_by_group[base_group], own_columns]))
            if base_group and group != base_group
            else own_columns
        )
        fits = _fit_group(data, columns, rows, options, rng)
        scores = _score_group(data, columns, rows, fits, options.bin_count)
        if group == base_group:
            baseline = scores
        ridge, information = scores.gain_over(baseline if group != base_group else None)
        result["groups"][group] = {
            "cols": int(len(columns)),
            "own_cols": int(len(own_columns)),
            "ridge": dict(zip(guess_names, ridge.tolist(), strict=False)),
            "mi": dict(zip(guess_names, information.tolist(), strict=False)),
        }
        result["rows"] = dict(zip(guess_names, scores.counts.astype(int).tolist(), strict=False))
    return result


def _select_folds(
    episode_ids: np.ndarray, selection: ImportanceSelection, options: ImportanceOptions
) -> _FoldRows:
    is_selected = (
        np.ones(len(episode_ids), bool)
        if selection.row_mask is None
        else np.asarray(selection.row_mask, bool).copy()
    )
    episode_ids = np.asarray(episode_ids)
    if selection.episode_ids is not None:
        is_selected &= np.isin(
            episode_ids, np.fromiter(selection.episode_ids, dtype=episode_ids.dtype)
        )
    indices = np.flatnonzero(is_selected)
    assignment = folds_of(episode_ids[indices], options.fold_count, options.seed)
    folds = np.array(
        [assignment[episode_id] for episode_id in episode_ids[indices].tolist()], dtype=np.int64
    )
    if len(set(folds.tolist())) < 2:
        raise ValueError("importance needs episodes in at least 2 folds")
    return _FoldRows(indices, folds, len(assignment), options.chunk_rows)


def _fit_group(
    data: ImportanceDataset,
    columns: np.ndarray,
    rows: _FoldRows,
    options: ImportanceOptions,
    rng: np.random.Generator,
) -> list[_FoldFit]:
    feature_count, head_count = len(columns), data.labels.shape[1]
    fold_moments = [FoldMoments(feature_count, head_count) for _ in range(options.fold_count)]
    for indices, folds in rows.chunks():
        features = np.asarray(data.features[indices][:, columns], dtype=np.float64)
        labels = np.asarray(data.labels[indices], dtype=np.float64)
        for fold_index, moments in enumerate(fold_moments):
            is_fold = folds == fold_index
            if is_fold.any():
                moments.add(features[is_fold], labels[is_fold])
    fits = []
    for fold_index in range(options.fold_count):
        moments = FoldMoments(feature_count, head_count)
        for other_index, other_moments in enumerate(fold_moments):
            if other_index != fold_index:
                moments += other_moments
        fit_rows = rows.indices[rows.folds != fold_index]
        if len(fit_rows) > options.max_fit_rows:
            fit_rows = np.sort(rng.choice(fit_rows, options.max_fit_rows, replace=False))
        features = np.asarray(data.features[fit_rows][:, columns], dtype=np.float64)
        labels = np.asarray(data.labels[fit_rows], dtype=np.float64)
        fits.append(_fit_fold(data.kinds, moments, features, labels, options))
    return fits


def _fit_fold(
    kinds: Sequence[str],
    moments: FoldMoments,
    features: np.ndarray,
    labels: np.ndarray,
    options: ImportanceOptions,
) -> _FoldFit:
    feature_count, head_count = features.shape[1], labels.shape[1]
    weights = np.zeros((feature_count, head_count))
    offsets, variances, priors = (
        np.zeros(head_count),
        np.ones(head_count),
        np.zeros((head_count, 2)),
    )
    for head_index in range(head_count):
        head = moments.for_head(head_index)
        weights[:, head_index], offsets[head_index], variances[head_index] = fit_ridge(
            head, options.regularization
        )
        priors[head_index] = (
            (np.clip(head.label_mean, PROBABILITY_CLIP, 1 - PROBABILITY_CLIP), 0.0)
            if kinds[head_index] == "bern"
            else (head.label_mean, max(head.label_variance, 1e-300))
        )
    scores = features @ weights + offsets
    calibration, score_edges, label_edges = [], [], []
    for head_index in range(head_count):
        has_truth = np.isfinite(labels[:, head_index])
        head_scores, truths = scores[has_truth, head_index], labels[has_truth, head_index]
        is_binary = kinds[head_index] == "bern"
        calibration.append(fit_platt(head_scores, truths) if is_binary else None)
        score_edges.append(quantile_edges(head_scores, options.bin_count))
        label_edges.append(
            np.array([0.5]) if is_binary else quantile_edges(truths, options.bin_count)
        )
    return _FoldFit(weights, offsets, variances, priors, calibration, score_edges, label_edges)


class _GroupScores:
    def __init__(self, head_count: int, bin_count: int) -> None:
        self.prior_losses = np.zeros(head_count)
        self.model_losses = np.zeros(head_count)
        self.counts = np.zeros(head_count)
        self.histograms = np.zeros((head_count, bin_count, bin_count))

    def add(self, labels: np.ndarray, scores: np.ndarray, fit: _FoldFit) -> None:
        for head_index in range(labels.shape[1]):
            has_truth = np.isfinite(labels[:, head_index])
            if not has_truth.any():
                continue
            truths, head_scores = labels[has_truth, head_index], scores[has_truth, head_index]
            calibration = fit.calibration[head_index]
            if calibration is None:
                prior_mean, prior_variance = fit.priors[head_index]
                variance = fit.residual_variances[head_index]
                model_loss = _gaussian_loss(truths, head_scores, variance)
                prior_loss = _gaussian_loss(truths, prior_mean, prior_variance)
            else:
                slope, intercept, mean, scale = calibration
                probabilities = 1 / (
                    1 + np.exp(-np.clip(slope * (head_scores - mean) / scale + intercept, -50, 50))
                )
                probabilities = np.clip(probabilities, PROBABILITY_CLIP, 1 - PROBABILITY_CLIP)
                model_loss = _binary_loss(truths, probabilities)
                prior_loss = _binary_loss(truths, fit.priors[head_index, 0])
            self.model_losses[head_index] += model_loss
            self.prior_losses[head_index] += prior_loss
            self.counts[head_index] += has_truth.sum()
            score_bins = np.digitize(head_scores, fit.score_edges[head_index])
            truth_bins = np.digitize(truths, fit.label_edges[head_index])
            np.add.at(self.histograms[head_index], (score_bins, truth_bins), 1)

    def gain_over(self, baseline: "_GroupScores | None") -> tuple[np.ndarray, np.ndarray]:
        baseline_losses = self.prior_losses if baseline is None else baseline.model_losses
        gain = (baseline_losses - self.model_losses) / np.maximum(self.counts, 1)
        information = np.array([histogram_information(histogram) for histogram in self.histograms])
        if baseline is not None:
            information = information - np.array(
                [histogram_information(histogram) for histogram in baseline.histograms]
            )
        return gain, information


def _gaussian_loss(truths: np.ndarray, means: np.ndarray | float, variance: float) -> float:
    return (0.5 * (LOG_TWO_PI + np.log(variance)) + 0.5 * (truths - means) ** 2 / variance).sum()


def _binary_loss(truths: np.ndarray, probabilities: np.ndarray | float) -> float:
    return -(truths * np.log(probabilities) + (1 - truths) * np.log(1 - probabilities)).sum()


def _score_group(
    data: ImportanceDataset,
    columns: np.ndarray,
    rows: _FoldRows,
    fits: list[_FoldFit],
    bin_count: int,
) -> _GroupScores:
    report = _GroupScores(data.labels.shape[1], bin_count)
    for indices, folds in rows.chunks():
        features = np.asarray(data.features[indices][:, columns], dtype=np.float64)
        labels = np.asarray(data.labels[indices], dtype=np.float64)
        for fold_index, fit in enumerate(fits):
            is_fold = folds == fold_index
            if is_fold.any():
                scores = features[is_fold] @ fit.weights + fit.offsets
                report.add(labels[is_fold], scores, fit)
    return report
