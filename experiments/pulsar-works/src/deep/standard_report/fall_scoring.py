"""Score fall discrimination, reliability, warnings and ensemble spread."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace

import numpy as np

from deep.standard_report.fall_thresholds import (
    ThresholdScore,
    WarningEpisode,
    labelled_no_fall_seconds,
    score_threshold,
)
from deep.standard_report.precision_recall import average_precision


@dataclass(frozen=True)
class FallScoringOptions:
    """Probability thresholds used for warning and alarm metrics."""

    thresholds: tuple[float, ...] = (0.1, 0.25, 0.5)

    def __post_init__(self) -> None:
        """Require distinct thresholds on the probability scale."""
        if len(set(self.thresholds)) != len(self.thresholds) or any(
            not 0 <= threshold <= 1 for threshold in self.thresholds
        ):
            raise ValueError("fall thresholds must be distinct probabilities on [0, 1]")


@dataclass(frozen=True)
class FallTicks:
    """Aligned predictions and episode timelines for a held-out set.

    Attributes
    ----------
    probability, label : ndarray
        Shape (tick_count,). Labels are binary, with NaN marking masked ticks.
    episode_index : ndarray
        Integer indices into episode_fall_time_s, shape (tick_count,).
    time_s : ndarray
        Per-tick time in seconds, shape (tick_count,).
    episode_fall_time_s : ndarray
        Time in the same clock, shape (episode_count,), NaN without a fall.
    driver_id : ndarray or None
        Driver name or ID per tick, shape (tick_count,), if available.
    """

    probability: np.ndarray
    label: np.ndarray
    episode_index: np.ndarray
    time_s: np.ndarray
    episode_fall_time_s: np.ndarray
    driver_id: np.ndarray | None = None


@dataclass(frozen=True)
class ReliabilityBin:
    """Probability bin lower and upper bounds, counts and calibration means."""

    lower: float
    upper: float
    count: int
    mean_probability: float
    observed_rate: float


@dataclass(frozen=True)
class FallScore:
    """Tick-level discrimination and calibration plus episode-based warning scores."""

    labelled_ticks: int
    base_rate: float
    pr_auc: float
    roc_auc: float
    expected_calibration_error: float
    reliability: tuple[ReliabilityBin, ...]
    low_tail_reliability: tuple[ReliabilityBin, ...]
    thresholds: tuple[ThresholdScore, ...]

    def csv_row(self) -> dict[str, int | float]:
        """Flatten scalar metrics, with one set of columns per threshold."""
        row: dict[str, int | float] = {
            "labelled_ticks": self.labelled_ticks,
            "base_rate": self.base_rate,
            "pr_auc": self.pr_auc,
            "roc_auc": self.roc_auc,
            "expected_calibration_error": self.expected_calibration_error,
        }
        for score in self.thresholds:
            suffix = str(score.threshold)
            row.update(
                {
                    f"fall_episodes_at_{suffix}": len(score.episode_lead_s),
                    f"median_lead_s_at_{suffix}": score.median_lead_s,
                    f"p10_lead_s_at_{suffix}": score.p10_lead_s,
                    f"miss_share_at_{suffix}": score.miss_share,
                    f"false_alarms_at_{suffix}": score.false_alarms,
                    f"labelled_no_fall_s_at_{suffix}": score.labelled_no_fall_s,
                    f"false_alarms_per_minute_at_{suffix}": score.false_alarms_per_minute,
                }
            )
        return row


def _validate_ticks(ticks: FallTicks) -> np.ndarray:
    shape = ticks.label.shape
    arrays = (ticks.probability, ticks.episode_index, ticks.time_s)
    if ticks.driver_id is not None:
        arrays += (ticks.driver_id,)
    if len(shape) != 1 or any(values.shape != shape for values in arrays):
        raise ValueError("fall scoring requires aligned one-dimensional tick arrays")
    fall_time_s = ticks.episode_fall_time_s
    if fall_time_s.ndim != 1 or np.isinf(fall_time_s).any():
        raise ValueError("episode fall times must be seconds or NaN in one dimension")
    indices = ticks.episode_index
    if indices.dtype.kind not in "iu" or np.any((indices < 0) | (indices >= len(fall_time_s))):
        raise ValueError("episode_index must index episode_fall_time_s")
    if not np.isfinite(ticks.time_s).all():
        raise ValueError("tick time_s must be finite")
    is_labelled = ~np.isnan(ticks.label)
    label = ticks.label[is_labelled]
    probability = ticks.probability[is_labelled]
    if np.any((label != 0) & (label != 1)) or not np.all((probability >= 0) & (probability <= 1)):
        raise ValueError("labelled ticks require binary labels and probabilities on [0, 1]")
    return is_labelled


def _reliability(
    probability: np.ndarray, label: np.ndarray, edges: np.ndarray
) -> tuple[ReliabilityBin, ...]:
    bin_count = len(edges) - 1
    interior_edges = edges[1:-1]
    if np.issubdtype(probability.dtype, np.floating):
        interior_edges = interior_edges.astype(probability.dtype)
    bin_index = np.searchsorted(interior_edges, probability, side="right")
    counts = np.bincount(bin_index, minlength=bin_count)
    probability_sums = np.bincount(bin_index, weights=probability, minlength=bin_count)
    positive_counts = np.bincount(bin_index, weights=label, minlength=bin_count)
    return tuple(
        ReliabilityBin(
            float(edges[index]),
            float(edges[index + 1]),
            int(count),
            float(probability_sums[index] / count) if count else np.nan,
            float(positive_counts[index] / count) if count else np.nan,
        )
        for index, count in enumerate(counts)
    )


def _roc_auc(sorted_probability: np.ndarray, sorted_label: np.ndarray) -> float:
    positive_count = int(sorted_label.sum())
    negative_count = len(sorted_label) - positive_count
    if not positive_count or not negative_count:
        return np.nan
    ends = np.r_[
        np.flatnonzero(sorted_probability[1:] != sorted_probability[:-1]) + 1, len(sorted_label)
    ]
    cumulative_positive = np.cumsum(sorted_label, dtype=np.int64)[ends - 1]
    positives = np.diff(cumulative_positive, prepend=0)
    cumulative_negative = ends - cumulative_positive
    negatives = np.diff(cumulative_negative, prepend=0)
    outranked_negatives = negative_count - cumulative_negative + 0.5 * negatives
    return float(np.dot(positives, outranked_negatives) / (positive_count * negative_count))


def _warning_episodes(ticks: FallTicks, is_labelled: np.ndarray) -> list[WarningEpisode]:
    if not ticks.label.size:
        return []
    order = np.lexsort((ticks.time_s, ticks.episode_index))
    episode_indices = ticks.episode_index[order]
    boundaries = np.flatnonzero(episode_indices[:-1] != episode_indices[1:]) + 1
    return [
        WarningEpisode(
            int(ticks.episode_index[indices[0]]),
            ticks.time_s[indices],
            ticks.probability[indices],
            is_labelled[indices],
            float(ticks.episode_fall_time_s[ticks.episode_index[indices[0]]]),
        )
        for indices in np.split(order, boundaries)
    ]


def score_falls(ticks: FallTicks, options: FallScoringOptions = FallScoringOptions()) -> FallScore:
    """Score labelled ticks and measure warnings on each episode's recorded clock."""
    is_labelled = _validate_ticks(ticks)
    probability = ticks.probability[is_labelled]
    label = ticks.label[is_labelled]
    order = np.argsort(probability)[::-1]
    reliability = _reliability(probability, label, np.arange(11) / 10)
    low_tail = probability < 0.05
    calibration_error = sum(
        item.count * abs(item.mean_probability - item.observed_rate)
        for item in reliability
        if item.count
    )
    episodes = _warning_episodes(ticks, is_labelled)
    labelled_no_fall_s = labelled_no_fall_seconds(episodes)
    return FallScore(
        len(label),
        float(label.mean()) if len(label) else np.nan,
        average_precision(label[order], probability[order]),
        _roc_auc(probability[order], label[order]),
        calibration_error / len(label) if len(label) else np.nan,
        reliability,
        _reliability(probability[low_tail], label[low_tail], np.arange(6) / 100),
        tuple(
            score_threshold(episodes, threshold, labelled_no_fall_s)
            for threshold in options.thresholds
        ),
    )


def grouped_fall_scores(
    splits: Mapping[str, FallTicks], options: FallScoringOptions = FallScoringOptions()
) -> Iterator[tuple[str, str, FallScore]]:
    """Yield (split, group, score) for each supplied set overall and by driver."""
    for split, ticks in splits.items():
        yield split, "all", score_falls(ticks, options)
        if ticks.driver_id is None:
            continue
        for driver_id in np.unique(ticks.driver_id):
            selected = ticks.driver_id == driver_id
            subset = replace(
                ticks,
                probability=ticks.probability[selected],
                label=ticks.label[selected],
                episode_index=ticks.episode_index[selected],
                time_s=ticks.time_s[selected],
                driver_id=None,
            )
            yield split, str(driver_id), score_falls(subset, options)


@dataclass(frozen=True)
class EnsembleSpread:
    """Unitless mean and population standard deviation, each shape (tick_count,)."""

    mean: np.ndarray
    std: np.ndarray
    mean_std: float
    mean_std_positive: float
    mean_std_negative: float


def ensemble_spread(probabilities: np.ndarray, label: np.ndarray | None = None) -> EnsembleSpread:
    """Summarize (seed_count, tick_count) probabilities, optionally by binary label.

    NaN labels are included in the overall spread only.
    """
    if probabilities.ndim != 2 or not len(probabilities):
        raise ValueError("expected probabilities of shape (seed_count, tick_count) with seeds")
    mean = probabilities.mean(axis=0)
    std = probabilities.std(axis=0)
    if label is None:
        label = np.full(mean.shape, np.nan)
    if label.shape != mean.shape:
        raise ValueError("ensemble labels must have shape (tick_count,)")
    positives, negatives = std[label == 1], std[label == 0]
    return EnsembleSpread(
        mean,
        std,
        float(std.mean()) if std.size else np.nan,
        float(positives.mean()) if positives.size else np.nan,
        float(negatives.mean()) if negatives.size else np.nan,
    )
