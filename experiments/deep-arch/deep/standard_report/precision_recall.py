"""Exact average precision and compact episode bootstrap histograms."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from deep.standard_report.bootstrap import interval, ratio
from deep.standard_report.events_score import EVENT_HEADS, EventWindow, event_windows, score_events
from deep.standard_report.slice_layout import (
    COMMON_SLICES,
    FAMILY_STARTS,
    SEAM_BINS,
    STITCHED_SLICES,
)

if TYPE_CHECKING:
    from deep.standard_report.prediction_rows import HeadRows, ScoreHeads

AP_BINS = 256
INVALID_LABEL = 2


@dataclass(frozen=True)
class BernoulliEpisode:
    """Per-tick Bernoulli data retained for one run's ranking statistics."""

    probability: np.ndarray
    labels: np.ndarray
    codes: np.ndarray


def average_precision(sorted_labels: np.ndarray, sorted_probability: np.ndarray) -> float:
    """Score aligned (tick_count,) labels and probabilities in descending score order."""
    if not np.any(sorted_labels):
        return np.nan
    cumulative_positives = np.cumsum(sorted_labels, dtype=np.int64)
    ends = np.r_[
        np.flatnonzero(sorted_probability[1:] != sorted_probability[:-1]),
        len(sorted_probability) - 1,
    ]
    positives = cumulative_positives[ends]
    positive_increments = np.diff(positives, prepend=0)
    return float(np.dot(positive_increments, positives / (ends + 1)) / positives[-1])


def _ap_from_histogram(pos: np.ndarray, total: np.ndarray) -> np.ndarray:
    positive_count = pos.sum(-1)
    cumulative_pos = np.cumsum(pos, axis=-1)
    cumulative_total = np.cumsum(total, axis=-1)
    precision = np.divide(
        cumulative_pos,
        cumulative_total,
        out=np.zeros_like(cumulative_pos),
        where=cumulative_total > 0,
    )
    return ratio((precision * pos).sum(-1), positive_count)


def _rank_bins(sorted_probability: np.ndarray, sorted_labels: np.ndarray) -> tuple[np.ndarray, int]:
    """Preserve every positive threshold when the distinct scores are sparse."""
    positive_scores = np.unique(sorted_probability[sorted_labels == 1])[::-1]
    if len(positive_scores) < AP_BINS:
        edges = np.unique(np.r_[positive_scores, sorted_probability[-1]])
    else:
        all_ranks = np.linspace(0, 1, AP_BINS // 2) ** 2
        positive_ranks = np.linspace(0, 1, AP_BINS // 2) ** 2
        all_cuts = sorted_probability[(all_ranks * (len(sorted_probability) - 1)).astype(int)]
        positive_cuts = positive_scores[(positive_ranks * (len(positive_scores) - 1)).astype(int)]
        edges = np.unique(np.r_[all_cuts, positive_cuts])
    return len(edges) - np.searchsorted(edges, sorted_probability, side="right"), len(edges)


def _ap_for_slice(
    sorted_labels: np.ndarray,
    sorted_probability: np.ndarray,
    episodes: np.ndarray,
    bootstrap: np.ndarray,
) -> tuple[float, float, float, float]:
    point = average_precision(sorted_labels, sorted_probability)
    if not np.isfinite(point):
        return point, np.nan, np.nan, np.nan
    bins, bin_count = _rank_bins(sorted_probability, sorted_labels)
    slots = episodes * bin_count + bins
    size = bootstrap.shape[1] * bin_count
    total = np.bincount(slots, minlength=size).reshape(-1, bin_count).astype(np.float32)
    pos = np.bincount(slots[sorted_labels == 1], minlength=size).reshape(-1, bin_count)
    pos = pos.astype(np.float32)
    if bin_count == 1:
        draw_pos = bootstrap @ pos[:, 0]
        draw_ap = np.where(draw_pos > 0, ratio(draw_pos, bootstrap @ total[:, 0]), np.nan)
    else:
        draw_ap = _ap_from_histogram(bootstrap @ pos, bootstrap @ total)
    binned_point = float(_ap_from_histogram(pos.sum(0), total.sum(0)))
    low, high = interval(np.clip(draw_ap + point - binned_point, 0, 1))
    return point, low, high, abs(binned_point - point)


class PrecisionRecall:
    """Keep one run's Bernoulli data in RAM and discard it after scoring."""

    def __init__(self, run: "ScoreHeads") -> None:
        self.run = run
        self.episodes: list[BernoulliEpisode] = []
        self.windows: dict[str, list[EventWindow]] = {
            head: [] for head in EVENT_HEADS if head in run.bernoulli_heads
        }
        self.tick_count = 0

    def add(self, rows: "HeadRows", codes: np.ndarray) -> None:
        """Store finite labels and probabilities and index the event windows."""
        values = rows.values[:, self.run.bern]
        valid = np.isfinite(values)
        if not (
            ((values == 0) | (values == 1) | ~valid).all()
            and np.isfinite(rows.probability[valid]).all()
        ):
            raise ValueError(f"{rows.episode.key}: invalid Bernoulli labels or predictions")
        labels = np.where(valid, values, INVALID_LABEL).astype(np.uint8)
        self.episodes.append(BernoulliEpisode(rows.probability, labels, codes))
        for head, windows in event_windows(rows, list(self.windows), self.tick_count).items():
            self.windows[head].extend(windows)
        self.tick_count += len(rows.ticks)

    def results(
        self, bootstrap: np.ndarray, episode_indices: np.ndarray
    ) -> tuple[dict, list[dict], list[dict]]:
        """Score each Bernoulli head and its supported slices."""
        ap = {}
        events = []
        event_details = []
        if not self.episodes:
            return ap, events, event_details
        episodes = np.repeat(
            episode_indices.astype(np.int32),
            [len(item.labels) for item in self.episodes],
        )
        codes = np.concatenate([item.codes for item in self.episodes], axis=1)
        slices = COMMON_SLICES
        starts = FAMILY_STARTS
        if len(codes) > len(starts):
            slices += STITCHED_SLICES
            starts += (len(COMMON_SLICES), len(COMMON_SLICES) + len(SEAM_BINS))
        for column, head in enumerate(self.run.bernoulli_heads):
            probability = np.concatenate([item.probability[:, column] for item in self.episodes])
            labels = np.concatenate([item.labels[:, column] for item in self.episodes])
            order = np.flatnonzero(labels != INVALID_LABEL)
            order = order[np.argsort(probability[order])[::-1]]
            ranked_labels, ranked_probability = labels[order], probability[order]
            ranked_episodes, ranked_codes = episodes[order], codes[:, order]
            for family_index, start in enumerate(starts):
                stop = (*starts[1:], len(slices))[family_index]
                for index in range(start, stop):
                    membership = ranked_codes[family_index] == index - start
                    ap[(head, *slices[index])] = _ap_for_slice(
                        ranked_labels[membership],
                        ranked_probability[membership],
                        ranked_episodes[membership],
                        bootstrap,
                    )
            ap[(head, "first_event", "none")] = ap[(head, "overall", "all")]
            if head in self.windows:
                summary, details = score_events(
                    probability, labels, self.windows[head], ap[(head, "overall", "all")][0]
                )
                events.append(dict(head=head, **summary))
                event_details.extend(dict(head=head, **item) for item in details)
        return ap, events, event_details
