"""Score sustained fall warnings and observed false alarm crossings."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WarningEpisode:
    """Full scored clock for one episode, with aligned (tick_count,) arrays."""

    episode_index: int
    time_s: np.ndarray
    probability: np.ndarray
    is_labelled: np.ndarray
    fall_time_s: float


@dataclass(frozen=True)
class ThresholdScore:
    """Episode warning leads, in seconds, and alarm exposure for one threshold.

    Each entry of episode_lead_s is (episode_index, lead_s). A zero lead
    marks a miss. The quantiles use positive leads only.
    """

    threshold: float
    episode_lead_s: tuple[tuple[int, float], ...]
    median_lead_s: float
    p10_lead_s: float
    miss_share: float
    false_alarms: int
    labelled_no_fall_s: float
    false_alarms_per_minute: float


def _lead_s(episode: WarningEpisode, threshold: float) -> float:
    through_fall = episode.is_labelled & (episode.time_s <= episode.fall_time_s)
    time_s = episode.time_s[through_fall]
    if not len(time_s):
        return 0.0
    below = np.flatnonzero(episode.probability[through_fall] < threshold)
    start = int(below[-1] + 1) if len(below) else 0
    return float(episode.fall_time_s - time_s[start]) if start < len(time_s) else 0.0


def score_threshold(
    episodes: list[WarningEpisode], threshold: float, labelled_no_fall_s: float
) -> ThresholdScore:
    """Use sustained labelled warnings and count observed below-to-above transitions."""
    episode_lead_s = []
    false_alarms = 0
    for episode in episodes:
        if np.isfinite(episode.fall_time_s):
            episode_lead_s.append((episode.episode_index, _lead_s(episode, threshold)))
        else:
            above = episode.probability >= threshold
            adjacent_labels = episode.is_labelled[:-1] & episode.is_labelled[1:]
            false_alarms += int(np.count_nonzero(adjacent_labels & ~above[:-1] & above[1:]))
    detected_leads_s = [lead_s for _, lead_s in episode_lead_s if lead_s > 0]
    return ThresholdScore(
        threshold,
        tuple(episode_lead_s),
        float(np.median(detected_leads_s)) if detected_leads_s else np.nan,
        float(np.quantile(detected_leads_s, 0.1)) if detected_leads_s else np.nan,
        1 - len(detected_leads_s) / len(episode_lead_s) if episode_lead_s else np.nan,
        false_alarms,
        labelled_no_fall_s,
        60 * false_alarms / labelled_no_fall_s if labelled_no_fall_s > 0 else np.nan,
    )


def labelled_no_fall_seconds(episodes: list[WarningEpisode]) -> float:
    """Sum observed intervals with labelled endpoints in episodes without falls."""
    return sum(
        float(np.diff(episode.time_s)[episode.is_labelled[:-1] & episode.is_labelled[1:]].sum())
        for episode in episodes
        if np.isnan(episode.fall_time_s)
    )
