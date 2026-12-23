"""Measure drop detection at a fixed episode-level false-alarm rate (D91)."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

DROP_BIN_CENTRES_M = (0.01, 0.02, 0.03, 0.05, 0.08)  # D91
FALSE_ALARM_SHARE = 0.01  # D91


def drop_detection(predictions: Sequence[ArrayLike], drop_heights_m: ArrayLike) -> dict:
    """Score one flag per episode at the negative-episode threshold.

    Predictions are finite probabilities by episode, reduced to the maximum
    over the supplied candidate ticks. Supply drop-window ticks for positive
    episodes and monitored ticks for controls. Heights in metres are zero
    for controls. A positive height goes into the closest D91 bin.
    """
    heights = np.asarray(drop_heights_m, dtype=float)
    if heights.shape != (len(predictions),) or not np.all(np.isfinite(heights) & (heights >= 0)):
        raise ValueError("provide one finite nonnegative drop height per episode")
    episode_values = [np.asarray(values, dtype=float) for values in predictions]
    for values in episode_values:
        if values.size == 0 or not np.all(np.isfinite(values) & (values >= 0) & (values <= 1)):
            raise ValueError("supply nonempty finite episode scores between zero and one")
    scores = np.asarray([values.max() for values in episode_values])
    controls = np.sort(scores[heights == 0])
    if not len(controls):
        raise ValueError("threshold estimation requires episodes without a drop")
    allowed = int(len(controls) * FALSE_ALARM_SHARE)
    threshold = float(controls[-allowed - 1])
    is_detected = scores > threshold
    centres = np.asarray(DROP_BIN_CENTRES_M)
    bins = np.searchsorted((centres[:-1] + centres[1:]) * 0.5, heights)
    rows = []
    for index, height_m in enumerate(DROP_BIN_CENTRES_M):
        members = (heights > 0) & (bins == index)
        count = int(members.sum())
        detected = int(is_detected[members].sum())
        rows.append(
            dict(
                height_m=height_m,
                count=count,
                detected=detected,
                rate=detected / count if count else None,
            )
        )
    return dict(
        threshold=threshold, false_alarm_rate=float((controls > threshold).mean()), bins=rows
    )
