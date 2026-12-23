"""Fade method B readout from the H1 first layer."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from deep.s1.frame_layout import FADE_BANK_S


def t_eff_from_bank(
    first_layer_weight: ArrayLike,
    channel_count: int,
    raw_frame_count: int,
    thinned_frame_count: int,
    bank_s: Sequence[float] = FADE_BANK_S,
) -> tuple[float, list[float]]:
    """Return effective time constant in seconds and absolute weight mass per fade.

    First-layer weights are float (hidden feature, input feature). Fade columns
    follow the raw and thinned frame columns in fade-major order.
    """
    weights = np.abs(np.asarray(first_layer_weight))
    start = channel_count * (raw_frame_count + thinned_frame_count)
    mass = np.array(
        [
            weights[:, start + index * channel_count : start + (index + 1) * channel_count].sum()
            for index in range(len(bank_s))
        ]
    )
    return float(np.sum(mass * np.array(bank_s)) / max(mass.sum(), 1e-12)), mass.tolist()
