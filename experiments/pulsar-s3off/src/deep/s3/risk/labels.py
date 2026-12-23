"""The extended unsafe label of the S3 risk head (D36, D43, D69).

Unsafe at tick t when any gate event happens in the next 1 s (ticks t+1 ...
t+H): fall, leg hit, height outside the stance band, roll / pitch over the
lean limit, self-collision gap broken, jerk over its limit. The thresholds that
turn measurements into these per-tick events are open (D43); this module only
combines already-thresholded events, so it takes no threshold.
"""

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

RISK_HORIZON_S = 1.0  # D36 / D43: R-a looks 1 s ahead.
GATE_EVENT_NAMES = (
    "fall",
    "leg_hit",
    "height_out_of_band",
    "lean_over_limit",
    "self_collision_gap",
    "jerk_over_limit",
)


def unsafe_within_horizon(
    events: Mapping[str, NDArray[np.bool_]], tick_s: float, *, is_episode_complete: bool
) -> NDArray[np.float64]:
    """Return the label (ticks,) float64: 1 unsafe, 0 safe, NaN where the horizon is cut.

    Parameters
    ----------
    events : every name in GATE_EVENT_NAMES -> bool (ticks,) per-tick event.
    tick_s : policy tick (s).
    is_episode_complete : True when the episode ran to its planned end, so a
        short remaining horizon at the end is still known to be safe; a
        blow-up or an unfinished run leaves the tail missing (as for fall_h10).
    """
    missing = [name for name in GATE_EVENT_NAMES if name not in events]
    if missing:
        raise KeyError(f"missing gate events: {missing}")
    any_event = np.zeros_like(np.asarray(events["fall"], dtype=bool))
    for name in GATE_EVENT_NAMES:
        any_event |= np.asarray(events[name], dtype=bool)
    horizon_ticks = int(round(RISK_HORIZON_S / tick_s))
    tick_count = len(any_event)
    # Count events in (t, t + H] with a cumulative sum.
    cumulative = np.concatenate(([0], np.cumsum(any_event)))
    stop = np.minimum(np.arange(tick_count) + 1 + horizon_ticks, tick_count)
    label = (cumulative[stop] - cumulative[np.arange(tick_count) + 1] > 0).astype(np.float64)
    # A seen event makes the label known; a cut horizon with no event is unknown
    # unless the episode ended as planned.
    is_cut = np.arange(tick_count) + horizon_ticks >= tick_count
    if not is_episode_complete:
        label[is_cut & (label == 0)] = np.nan
    return label
