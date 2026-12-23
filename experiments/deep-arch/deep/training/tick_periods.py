"""Read each recurrent update's tick interval from the recorded episode clock."""

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from torch import Tensor

    from deep.training.store import Store


def episode_periods_s(metadata: dict) -> np.ndarray:
    """Return float32 (tick,) seconds with a recorded first interval at each seam."""
    times_s = np.asarray(metadata["t"], dtype=np.float64)
    intervals_s = np.diff(times_s)
    first_period_s = metadata.get("period_s", np.nan)
    if not np.isfinite(first_period_s) or first_period_s <= 0:
        first_period_s = intervals_s[0] if len(intervals_s) else np.nan
    periods_s = np.r_[first_period_s, intervals_s]
    if np.any(~np.isfinite(periods_s) | (periods_s <= 0)):
        raise ValueError(f"positive recorded tick periods required for episode {metadata['key']}")
    return periods_s.astype(np.float32)


def batch_periods_s(store: "Store", members: np.ndarray, tick_count: int) -> "Tensor":
    """Return float32 (episode, tick) seconds with a zero period on padded rows."""
    positions = np.arange(tick_count)
    rows = np.where(
        positions < store.lens[members, None],
        store.off[members, None] + positions,
        store.pad_row,
    )
    return store.tick_periods_s[rows].to(store.device, non_blocking=True)
