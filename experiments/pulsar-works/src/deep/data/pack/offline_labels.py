"""Rebuild opt-in truth columns offline from recorded columns while packing (user, 1 Dec).

Only labels that follow exactly from what the collector recorded are rebuilt:

- ``grip_change``: the D67 / D68 grip-change heads from the per-tick ``grip``
  column (the collector's own ``EventTruth.grip_change`` reads the same
  world grip at the same tick). The stored grip is float32, so the log
  ratio carries float32 rounding (~1e-7).

The old drop window and world drop_m identify drop height on marked ticks.
The push schedule and full-rate IMU / wheel samples are absent. C2 floors
need measurements, so this relabel preserves the round-3 drop label.
The raw collect folders are never written; the labels go into a new pack.
"""

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from deep.data.collection.event_truth import GRIP_CHANGE_WINDOW_S
from deep.s2.targets import RECORDED_COLUMN_BY_NAME

OFFLINE_LABEL_SETS = ("grip_change",)
OFFLINE_RULES = {
    "grip_change": "D67/D68 grip-change heads from the per-tick grip column "
    "(deep/data/pack/offline_labels.py, as EventTruth.grip_change)",
}


def grip_change_columns(
    grip: NDArray[np.floating], time_s: NDArray[np.floating]
) -> dict[str, NDArray[np.float64]]:
    """Return the four grip-change label columns, each float64 (tick_count,).

    Parameters
    ----------
    grip
        float (tick_count,) friction coefficient per tick, ratio.
    time_s
        float (tick_count,) elapsed episode time per tick, s.
    """
    tick_count = len(grip)
    columns = {
        name: np.full(tick_count, np.nan)
        for name in (
            "grip_changed_recent",
            "grip_ratio_log",
            "time_since_grip_change_s",
            "grip_lower_bound",
        )
    }
    if tick_count == 0:
        return columns
    previous_grip, last_change_s, ratio_log = float(grip[0]), -math.inf, math.nan
    for tick_index in range(tick_count):
        current_grip, elapsed_s = float(grip[tick_index]), float(time_s[tick_index])
        if current_grip != previous_grip:
            is_positive = current_grip > 0 and previous_grip > 0
            ratio_log = math.log(current_grip / previous_grip) if is_positive else math.nan
            previous_grip, last_change_s = current_grip, elapsed_s
        age_s = elapsed_s - last_change_s
        columns["grip_changed_recent"][tick_index] = float(age_s < GRIP_CHANGE_WINDOW_S)
        columns["grip_ratio_log"][tick_index] = ratio_log
        columns["time_since_grip_change_s"][tick_index] = age_s if math.isfinite(age_s) else np.nan
        columns["grip_lower_bound"][tick_index] = current_grip
    return columns


class OfflineLabels:
    """Fill the selected label sets into a truth matrix of the extended width."""

    def __init__(self, label_sets: Sequence[str]) -> None:
        unknown = sorted(set(label_sets) - set(OFFLINE_LABEL_SETS))
        if unknown:
            raise ValueError(f"unknown offline label sets {unknown}; known {OFFLINE_LABEL_SETS}")
        self.label_sets = tuple(sorted(set(label_sets)))

    def apply(self, truth: NDArray, time_s: NDArray, width: int) -> NDArray[np.float32]:
        """Return a float32 (tick_count, width) copy with the rebuilt columns filled.

        Columns the episode recorded itself are kept (recorded beats rebuilt).
        """
        filled = np.full((len(truth), width), np.nan, np.float32)
        filled[:, : truth.shape[1]] = truth
        grip = truth[:, RECORDED_COLUMN_BY_NAME["grip"]]
        for name, values in grip_change_columns(grip, time_s).items():
            column = RECORDED_COLUMN_BY_NAME[name]
            if not np.isfinite(filled[:, column]).any():
                filled[:, column] = values
        return filled

    def metadata(self) -> dict[str, object]:
        """Return the provenance written into the pack manifest."""
        return {"sets": list(self.label_sets), "rules": [OFFLINE_RULES[n] for n in self.label_sets]}
