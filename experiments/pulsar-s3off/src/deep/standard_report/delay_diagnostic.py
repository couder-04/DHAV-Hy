"""Command-delay gains, label distributions and W2 reset counts for C5."""

from collections import Counter, defaultdict
from typing import TYPE_CHECKING

import numpy as np

from deep.s2.networks.tcn import store_head_indices
from deep.standard_report.slice_layout import ONSET_BINS, tick_slices
from deep.standard_report.tables_io import write_csv

if TYPE_CHECKING:
    from pathlib import Path

    from deep.s2.networks.config import GuesserConfig
    from deep.standard_report.prediction_rows import HeadRows

DELAY_HEAD = "cmd_delay_ms"


class DelayDiagnostic:
    """Accumulate C5 by driver and scoring set without keeping prediction rows."""

    def __init__(self, config: "GuesserConfig") -> None:
        self.store_names = tuple(store_head_indices(config))
        self.column = config.extra["head_names"].index(DELAY_HEAD)
        self.distribution = defaultdict(Counter)
        self.resets = defaultdict(Counter)
        self.scored = defaultdict(Counter)

    def add(self, rows: "HeadRows") -> None:
        """Add physical delay labels, finite scored losses, and full-episode reset counts."""
        episode = rows.episode
        key = (episode.set_name, str(episode.raw.get("driver", "unknown")))
        labels = episode.get_labels([DELAY_HEAD])[:, 0]
        values, counts = np.unique(labels[np.isfinite(labels)], return_counts=True)
        self.distribution[key].update(dict(zip(values.tolist(), counts.tolist(), strict=True)))
        mask = rows.surprise_mask
        if mask is None:
            raise ValueError("C5 requires W2 reset masks")
        names = self.store_names or tuple(f"store_{column}" for column in range(mask.shape[1]))
        self.resets[key].update(dict(zip(names, mask.sum(0).tolist(), strict=True)))
        self.resets[key]["policy_ticks"] += len(mask)
        self.resets[key]["episodes"] += 1
        codes, _ = tick_slices(episode, rows.ticks)
        delta = rows.model_loss[:, self.column] - rows.prior_loss[:, self.column]
        for index, interval in enumerate(ONSET_BINS):
            selected = delta[(codes[1] == index) & np.isfinite(delta)]
            self.scored[key + (interval,)].update(rows=selected.size, gain_sum=selected.sum())

    def write(self, out: "Path") -> None:
        """Write per-delay frequencies, W2 counts and mean NLL differences."""
        write_csv(
            out / "cmd_delay_distribution.csv",
            [
                dict(split=split, driver=driver, delay_ms=delay, ticks=ticks)
                for (split, driver), counts in sorted(self.distribution.items())
                for delay, ticks in sorted(counts.items())
            ],
        )
        write_csv(
            out / "w2_resets.csv",
            [
                dict(split=split, driver=driver, **counts)
                for (split, driver), counts in sorted(self.resets.items())
            ],
        )
        write_csv(
            out / "cmd_delay_time_gain.csv",
            [
                dict(
                    split=split,
                    driver=driver,
                    episode_time=interval,
                    rows=counts["rows"],
                    gain_nats=counts["gain_sum"] / counts["rows"] if counts["rows"] else None,
                )
                for (split, driver, interval), counts in sorted(self.scored.items())
            ],
        )


def floor_rows(report: dict) -> list[dict]:
    """Flatten the Q2 floor-occupancy summary into one row per set and head."""
    return [
        dict(split=split, head=head, **values)
        for split, heads in report.items()
        for head, values in heads.items()
    ]
