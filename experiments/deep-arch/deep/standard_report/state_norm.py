"""Summarize the stitched trunk state norm over the sequence clock."""

from dataclasses import dataclass, field

import numpy as np

from deep.standard_report.prediction_rows import StitchRows
from deep.standard_report.slice_layout import SEQUENCE_BINS, sequence_bins

PERCENTILES = (5, 50, 95)


@dataclass
class StateNorm:
    """Retain unitless float32 per-tick norms for exact within-bin quantiles."""

    percentiles: tuple[float, ...] = PERCENTILES
    norms_by_bin: list[list[np.ndarray]] = field(
        default_factory=lambda: [[] for _ in SEQUENCE_BINS]
    )

    def add(self, rows: StitchRows) -> None:
        """Append finite norms from the current segment."""
        bins = sequence_bins(rows.sequence_time_s)
        for index, chunks in enumerate(self.norms_by_bin):
            chunks.append(rows.trunk_norm[(bins == index) & np.isfinite(rows.trunk_norm)])

    def results(self) -> list[dict]:
        """Return one row per sequence-time bin for the current run and split."""
        results = []
        for name, chunks in zip(SEQUENCE_BINS, self.norms_by_bin, strict=True):
            values = np.concatenate(chunks) if chunks else np.empty(0, np.float32)
            percentiles = (
                np.percentile(values, self.percentiles)
                if len(values)
                else [None] * len(self.percentiles)
            )
            names = [f"p{value:02g}" for value in self.percentiles]
            results.append(
                {
                    "slice": name,
                    "n_ticks": len(values),
                    "mean": values.mean(dtype=np.float64) if len(values) else None,
                    **dict(zip(names, percentiles, strict=True)),
                }
            )
        return results
