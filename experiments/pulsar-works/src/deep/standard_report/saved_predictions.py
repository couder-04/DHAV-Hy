"""Stream original episode segments from a trainer prediction NPZ."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from deep.standard_report.episode_source import EpisodeSource
from deep.standard_report.prediction_rows import HeadRows, ScoreHeads, StitchRows, set_tick_losses
from deep.training.prediction_files import load_pred

STITCH_FIELDS = ("sequence_id", "seam_age_s", "sequence_time_s", "trunk_norm")
PREDICTION_FIELDS = ("tick", "Y", "mu", "sigma", "p")


def _check_stitch(predictions: dict) -> None:
    row_count = len(predictions["epi"])
    for name, dtype in zip(
        STITCH_FIELDS, (np.int64, np.float32, np.float32, np.float32), strict=True
    ):
        values = predictions.get(name)
        if values is None or values.shape != (row_count,) or values.dtype != dtype:
            raise ValueError(f"{predictions['path']}: unexpected {name} shape or dtype")
    for clock in ("seam_age_s", "sequence_time_s"):
        if not (np.isfinite(predictions[clock]) & (predictions[clock] >= 0)).all():
            raise ValueError(f"{predictions['path']}: invalid {clock}")


def _indices(predictions: dict, *, is_stitched: bool) -> dict:
    keys = predictions.get("epi_key")
    if keys is None:
        raise ValueError(f"{predictions['path']}: epi_key is required to join original episodes")
    if keys.shape != predictions["tick"].shape:
        raise ValueError(f"{predictions['path']}: epi_key and tick shapes differ")
    primary = predictions["sequence_id"] if is_stitched else predictions["epi"]
    order = np.lexsort((predictions["tick"], primary, keys))
    keys, primary = keys[order], primary[order]
    boundaries = np.flatnonzero((keys[1:] != keys[:-1]) | (primary[1:] != primary[:-1])) + 1
    indices: dict[str, list[np.ndarray]] = {}
    for segment in np.split(order, boundaries):
        if len(segment):
            key = str(predictions["epi_key"][segment[0]])
            indices.setdefault(key, []).append(segment)
    return indices


def saved_rows(
    run_dir: Path, split: str, source: EpisodeSource, heads: ScoreHeads
) -> Iterator[HeadRows]:
    """Join an NPZ to full label timelines on the original key and int64 tick.

    Stitched rows are reduced separately for each sequence and original episode.
    The caller can then bootstrap all segments of the same episode together.
    """
    is_stitched = split.endswith("_stitched")
    predictions = load_pred(run_dir, split, has_sequences=is_stitched)
    kinds = ["gauss" if head in heads.gaussian_heads else "bern" for head in heads.guesses]
    if predictions["guesses"] != heads.guesses or predictions["kinds"] != kinds:
        raise ValueError(f"{predictions['path']}: head layout differs from the run metadata")
    if is_stitched:
        _check_stitch(predictions)
    indices = _indices(predictions, is_stitched=is_stitched)
    for episode in source.episodes((split.removesuffix("_stitched"),)):
        for segment in indices.pop(episode.key, ()):
            values = [predictions[name][segment] for name in PREDICTION_FIELDS]
            ticks = values[0]
            if np.any(ticks >= len(episode.time_s)):
                raise ValueError(f"{episode.key}: scored tick is outside original episode")
            if not np.array_equal(predictions["t"][segment], episode.time_s[ticks]):
                raise ValueError(f"{episode.key}: prediction clock differs from original episode")
            stitched = (
                StitchRows(*(predictions[name][segment] for name in STITCH_FIELDS))
                if is_stitched
                else None
            )
            spike_p = predictions["spike_p"][segment] if "spike_p" in predictions else None
            rows = HeadRows(episode, *values, stitched=stitched, spike_p=spike_p)
            set_tick_losses(heads, rows)
            yield rows
    if indices:
        raise ValueError(
            f"{predictions['path']}: {len(indices)} episode keys were not in the split"
        )
