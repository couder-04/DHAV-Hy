"""Run fixed stitched validation sequences and retain original episode row keys."""

from typing import TYPE_CHECKING

import numpy as np

from deep.training.prediction import (
    PREDICTION_FIELDS,
    PredictionOptions,
    add_episode_rows,
    autocast_context,
    joined_rows,
    prediction_heads,
    prediction_mask,
)
from deep.training.run_config import StitchSettings
from deep.training.stitched_sampler import StitchedSampler
from deep.training.stitched_sequence import SequenceRows, episode_durations_s, sequence_rows
from deep.training.store import Store

if TYPE_CHECKING:
    from deep.s2.networks.base import Base

STITCHED_FIELDS = ("sequence_id", "seam_age_s", "sequence_time_s", "trunk_norm")


def _batch_outputs(
    model: "Base", store: Store, rows: list[SequenceRows], chunk_s: float, precision: str
) -> list[dict[str, np.ndarray]]:
    """Return per sequence the physical head outputs and trunk norms, (tick, ...) host arrays."""
    import torch  # noqa: PLC0415 - torch loads with the trainer

    from deep.s2.networks.chunk import ChunkClock  # noqa: PLC0415
    from deep.s2.networks.h1_parts import to_units  # noqa: PLC0415
    from deep.training.stitched_batch import chunk_slices, pad_sequences  # noqa: PLC0415

    batch = pad_sequences(rows, store)
    output_names = prediction_heads(model)
    outputs = {name: [] for name in (*output_names, "trunk_norm")}
    state = model.zero_state(len(rows), store.x.new_zeros((), device=store.device))
    with torch.no_grad():
        for chunk in chunk_slices(batch.tick_count, chunk_s):
            chunk_rows = batch.row_index[:, chunk]
            inputs = store.x[chunk_rows].to(store.device, non_blocking=True)
            periods_s = (
                store.tick_periods_s[chunk_rows].to(store.device, non_blocking=True)
                if getattr(model, "needs_tick_periods", False)
                else None
            )
            elapsed_s = batch.elapsed_s[:, chunk].to(store.device, non_blocking=True)
            with autocast_context(store.device, precision):
                heads, features, state = model.forward_chunk(
                    inputs, state, ChunkClock(chunk.start, elapsed_s, periods_s)
                )
            physical = to_units(model, heads)
            for name in output_names:
                values = physical[name]
                assert values is not None
                outputs[name].append(values)
            outputs["trunk_norm"].append(torch.linalg.vector_norm(features.float(), dim=-1))
        joined = {name: torch.cat(parts, 1).cpu().numpy() for name, parts in outputs.items()}
    return [
        {name: values[position, :length] for name, values in joined.items()}
        for position, length in enumerate(batch.lengths)
    ]


def predict_stitched(
    model: "Base", store: Store, stitching: StitchSettings, options: PredictionOptions
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return supervised calibrated predictions and per-tick stitched metadata.

    The extra columns are (tick,) int64 sequence id, and float32 seam age
    (s), sequence time (s), and trunk L2 norm.
    """
    durations_s = episode_durations_s(store)
    sampler = StitchedSampler(durations_s, stitching.validation_seed, stitching)
    output_names = prediction_heads(model)
    rows = {name: [] for name in (*PREDICTION_FIELDS, *output_names)}
    metadata = {name: [] for name in STITCHED_FIELDS}
    model.eval()
    sequences = list(sampler.validation_sequences())
    for start in range(0, len(sequences), options.chunk):
        group = sequences[start : start + options.chunk]
        group_rows = [sequence_rows(sequence, store, durations_s) for sequence in group]
        group_outputs = _batch_outputs(
            model, store, group_rows, stitching.chunk_s, options.precision
        )
        for sequence, ticks, outputs in zip(group, group_rows, group_outputs, strict=True):
            extra = dict(
                sequence_id=ticks.sequence_id,
                seam_age_s=ticks.seam_age_s.astype(np.float32),
                sequence_time_s=ticks.sequence_time_s.astype(np.float32),
                trunk_norm=outputs["trunk_norm"],
            )
            first = 0
            for episode in sequence.episode_indices:
                end = first + int(store.lens[episode])
                episode_outputs = {name: outputs[name][first:end] for name in output_names}
                add_episode_rows(rows, store, episode, episode_outputs, options.stride)
                keep = prediction_mask(store, episode, options.stride)
                for name in STITCHED_FIELDS:
                    metadata[name].append(extra[name][first:end][keep])
                first = end
    return joined_rows(rows, model, store.Y_host.shape[1]), {
        name: np.concatenate(parts) for name, parts in metadata.items()
    }
