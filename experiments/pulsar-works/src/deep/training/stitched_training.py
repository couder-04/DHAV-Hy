"""Accumulate one stitched batch with detached state between time chunks."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

from deep.training.accumulation import loss_sums
from deep.training.prediction import autocast_context
from deep.training.run_config import StitchSettings
from deep.training.speed_options import to_device
from deep.training.stitched_batch import NO_EPISODE, chunk_slices, pad_sequences
from deep.training.stitched_sampler import StitchedSampler
from deep.training.stitched_sequence import SequenceRows, episode_durations_s, sequence_rows
from deep.training.store import Store

if TYPE_CHECKING:
    import torch

    from deep.s2.networks.base import Base


@dataclass(frozen=True)
class StitchedUpdate:
    """Detached float32 scalar losses and host counts for a logical batch."""

    nll: "torch.Tensor"
    ce: "torch.Tensor"
    supervised_ticks: int
    label_entries: int


@dataclass(frozen=True)
class _ChunkObjective:
    """Logical batch denominators and precision for sequence micro-batches."""

    gauss_count: int
    bern_count: int
    tick_count: int
    precision: str
    pos_weight: "torch.Tensor"


class StitchedTraining:
    """Read sequences from one prepared store and accumulate their loss gradients."""

    def __init__(
        self, store: Store, seed: int, settings: StitchSettings, *, is_async_copies: bool = False
    ) -> None:
        self.store = store
        self.is_async_copies = is_async_copies  # train.async_index_copies (speed_options.py)
        self.durations_s = episode_durations_s(store)
        self.sampler = StitchedSampler(self.durations_s, seed, settings)
        self.settings = settings

    def accumulate(
        self, model: "Base", update: int, pos_weight: "torch.Tensor", precision: str
    ) -> StitchedUpdate:
        """Backpropagate each time chunk using the entire logical batch's label counts."""
        store = self.store
        sequences = self.sampler.batch_at(update)
        members = [episode for sequence in sequences for episode in sequence.episode_indices]
        gauss_count = int(store.cnt_g[members].sum())
        bern_count = int(store.cnt_b[members].sum())
        objective = _ChunkObjective(
            gauss_count, bern_count, int(store.lens[members].sum()), precision, pos_weight
        )
        nll_total = ce_total = store.x.new_zeros((), device=store.device)
        rows = [sequence_rows(sequence, store, self.durations_s) for sequence in sequences]
        if self.settings.is_batched:
            micro = self.settings.micro_sequences or len(rows)
            parts = (
                part
                for start in range(0, len(rows), micro)
                for part in self._batch_losses(model, rows[start : start + micro], objective)
            )
        else:  # the one-sequence-at-a-time reference path
            parts = (part for one in rows for part in self._sequence_losses(model, one, objective))
        for nll_part, ce_part in parts:
            nll_total, ce_total = nll_total + nll_part, ce_total + ce_part
        return StitchedUpdate(
            nll_total, ce_total, int(store.n_sup[members].sum()), gauss_count + bern_count
        )

    def _batch_losses(
        self, model: "Base", rows: list[SequenceRows], objective: _ChunkObjective
    ) -> Iterator[tuple["torch.Tensor", "torch.Tensor"]]:
        """Backpropagate a padded (sequence, tick) batch chunk by chunk, state carried detached."""
        from deep.s2.networks.chunk import ChunkClock  # noqa: PLC0415

        store = self.store
        assert store.y is not None
        batch = pad_sequences(rows, store, is_async=self.is_async_copies)
        drivers = None
        if model.driver_judge is not None:
            real = batch.episode_index != NO_EPISODE
            drivers = store.driver_ids[batch.episode_index.clamp_min(0)].where(real, -1)
        reference = store.x.new_zeros((), device=store.device)
        state = model.zero_state(len(rows), reference)
        mask = model.dropout_mask(len(rows), reference)
        for chunk in chunk_slices(batch.tick_count, self.settings.chunk_s):
            chunk_rows = batch.row_index[:, chunk]
            periods_s = store.tick_periods_s[chunk_rows] if model.needs_tick_periods else None
            if periods_s is not None:
                periods_s = periods_s.to(store.device)
            elapsed_s = batch.elapsed_s[:, chunk].to(store.device)
            clock = ChunkClock(chunk.start, elapsed_s, periods_s, mask)
            inputs, labels = store.take_rows(chunk_rows)
            weight = (
                None
                if store.loss_weight is None
                else store.loss_weight[chunk_rows].to(store.device)
            )
            with autocast_context(store.device, objective.precision):
                outputs, _, state = model.forward_chunk(inputs, state, clock)
            nll_sum, ce_sum = loss_sums(model, outputs, labels, objective.pos_weight, weight)
            nll_part = nll_sum / max(objective.gauss_count, 1)
            ce_part = ce_sum / max(objective.bern_count, 1)
            loss = nll_part + ce_part
            if drivers is not None:
                from deep.training.driver_targets import driver_loss  # noqa: PLC0415

                loss = loss + driver_loss(
                    outputs["driver_logits"],
                    drivers[:, chunk].to(store.device),
                    objective.tick_count,
                )
            loss.backward()
            yield nll_part.detach(), ce_part.detach()

    def _sequence_losses(
        self, model: "Base", rows: SequenceRows, objective: _ChunkObjective
    ) -> Iterator[tuple["torch.Tensor", "torch.Tensor"]]:
        import torch  # noqa: PLC0415 - torch loads with the trainer

        from deep.s2.networks.chunk import ChunkClock  # noqa: PLC0415
        from deep.training.driver_targets import driver_loss  # noqa: PLC0415

        store = self.store
        assert store.y is not None
        is_async = self.is_async_copies
        indices = to_device(rows.row_indices, store.x.device, is_async=is_async)
        times_s = to_device(rows.sequence_time_s, store.x.device, torch.float32, is_async=is_async)
        periods_s = store.tick_periods_s[indices] if model.needs_tick_periods else None
        drivers = (
            store.driver_ids[rows.episode_indices].unsqueeze(0)
            if model.driver_judge is not None
            else None
        )
        reference = store.x.new_zeros((), device=store.device)
        state = model.zero_state(1, reference)
        mask = model.dropout_mask(1, reference)
        for chunk in rows.chunks(self.settings.chunk_s):
            chunk_indices = indices[chunk]
            chunk_rows = chunk_indices.unsqueeze(0)
            inputs, labels = store.take_rows(chunk_rows)
            weight = (
                None
                if store.loss_weight is None
                else store.loss_weight[chunk_rows].to(store.device)
            )
            clock = ChunkClock(
                chunk.start,
                times_s[chunk].to(store.device),
                None if periods_s is None else periods_s[chunk].to(store.device),
                mask,
            )
            with autocast_context(store.device, objective.precision):
                outputs, _, state = model.forward_chunk(inputs, state, clock)
            nll_sum, ce_sum = loss_sums(model, outputs, labels, objective.pos_weight, weight)
            nll_part = nll_sum / max(objective.gauss_count, 1)
            ce_part = ce_sum / max(objective.bern_count, 1)
            loss = nll_part + ce_part
            if drivers is not None:
                loss = loss + driver_loss(
                    outputs["driver_logits"],
                    drivers[:, chunk].to(store.device),
                    objective.tick_count,
                )
            loss.backward()
            yield nll_part.detach(), ce_part.detach()
