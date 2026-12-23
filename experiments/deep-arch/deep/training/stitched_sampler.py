"""Group one set's seeded episode stream into deterministic sequences."""

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from deep.training.run_config import StitchSettings
from deep.training.sampler import EpisodeSampler


@dataclass(frozen=True)
class StitchedSequence:
    """Sequence id and the ordered indices in its episode store."""

    sequence_id: int
    episode_indices: tuple[int, ...]


class StitchedSampler:
    """Partition the EpisodeSampler stream at independently sampled lengths.

    The cached cursor only avoids replay: generating up to any sequence id
    gives the same partition regardless of the order of calls.
    """

    def __init__(self, durations_s: np.ndarray, seed: int, settings: StitchSettings) -> None:
        if durations_s.ndim != 1 or not (np.isfinite(durations_s) & (durations_s > 0)).all():
            raise ValueError("stitching requires positive finite episode durations in seconds")
        self.durations_s = durations_s.copy()
        self.episodes = EpisodeSampler(len(durations_s), seed, 1)
        self.settings = settings
        self._sequence_ends = [0]

    def _episode_at(self, position: int) -> int:
        epoch, offset = divmod(position, self.episodes.n)
        return int(self.episodes.order(epoch)[offset])

    def _sequence_end(self, sequence_id: int, start: int, *, stop: int | None = None) -> int:
        rng = np.random.default_rng([self.episodes.seed, sequence_id])
        target_s = rng.uniform(self.settings.min_length_s, self.settings.max_length_s)
        duration_s = 0.0
        position = start
        while duration_s < target_s and (stop is None or position < stop):
            duration_s += self.durations_s[self._episode_at(position)]
            position += 1
        return position

    def _ensure_sequences(self, count: int) -> None:
        while len(self._sequence_ends) <= count:
            sequence_id = len(self._sequence_ends) - 1
            self._sequence_ends.append(self._sequence_end(sequence_id, self._sequence_ends[-1]))

    def _sequence(self, sequence_id: int, start: int, stop: int) -> StitchedSequence:
        return StitchedSequence(
            sequence_id, tuple(self._episode_at(position) for position in range(start, stop))
        )

    def batch_at(self, update: int) -> tuple[StitchedSequence, ...]:
        """Return the logical batch of sequences at a zero-based update."""
        first = update * self.settings.batch_sequences
        end = first + self.settings.batch_sequences
        self._ensure_sequences(end)
        return tuple(
            self._sequence(
                sequence_id, self._sequence_ends[sequence_id], self._sequence_ends[sequence_id + 1]
            )
            for sequence_id in range(first, end)
        )

    def validation_sequences(self) -> Iterator[StitchedSequence]:
        """Use the first permutation once, including any final sequence below target."""
        start = sequence_id = 0
        while start < self.episodes.n:
            end = self._sequence_end(sequence_id, start, stop=self.episodes.n)
            yield self._sequence(sequence_id, start, end)
            start, sequence_id = end, sequence_id + 1

    def updates_for_passes(self, passes: float) -> int:
        """Count updates through the first batch that covers the episode budget."""
        episodes_needed = passes * self.episodes.n
        update_count = 0
        while self._sequence_ends[update_count * self.settings.batch_sequences] < episodes_needed:
            update_count += 1
            self._ensure_sequences(update_count * self.settings.batch_sequences)
        return update_count

    def episode_count_at(self, update: int) -> int:
        """Count episode occurrences in all batches before the given update."""
        count = update * self.settings.batch_sequences
        self._ensure_sequences(count)
        return self._sequence_ends[count]

    def receipt(self, updates: int, keys: list[str]) -> str:
        """Hash the ordered episode keys per update using the episode receipt format."""
        digest = hashlib.sha256()
        for update in range(updates):
            batch_keys = "|".join(
                keys[episode_index]
                for sequence in self.batch_at(update)
                for episode_index in sequence.episode_indices
            )
            digest.update((batch_keys + "\n").encode())
        return digest.hexdigest()
