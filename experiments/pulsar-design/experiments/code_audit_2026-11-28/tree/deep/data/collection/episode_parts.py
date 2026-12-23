"""Buffer collection rows and write the paired part files consumed by the dataset loader."""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from numpy.typing import NDArray

AtomicWriter = Callable[[Path, Callable[[BinaryIO], object]], None]
DriverRange = tuple[NDArray[np.floating], NDArray[np.floating]]
EpisodeMetadata = dict[str, Any]


@dataclass(frozen=True, kw_only=True)
class RecordedTick:
    """One policy tick in encoded frame units, plus truth and episode time.

    Frames have shape (60,) and the input floating dtype. The sent action
    (16,) and the ordered truth vector are float32. When enabled, the OU
    offset is float32 with shape (16,) in normalized action units.
    """

    seen_frame: NDArray[np.floating]
    clean_frame: NDArray[np.floating]
    sent_action: NDArray[np.float32]
    truth: NDArray[np.float32]
    elapsed_s: float
    episode_index: int
    exciting_segment: int | None = None
    action_noise_ou: NDArray[np.float32] | None = None


class EpisodeParts:
    """Buffer complete episodes for one worker and persist them in numbered parts."""

    def __init__(
        self,
        output_dir: Path,
        worker_index: int,
        driver_physics: Sequence[dict[str, float]],
        driver_ranges: Sequence[DriverRange],
    ) -> None:
        self.output_dir, self.worker_index = output_dir, worker_index
        self.driver_physics, self.driver_ranges = driver_physics, driver_ranges
        self.part_index = 0
        self.episodes: list[EpisodeMetadata] = []
        self._seen: list[NDArray[np.float32]] = []
        self._clean: list[NDArray[np.float32]] = []
        self._sent: list[NDArray[np.float32]] = []
        self._truth: list[NDArray[np.float32]] = []
        self._elapsed_s: list[float] = []
        self._episode_indices: list[int] = []
        self._exciting_segments: list[int] = []
        self._action_noise_ou: list[NDArray[np.float32]] = []

    @property
    def tick_count(self) -> int:
        """Return the number of rows waiting to be written."""
        return len(self._elapsed_s)

    def append(self, tick: RecordedTick) -> None:
        """Record a tick independently of the mutable policy and sensor buffers."""
        self._seen.append(tick.seen_frame.astype(np.float32))
        self._clean.append(tick.clean_frame.astype(np.float32))
        self._sent.append(tick.sent_action.copy())
        self._truth.append(tick.truth)
        self._elapsed_s.append(tick.elapsed_s)
        self._episode_indices.append(tick.episode_index)
        if tick.exciting_segment is not None:
            self._exciting_segments.append(tick.exciting_segment)
        if tick.action_noise_ou is not None:
            self._action_noise_ou.append(tick.action_noise_ou.copy())

    def truncate(self, tick_count: int) -> None:
        """Discard partial rows from a failed episode."""
        del self._seen[tick_count:]
        del self._clean[tick_count:]
        del self._sent[tick_count:]
        del self._truth[tick_count:]
        del self._elapsed_s[tick_count:]
        del self._episode_indices[tick_count:]
        del self._exciting_segments[tick_count:]
        del self._action_noise_ou[tick_count:]

    def save(self, atomic_write: AtomicWriter) -> None:
        """Flush a part, publishing metadata before its array archive."""
        if not self.episodes:
            return
        stem = self.output_dir / f"part_{self.worker_index:03d}_{self.part_index:03d}"
        metadata = {
            "episodes": self.episodes,
            "phys": self.driver_physics,
            "driver_ranges": [
                [lower.tolist(), upper.tolist()] for lower, upper in self.driver_ranges
            ],
        }
        # A reader that sees the NPZ can always find its JSON.
        atomic_write(
            stem.with_suffix(".json"),
            lambda stream: stream.write(json.dumps(metadata, indent=1).encode()),
        )
        if self.tick_count:
            arrays = {
                "seen": np.array(self._seen, np.float32),
                "clean": np.array(self._clean, np.float32),
                "sent": np.array(self._sent, np.float32),
                "truth": np.array(self._truth, np.float32),
                "t": np.array(self._elapsed_s, np.float32),
                "epi": np.array(self._episode_indices, np.int64),
            }
            if self._exciting_segments:
                arrays["exciting_segment"] = np.array(self._exciting_segments, np.uint8)
            if self._action_noise_ou:
                arrays["action_noise_ou"] = np.array(self._action_noise_ou, np.float32)
            atomic_write(
                stem.with_suffix(".npz"), lambda stream: np.savez_compressed(stream, **arrays)
            )
        self.truncate(0)
        self.episodes = []
        self.part_index += 1
