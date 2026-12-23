"""Build the start-of-episode history from an explicit fill strategy."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class FillStatistics:
    """Hold the float64 training mean and standard deviation by channel."""

    mean: np.ndarray
    std: np.ndarray

    def to_dict(self) -> list[list[float]]:
        """Write the checkpoint's existing [mean, std] payload."""
        return [self.mean.tolist(), self.std.tolist()]

    @classmethod
    def from_dict(cls, values: list[list[float]]) -> "FillStatistics":
        """Read the checkpoint's existing [mean, std] payload."""
        mean, std = values
        return cls(np.asarray(mean, dtype=np.float64), np.asarray(std, dtype=np.float64))


class HistoryFill(Protocol):
    """Supply float64 history frames in oldest-to-newest order."""

    def fill(self, first_frame: np.ndarray, depth: int) -> np.ndarray:
        """Build (depth, channel_count) rows ending with the first frame."""
        ...


class CopyFill:
    """Treat the first frame as the observation for every earlier tick."""

    def fill(self, first_frame: np.ndarray, depth: int) -> np.ndarray:
        """Repeat the first frame for all history rows."""
        return np.tile(np.asarray(first_frame, dtype=np.float64), (depth, 1))


class ZeroFill:
    """Fill all rows preceding the first frame with raw zeros."""

    def fill(self, first_frame: np.ndarray, depth: int) -> np.ndarray:
        """Build zero history with the first frame as the newest row."""
        frames = np.zeros((depth, first_frame.size), dtype=np.float64)
        frames[-1] = first_frame
        return frames


class RandomFill:
    """Draw independent Gaussian history frames using a private generator."""

    def __init__(self, statistics: FillStatistics | None, seed: int | None = None) -> None:
        self.statistics = statistics
        self._rng = np.random.default_rng(seed)

    def fill(self, first_frame: np.ndarray, depth: int) -> np.ndarray:
        """Draw history rows and set the newest row to the first frame."""
        mean = 0.0 if self.statistics is None else self.statistics.mean
        std = 1.0 if self.statistics is None else self.statistics.std
        # Keep the draw for the overwritten row to preserve the RNG sequence.
        frames = self._rng.normal(mean, std, (depth, first_frame.size))
        frames[-1] = first_frame
        return frames


class MeanFill:
    """Fill earlier rows with the training mean for zero after normalization."""

    def __init__(self, mean: ArrayLike) -> None:
        self.mean = np.asarray(mean, dtype=np.float64)

    def fill(self, first_frame: np.ndarray, depth: int) -> np.ndarray:
        """Repeat the training mean before the first observed frame."""
        frames = np.tile(self.mean, (depth, 1))
        frames[-1] = first_frame
        return frames


FILLS = {
    "copies": CopyFill,
    "zeros": ZeroFill,
    "zero_after_norm": MeanFill,
    "random": RandomFill,
    "user": RandomFill,
}
