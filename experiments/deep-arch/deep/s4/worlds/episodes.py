"""Episode lengths of B0 and the interface of the world-weighting arms (D101, D102)."""

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

# D101: 75 % of robots 20 s, 20 % 60 s, 5 % 240 s.
EPISODE_LENGTHS_S = (20.0, 60.0, 240.0)
EPISODE_LENGTH_SHARES = (0.75, 0.20, 0.05)


def draw_episode_lengths_s(count: int, rng: np.random.Generator) -> NDArray[np.float64]:
    """Draw float64 (count,) episode lengths (s) with the D101 shares."""
    return rng.choice(np.array(EPISODE_LENGTHS_S), size=count, p=np.array(EPISODE_LENGTH_SHARES))


class WorldWeighting(Protocol):
    """Hook for arms 6-1 (failure-weighted), 6-2 (curriculum), 6-3 (replay); not built in B0."""

    def probabilities(self, pool_size: int) -> NDArray[np.float64]:
        """Return float64 (pool_size,) draw probabilities over a pool of feasible worlds."""
        ...

    def record_outcomes(self, world_indices: Sequence[int], outcomes: Sequence[float]) -> None:
        """Record per-episode outcomes (e.g. 1 for a fall or leg hit) of drawn worlds."""
        ...


class UniformWeighting:
    """B0: every feasible world equally likely; outcomes are ignored."""

    def probabilities(self, pool_size: int) -> NDArray[np.float64]:
        """Return the uniform distribution over the pool."""
        return np.full(pool_size, 1.0 / pool_size)

    def record_outcomes(self, world_indices: Sequence[int], outcomes: Sequence[float]) -> None:
        """Ignore outcomes: B0 draws uniformly over F."""
        del world_indices, outcomes


def pick_worlds(
    pool_size: int, count: int, weighting: WorldWeighting, rng: np.random.Generator
) -> NDArray[np.int64]:
    """Return int64 (count,) indices into a pool of feasible worlds, drawn by the weighting."""
    return rng.choice(pool_size, size=count, p=weighting.probabilities(pool_size))
