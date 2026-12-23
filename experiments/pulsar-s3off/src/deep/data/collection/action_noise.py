"""Generate seeded Ornstein–Uhlenbeck offsets in normalized policy action units."""

import math

import numpy as np
from numpy.typing import NDArray

ACTION_COUNT = 16


class OrnsteinUhlenbeckActionNoise:
    """Maintain independent stationary OU processes for the action channels."""

    def __init__(
        self, rng: np.random.Generator, period_s: float, *, sigma: float, tau_s: float
    ) -> None:
        self._rng = rng
        self._decay = math.exp(-period_s / tau_s)
        self._innovation_scale = sigma * math.sqrt(-math.expm1(-2 * period_s / tau_s))
        self._state = rng.normal(0.0, sigma, ACTION_COUNT)

    def step(self) -> NDArray[np.float32]:
        """Return the next normalized action offset, float32 with shape (16,)."""
        self._state *= self._decay
        self._state += self._innovation_scale * self._rng.standard_normal(ACTION_COUNT)
        return self._state.astype(np.float32)
