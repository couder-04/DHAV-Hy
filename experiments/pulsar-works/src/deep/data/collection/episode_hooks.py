"""Optional scripted input and observation interface for the collection runner."""

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from deep.data.collection.actuators import EpisodeActuator
from deep.data.collection.episode_parts import RecordedTick
from deep.data.collection.episode_world import EpisodeWorld


class ScriptComplete(Exception):  # noqa: N818
    """Return from the evaluator after a scripted episode's final tick."""


class EpisodeHooks(Protocol):
    """Provide a stick and consume runner ticks without changing collection output."""

    def bind(self, world: EpisodeWorld, actuator: EpisodeActuator) -> None:
        """Receive the initialised world and actuator."""

    def command(self, elapsed_s: float) -> NDArray[np.float64]:
        """Return the (3,) stick in m/s, m/s and rad/s."""
        ...

    def record(self, tick: RecordedTick, applied_action: NDArray[np.floating]) -> None:
        """Capture the current tick and the delayed action for the following step."""
