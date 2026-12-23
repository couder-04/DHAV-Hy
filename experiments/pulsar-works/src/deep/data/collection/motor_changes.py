"""Schedule an opt-in change in motor torque capability during collection."""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MotorChangeConfig:
    """Set the episode share, number of changes, and relative torque capability."""

    mid_run_motor_share: float = 0.0
    motor_change_count: int | None = None
    motor_change_factor: float | None = None

    def __post_init__(self) -> None:
        """Require the event count and factor when a nonzero share is selected."""
        if not 0 <= self.mid_run_motor_share <= 1:
            raise ValueError("mid_run_motor_share must be in [0, 1]")
        if self.mid_run_motor_share and (
            type(self.motor_change_count) is not int
            or self.motor_change_count < 1
            or self.motor_change_factor is None
            or not math.isfinite(self.motor_change_factor)
            or self.motor_change_factor <= 0
            or self.motor_change_factor == 1
        ):
            raise ValueError("motor changes require a positive count and positive non-unit factor")

    def ticks(self, tick_count: int, rng: np.random.Generator) -> tuple[int, ...]:
        """Draw distinct interior policy ticks for selected episodes."""
        if not self.mid_run_motor_share or rng.random() >= self.mid_run_motor_share:
            return ()
        count = self.motor_change_count
        if count is None or count >= tick_count:
            raise ValueError("motor_change_count must be less than the episode tick count")
        return tuple(
            sorted(int(tick) + 1 for tick in rng.choice(tick_count - 1, count, replace=False))
        )
