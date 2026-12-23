"""Fading weights for training-only guides: reference priors and the anchor (D71, D85, D97).

D71: a reference may guide S4 only as a prior whose weight fades to 0 during training, and the
final gait must stand without it. D85 cites Ajitesh's gallop prior (weight 1 until iteration
350, linear to 0 at 750) as the one proven shape; the lengths and shape here are required
config, because the design leaves them to the arm.
"""

import math
from dataclasses import dataclass
from typing import Literal

FadeShape = Literal["linear", "cosine"]


@dataclass(frozen=True, kw_only=True)
class FadeSchedule:
    """A weight that holds, then fades to exactly 0, over the fraction of training.

    Attributes
    ----------
    start_weight : float
        Weight before the fade starts. Required.
    fade_start_fraction, fade_end_fraction : float
        Fractions of training where the fade starts and where the weight reaches 0
        (0 <= start < end <= 1). Required.
    shape : FadeShape
        "linear" or "cosine" between the two fractions. Required.
    """

    start_weight: float
    fade_start_fraction: float
    fade_end_fraction: float
    shape: FadeShape

    def __post_init__(self) -> None:
        """Reject a fade that never ends inside training (D71: it must reach 0)."""
        if not 0.0 <= self.fade_start_fraction < self.fade_end_fraction <= 1.0:
            raise ValueError("need 0 <= fade_start_fraction < fade_end_fraction <= 1")
        if self.start_weight < 0.0:
            raise ValueError("start_weight must not be negative")
        if self.shape not in ("linear", "cosine"):
            raise ValueError(f"unknown fade shape {self.shape!r}")

    def weight_at(self, training_fraction: float) -> float:
        """Return the weight at a fraction of training in [0, 1]; exactly 0 after the fade."""
        span = self.fade_end_fraction - self.fade_start_fraction
        progress = min(max((training_fraction - self.fade_start_fraction) / span, 0.0), 1.0)
        if progress >= 1.0:
            return 0.0
        if self.shape == "cosine":
            progress = 0.5 * (1.0 - math.cos(math.pi * progress))
        return self.start_weight * (1.0 - progress)


class FadingWeight:
    """The current value of one `FadeSchedule`, moved by the runner once per iteration.

    The PPO runner calls `set_training_fraction` through its schedule hooks; terms and losses
    read `value`. A weight that is never set reads the schedule's start (fraction 0).
    """

    def __init__(self, schedule: FadeSchedule) -> None:
        self.schedule = schedule
        self.value = schedule.weight_at(0.0)

    def set_training_fraction(self, training_fraction: float) -> None:
        """Move the weight to its value at ``training_fraction``."""
        self.value = self.schedule.weight_at(training_fraction)
