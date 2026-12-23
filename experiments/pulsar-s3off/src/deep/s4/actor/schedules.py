"""Schedules for the action-spread caps and the entropy bonus (G21, D96; s4-st-4c).

The organisers' rule (G21): every action's sigma under 0.3 at the submitted checkpoint. The cap
per group (legs, wheels) decays to an end value below 0.3 and the entropy coefficient decays
to 0, so the policy ends confident by construction. Every shape value is required config.
"""

import math
from dataclasses import dataclass
from typing import Literal

G21_STD_LIMIT = 0.3  # organisers' rule: mean_action_std under 0.3 (s4-st-q5, 3b)
DecayShape = Literal["linear", "cosine"]


def decay_fraction(training_fraction: float, end_fraction: float, shape: DecayShape) -> float:
    """Return how far a decay has gone, 0 at the start to 1 at ``end_fraction`` of training."""
    if not 0.0 < end_fraction <= 1.0:
        raise ValueError("end_fraction must be in (0, 1]")
    linear = min(max(training_fraction / end_fraction, 0.0), 1.0)
    if shape == "linear":
        return linear
    if shape == "cosine":
        return 0.5 * (1.0 - math.cos(math.pi * linear))
    raise ValueError(f"unknown decay shape {shape!r}")


@dataclass(frozen=True, kw_only=True)
class SpreadCapSchedule:
    """Action-spread cap per group, in action units, decaying from start to end.

    Attributes
    ----------
    leg_start_cap, wheel_start_cap : float
        Caps at the start of training (required; Deepak capped wheels at 0.5, s4-st-q5).
    end_cap : float
        Cap for both groups once the decay ends; must be below 0.3 (G21). Required.
    end_fraction : float
        Fraction of training at which the decay ends. Required.
    shape : DecayShape
        "linear" or "cosine". Required.
    """

    leg_start_cap: float
    wheel_start_cap: float
    end_cap: float
    end_fraction: float
    shape: DecayShape

    def __post_init__(self) -> None:
        """Enforce G21 at the end of the schedule."""
        if not 0.0 < self.end_cap < G21_STD_LIMIT:
            raise ValueError(f"end_cap must be in (0, {G21_STD_LIMIT}) (G21)")

    def caps_at(self, training_fraction: float) -> tuple[float, float]:
        """Return (leg_cap, wheel_cap) at a fraction of training in [0, 1]."""
        progress = decay_fraction(training_fraction, self.end_fraction, self.shape)
        leg_cap = self.leg_start_cap + progress * (self.end_cap - self.leg_start_cap)
        wheel_cap = self.wheel_start_cap + progress * (self.end_cap - self.wheel_start_cap)
        return leg_cap, wheel_cap


@dataclass(frozen=True, kw_only=True)
class EntropySchedule:
    """Entropy-bonus coefficient decaying to 0 (s4-st-4c: 0.01 -> 0, value to check: required).

    Attributes
    ----------
    start_coefficient : float
        Coefficient at the start of training.
    end_fraction : float
        Fraction of training at which it reaches 0.
    shape : DecayShape
        "linear" or "cosine".
    """

    start_coefficient: float
    end_fraction: float
    shape: DecayShape

    def coefficient_at(self, training_fraction: float) -> float:
        """Return the entropy coefficient at a fraction of training in [0, 1]."""
        progress = decay_fraction(training_fraction, self.end_fraction, self.shape)
        return self.start_coefficient * (1.0 - progress)
