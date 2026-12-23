"""S4 actor: MLP, tanh-squashed Gaussian, spread caps and entropy schedule (A2, G21, D96, D100)."""

from deep.s4.actor.deterministic import DeterministicActor, exportable_actor
from deep.s4.actor.distribution import TanhGaussian, log_one_minus_tanh_squared
from deep.s4.actor.network import (
    ACTOR_HIDDEN_SIZES,
    ActionLayout,
    ActorConfig,
    SquashedGaussianActor,
    parameter_count,
)
from deep.s4.actor.schedules import (
    G21_STD_LIMIT,
    EntropySchedule,
    SpreadCapSchedule,
    decay_fraction,
)

__all__ = [
    "ACTOR_HIDDEN_SIZES",
    "G21_STD_LIMIT",
    "ActionLayout",
    "ActorConfig",
    "DeterministicActor",
    "EntropySchedule",
    "SpreadCapSchedule",
    "SquashedGaussianActor",
    "TanhGaussian",
    "decay_fraction",
    "exportable_actor",
    "log_one_minus_tanh_squared",
    "parameter_count",
]
