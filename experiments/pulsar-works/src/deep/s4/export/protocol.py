"""Interfaces of the parts inside the exported TorchScript file, and the training-only mark.

The file holds three parts (D56: several networks and switches inside one
file are allowed):

- S2 network: ``forward(frames)`` with float32 (batch, history_ticks, 60)
  S1 frames, oldest first, returns ``(belief, ensemble_spread)``: the
  belief vector float32 (batch, S2_BELIEF_SIZE) of `deep.s2.belief_vector`
  in physical units, and the ensemble spread float32 (batch,
  GAUSS_HEAD_COUNT) in the limiter's Gaussian order (zeros for one
  member); a buffer ``spike_values`` float32 (12,) with the point-mass
  value of each two-part head (``TWO_PART_HEAD_NAMES`` order, head
  units); and a ``@torch.jit.export`` ``reset()``.
- S3 limiter: ``deep.s3.limiter.limiter.S3Limiter`` built for batch 1; it
  reads the belief through ``LimiterBeliefView``.
- Actor: ``forward(actor_input)`` float32 (batch, ACTOR_INPUT_SIZE) to
  (batch, 16) actions. A `SquashedGaussianActor` is exported through
  `DeterministicActor` (B tanh(mean)). Parameter count <= ~1 M (D98).

A module whose ``is_training_only`` attribute is True (a critic, a teacher,
a damping-shim driver: D86) must never be exported.
"""

from torch import nn

from deep.s4.observations.layout import ActorObservationLayout

ACTION_COUNT = 16
TRAINING_ONLY_ATTRIBUTE = "is_training_only"
# The exported actor reads the same E0 layout S4 trains on: frame 60 + belief 113 + S3 37.
ACTOR_INPUT_SIZE = ActorObservationLayout().size


class TrainingOnlyModuleError(ValueError):
    """An export was asked to include a module marked training-only."""


def mark_training_only(module: nn.Module) -> nn.Module:
    """Mark ``module`` so that the export refuses it; return it for chaining."""
    setattr(module, TRAINING_ONLY_ATTRIBUTE, True)
    return module


def training_only_paths(module: nn.Module) -> list[str]:
    """Return the dotted names of every submodule (or the module, "") marked training-only."""
    return [
        name
        for name, submodule in module.named_modules()
        if getattr(submodule, TRAINING_ONLY_ATTRIBUTE, False) is True
    ]


def parameter_count(module: nn.Module) -> int:
    """Return the number of parameters (weights and biases) of a module."""
    return sum(parameter.numel() for parameter in module.parameters())
