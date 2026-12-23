"""Training-only driver classification with gradient reversal at the trunk."""

import torch
from torch import Tensor, nn


class ReverseGradient(torch.autograd.Function):
    """Pass features forward and multiply their backward gradient by minus strength."""

    @staticmethod
    def forward(context: object, features: Tensor, strength: float) -> Tensor:
        """Return the input features with their original shape and dtype."""
        context.strength = strength
        return features.view_as(features)

    @staticmethod
    def backward(context: object, gradient: Tensor) -> tuple[Tensor, None]:
        """Reverse and scale the feature gradient, leaving the strength fixed."""
        return -context.strength * gradient, None


class DriverJudge(nn.Module):
    """Predict a training driver class at each float trunk feature vector."""

    def __init__(self, trunk_width: int, options: dict) -> None:
        super().__init__()
        self.strength = options["lambda"]
        self.network = nn.Sequential(
            nn.Linear(trunk_width, options["hidden"] or trunk_width),
            nn.ReLU(),
            nn.Linear(options["hidden"] or trunk_width, options["classes"]),
        )

    def forward(self, features: Tensor) -> Tensor:
        """Return driver logits (..., driver) from float features (..., trunk width)."""
        return self.network(ReverseGradient.apply(features, self.strength))
