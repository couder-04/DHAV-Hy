"""Preserve reported loss values while differentiating the clipped objective."""

import torch
from torch import Tensor


class ReportedLoss(torch.autograd.Function):
    """Expose an unclipped scalar in nats with the clipped scalar's gradient."""

    @staticmethod
    def forward(reported_nats: Tensor, objective_nats: Tensor) -> Tensor:
        """Return the detached scalar in nats used for metrics."""
        return reported_nats

    @staticmethod
    def setup_context(
        context: torch.autograd.function.FunctionCtx,
        inputs: tuple[Tensor, Tensor],
        output: Tensor,
    ) -> None:
        """Leave context empty for the identity backward pass."""

    @staticmethod
    def backward(
        context: torch.autograd.function.FunctionCtx, gradient: Tensor
    ) -> tuple[None, Tensor]:
        """Pass the scalar gradient only to the clipped objective."""
        return None, gradient
