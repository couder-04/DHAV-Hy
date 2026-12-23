"""Gate likelihood and fitted prior for Gaussian heads with a point mass."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.nn import functional

if TYPE_CHECKING:
    from deep.s2.losses import LossModel
    from deep.s2.networks.head_projection import HeadOutputs


@dataclass(frozen=True)
class SpikeLossParts:
    """Gate and conditional Gaussian sums in nats and int64 counts (spike head,)."""

    spike_sum: Tensor
    spike_count: Tensor
    off_spike_sum: Tensor
    off_spike_count: Tensor


def spike_log_losses(
    model: "LossModel", output: "HeadOutputs", labels: Tensor, is_valid: Tensor
) -> tuple[Tensor, Tensor]:
    """Return gate NLL in nats and bool off-spike membership (..., spike head).

    Labels are float (..., head) in physical units. Validity is bool
    (..., Gaussian head).
    """
    positions = model.config.spike_positions
    indices = [model.gauss_indices[position] for position in positions]
    valid_spike = is_valid[..., positions]
    scalers = model.sc
    is_at_spike = (
        labels[..., indices].double() - scalers.spike_value[indices]
    ).abs() < scalers.spike_tolerance[indices]
    logits = torch.where(valid_spike, output["spike_logit"], 0.0)
    signed_logits = torch.where(is_at_spike, logits, -logits)
    nll = -functional.logsigmoid(signed_logits)
    return torch.where(valid_spike, nll, 0.0), valid_spike & ~is_at_spike


def spike_prior_nll(
    model: "LossModel", labels: NDArray[np.floating], gaussian_nll: NDArray[np.floating]
) -> None:
    """Add the training gate prior in place to float (tick, Gaussian head) nats."""
    scalers = model.sc
    positions = model.config.spike_positions
    indices = [model.gauss_indices[position] for position in positions]
    values = scalers.spike_value[indices].cpu().numpy()
    tolerance = scalers.spike_tolerance[indices].cpu().numpy()
    probability = np.clip(scalers.spike_prior[indices].cpu().numpy(), 1e-4, 1 - 1e-4)
    spike_labels = labels[:, indices].astype(np.float64)
    is_at_spike = np.abs(spike_labels - values) < tolerance
    nll = np.where(
        is_at_spike, -np.log(probability), gaussian_nll[:, positions] - np.log1p(-probability)
    )
    gaussian_nll[:, positions] = np.where(np.isfinite(spike_labels), nll, np.nan)
