"""Fit the p_fall ensemble on (belief features, command, unsafe label) arrays."""

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch.nn import functional

from deep.s3.risk.network import RiskEnsemble


@dataclass(frozen=True)
class RiskTrainingOptions:
    """Optimiser settings (open in the design: set by the experiment)."""

    epoch_count: int
    batch_size: int
    learning_rate: float
    base_seed: int


@dataclass(frozen=True)
class RiskTrainingSet:
    """Training arrays: features float (n, F), command float (n, 3) m/s, m/s, rad/s, label (n,).

    ``label`` is 1 for the extended unsafe event within 1 s (D43), 0 otherwise;
    rows with a missing label (NaN) are dropped before fitting.
    """

    features: NDArray[np.floating]
    command: NDArray[np.floating]
    label: NDArray[np.floating]


def _fit_member(
    ensemble: RiskEnsemble,
    member_index: int,
    tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    options: RiskTrainingOptions,
) -> list[float]:
    features, command, label = tensors
    member = ensemble.members[member_index]
    # Each member gets its own seed: the spread between members is the D39 risk spread.
    generator = torch.Generator().manual_seed(options.base_seed + member_index)
    for parameter in member.parameters():
        parameter.data.normal_(0.0, 0.1, generator=generator)
    optimiser = torch.optim.Adam(member.parameters(), lr=options.learning_rate)
    standardised = ensemble.standardise(features)
    epoch_losses = []
    for _ in range(options.epoch_count):
        order = torch.randperm(len(label), generator=generator)
        total_loss, row_count = 0.0, 0
        for start in range(0, len(label), options.batch_size):
            rows = order[start : start + options.batch_size]
            logits = member(standardised[rows], command[rows])
            loss = functional.binary_cross_entropy_with_logits(logits, label[rows])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total_loss += float(loss.detach()) * len(rows)
            row_count += len(rows)
        epoch_losses.append(total_loss / row_count)
    return epoch_losses


def fit_risk_ensemble(
    ensemble: RiskEnsemble, training_set: RiskTrainingSet, options: RiskTrainingOptions
) -> list[list[float]]:
    """Standardise on the training rows, then fit every member; return losses (member, epoch)."""
    has_label = np.isfinite(training_set.label)
    if not has_label.any():
        raise ValueError("risk training set has no labelled rows")
    features = torch.as_tensor(training_set.features[has_label], dtype=torch.float32)
    command = torch.as_tensor(training_set.command[has_label], dtype=torch.float32)
    label = torch.as_tensor(training_set.label[has_label], dtype=torch.float32)
    if features.shape[1] != ensemble.feature_count:
        raise ValueError(f"expected {ensemble.feature_count} features, got {features.shape[1]}")
    ensemble.set_standardisation(features)
    ensemble.train()
    losses = [
        _fit_member(ensemble, member_index, (features, command, label), options)
        for member_index in range(len(ensemble.members))
    ]
    ensemble.eval()
    return losses
