"""Masked Gaussian and Bernoulli losses, H5 loss and physical sigma floors."""

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.nn import functional

from deep.s2.networks.config import LOG_SIGMA_RANGE, GuesserConfig
from deep.s2.networks.h1_parts import HeadOutputs, Scalers


class LossModel(Protocol):
    """Scalers and head layout used to compute losses and predictions."""

    config: GuesserConfig
    sc: Scalers
    gauss_indices: list[int]
    bern_indices: list[int]


class PriorModel(LossModel, Protocol):
    """Loss model with fitted training-set Bernoulli frequencies."""

    base_rate: NDArray[np.floating]


@dataclass(frozen=True)
class NextFrameTargets:
    """Float (..., channel) next frames in physical units and an optional bool mask (...,)."""

    frames: Tensor
    has_next_frame: Tensor | None = None


def _physical_sigma_floor(model: LossModel) -> Tensor | None:
    """Return float (Gaussian head,) sigma floors in physical units on the model device."""
    configured_floor = getattr(model.config, "sigma_floor", None)
    if configured_floor is None or not model.gauss_indices:
        return None
    deviations = model.sc.y_s
    key = (deviations.device, deviations.dtype, tuple(float(value) for value in configured_floor))
    # Include values so a changed floor cannot reuse a stale device tensor.
    cache = model.__dict__.setdefault("_floor_t", {})
    floor = cache.get(key)
    if floor is None:
        floor = torch.as_tensor(
            np.asarray(configured_floor, dtype=np.float64), dtype=deviations.dtype
        ).reshape(-1)
        gauss_count = len(model.gauss_indices)
        if len(floor) != gauss_count or not (torch.isfinite(floor) & (floor > 0)).all():
            raise ValueError(
                f"sigma_floor needs {gauss_count} finite values > 0 "
                f"(one per gauss head), got {configured_floor}"
            )
        floor = cache[key] = floor.to(deviations.device)
    return floor


def logsig_lo(model: LossModel) -> Tensor | None:
    """Return float (Gaussian head,) log sigma bounds in standardised units."""
    floor = _physical_sigma_floor(model)
    if floor is None:
        return None
    return floor.log() - model.sc.y_s[model.gauss_indices].log()


def _floored(
    model: LossModel, log_sigma: Tensor, *, is_mixture: bool = False, raw: Tensor | None = None
) -> Tensor:
    """Apply the physical floor to float (..., Gaussian head[, component]) log sigma.

    A configured floor replaces the global lower bound. Raw estimates can
    therefore pass below the global lower bound when the physical floor allows it.
    """
    lower_bound = logsig_lo(model)
    if lower_bound is None:
        return log_sigma
    lower_bound = lower_bound.unsqueeze(-1) if is_mixture else lower_bound
    estimate = log_sigma if raw is None else raw
    return torch.clamp(
        estimate, min=lower_bound, max=torch.clamp(lower_bound, min=LOG_SIGMA_RANGE[1])
    )


def gaussian_nll(model: LossModel, output: HeadOutputs, labels: Tensor) -> tuple[Tensor, Tensor]:
    """Return NLL (float) and finite-label mask (bool), shaped (..., Gaussian head).

    Labels are float (..., head) in physical units. Output parameters and NLL use
    standardised units. The mixture parameters include a final component axis.
    """
    scalers, indices = model.sc, model.gauss_indices
    targets = (labels[..., indices] - scalers.y_m[indices]) / scalers.y_s[indices]
    is_valid = torch.isfinite(targets)
    # Mask before calculating the residual so missing values cannot contaminate gradients.
    targets = torch.where(is_valid, targets, torch.zeros_like(targets))
    if model.config.mdn:
        is_component_valid = is_valid.unsqueeze(-1)
        log_sigma = _floored(
            model, output["logsig_m"], is_mixture=True, raw=output.get("logsig_m_raw")
        )
        log_sigma = torch.where(is_component_valid, log_sigma, 0.0)
        log_probability = torch.where(is_component_valid, output["logit_pi"], 0.0).log_softmax(-1)
        residual = (
            targets.unsqueeze(-1) - torch.where(is_component_valid, output["mu_m"], 0.0)
        ) / log_sigma.exp()
        nll = -torch.logsumexp(
            log_probability - 0.5 * residual**2 - log_sigma - 0.5 * math.log(2 * math.pi), -1
        )
    else:
        log_sigma = _floored(model, output["logsig"], raw=output.get("logsig_raw"))
        log_sigma = torch.where(is_valid, log_sigma, 0.0)
        residual = (targets - torch.where(is_valid, output["mu"], 0.0)) / log_sigma.exp()
        nll = 0.5 * residual**2 + log_sigma + 0.5 * math.log(2 * math.pi)
    return torch.where(is_valid, nll, torch.zeros_like(nll)), is_valid


def masked_bce(
    logits: Tensor, targets: Tensor, *, positive_weight: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """Return float losses and bool validity for unitless float (..., Bernoulli head)."""
    is_valid = torch.isfinite(targets)
    cross_entropy = functional.binary_cross_entropy_with_logits(
        torch.where(is_valid, logits, 0.0),
        torch.where(is_valid, targets, 0.0),
        pos_weight=positive_weight,
        reduction="none",
    )
    return torch.where(is_valid, cross_entropy, 0.0), is_valid


def _next_frame_loss(model: LossModel, predicted: Tensor, targets: NextFrameTargets) -> Tensor:
    standardised = (targets.frames - model.sc.nx_m) / model.sc.nx_s
    predicted = predicted.reshape(standardised.shape)
    is_valid = torch.isfinite(standardised)
    if targets.has_next_frame is not None:
        is_valid = is_valid & targets.has_next_frame.bool().unsqueeze(-1)
    squared_error = (
        predicted - torch.where(is_valid, standardised, torch.zeros_like(standardised))
    ) ** 2
    return (
        model.config.h5_weight
        * torch.where(is_valid, squared_error, torch.zeros_like(squared_error)).sum()
        / is_valid.sum().clamp_min(1)
    )


def loss(
    model: LossModel,
    output: HeadOutputs,
    labels: Tensor,
    *,
    next_targets: NextFrameTargets | None = None,
    positive_weight: Tensor | None = None,
) -> tuple[Tensor | int, dict[str, Tensor]]:
    """Return total and detached scalar terms for float (..., head) physical labels.

    Gaussian NLL uses standardised parameters. Bernoulli logits and optional
    positive-class weights (Bernoulli head,) are unitless.
    """
    parts: dict[str, Tensor] = {}
    if model.gauss_indices:
        nll, is_valid = gaussian_nll(model, output, labels)
        parts["nll"] = nll.sum() / is_valid.sum().clamp_min(1)
    indices = model.bern_indices
    if indices:
        weights = (
            positive_weight
            if positive_weight is not None
            else torch.ones(len(indices), device=labels.device)
        )
        cross_entropy, is_valid = masked_bce(
            output["logit"], labels[..., indices], positive_weight=weights
        )
        parts["ce"] = cross_entropy.sum() / is_valid.sum().clamp_min(1)
    if model.config.h5_summary and next_targets is not None and "next" in output:
        parts["next"] = _next_frame_loss(model, output["next"], next_targets)
    return sum(parts.values()), {name: value.detach() for name, value in parts.items()}


def head_losses(
    model: LossModel, output: HeadOutputs, labels: Tensor, *, logit_shift: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """Sum float losses and count finite entries for each Gaussian then Bernoulli head.

    Physical labels have shape (..., head). Losses use standardised parameters
    and unitless probabilities corrected by the optional shift (Bernoulli head,).
    """
    sums, counts = [], []
    if model.gauss_indices:
        nll, is_valid = gaussian_nll(model, output, labels)
        axes = tuple(range(nll.dim() - 1))
        sums.append(nll.sum(axes))
        counts.append(is_valid.sum(axes))
    indices = model.bern_indices
    if indices:
        shift = model.sc.logit_shift[indices] if logit_shift is None else logit_shift
        cross_entropy, is_valid = masked_bce(output["logit"] + shift, labels[..., indices])
        axes = tuple(range(cross_entropy.dim() - 1))
        sums.append(cross_entropy.sum(axes))
        counts.append(is_valid.sum(axes))
    return torch.cat(sums), torch.cat(counts)


def prior_losses(model: PriorModel, labels: NDArray[np.floating]) -> NDArray[np.floating]:
    """Score training means and base rates on float (sample, head) physical labels.

    Return mean losses (head,), with Gaussian heads first.
    """
    scalers = model.sc
    gauss_indices, bern_indices = model.gauss_indices, model.bern_indices
    parts = []
    if gauss_indices:
        targets = (
            labels[:, gauss_indices] - scalers.y_m[gauss_indices].cpu().numpy()
        ) / scalers.y_s[gauss_indices].cpu().numpy()
        parts.append(np.nanmean(0.5 * targets**2 + 0.5 * math.log(2 * math.pi), 0))
    if bern_indices:
        targets = labels[:, bern_indices]
        probability = np.clip(model.base_rate, 1e-4, 1 - 1e-4)
        parts.append(
            np.nanmean(
                -(targets * np.log(probability) + (1 - targets) * np.log(1 - probability)), 0
            )
        )
    return np.concatenate(parts)


def parameter_count(model: nn.Module) -> int:
    """Count scalar parameters, including frozen parameters."""
    return sum(parameter.numel() for parameter in model.parameters())
