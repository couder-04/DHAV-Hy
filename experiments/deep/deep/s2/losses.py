"""Masked Gaussian and Bernoulli losses, H5 loss and physical sigma floors."""

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.nn import functional

from deep.s2.networks.config import GuesserConfig
from deep.s2.networks.h1_parts import HeadOutputs, Scalers
from deep.s2.sigma_floors import _floored, _physical_sigma_floor, logsig_lo
from deep.s2.spike_losses import SpikeLossParts, spike_log_losses, spike_prior_nll

__all__ = ["_physical_sigma_floor", "logsig_lo"]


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


def _quadratic_nats(residual: Tensor, loss_clip_nats: float | None) -> Tensor:
    if loss_clip_nats is None:
        return 0.5 * residual**2
    threshold = math.sqrt(loss_clip_nats) * math.sqrt(2)
    magnitude = residual.abs()
    bounded = magnitude.clamp_max(threshold)
    return 0.5 * bounded**2 + threshold * (magnitude - bounded)


def _mixture_nll(
    model: LossModel,
    output: HeadOutputs,
    targets: Tensor,
    is_valid: Tensor,
    loss_clip_nats: float | None,
) -> Tensor:
    is_component_valid = is_valid.unsqueeze(-1)
    log_sigma = _floored(model, output["logsig_m"], is_mixture=True, raw=output.get("logsig_m_raw"))
    log_sigma = torch.where(is_component_valid, log_sigma, 0.0)
    log_probability = torch.where(is_component_valid, output["logit_pi"], 0.0).log_softmax(-1)
    residual = (
        targets.unsqueeze(-1) - torch.where(is_component_valid, output["mu_m"], 0.0)
    ) / log_sigma.exp()
    return -torch.logsumexp(
        log_probability
        - _quadratic_nats(residual, loss_clip_nats)
        - log_sigma
        - 0.5 * math.log(2 * math.pi),
        -1,
    )


def _gaussian_terms(
    model: LossModel,
    output: HeadOutputs,
    targets: Tensor,
    is_valid: Tensor,
    loss_clip_nats: float | None,
) -> Tensor:
    log_sigma = _floored(model, output["logsig"], raw=output.get("logsig_raw"))
    log_sigma = torch.where(is_valid, log_sigma, 0.0)
    mean = torch.where(is_valid, output["mu"], 0.0)
    residual = (torch.where(is_valid, targets, 0.0) - mean) / log_sigma.exp()
    nll = _quadratic_nats(residual, loss_clip_nats) + log_sigma + 0.5 * math.log(2 * math.pi)
    return torch.where(is_valid, nll, 0.0)


def gaussian_nll(
    model: LossModel, output: HeadOutputs, labels: Tensor, *, loss_clip_nats: float | None = None
) -> tuple[Tensor, Tensor]:
    """Return loss in nats and a bool validity mask (..., Gaussian head).

    Labels are float (..., head) in physical units. Gaussian parameters
    are standardised. The optional clipping threshold is in nats.
    """
    scalers, indices = model.sc, model.gauss_indices
    targets = (labels[..., indices] - scalers.y_m[indices]) / scalers.y_s[indices]
    is_valid = torch.isfinite(targets)
    if model.config.mdn:
        targets = torch.where(is_valid, targets, torch.zeros_like(targets))
        nll = _mixture_nll(model, output, targets, is_valid, loss_clip_nats)
        return torch.where(is_valid, nll, torch.zeros_like(nll)), is_valid
    positions = model.config.spike_positions
    if not positions:
        return _gaussian_terms(model, output, targets, is_valid, loss_clip_nats), is_valid
    spike_nll, is_off_spike = spike_log_losses(model, output, labels, is_valid)
    gaussian_mask = is_valid.clone()
    gaussian_mask[..., positions] = is_off_spike
    nll = _gaussian_terms(model, output, targets, gaussian_mask, loss_clip_nats)
    nll[..., positions] = nll[..., positions] + spike_nll
    return nll, is_valid


def pinball_loss(residual: Tensor, tau: float) -> Tensor:
    """Return elementwise quantile loss for float target-minus-estimate residuals (D67, D68)."""
    return torch.where(residual >= 0, tau * residual, (tau - 1) * residual)


def amount_loss(
    model: LossModel, output: HeadOutputs, labels: Tensor, *, loss_clip_nats: float | None = None
) -> tuple[Tensor, Tensor]:
    """Return masked Gaussian or pinball terms in standardised label units."""
    terms, valid = gaussian_nll(model, output, labels, loss_clip_nats=loss_clip_nats)
    quantile = getattr(model.config, "extra", {}).get("grip_quantile")
    if quantile is not None:
        position = quantile["position"]
        column = model.gauss_indices[position]
        y = (labels[..., column] - model.sc.y_m[column]) / model.sc.y_s[column]
        is_valid = valid[..., position]
        residual = torch.where(is_valid, y, 0.0) - output["mu"][..., position]
        terms[..., position] = torch.where(is_valid, pinball_loss(residual, quantile["tau"]), 0.0)
    return terms, valid


def spike_parts(model: LossModel, output: HeadOutputs, labels: Tensor) -> SpikeLossParts:
    """Return component sums and counts in the configured spike-head order.

    Labels are float (..., head) in physical units. The gate uses all
    valid spike-head entries and the Gaussian term uses off-spike entries.
    """
    positions = model.config.spike_positions
    if not positions:
        empty = labels.new_empty((0,))
        return SpikeLossParts(empty, empty.long(), empty, empty.long())
    scalers, indices = model.sc, model.gauss_indices
    targets = (labels[..., indices] - scalers.y_m[indices]) / scalers.y_s[indices]
    is_valid = torch.isfinite(targets)
    spike_nll, is_off_spike = spike_log_losses(model, output, labels, is_valid)
    gaussian_mask = torch.zeros_like(is_valid)
    gaussian_mask[..., positions] = is_off_spike
    gaussian = _gaussian_terms(model, output, targets, gaussian_mask, None)[..., positions]
    axes = tuple(range(spike_nll.ndim - 1))
    if not axes:
        return SpikeLossParts(
            spike_nll, is_valid[..., positions].long(), gaussian, is_off_spike.long()
        )
    return SpikeLossParts(
        spike_nll.sum(axes),
        is_valid[..., positions].sum(axes),
        gaussian.sum(axes),
        is_off_spike.sum(axes),
    )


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
        nll, is_valid = amount_loss(model, output, labels)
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
        nll, is_valid = amount_loss(model, output, labels)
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
        nll = 0.5 * targets**2 + 0.5 * math.log(2 * math.pi)
        # Report-side prior models carry no network config (and no spike heads).
        if getattr(getattr(model, "config", None), "spike_positions", None):
            spike_prior_nll(model, labels, nll)
        quantile = getattr(getattr(model, "config", None), "extra", {}).get("grip_quantile")
        if quantile is not None:
            position, tau = quantile["position"], quantile["tau"]
            residual = targets[:, position] - quantile["prior"]
            nll[:, position] = np.maximum(tau * residual, (tau - 1) * residual)
        parts.append(np.nanmean(nll, 0))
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
