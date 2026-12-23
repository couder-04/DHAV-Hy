"""Resolve physical and standard deviation based bounds for Gaussian scales."""

import math
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from deep.s2.networks.config import LOG_SIGMA_RANGE

if TYPE_CHECKING:
    from deep.s2.losses import LossModel


def _configured_floor(model: "LossModel") -> Tensor | None:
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
    fraction_only = getattr(model.config, "extra", {}).get("sigma_floor_fraction_only_indices")
    if fraction_only:
        floor = floor.clone()
        floor[fraction_only] = 0
    return floor


def _physical_sigma_floor(model: "LossModel") -> Tensor | None:
    """Return the combined float (Gaussian head,) floors in physical units."""
    floor = _configured_floor(model)
    fraction = model.config.sigma_floor_fraction
    if fraction is None or not model.gauss_indices:
        return floor
    fraction_floor = fraction * model.sc.y_s[model.gauss_indices]
    return fraction_floor if floor is None else torch.maximum(floor, fraction_floor)


def logsig_lo(model: "LossModel") -> Tensor | None:
    """Return float (Gaussian head,) log sigma bounds in standardised units."""
    floor = _configured_floor(model)
    fraction = model.config.sigma_floor_fraction
    if floor is None and (fraction is None or not model.gauss_indices):
        return None
    deviations = model.sc.y_s[model.gauss_indices]
    bounds = None if floor is None else floor.log() - deviations.log()
    if fraction is None:
        return bounds
    fraction_bound = math.log(fraction)
    return (
        torch.full_like(deviations, fraction_bound)
        if bounds is None
        else bounds.clamp_min(fraction_bound)
    )


def _floored(
    model: "LossModel", log_sigma: Tensor, *, is_mixture: bool = False, raw: Tensor | None = None
) -> Tensor:
    """Apply configured sigma bounds to float (..., Gaussian head[, component]) log sigma.

    A configured floor replaces the global lower bound. Raw estimates can
    therefore pass below the global lower bound when the configured floor allows it.
    """
    lower_bound = logsig_lo(model)
    if lower_bound is not None and is_mixture:
        lower_bound = lower_bound.unsqueeze(-1)
    return apply_logsig_bounds(log_sigma, lower_bound, raw)


def apply_logsig_bounds(
    log_sigma: Tensor, lower_bound: Tensor | None, raw: Tensor | None
) -> Tensor:
    """Clamp an estimate using precomputed standardised bounds, when configured."""
    if lower_bound is None:
        return log_sigma
    estimate = log_sigma if raw is None else raw
    return torch.clamp(
        estimate, min=lower_bound, max=torch.clamp(lower_bound, min=LOG_SIGMA_RANGE[1])
    )
