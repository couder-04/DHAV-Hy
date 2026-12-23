"""Shared heads, scaling and checkpoint utilities for Stage 2 networks."""

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

from deep.s2.networks.config import ACTIVATIONS
from deep.s2.networks.head_projection import HeadOutputs, Heads, head_indices
from deep.s2.networks.spike_heads import SpikeFit, fit_spike

if TYPE_CHECKING:
    from deep.s2.losses import LossModel

__all__ = ["HeadOutputs", "Heads", "head_indices"]
SPIKE_BUFFER_DEFAULTS = {"spike_value": np.nan, "spike_tolerance": 0.0, "spike_prior": 0.0}

type Predictions = dict[str, Tensor | None]


def mlp(
    widths: Sequence[int], activation: str, *, include_last_activation: bool = False
) -> nn.Sequential:
    """Build a linear stack with the activation between layers."""
    layers = []
    for layer_index in range(len(widths) - 1):
        layers.append(nn.Linear(widths[layer_index], widths[layer_index + 1]))
        if layer_index < len(widths) - 2 or include_last_activation:
            layers.append(ACTIVATIONS[activation]())
    return nn.Sequential(*layers)


@dataclass(frozen=True)
class ScalerSamples:
    """Float arrays (sample, field) in the original units of each column.

    The optional bool array (sample,) identifies real next-frame targets.
    """

    features: NDArray[np.floating]
    labels: NDArray[np.floating]
    next_frames: NDArray[np.floating]
    actions: NDArray[np.floating]
    has_next_frame: NDArray[np.bool_] | None = None


class Scalers(nn.Module):
    """Fit and store per-column means, scales and calibration as buffers."""

    x_m: Tensor
    x_s: Tensor
    y_m: Tensor
    y_s: Tensor
    nx_m: Tensor
    nx_s: Tensor
    a_m: Tensor
    a_s: Tensor
    calib: Tensor
    logit_shift: Tensor
    spike_value: Tensor
    spike_tolerance: Tensor
    spike_prior: Tensor

    def __init__(
        self,
        feature_count: int,
        head_count: int,
        next_frame_width: int,
        action_count: int,
        *,
        has_spike_heads: bool = False,
    ) -> None:
        super().__init__()
        for name, width in (
            ("x", feature_count),
            ("y", head_count),
            ("nx", next_frame_width),
            ("a", action_count),
        ):
            self.register_buffer(f"{name}_m", torch.zeros(width))
            self.register_buffer(f"{name}_s", torch.ones(width))
        self.register_buffer("calib", torch.ones(head_count))
        self.register_buffer("logit_shift", torch.zeros(head_count))
        for name, default in SPIKE_BUFFER_DEFAULTS.items():
            self.register_buffer(
                name,
                torch.full((head_count,), default, dtype=torch.float64),
                persistent=has_spike_heads,
            )

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Tensor],
        prefix: str,
        *args: Any,  # noqa: ANN401
        **kwargs: Any,  # noqa: ANN401
    ) -> None:
        # Torch supplies load metadata and error lists to the inherited hook.
        shift_key = prefix + "logit_shift"
        if shift_key not in state_dict:
            # Checkpoints before calibration of Bernoulli logits used zero shift.
            state_dict[shift_key] = torch.zeros_like(self.logit_shift)
        for name, default in SPIKE_BUFFER_DEFAULTS.items():
            key = prefix + name
            if name not in self._non_persistent_buffers_set and key not in state_dict:
                state_dict[key] = torch.full_like(getattr(self, name), default)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def fit(self, samples: ScalerSamples, kinds: Sequence[str]) -> None:
        """Fit from real samples, keeping Bernoulli labels in their original units."""
        next_frames = samples.next_frames
        if samples.has_next_frame is not None:
            has_next_frame = np.asarray(samples.has_next_frame, bool)[:, None]
            next_frames = np.where(has_next_frame & np.isfinite(next_frames), next_frames, np.nan)
        for name, values in (("x", samples.features), ("nx", next_frames), ("a", samples.actions)):
            with np.errstate(all="ignore"), warnings.catch_warnings():
                # An unobserved feature should keep the identity scaler.
                warnings.simplefilter("ignore", RuntimeWarning)
                mean, deviation = np.nanmean(values, 0), np.nanstd(values, 0)
            getattr(self, f"{name}_m").copy_(torch.tensor(np.nan_to_num(mean, nan=0.0)))
            getattr(self, f"{name}_s").copy_(
                torch.tensor(np.nan_to_num(deviation, nan=1.0)).clamp_min(1e-6)
            )
        labels = samples.labels
        gauss_indices = head_indices(kinds, "gauss")
        mean, deviation = np.zeros(labels.shape[1]), np.ones(labels.shape[1])
        mean[gauss_indices] = np.nanmean(labels[:, gauss_indices], 0)
        deviation[gauss_indices] = np.maximum(np.nanstd(labels[:, gauss_indices], 0), 1e-6)
        self.y_m.copy_(torch.tensor(mean))
        self.y_s.copy_(torch.tensor(deviation))

    @staticmethod
    def fit_spikes(
        labels: NDArray[np.floating],
        gauss_indices: Sequence[int],
        gauss_names: Sequence[str],
        requested: Sequence[str] | str,
    ) -> tuple[SpikeFit, ...]:
        """Fit requested spike heads using physical float labels (training tick, head)."""
        fits = []
        is_automatic = requested == "auto"
        for position, (index, name) in enumerate(zip(gauss_indices, gauss_names, strict=True)):
            if is_automatic or name in requested:
                fit = fit_spike(labels[:, index], position, is_automatic=is_automatic)
                if fit is not None:
                    fits.append(fit)
        return tuple(fits)

    def set_spike_fits(self, gauss_indices: Sequence[int], fits: Sequence[SpikeFit]) -> None:
        """Set fitted physical scalers and unitless spike priors in label order."""
        for fit in fits:
            index = gauss_indices[fit.position]
            self.spike_value[index] = fit.value
            self.spike_tolerance[index] = fit.tolerance
            self.spike_prior[index] = fit.share
            self.y_m[index] = fit.off_spike_mean
            self.y_s[index] = fit.off_spike_sd


def to_units(
    model: "LossModel",
    output: HeadOutputs,
    *,
    sigma_bounds: tuple[Tensor | None, Tensor | None] | None = None,
    label_indices: tuple[Tensor, Tensor] | None = None,
) -> Predictions:
    """Return floating head predictions (..., head) in their original units.

    Gaussian sigma retains its physical floor after calibration. Bernoulli
    probabilities apply the checkpoint's unitless logit correction.
    For spike heads, spike_p has shape (..., spike head). The mixture
    mean and spread are in physical units with shape (..., Gaussian head).
    """
    # Losses import the head layout and scaler types during initialisation.
    from deep.s2.sigma_floors import (  # noqa: PLC0415
        _floored,
        _physical_sigma_floor,
        apply_logsig_bounds,
        logsig_lo,
    )

    scalers = model.sc
    gauss_indices, bern_indices = (
        (model.gauss_indices, model.bern_indices) if label_indices is None else label_indices
    )
    mean = output["mu"] * scalers.y_s[gauss_indices] + scalers.y_m[gauss_indices]
    lower_bound, floor = (
        (logsig_lo(model), _physical_sigma_floor(model)) if sigma_bounds is None else sigma_bounds
    )
    log_sigma = apply_logsig_bounds(output["logsig"], lower_bound, output.get("logsig_raw"))
    sigma_standardised = log_sigma.exp()
    if model.config.sigma_floor_fraction is not None and model.config.mdn:
        component_log_sigma = _floored(
            model, output["logsig_m"], is_mixture=True, raw=output.get("logsig_m_raw")
        )
        component_difference = output["mu_m"] - output["mu"].unsqueeze(-1)
        component_variance = component_log_sigma.exp() ** 2 + component_difference**2
        sigma_standardised = (output["logit_pi"].softmax(-1) * component_variance).sum(-1).sqrt()
    sigma = sigma_standardised * scalers.y_s[gauss_indices] * scalers.calib[gauss_indices]
    if floor is not None:
        sigma = torch.maximum(sigma, floor.to(sigma.dtype))
    probability = torch.sigmoid(output["logit"] + scalers.logit_shift[bern_indices])
    predictions = {"mu": mean, "sigma": sigma, "p": probability, "summary": output.get("summary")}
    if model.config.spike_positions:
        predictions.update(_spike_predictions(model, output["spike_logit"], mean, sigma))
    return predictions


def _spike_predictions(
    model: "LossModel", logits: Tensor, gaussian_mean: Tensor, gaussian_sigma: Tensor
) -> dict[str, Tensor]:
    positions = model.config.spike_positions
    indices = [model.gauss_indices[position] for position in positions]
    spike_value = model.sc.spike_value[indices].to(gaussian_mean.dtype)
    probability = logits.sigmoid()
    off_spike_probability = 1 - probability
    conditional_mean = gaussian_mean[..., positions]
    conditional_sigma = gaussian_sigma[..., positions]
    mean, spread = gaussian_mean.clone(), gaussian_sigma.clone()
    mean[..., positions] = probability * spike_value + off_spike_probability * conditional_mean
    spread[..., positions] = (
        off_spike_probability * conditional_sigma.square()
        + probability * off_spike_probability * (spike_value - conditional_mean).square()
    ).sqrt()
    return {"spike_p": probability, "mean": mean, "spread": spread}


def set_logit_shift(model: "LossModel", shift: Tensor | Sequence[float]) -> None:
    """Store the unitless correction for each Bernoulli head, in model order."""
    buffer = model.sc.logit_shift
    shift_tensor = torch.as_tensor(shift, dtype=buffer.dtype, device=buffer.device).reshape(-1)
    bern_indices = model.bern_indices
    if len(shift_tensor) != len(bern_indices):
        raise ValueError(
            f"logit_shift has {len(shift_tensor)} values for {len(bern_indices)} yes/no heads"
        )
    buffer[bern_indices] = shift_tensor


def migrate_checkpoint(checkpoint: dict[str, Any]) -> dict[str, Any]:
    """Move a legacy top-level logit shift to the scaler buffer in place."""
    state_dict, old_shift = checkpoint.get("state_dict", {}), checkpoint.get("logit_shift")
    if old_shift is None:
        return checkpoint
    if "sc.logit_shift" in state_dict:
        raise ValueError(
            "checkpoint has logit_shift both at top level and in the state dict: "
            "which one is right?"
        )
    kinds = checkpoint["cfg"]["kinds"]
    bern_indices = head_indices(kinds, "bern")
    old_shift = torch.as_tensor(old_shift, dtype=torch.float32).reshape(-1)
    if len(old_shift) != len(bern_indices):
        raise ValueError(
            f"checkpoint logit_shift has {len(old_shift)} values "
            f"for {len(bern_indices)} yes/no heads"
        )
    shift = torch.zeros(len(kinds))
    shift[bern_indices] = old_shift
    state_dict["sc.logit_shift"] = shift
    checkpoint.pop("logit_shift")
    return checkpoint
