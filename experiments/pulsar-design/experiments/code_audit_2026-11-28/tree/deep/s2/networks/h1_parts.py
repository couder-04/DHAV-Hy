"""Shared heads, scaling and checkpoint utilities for Stage 2 networks."""

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

from deep.s2.networks.config import ACTIVATIONS, LOG_SIGMA_RANGE

if TYPE_CHECKING:
    from deep.s2.losses import LossModel

type HeadOutputs = dict[str, Tensor]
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


def head_indices(kinds: Sequence[str], kind: str) -> list[int]:
    """Return the indices of heads of the requested kind, in config order."""
    return [index for index, head_kind in enumerate(kinds) if head_kind == kind]


class Heads(nn.Module):
    """Project the trunk to Gaussian parameters and Bernoulli logits."""

    def __init__(self, input_width: int, kinds: Sequence[str], mixture_count: int) -> None:
        super().__init__()
        self.gauss_indices = head_indices(kinds, "gauss")
        self.bern_indices = head_indices(kinds, "bern")
        self.mixture_count = mixture_count
        fields_per_gaussian = 3 * mixture_count if mixture_count else 2
        self.lin = nn.Linear(
            input_width, fields_per_gaussian * len(self.gauss_indices) + len(self.bern_indices)
        )

    def add_store_reads(self, gauss_indices: list[int], read_width: int) -> None:
        """Give each routed Gaussian its own weights for its store's float readings."""
        store_count = len(gauss_indices)
        self.store_head_indices = gauss_indices
        self.store_read_width = read_width
        self.store_projections = nn.ModuleList(
            nn.Linear(read_width // store_count, 3 * self.mixture_count or 2, bias=False)
            for _ in gauss_indices
        )

    def _project(self, features: Tensor) -> Tensor:
        if not hasattr(self, "store_projections"):
            return self.lin(features)
        shared, reads = features.split((self.lin.in_features, self.store_read_width), -1)
        projected = self.lin(shared)
        store_count = len(self.store_head_indices)
        store_reads = reads.reshape(*reads.shape[:-1], -1, store_count)
        additions = []
        output_columns = []
        for store_index, (gauss_index, projection) in enumerate(
            zip(self.store_head_indices, self.store_projections, strict=True)
        ):
            additions.append(projection(store_reads[..., store_index]))
            if self.mixture_count:
                field_count = 3 * self.mixture_count
                output_columns.extend(
                    range(gauss_index * field_count, (gauss_index + 1) * field_count)
                )
            else:
                output_columns.extend((gauss_index, gauss_index + len(self.gauss_indices)))
        columns = torch.tensor(output_columns, device=features.device)
        return projected.index_add(-1, columns, torch.cat(additions, -1))

    def forward(self, features: Tensor) -> HeadOutputs:
        """Return float head tensors (..., head), in standardised units.

        Mixture components have shape (..., Gaussian head, component).
        The leading axes match the float input (..., trunk feature).
        """
        projected = self._project(features)
        gauss_count = len(self.gauss_indices)
        if self.mixture_count:
            mixture_width = 3 * self.mixture_count * gauss_count
            mixture = projected[..., :mixture_width].reshape(
                *projected.shape[:-1], gauss_count, 3, self.mixture_count
            )
            logits, means, raw_log_sigma = (
                mixture[..., 0, :],
                mixture[..., 1, :],
                mixture[..., 2, :],
            )
            log_sigma = raw_log_sigma.clamp(*LOG_SIGMA_RANGE)
            probability = logits.softmax(-1)
            mean = (probability * means).sum(-1)
            variance = (probability * (log_sigma.exp() ** 2 + means**2)).sum(-1) - mean**2
            return {
                "logit_pi": logits,
                "mu_m": means,
                "logsig_m_raw": raw_log_sigma,
                "logsig_m": log_sigma,
                "mu": mean,
                "logsig": 0.5 * variance.clamp_min(1e-12).log(),
                "logit": projected[..., mixture_width:],
            }
        raw_log_sigma = projected[..., gauss_count : 2 * gauss_count]
        return {
            "mu": projected[..., :gauss_count],
            "logsig": raw_log_sigma.clamp(*LOG_SIGMA_RANGE),
            "logsig_raw": raw_log_sigma,
            "logit": projected[..., 2 * gauss_count :],
        }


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

    def __init__(
        self, feature_count: int, head_count: int, next_frame_width: int, action_count: int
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


def to_units(model: "LossModel", output: HeadOutputs) -> Predictions:
    """Return floating head predictions (..., head) in their original units.

    Gaussian sigma retains its physical floor after calibration. Bernoulli
    probabilities apply the checkpoint's unitless logit correction.
    """
    # Losses import the head layout and scaler types during initialisation.
    from deep.s2.losses import _floored, _physical_sigma_floor  # noqa: PLC0415

    scalers = model.sc
    gauss_indices, bern_indices = model.gauss_indices, model.bern_indices
    mean = output["mu"] * scalers.y_s[gauss_indices] + scalers.y_m[gauss_indices]
    sigma = (
        _floored(model, output["logsig"], raw=output.get("logsig_raw")).exp()
        * scalers.y_s[gauss_indices]
        * scalers.calib[gauss_indices]
    )
    floor = _physical_sigma_floor(model)
    if floor is not None:
        sigma = torch.maximum(sigma, floor.to(sigma.dtype))
    probability = torch.sigmoid(output["logit"] + scalers.logit_shift[bern_indices])
    return {"mu": mean, "sigma": sigma, "p": probability, "summary": output.get("summary")}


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
