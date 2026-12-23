"""The fit-subset prior built from the independent ``--prior`` scalers (Q14, D109 [WA]).

The trainer's own fit-subset gain scores its prior with the trained
model's scalers. C1 uses the independent Gaussian scalers and Bernoulli
base rates, with spike shares counted on supervised train labels using
the checkpoint's event definition. The grip quantile keeps its physical value.
"""

from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch

from deep.s2.losses import PriorModel

if TYPE_CHECKING:
    from deep.standard_report.episode_source import EpisodeSource
    from deep.standard_report.prediction_rows import ScoreHeads
    from deep.standard_report.repredict import CheckpointRun

SPIKE_SCALER_NAMES = ("spike_value", "spike_tolerance", "spike_prior")


def independent_heads(heads: "ScoreHeads", source: "EpisodeSource", modes: object) -> "ScoreHeads":
    """Apply independent Gaussian and gate priors to C1 scoring in physical units."""
    layout = heads.spike
    if layout is None:
        return heads
    names = [heads.gaussian_heads[position] for position in layout.positions]
    count = np.zeros(len(names), dtype=np.int64)
    at_spike = np.zeros_like(count)
    for episode in source.episodes(("train",)):
        values = episode.get_labels(names, modes)[episode.is_supervised].astype(np.float64)
        count += np.isfinite(values).sum(axis=0)
        at_spike += (np.abs(values - layout.value) < layout.tolerance).sum(axis=0)
    if not count.all():
        missing = [name for name, total in zip(names, count, strict=True) if total == 0]
        raise ValueError(f"independent C1 prior has no supervised train labels for {missing}")
    means, scales, _ = heads.prior.gaussian(names)
    return replace(
        heads,
        spike=replace(layout, share=at_spike / count, off_spike_mean=means, off_spike_sd=scales),
    )


def _independent_quantile(run: "CheckpointRun", extra: dict[str, Any]) -> dict[str, Any]:
    quantile = extra.get("grip_quantile")
    if quantile is None:
        return extra
    position = quantile["position"]
    head_index = run.model.gauss_indices[position]
    trained = run.model.sc
    physical_prior = float(trained.y_m[head_index] + trained.y_s[head_index] * quantile["prior"])
    independent = run.prior.scalers
    standardised = (physical_prior - float(independent.label_mean[head_index])) / float(
        independent.label_sd[head_index]
    )
    return {**extra, "grip_quantile": {**quantile, "prior": standardised}}


def independent_prior_model(run: "CheckpointRun") -> PriorModel:
    """Return a prior model with the independent scalers (the run's model is not touched)."""
    trained = run.model
    scalers = run.prior.scalers
    spike_scalers = {
        name: getattr(trained.sc, name) for name in SPIKE_SCALER_NAMES if hasattr(trained.sc, name)
    }
    config = trained.config
    if config.spike_positions:
        layout = run.heads.spike
        assert layout is not None
        indices = [trained.gauss_indices[position] for position in layout.positions]
        shares = spike_scalers["spike_prior"].detach().cpu().clone()
        shares[indices] = torch.as_tensor(layout.share, dtype=shares.dtype)
        spike_scalers["spike_prior"] = shares
    model = SimpleNamespace(
        sc=SimpleNamespace(
            y_m=torch.as_tensor(scalers.label_mean, dtype=torch.float32),
            y_s=torch.as_tensor(scalers.label_sd, dtype=torch.float32),
            **spike_scalers,
        ),
        gauss_indices=trained.gauss_indices,
        bern_indices=trained.bern_indices,
        base_rate=scalers.base_rate,
        config=SimpleNamespace(
            spike_positions=getattr(config, "spike_positions", None),
            extra=_independent_quantile(run, dict(getattr(config, "extra", {}) or {})),
        ),
    )
    return cast("PriorModel", model)
