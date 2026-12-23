"""Shared per-episode predictions and per-tick losses for Step 4."""

from dataclasses import dataclass

import numpy as np

from deep.standard_report.episode_source import Episode, head_indices
from deep.standard_report.prior_model import NORMAL_LOG_CONSTANT, Prior, gaussian_nll
from deep.standard_report.spike_scoring import SpikeLayout, spike_losses


@dataclass(frozen=True)
class ScoreHeads:
    """Head layout and training prior shared by a run's scored sets."""

    guesses: list[str]
    prior: Prior
    spike: SpikeLayout | None = None  # two-part heads (F1)
    quantile: dict | None = None  # mean slot with the D67/D68 pinball objective

    @property
    def gauss(self) -> list[int]:
        """Return Gaussian column indices in guess order."""
        return head_indices(self.guesses, "gauss")

    @property
    def bern(self) -> list[int]:
        """Return Bernoulli column indices in guess order."""
        return head_indices(self.guesses, "bern")

    @property
    def gaussian_heads(self) -> list[str]:
        """Return Gaussian names in array order."""
        return [self.guesses[index] for index in self.gauss]

    @property
    def bernoulli_heads(self) -> list[str]:
        """Return Bernoulli names in array order."""
        return [self.guesses[index] for index in self.bern]


@dataclass(frozen=True)
class StitchRows:
    """Stitched metadata on the scored ticks in one original episode segment.

    Each array has shape (scored_tick_count,). The sequence identifier is int64,
    the clocks are float32 seconds, and the trunk norm is unitless float32.
    """

    sequence_id: np.ndarray
    seam_age_s: np.ndarray
    sequence_time_s: np.ndarray
    trunk_norm: np.ndarray


@dataclass
class HeadRows:
    """One original episode segment's scored rows.

    Ticks are int64 (scored_tick_count,). Values and losses follow guess order
    with shape (scored_tick_count, head_count). Gaussian predictions and
    Bernoulli probabilities have one column per head of their respective kind.
    Values and Gaussian predictions are float32 in physical units. Losses
    are float64 nats per tick. Raw sigma is only needed for checkpoint checks.
    """

    episode: Episode
    ticks: np.ndarray
    values: np.ndarray
    mean: np.ndarray
    sigma: np.ndarray
    probability: np.ndarray
    raw_sigma: np.ndarray | None = None
    stitched: StitchRows | None = None
    model_loss: np.ndarray | None = None
    prior_loss: np.ndarray | None = None
    spike_p: np.ndarray | None = None  # (scored_tick_count, spike head count) P(at spike)
    surprise_mask: np.ndarray | None = None  # bool (episode_tick_count, store_count)


def set_tick_losses(
    heads: ScoreHeads,
    rows: HeadRows,
    *,
    bernoulli_loss: np.ndarray | None = None,
    is_trainer_scale: bool = False,
) -> None:
    """Attach float64 NLLs with shape (scored_tick_count, head_count)."""
    mean, trainer_sigma, floor_sigma = heads.prior.gaussian(heads.gaussian_heads)
    gauss_truth = rows.values[:, heads.gauss]
    model_loss = np.full(rows.values.shape, np.nan)
    prior_loss = np.full(rows.values.shape, np.nan)
    if is_trainer_scale:
        label_sd = trainer_sigma.astype(np.float32)
        centered = (gauss_truth - mean.astype(np.float32)) / label_sd
        error = (gauss_truth.astype(np.float64) - rows.mean) / label_sd
        model_loss[:, heads.gauss] = gaussian_nll(
            error**2, rows.sigma.astype(np.float64) / label_sd
        )
        prior_loss[:, heads.gauss] = 0.5 * centered**2 + NORMAL_LOG_CONSTANT
    else:
        model_loss[:, heads.gauss] = gaussian_nll(
            (gauss_truth.astype(np.float64) - rows.mean) ** 2, rows.sigma
        )
        prior_loss[:, heads.gauss] = gaussian_nll((gauss_truth - mean) ** 2, floor_sigma)
    if heads.spike is not None and rows.spike_p is not None:
        _set_spike_losses(heads, rows, model_loss, prior_loss)
    if heads.quantile is not None:
        _set_quantile_losses(heads, rows, model_loss, prior_loss)
    bern_truth = rows.values[:, heads.bern]
    if bernoulli_loss is None:
        probability = rows.probability.astype(np.float64)
        epsilon = np.finfo(np.float64).eps
        probability = np.clip(probability, epsilon, 1 - epsilon)
        model_loss[:, heads.bern] = _cross_entropy(bern_truth, probability)
    else:
        model_loss[:, heads.bern] = bernoulli_loss
    prior_probability = np.clip(heads.prior.scalers.base_rate, 1e-4, 1 - 1e-4)
    prior_loss[:, heads.bern] = _cross_entropy(bern_truth, prior_probability)
    is_missing = ~np.isfinite(rows.values)
    model_loss[is_missing] = np.nan
    prior_loss[is_missing] = np.nan
    rows.model_loss, rows.prior_loss = model_loss, prior_loss


def _set_quantile_losses(
    heads: ScoreHeads, rows: HeadRows, model_loss: np.ndarray, prior_loss: np.ndarray
) -> None:
    position, tau = heads.quantile["position"], heads.quantile["tau"]
    column = heads.gauss[position]
    mean, sd, _ = heads.prior.gaussian([heads.guesses[column]])
    truth = rows.values[:, column].astype(np.float64)
    residual = (truth - rows.mean[:, position]) / sd[0]
    prior_residual = (truth - mean[0]) / sd[0] - heads.quantile["prior"]
    model_loss[:, column] = np.maximum(tau * residual, (tau - 1) * residual)
    prior_loss[:, column] = np.maximum(tau * prior_residual, (tau - 1) * prior_residual)


def _set_spike_losses(
    heads: ScoreHeads, rows: HeadRows, model_loss: np.ndarray, prior_loss: np.ndarray
) -> None:
    """Replace the plain Gaussian losses of spike heads by the two-part form (in place)."""
    positions = heads.spike.positions
    columns = [heads.gauss[position] for position in positions]
    model, prior = spike_losses(
        heads.spike,
        rows.values[:, columns],
        (rows.mean[:, positions], rows.sigma[:, positions]),
        rows.spike_p,
    )
    model_loss[:, columns], prior_loss[:, columns] = model, prior


def _cross_entropy(truth: np.ndarray, probability: np.ndarray) -> np.ndarray:
    return -(truth * np.log(probability) + (1 - truth) * np.log1p(-probability))
