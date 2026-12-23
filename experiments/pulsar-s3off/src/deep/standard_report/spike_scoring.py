"""Two-part scoring of spike heads (F1, D54) for the standard report, from the trainer's own fit.

A spike head predicts p = P(label at the spike value s) and a Gaussian (mu, sigma) for the other
ticks. Its loss per tick is -log p at the spike and -log(1 - p) + NLL(y | mu, sigma) off it; the
prior is the same form with the train share p0 and the off-spike train mean / sd. Both come from
the run's checkpoint buffers, so the report scores exactly what the trainer fitted.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from deep.standard_report.prior_model import gaussian_nll

PROBABILITY_FLOOR = 1e-6  # keeps -log p finite for a saturated gate
PRIOR_PROBABILITY_RANGE = (1e-4, 1 - 1e-4)  # as deep.s2.spike_losses.spike_prior_nll
CHECKPOINT_NAMES = ("checkpoint/best.pt", "../checkpoint/best.pt", "checkpoint/final.pt")


@dataclass(frozen=True)
class SpikeLayout:
    """Spike heads of one run: positions among the Gaussian heads and the trainer's fit.

    All arrays have shape (spike head count,). Values, tolerances, means and sds are in each
    head's physical units; shares are unitless train fractions at the spike.
    """

    positions: np.ndarray
    value: np.ndarray
    tolerance: np.ndarray
    share: np.ndarray
    off_spike_mean: np.ndarray
    off_spike_sd: np.ndarray


def load_spike_layout(run_dir: Path, gauss_indices: list[int]) -> SpikeLayout | None:
    """Read the spike fit from the run's checkpoint (best first); None without spike heads."""
    checkpoint = load_prediction_checkpoint(run_dir)
    return checkpoint_spike_layout(checkpoint, gauss_indices) if checkpoint is not None else None


def load_prediction_checkpoint(run_dir: Path) -> dict | None:
    """Read the checkpoint associated with a saved prediction archive."""
    import torch  # noqa: PLC0415 - torch loads only for runs that have checkpoints

    for name in CHECKPOINT_NAMES:
        path = (run_dir / name).resolve()
        if path.is_file():
            return torch.load(path, map_location="cpu", weights_only=True)
    return None


def checkpoint_spike_layout(checkpoint: dict, gauss_indices: list[int]) -> SpikeLayout | None:
    """Read spike parameters for the checkpoint used to produce the current rows."""
    positions = tuple(checkpoint["cfg"].get("spike_positions") or ())
    if not positions:
        return None
    state = checkpoint.get("model", checkpoint.get("state_dict"))
    heads = [gauss_indices[position] for position in positions]

    def buffer(name: str) -> np.ndarray:
        return state[f"sc.{name}"].double().numpy()[heads]

    return SpikeLayout(
        np.asarray(positions, np.int64),
        buffer("spike_value"),
        buffer("spike_tolerance"),
        buffer("spike_prior"),
        buffer("y_m"),
        buffer("y_s"),
    )


def spike_losses(
    layout: SpikeLayout,
    labels: np.ndarray,
    gaussian: tuple[np.ndarray, np.ndarray],
    spike_p: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return float64 (tick, spike head) model and prior losses in nats.

    labels: (tick, spike head) physical units; gaussian: the saved (mu, sigma) of those heads;
    spike_p: (tick, spike head) saved P(at spike). NaN labels give NaN losses.
    """
    labels = labels.astype(np.float64)
    mean, sigma = (values.astype(np.float64) for values in gaussian)
    is_at_spike = np.abs(labels - layout.value) < layout.tolerance
    probability = np.clip(spike_p.astype(np.float64), PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR)
    off_spike = gaussian_nll((labels - mean) ** 2, sigma)
    model = np.where(is_at_spike, -np.log(probability), off_spike - np.log1p(-probability))
    share = np.clip(layout.share, *PRIOR_PROBABILITY_RANGE)
    prior_off = gaussian_nll((labels - layout.off_spike_mean) ** 2, layout.off_spike_sd)
    prior = np.where(is_at_spike, -np.log(share), prior_off - np.log1p(-share))
    is_missing = ~np.isfinite(labels)
    model[is_missing], prior[is_missing] = np.nan, np.nan
    return model, prior


SPIKE_SUM_FIELDS = (
    "gate_loss",
    "off_count",
    "off_nll",
    "off_error",
    "off_sum",
    "off_square",
    "off_covered",
    "mixture_error",
    "mixture_spread",
    "mixture_covered",
)


def spike_score_totals(
    layout: SpikeLayout,
    labels: np.ndarray,
    gaussian: tuple[np.ndarray, np.ndarray],
    spike_p: np.ndarray,
) -> np.ndarray:
    """Return float64 additive statistics (tick, spike head, statistic).

    Means, sigmas and labels are in physical units. Losses are in nats.
    """
    labels = labels.astype(np.float64)
    mean, sigma = (values.astype(np.float64) for values in gaussian)
    valid = np.isfinite(labels)
    at_spike = np.abs(labels - layout.value) < layout.tolerance
    off_spike = valid & ~at_spike
    probability = spike_p.astype(np.float64)
    clipped = np.clip(probability, PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR)
    gate_loss = np.where(at_spike, -np.log(clipped), -np.log1p(-clipped))
    difference = labels - mean
    centered = labels - layout.off_spike_mean
    mixture_mean = probability * layout.value + (1 - probability) * mean
    mixture_spread = np.sqrt(
        (1 - probability) * sigma**2 + probability * (1 - probability) * (layout.value - mean) ** 2
    )
    mixture_error = labels - mixture_mean
    return np.stack(
        (
            np.where(valid, gate_loss, 0),
            off_spike,
            np.where(off_spike, gaussian_nll(difference**2, sigma), 0),
            np.where(off_spike, difference**2, 0),
            np.where(off_spike, centered, 0),
            np.where(off_spike, centered**2, 0),
            off_spike & (np.abs(difference) <= sigma),
            np.where(valid, mixture_error**2, 0),
            np.where(valid, mixture_spread, 0),
            valid & (np.abs(mixture_error) <= mixture_spread),
        ),
        axis=-1,
    )
