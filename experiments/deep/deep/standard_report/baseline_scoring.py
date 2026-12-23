"""Score fixed Gaussian baselines against the matched-row train prior.

Each baseline's predictive sigma is the RMS of its residuals on ``val_fit``;
gain = baseline NLL - prior NLL in nats per tick (physical units, prior floor).
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from deep.standard_report.episode_source import FIT_SET, Episode, EpisodeSource, scored_ticks
from deep.standard_report.prior_model import Prior, gaussian_nll
from deep.training.prediction import PRED_SETS

MIN_SCORED_SIGMA = 1e-12

type Predictor = Callable[[Episode], dict[str, np.ndarray]]


def divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Divide elementwise, NaN where the denominator is zero."""
    return np.divide(
        numerator, denominator, out=np.full(np.shape(numerator), np.nan), where=denominator > 0
    )


@dataclass
class GaussianErrors:
    """Per-head counts and float64 squared residual sums of a baseline and the prior mean."""

    count: np.ndarray
    label_count: np.ndarray
    squared_error: np.ndarray
    prior_squared_error: np.ndarray

    @classmethod
    def empty(cls, head_count: int) -> "GaussianErrors":
        """Return zeroed accumulators for ``head_count`` heads."""
        zeros = np.zeros(head_count)
        return cls(
            np.zeros(head_count, np.int64), np.zeros(head_count, np.int64), zeros, zeros.copy()
        )

    def update(self, truth: np.ndarray, guess: np.ndarray, prior_mean: np.ndarray) -> None:
        """Add (tick_count, head_count) labels and guesses; pairs need both finite."""
        has_label = np.isfinite(truth)
        is_valid = has_label & np.isfinite(guess)
        self.label_count += has_label.sum(0)
        self.count += is_valid.sum(0)
        self.squared_error += np.square(np.where(is_valid, truth - guess, 0.0)).sum(0)
        self.prior_squared_error += np.square(np.where(is_valid, truth - prior_mean, 0.0)).sum(0)

    def mse(self) -> np.ndarray:
        """Return (head_count,) mean squared residual, NaN with no pair."""
        return divide(self.squared_error, self.count)

    def rows(
        self, prior: Prior, heads: list[str], sigma_rms: np.ndarray, split_name: str
    ) -> list[dict]:
        """Return one row per head: matched-row NLL and gains against both priors."""
        _, prior_sigma, floored_sigma = prior.gaussian(heads)
        scored_sigma = np.maximum(sigma_rms, MIN_SCORED_SIGMA)
        baseline_nll = gaussian_nll(self.mse(), scored_sigma)
        prior_mse = divide(self.prior_squared_error, self.count)
        trainer_prior_nll = gaussian_nll(prior_mse, prior_sigma)
        floored_prior_nll = gaussian_nll(prior_mse, floored_sigma)
        return [
            {
                "head": head,
                "split": split_name,
                "n": self.count[index],
                "finite_labels": self.label_count[index],
                "sigma_rms": sigma_rms[index],
                "sigma_scored": scored_sigma[index],
                "nll": baseline_nll[index],
                "prior_nll": floored_prior_nll[index],
                "nll_gain": baseline_nll[index] - floored_prior_nll[index],
                "trainer_prior_nll": trainer_prior_nll[index],
                "nll_gain_trainer_prior": baseline_nll[index] - trainer_prior_nll[index],
            }
            for index, head in enumerate(heads)
        ]


def evaluate_guesses(
    source: EpisodeSource, prior: Prior, heads: list[str], predict: Predictor
) -> list[dict]:
    """Fit each method's RMS on val_fit and score it on both score splits.

    ``predict`` maps an episode to ``{method: float64 (tick_count, head_count)}``
    in physical units; scoring uses the trainer's scored ticks only.
    """
    accumulators: dict[tuple[str, str], GaussianErrors] = {}
    mean, _, _ = prior.gaussian(heads)
    for episode in source.episodes((FIT_SET, *PRED_SETS)):
        ticks = scored_ticks(episode)
        truth = episode.get_labels(heads)[ticks].astype(np.float64)
        for method, predictions in predict(episode).items():
            key = (method, episode.set_name)
            accumulators.setdefault(key, GaussianErrors.empty(len(heads)))
            accumulators[key].update(truth, predictions[ticks], mean)

    rows = []
    for (method, split_name), errors in accumulators.items():
        if split_name == FIT_SET:
            continue
        fit = accumulators.get((method, FIT_SET), GaussianErrors.empty(len(heads)))
        for index, row in enumerate(errors.rows(prior, heads, np.sqrt(fit.mse()), split_name)):
            rows.append(
                {
                    "method": method,
                    "val_fit_n": fit.count[index],
                    "val_fit_finite_labels": fit.label_count[index],
                    **row,
                }
            )
    return rows
