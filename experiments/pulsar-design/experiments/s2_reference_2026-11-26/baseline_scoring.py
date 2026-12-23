"""Collect baseline errors and compare Gaussian forecasts to matched-row priors."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from deep.training.prediction import PRED_SETS

from priors import Prior, gaussian_nll
from reference_data import Episode, Source, scored_ticks


@dataclass
class GaussianErrors:
    """Per-head finite label counts, squared residuals and matched prior errors."""

    count: np.ndarray
    label_count: np.ndarray
    squared_error: np.ndarray
    prior_squared_error: np.ndarray

    @classmethod
    def empty(cls, width: int) -> "GaussianErrors":
        """Initialize additive per-head accumulators."""
        return cls(
            np.zeros(width, np.int64),
            np.zeros(width, np.int64),
            np.zeros(width),
            np.zeros(width),
        )

    def update(self, truth: np.ndarray, guess: np.ndarray, prior_mean: np.ndarray) -> None:
        """Accumulate paired residuals in float64."""
        has_label = np.isfinite(truth)
        valid = has_label & np.isfinite(guess)
        self.label_count += has_label.sum(0)
        self.count += valid.sum(0)
        self.squared_error += np.square(np.where(valid, truth - guess, 0.0)).sum(0)
        self.prior_squared_error += np.square(np.where(valid, truth - prior_mean, 0.0)).sum(0)

    def mse(self) -> np.ndarray:
        """Return mean squared residual per head, NaN when no pair is available."""
        return divide(self.squared_error, self.count)

    def rows(
        self, prior: Prior, heads: list[str], sigma_rms: np.ndarray, split_name: str
    ) -> list[dict]:
        """Report matched-row NLL and losses relative to both priors."""
        _, prior_sigma, floored_sigma = prior.gaussian(heads)
        score_sigma = np.maximum(sigma_rms, 1e-12)
        baseline = gaussian_nll(self.mse(), score_sigma)
        prior_mse = divide(self.prior_squared_error, self.count)
        trainer_prior = gaussian_nll(prior_mse, prior_sigma)
        floored_prior = gaussian_nll(prior_mse, floored_sigma)
        return [
            {
                "head": head,
                "split": split_name,
                "n": self.count[index],
                "finite_labels": self.label_count[index],
                "sigma_rms": sigma_rms[index],
                "sigma_scored": score_sigma[index],
                "nll": baseline[index],
                "prior_nll": floored_prior[index],
                "nll_gain": baseline[index] - floored_prior[index],
                "trainer_prior_nll": trainer_prior[index],
                "nll_gain_trainer_prior": baseline[index] - trainer_prior[index],
            }
            for index, head in enumerate(heads)
        ]


def divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Divide elementwise, with NaN for empty groups."""
    return np.divide(
        numerator, denominator, out=np.full(np.shape(numerator), np.nan), where=denominator > 0
    )


def evaluate_guesses(
    source: Source,
    prior: Prior,
    heads: list[str],
    predict: Callable[[Episode], dict[str, np.ndarray]],
) -> list[dict]:
    """Calibrate RMS on val_fit and score each fixed predictor on both score splits."""
    accumulators = {}
    mean, _, _ = prior.gaussian(heads)
    for episode in source.episodes(("val_fit", *PRED_SETS)):
        ticks = scored_ticks(episode)
        truth = episode.get_labels(heads)[ticks].astype(np.float64)
        for method, predictions in predict(episode).items():
            key = (method, episode.set_name)
            if key not in accumulators:
                accumulators[key] = GaussianErrors.empty(len(heads))
            accumulators[key].update(truth, predictions[ticks], mean)
    rows = []
    for (method, split_name), errors in accumulators.items():
        if split_name == "val_fit":
            continue
        fit = accumulators.get((method, "val_fit"), GaussianErrors.empty(len(heads)))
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
