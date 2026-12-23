"""Fit the screen's constant priors and score the two evaluation splits."""

import math
import warnings
from dataclasses import dataclass
from types import SimpleNamespace
from typing import cast

import numpy as np
import torch
from deep.s2.losses import PriorModel, prior_losses
from deep.s2.targets import SIGMA_FLOOR
from deep.training.prediction import PRED_SETS
from deep.training.raw_sets import Scalers
from scipy.special import xlogy

from reference_data import (
    SCREEN_HEADS,
    Source,
    arguments,
    fit_screen_scalers,
    head_indices,
    scored_ticks,
)
from reference_output import write_csv, write_summary

NORMAL_LOG_CONSTANT = 0.5 * math.log(2 * math.pi)


@dataclass
class Prior:
    """Screen scaler parameters and the separately floor-clamped Gaussian scales."""

    heads: list[str]
    scalers: Scalers

    def trainer_model(self) -> PriorModel:
        """Provide the fitted attributes consumed by deep.s2.losses.prior_losses."""
        model = SimpleNamespace(
            sc=SimpleNamespace(
                y_m=torch.as_tensor(self.scalers.label_mean, dtype=torch.float32),
                y_s=torch.as_tensor(self.scalers.label_sd, dtype=torch.float32),
            ),
            gauss_indices=head_indices(self.heads, "gauss"),
            bern_indices=head_indices(self.heads, "bern"),
            base_rate=self.scalers.base_rate,
        )
        return cast("PriorModel", model)

    def gaussian(self, heads: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return physical means, trainer sigma, and physical floor-clamped sigma."""
        indices = [self.heads.index(head) for head in heads]
        mean = self.scalers.label_mean[indices].astype(np.float32).astype(np.float64)
        sigma = self.scalers.label_sd[indices].astype(np.float32).astype(np.float64)
        return mean, sigma, np.maximum(sigma, [SIGMA_FLOOR[head] for head in heads])


def gaussian_nll(errors_squared: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Convert mean squared error and predictive standard deviation to physical NLL."""
    return 0.5 * errors_squared / np.square(sigma) + np.log(sigma) + NORMAL_LOG_CONSTANT


def score(source: Source, prior: Prior) -> list[dict]:
    """Aggregate the trainer loss over finite labels and compute the floored loss."""
    model = prior.trainer_model()
    gauss, bern = model.gauss_indices, model.bern_indices
    gaussian_heads = [prior.heads[index] for index in gauss]
    mean, sigma, floored = prior.gaussian(gaussian_heads)
    count = {name: np.zeros(len(prior.heads), np.int64) for name in PRED_SETS}
    trainer_sum = {name: np.zeros(len(prior.heads)) for name in PRED_SETS}
    squared = {name: np.zeros(len(gauss)) for name in PRED_SETS}
    for episode in source.episodes(PRED_SETS):
        name = episode.set_name
        values = episode.get_labels(prior.heads)[scored_ticks(episode)]
        valid = np.isfinite(values)
        count[name] += valid.sum(0)
        values[~valid] = np.nan
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Mean of empty slice", category=RuntimeWarning
            )
            term = prior_losses(model, values)
        trainer_sum[name][gauss + bern] += np.nan_to_num(term) * valid.sum(0)[gauss + bern]
        squared[name] += np.nansum((values[:, gauss] - mean) ** 2, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return [
            row
            for name in PRED_SETS
            for row in prior_rows(
                prior,
                name,
                count[name],
                trainer_sum[name] / count[name],
                gaussian_nll(squared[name] / count[name][gauss], floored),
            )
        ]


def prior_rows(
    prior: Prior,
    split_name: str,
    count: np.ndarray,
    trainer_loss: np.ndarray,
    floor_loss: np.ndarray,
) -> list[dict]:
    """Combine the split loss with fitted Gaussian or Bernoulli parameters."""
    rows = []
    gauss = head_indices(prior.heads, "gauss")
    bern = head_indices(prior.heads, "bern")
    mean, sigma, floored = prior.gaussian([prior.heads[index] for index in gauss])
    for index, head in enumerate(prior.heads):
        row: dict[str, object] = dict(
            head=head, split=split_name, n=count[index], trainer_loss=trainer_loss[index]
        )
        if index in gauss:
            position = gauss.index(index)
            row.update(
                kind="gauss",
                mu_0=mean[position],
                trainer_sigma_0=sigma[position],
                head_sigma_floor=SIGMA_FLOOR[head],
                sigma_0=floored[position],
                floored_loss=floor_loss[position],
            )
        else:
            probability = prior.scalers.base_rate[bern.index(index)]
            row.update(
                kind="bern",
                p_0=probability,
                entropy_nats=-xlogy(probability, probability)
                - xlogy(1 - probability, 1 - probability),
                floored_loss=trainer_loss[index],
            )
        rows.append(row)
    return rows


def main() -> None:
    """Run the prior analysis and write CSV and JSON files."""
    args = arguments(__doc__)
    source = Source(args)
    prior = Prior(SCREEN_HEADS, fit_screen_scalers(source, SCREEN_HEADS))
    summary = source.summary()
    rows = score(source, prior)
    write_csv(args.out / "priors.csv", rows)
    write_summary(
        args.out,
        "priors",
        summary,
        gaussian_trainer_loss="normalized label units",
        gaussian_floored_loss="physical units",
        bernoulli_clip=1e-4,
    )


if __name__ == "__main__":
    main()
