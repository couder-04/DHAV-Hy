"""Table priors.csv: the train prior per head scored on both score splits.

Columns: ``head, split, n, trainer_loss, kind`` plus ``mu_0, trainer_sigma_0,
head_sigma_floor, sigma_0, floored_loss`` for Gaussian heads and ``p_0,
entropy_nats, floored_loss`` for Bernoulli heads. ``trainer_loss`` is the
trainer's prior loss (normalized label units for Gaussian heads);
``floored_loss`` is the Gaussian NLL in physical units with the head floor.
"""

import warnings
from pathlib import Path

import numpy as np
from scipy.special import xlogy

from deep.s2.losses import prior_losses
from deep.s2.targets import SIGMA_FLOOR
from deep.standard_report.episode_source import (
    SCREEN_HEADS,
    EpisodeSource,
    head_indices,
    scored_ticks,
)
from deep.standard_report.prior_model import Prior, fit_prior_scalers, gaussian_nll
from deep.standard_report.tables_io import write_csv, write_summary
from deep.training.prediction import PRED_SETS


def score_prior(source: EpisodeSource, prior: Prior) -> list[dict]:
    """Return priors.csv rows: trainer prior loss and floored Gaussian loss per split and head."""
    model = prior.trainer_model()
    gauss, bern = model.gauss_indices, model.bern_indices
    mean, _, floored_sigma = prior.gaussian([prior.heads[index] for index in gauss])
    head_count = len(prior.heads)
    label_count = {name: np.zeros(head_count, np.int64) for name in PRED_SETS}
    trainer_loss_sum = {name: np.zeros(head_count) for name in PRED_SETS}
    squared_error_sum = {name: np.zeros(len(gauss)) for name in PRED_SETS}

    for episode in source.episodes(PRED_SETS):
        name = episode.set_name
        values = episode.get_labels(prior.heads)[scored_ticks(episode)]
        is_valid = np.isfinite(values)
        label_count[name] += is_valid.sum(0)
        values[~is_valid] = np.nan
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Mean of empty slice", category=RuntimeWarning
            )
            episode_loss = prior_losses(model, values)
        trainer_loss_sum[name][gauss + bern] += (
            np.nan_to_num(episode_loss) * is_valid.sum(0)[gauss + bern]
        )
        squared_error_sum[name] += np.nansum((values[:, gauss] - mean) ** 2, axis=0)

    rows = []
    with np.errstate(invalid="ignore", divide="ignore"):
        for name in PRED_SETS:
            trainer_loss = trainer_loss_sum[name] / label_count[name]
            mean_squared_error = squared_error_sum[name] / label_count[name][gauss]
            floored_loss = gaussian_nll(mean_squared_error, floored_sigma)
            rows += prior_rows(prior, name, label_count[name], trainer_loss, floored_loss)
    return rows


def prior_rows(
    prior: Prior,
    split_name: str,
    label_count: np.ndarray,
    trainer_loss: np.ndarray,
    floored_loss: np.ndarray,
) -> list[dict]:
    """Combine one split's losses with the fitted Gaussian or Bernoulli parameters.

    Parameters
    ----------
    label_count, trainer_loss : ndarray
        (head_count,) finite label counts and mean trainer prior loss.
    floored_loss : ndarray
        (gauss_head_count,) Gaussian NLL in physical units with the head floor.
    """
    gauss = head_indices(prior.heads, "gauss")
    bern = head_indices(prior.heads, "bern")
    mean, sigma, floored_sigma = prior.gaussian([prior.heads[index] for index in gauss])
    rows = []
    for index, head in enumerate(prior.heads):
        row: dict[str, object] = dict(
            head=head, split=split_name, n=label_count[index], trainer_loss=trainer_loss[index]
        )
        if index in gauss:
            position = gauss.index(index)
            row.update(
                kind="gauss",
                mu_0=mean[position],
                trainer_sigma_0=sigma[position],
                head_sigma_floor=SIGMA_FLOOR[head],
                sigma_0=floored_sigma[position],
                floored_loss=floored_loss[position],
            )
        else:
            probability = prior.scalers.base_rate[bern.index(index)]
            entropy_nats = -xlogy(probability, probability) - xlogy(
                1 - probability, 1 - probability
            )
            row.update(
                kind="bern",
                p_0=probability,
                entropy_nats=entropy_nats,
                floored_loss=trainer_loss[index],
            )
        rows.append(row)
    return rows


def write_priors(source: EpisodeSource, out_dir: Path) -> None:
    """Fit the train prior on the screen heads and write priors.csv and its summary.

    Streams the train set once (scaler fit) and both score sets once; memory is
    one episode at a time.
    """
    prior = Prior(SCREEN_HEADS, fit_prior_scalers(source, SCREEN_HEADS))
    rows = score_prior(source, prior)
    write_csv(out_dir / "priors.csv", rows)
    write_summary(
        out_dir,
        "priors",
        source.summary(),
        gaussian_trainer_loss="normalized label units",
        gaussian_floored_loss="physical units",
        bernoulli_clip=1e-4,
    )
