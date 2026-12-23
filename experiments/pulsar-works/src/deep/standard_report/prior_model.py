"""The train prior per head: trainer scalers, floored Gaussian scales and the NLL formula."""

import csv
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import torch

from deep.s2.losses import PriorModel
from deep.s2.targets import SIGMA_FLOOR
from deep.standard_report.episode_source import Episode, EpisodeSource, head_indices
from deep.training.raw_sets import RawEpisode, Scalers, fit_scalers
from deep.training.sources import packed_inputs

NORMAL_LOG_CONSTANT = 0.5 * math.log(2 * math.pi)
TRAIN_STRIDE = 4


@dataclass
class Prior:
    """Trainer scaler parameters per head and the separately floor-clamped Gaussian scales."""

    heads: list[str]
    scalers: Scalers

    def trainer_model(self) -> PriorModel:
        """Return the attributes that ``deep.s2.losses.prior_losses`` reads."""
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
        """Return float64 (head_count,) mean, trainer sigma and floored sigma, physical units.

        Mean and sigma pass through float32 because the trainer stores them so.
        """
        indices = [self.heads.index(head) for head in heads]
        mean = self.scalers.label_mean[indices].astype(np.float32).astype(np.float64)
        sigma = self.scalers.label_sd[indices].astype(np.float32).astype(np.float64)
        return mean, sigma, np.maximum(sigma, [SIGMA_FLOOR[head] for head in heads])


def gaussian_nll(squared_error: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Return the Gaussian NLL in nats from mean squared error and predictive sigma."""
    return 0.5 * squared_error / np.square(sigma) + np.log(sigma) + NORMAL_LOG_CONSTANT


def fit_prior_scalers(
    source: EpisodeSource,
    heads: list[str],
    *,
    stride_counts: dict[str, int] | None = None,
    observe: Callable[[Episode, np.ndarray], None] | None = None,
) -> Scalers:
    """Fit the trainer's scalers on a lazy stream of train episodes.

    ``stride_counts`` (optional) collects supervised stride-4 rows per folder;
    ``observe`` (optional) sees each episode with its (tick_count, head_count) labels.
    """
    build_inputs, input_names = packed_inputs({})

    def train_rows() -> Iterator[RawEpisode]:
        for episode in source.episodes(("train",), is_counting=True):
            if stride_counts is not None:
                folder = episode.raw["folder"]
                stride_rows = int(episode.is_supervised[::TRAIN_STRIDE].sum())
                stride_counts[folder] = stride_counts.get(folder, 0) + stride_rows
            record = episode.trainer_record()
            inputs, fill = build_inputs(record)
            values = episode.get_labels(heads)
            if observe is not None:
                observe(episode, values)
            yield record, inputs, fill, values, episode.is_supervised

    # fit_scalers iterates its rows once, so a generator keeps memory bounded.
    return fit_scalers(
        cast(list[RawEpisode], train_rows()),
        np.arange(len(heads)),
        len(input_names),
        (head_indices(heads, "gauss"), head_indices(heads, "bern")),
    )


def load_prior(path: Path, guesses: list[str]) -> Prior:
    """Read the train prior back from a ``priors.csv`` (its ``val_score`` rows).

    Bernoulli heads get mean 0 and sd 1, which the trainer never reads for them.
    """
    with path.open(encoding="utf-8", newline="") as table_file:
        rows = {
            row["head"]: row for row in csv.DictReader(table_file) if row["split"] == "val_score"
        }
    ordered = [rows[guess] for guess in guesses]
    is_gauss = [row["kind"] == "gauss" for row in ordered]
    gauss_rows = list(zip(ordered, is_gauss, strict=True))
    mean = np.array([float(row["mu_0"]) if gauss else 0.0 for row, gauss in gauss_rows])
    trainer_sigma = np.array(
        [float(row["trainer_sigma_0"]) if gauss else 1.0 for row, gauss in gauss_rows]
    )
    base_rate = np.array([float(row["p_0"]) for row in ordered if row["kind"] == "bern"])
    if not np.isfinite(base_rate).all():
        raise ValueError(f"{path}: invalid prior")
    if not ((base_rate >= 0) & (base_rate <= 1)).all():
        raise ValueError(f"{path}: base rate outside [0, 1]")
    return Prior(guesses, Scalers(np.empty(0), np.empty(0), mean, trainer_sigma, base_rate))
