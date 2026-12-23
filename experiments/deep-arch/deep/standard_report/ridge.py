"""Table ridge_baseline.csv: ridge and logistic readouts of the trainer's H1 inputs.

Ridge is fitted at train stride 4 (lambda picked per head by val_fit MSE,
unpenalized intercept); logistic regression on up to 300,000 uniformly
sampled stride-4 rows. Memory: one Gram (width^2 float64) per mask group per
worker plus a (300000, width) float32 memory-mapped sample under ``out_dir``.
"""

import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from deep.standard_report.baseline_scoring import GaussianErrors, divide
from deep.standard_report.episode_source import FIT_SET, SCREEN_HEADS, EpisodeSource
from deep.standard_report.logistic_fit import (
    LOGISTIC_EPOCHS,
    LOGISTIC_L2,
    LOGISTIC_ROWS,
    LOGISTIC_SEED,
    PROBABILITY_CLIP,
    train_sample,
)
from deep.standard_report.prior_model import Prior, fit_prior_scalers
from deep.standard_report.ridge_features import (
    BERN,
    GAUSS,
    TRAIN_STRIDE,
    FeatureBatch,
    H1Features,
    bounded_batches,
)
from deep.standard_report.ridge_fit import LAMBDAS, MaskGroups, tune
from deep.standard_report.ridge_workers import (
    WorkerInputs,
    feature_rows,
    train_gaussian,
    worker_jobs,
)
from deep.standard_report.tables_io import write_csv, write_summary
from deep.training.prediction import PRED_SETS

GAUSS_HEADS = [SCREEN_HEADS[index] for index in GAUSS]
BERN_HEADS = [SCREEN_HEADS[index] for index in BERN]
MAX_BLAS_THREADS = 4


@dataclass
class FittedReadouts:
    """Picked ridge weights, logistic weights, val_fit RMS, val_fit counts and lambdas."""

    gaussian: np.ndarray
    logistic: np.ndarray
    sigma_rms: np.ndarray
    fit_count: np.ndarray
    lambdas: np.ndarray


def cross_entropy(truth: np.ndarray, probability: np.ndarray) -> np.ndarray:
    """Return the Bernoulli loss in nats."""
    return -(truth * np.log(probability) + (1 - truth) * np.log1p(-probability))


def score_split(
    feature_batches: Iterator[FeatureBatch], fit: FittedReadouts, prior: Prior, split_name: str
) -> list[dict]:
    """Score every finite label of one split against the prior on the same rows."""
    gaussian = GaussianErrors.empty(len(GAUSS))
    means, _, _ = prior.gaussian(GAUSS_HEADS)
    base_rate = np.clip(prior.scalers.base_rate, PROBABILITY_CLIP, 1 - PROBABILITY_CLIP)
    count = np.zeros(len(BERN), np.int64)
    finite_labels = np.zeros(len(BERN), np.int64)
    loss_sum, prior_loss_sum = np.zeros(len(BERN)), np.zeros(len(BERN))
    for features, labels in feature_batches:
        gaussian.update(labels[:, GAUSS].astype(np.float64), features @ fit.gaussian, means)
        truth = labels[:, BERN]
        logit = (features @ fit.logistic).astype(np.float64)
        has_label = np.isfinite(truth)
        is_known = has_label & np.isfinite(logit)
        finite_labels += has_label.sum(0)
        count += is_known.sum(0)
        loss_sum += np.where(is_known, np.logaddexp(0, logit) - truth * logit, 0.0).sum(0)
        prior_loss_sum += np.where(is_known, cross_entropy(truth, base_rate), 0.0).sum(0)
    loss, prior_loss = divide(loss_sum, count), divide(prior_loss_sum, count)
    gauss_rows = gaussian.rows(prior, GAUSS_HEADS, fit.sigma_rms, split_name)
    rows = [
        dict(kind="gauss", ridge_lambda=fit.lambdas[index], val_fit_n=fit.fit_count[index], **row)
        for index, row in enumerate(gauss_rows)
    ]
    rows.extend(
        dict(
            head=head,
            split=split_name,
            kind="bern",
            n=count[index],
            finite_labels=finite_labels[index],
            nll=loss[index],
            prior_nll=prior_loss[index],
            nll_gain=loss[index] - prior_loss[index],
            trainer_prior_nll=prior_loss[index],
            nll_gain_trainer_prior=loss[index] - prior_loss[index],
        )
        for index, head in enumerate(BERN_HEADS)
    )
    return rows


def estimated_seconds(
    source: EpisodeSource, timings: dict[str, float], sample_size: int, worker_count: int
) -> float:
    """Extrapolate the stage times to the full split (by folders and sample size)."""
    full_folders = len(source.manifest["folders"])
    tested_folders = len(source.directories)
    folder_ratio = full_folders / tested_folders
    full_waves = math.ceil(full_folders / worker_count)
    tested_waves = math.ceil(tested_folders / worker_count)
    sample_ratio = max(1, LOGISTIC_ROWS / sample_size) if sample_size else 1
    return (
        folder_ratio * (timings["scalers"] + timings[FIT_SET] + timings["score"])
        + full_waves / tested_waves * timings["gram"]
        + timings["solve"]
        + sample_ratio * timings["logistic"]
    )


def fit_readouts(
    source: EpisodeSource, scratch_dir: Path, worker_count: int
) -> tuple[FittedReadouts, Prior, H1Features, dict]:
    """Fit scalers, ridge and logistic readouts; return them with timing details."""
    timings: dict[str, float] = {}
    started = perf_counter()
    masks, folder_rows = MaskGroups(), {}
    scalers = fit_prior_scalers(
        source, SCREEN_HEADS, stride_counts=folder_rows, observe=masks.update
    )
    features = H1Features(scalers)
    timings["scalers"] = perf_counter() - started
    inputs = WorkerInputs(source, scalers, masks.groups(), scratch_dir)
    jobs, sample_size = worker_jobs(inputs, features.width, worker_count, folder_rows)
    grid, timings["gram"], timings["solve"] = train_gaussian(jobs, features.width)

    started = perf_counter()
    sample_features = np.load(scratch_dir / "sample_x.npy", mmap_mode="r")
    sample_labels = np.load(scratch_dir / "sample_y.npy", mmap_mode="r")
    logistic = train_sample(sample_features, sample_labels, scalers.base_rate)
    timings["logistic"] = perf_counter() - started

    started = perf_counter()
    validation = bounded_batches(feature_rows(source, features, (FIT_SET,)))
    gaussian, rms, fit_count, lambdas = tune(grid, validation)
    timings[FIT_SET] = perf_counter() - started
    details = dict(
        stage_seconds=timings,
        sample_size=sample_size,
        feature_count=features.width - 1,
        stride_train_rows=masks.rows,
        logistic_sample_rows=sample_size,
        gaussian_mask_groups=len(inputs.groups),
        workers_used=len(jobs),
    )
    fit = FittedReadouts(gaussian, logistic, rms, fit_count, lambdas)
    return fit, Prior(SCREEN_HEADS, scalers), features, details


def run_ridge(
    source: EpisodeSource, scratch_dir: Path, worker_count: int
) -> tuple[list[dict], dict]:
    """Fit and score the readouts; return ridge_baseline.csv rows and summary details."""
    fit, prior, features, details = fit_readouts(source, scratch_dir, worker_count)
    timings = details["stage_seconds"]
    started = perf_counter()
    rows = [
        row
        for split_name in PRED_SETS
        for row in score_split(
            bounded_batches(feature_rows(source, features, (split_name,))), fit, prior, split_name
        )
    ]
    timings["score"] = perf_counter() - started
    sample_size = details.pop("sample_size")
    details.pop("stage_seconds")
    summary_details = dict(
        stage_seconds=timings,
        elapsed_s=sum(timings.values()),
        estimated_full_run_s=estimated_seconds(source, timings, sample_size, worker_count),
        **details,
    )
    return rows, summary_details


def write_ridge(source: EpisodeSource, out_dir: Path, *, worker_count: int = 4) -> None:
    """Write ridge_baseline.csv and its summary; ``worker_count`` spawned shard processes."""
    torch.set_num_threads(1)
    with (
        TemporaryDirectory(prefix=".ridge-", dir=out_dir) as scratch,
        threadpool_limits(limits=min(worker_count, MAX_BLAS_THREADS)),
    ):
        rows, details = run_ridge(source, Path(scratch), worker_count)
    write_csv(out_dir / "ridge_baseline.csv", rows)
    write_summary(
        out_dir,
        "ridge_baseline",
        source.summary(),
        **details,
        train_stride=TRAIN_STRIDE,
        lambda_grid=LAMBDAS.tolist(),
        logistic_epochs=LOGISTIC_EPOCHS,
        logistic_l2=LOGISTIC_L2,
        logistic_seed=LOGISTIC_SEED,
        gain_definition="baseline NLL minus matched prior NLL",
    )
