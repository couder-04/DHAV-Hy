"""Fit ridge and logistic readouts of the screen's H1 features."""

import math
import multiprocessing
from collections.abc import Collection, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from deep.training.prediction import PRED_SETS
from deep.training.raw_sets import Scalers
from threadpoolctl import threadpool_limits

from baseline_scoring import GaussianErrors, divide
from logistic_fit import LOGISTIC_EPOCHS, LOGISTIC_L2, LOGISTIC_ROWS, LOGISTIC_SEED, train_sample
from priors import Prior
from reference_data import SCREEN_HEADS, Source, arguments, fit_screen_scalers, scored_ticks
from reference_output import write_csv, write_summary
from ridge_features import BERN, GAUSS, TRAIN_STRIDE, H1Features, bounded_batches
from ridge_fit import LAMBDAS, MaskGroup, MaskGroups, NormalEquations, fit_grid, tune

GAUSS_HEADS = [SCREEN_HEADS[index] for index in GAUSS]
BERN_HEADS = [SCREEN_HEADS[index] for index in BERN]


@dataclass
class WorkerInputs:
    """Provide common fit inputs to each ridge worker."""

    source: Source
    scalers: Scalers
    groups: list[MaskGroup]
    scratch: Path


@dataclass
class WorkerJob:
    """Assign folders and a disjoint section of the deterministic sample to one worker."""

    inputs: WorkerInputs
    folders: list[str]
    worker_index: int
    global_start: int
    row_ranks: np.ndarray
    sample_start: int


def feature_rows(
    source: Source,
    features: H1Features,
    sets: Collection[str],
    folders: Collection[str] | None = None,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Extract only supervised rows, on every fourth original train tick."""
    for episode in source.episodes(sets, folders=folders):
        ticks = (
            np.flatnonzero(episode.mask[::TRAIN_STRIDE]) * TRAIN_STRIDE
            if episode.set_name == "train"
            else scored_ticks(episode)
        )
        if len(ticks):
            yield features.rows(episode, ticks)


def accumulate(job: WorkerJob) -> Path:
    """Stream a worker shard into Gram matrices and its logistic sample slots."""
    torch.set_num_threads(1)
    inputs = job.inputs
    with threadpool_limits(limits=1):
        features = H1Features(inputs.scalers)
        equations = NormalEquations.empty(inputs.groups, features.width)
        sample_x = np.load(inputs.scratch / "sample_x.npy", mmap_mode="r+")
        sample_y = np.load(inputs.scratch / "sample_y.npy", mmap_mode="r+")
        batch_start = job.global_start
        sample_cursor = 0
        stream = feature_rows(inputs.source, features, ("train",), job.folders)
        for batch, labels in bounded_batches(stream):
            equations.update(batch, labels)
            batch_end = batch_start + len(batch)
            sample_stop = int(np.searchsorted(job.row_ranks, batch_end))
            positions = job.row_ranks[sample_cursor:sample_stop] - batch_start
            slots = slice(job.sample_start + sample_cursor, job.sample_start + sample_stop)
            sample_x[slots] = batch[positions]
            sample_y[slots] = labels[positions][:, BERN]
            sample_cursor, batch_start = sample_stop, batch_end
        if sample_cursor != len(job.row_ranks):
            raise RuntimeError("Worker did not visit every sampled train row")
        sample_x.flush()
        sample_y.flush()
        return equations.save(inputs.scratch / f"worker_{job.worker_index}")


def worker_jobs(
    inputs: WorkerInputs,
    width: int,
    workers: int,
    folder_rows: dict[str, int],
) -> tuple[list[WorkerJob], int]:
    """Allocate the bounded sample and split its uniform row ranks across worker shards."""
    total = sum(folder_rows.values())
    if not total:
        raise ValueError("No supervised stride-4 train rows")
    sample_size = min(total, LOGISTIC_ROWS)
    for name, columns in (("sample_x", width), ("sample_y", len(BERN))):
        sample = np.lib.format.open_memmap(
            inputs.scratch / f"{name}.npy",
            mode="w+",
            dtype=np.float32,
            shape=(sample_size, columns),
        )
        del sample
    generator = np.random.default_rng(LOGISTIC_SEED)
    ranks = np.sort(generator.choice(total, size=sample_size, replace=False))
    folders = list(inputs.source.directories)
    partitions = np.array_split(folders, min(workers, len(folders)))
    jobs, start, sample_start = [], 0, 0
    for index, folders in enumerate(partitions):
        stop = start + sum(folder_rows.get(folder, 0) for folder in folders)
        sample_stop = int(np.searchsorted(ranks, stop))
        jobs.append(
            WorkerJob(
                inputs,
                list(folders),
                index,
                start,
                ranks[sample_start:sample_stop].copy(),
                sample_start,
            )
        )
        start, sample_start = stop, sample_stop
    return jobs, sample_size


def train_gaussian(jobs: list[WorkerJob], width: int) -> tuple[np.ndarray, float, float]:
    """Run per-worker reducers, then combine and solve all lambda candidates."""
    started = perf_counter()
    if len(jobs) == 1:
        paths = [accumulate(jobs[0])]
    else:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=len(jobs), mp_context=context) as pool:
            paths = list(pool.map(accumulate, jobs))
    reduced_at = perf_counter()
    equations = NormalEquations.empty(jobs[0].inputs.groups, width)
    for path in paths:
        equations.add(path)
    grid = fit_grid(equations)
    return grid, reduced_at - started, perf_counter() - reduced_at


@dataclass
class FittedReadouts:
    """Fitted Gaussian and binary weights with val_fit uncertainty and support."""

    gaussian: np.ndarray
    logistic: np.ndarray
    sigma_rms: np.ndarray
    fit_count: np.ndarray
    lambdas: np.ndarray


def score_split(
    feature_batches: Iterator[tuple[np.ndarray, np.ndarray]],
    fit: FittedReadouts,
    prior: Prior,
    split_name: str,
) -> list[dict]:
    """Score every finite label in one split and compare on the same rows."""
    gaussian = GaussianErrors.empty(len(GAUSS))
    means, _, _ = prior.gaussian(GAUSS_HEADS)
    base_rate = np.clip(prior.scalers.base_rate, 1e-4, 1 - 1e-4)
    count = np.zeros(len(BERN), np.int64)
    finite_labels = np.zeros(len(BERN), np.int64)
    ce, prior_ce = np.zeros(len(BERN)), np.zeros(len(BERN))
    for features, labels in feature_batches:
        gaussian.update(labels[:, GAUSS].astype(np.float64), features @ fit.gaussian, means)
        truth = labels[:, BERN]
        logit = (features @ fit.logistic).astype(np.float64)
        has_label = np.isfinite(truth)
        known = has_label & np.isfinite(logit)
        finite_labels += has_label.sum(0)
        count += known.sum(0)
        ce += np.where(known, np.logaddexp(0, logit) - truth * logit, 0.0).sum(0)
        prior_ce += np.where(known, cross_entropy(truth, base_rate), 0.0).sum(0)
    loss, prior_loss = divide(ce, count), divide(prior_ce, count)
    rows = [
        dict(kind="gauss", ridge_lambda=fit.lambdas[index], val_fit_n=fit.fit_count[index], **row)
        for index, row in enumerate(gaussian.rows(prior, GAUSS_HEADS, fit.sigma_rms, split_name))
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


def cross_entropy(truth: np.ndarray, probability: np.ndarray) -> np.ndarray:
    """Return unweighted Bernoulli loss in nats."""
    return -(truth * np.log(probability) + (1 - truth) * np.log1p(-probability))


def estimated_seconds(
    source: Source, timings: dict[str, float], sample_size: int, workers: int
) -> float:
    """Extrapolate streaming stages by folder and sample size, allowing worker waves."""
    full_folders = len(source.manifest["folders"])
    tested_folders = len(source.directories)
    folder_ratio = full_folders / tested_folders
    full_waves = math.ceil(full_folders / workers)
    tested_waves = math.ceil(tested_folders / workers)
    sample_ratio = max(1, LOGISTIC_ROWS / sample_size)
    return (
        folder_ratio * (timings["scalers"] + timings["val_fit"] + timings["score"])
        + full_waves / tested_waves * timings["gram"]
        + timings["solve"]
        + sample_ratio * timings["logistic"]
    )


def run(
    source: Source,
    scratch: Path,
    workers: int,
) -> tuple[list[dict], dict, dict]:
    """Fit the readouts and return scores, dataset counts and runtime details."""
    timings = {}
    started = perf_counter()
    masks, folder_rows = MaskGroups(), {}
    scalers = fit_screen_scalers(
        source, SCREEN_HEADS, stride_counts=folder_rows, observe=masks.update
    )
    counts = source.summary()
    features = H1Features(scalers)
    timings["scalers"] = perf_counter() - started
    inputs = WorkerInputs(source, scalers, masks.groups(), scratch)
    jobs, sample_size = worker_jobs(inputs, features.width, workers, folder_rows)
    grid, timings["gram"], timings["solve"] = train_gaussian(jobs, features.width)
    started = perf_counter()
    sample_x = np.load(scratch / "sample_x.npy", mmap_mode="r")
    sample_y = np.load(scratch / "sample_y.npy", mmap_mode="r")
    logistic = train_sample(sample_x, sample_y, scalers.base_rate)
    timings["logistic"] = perf_counter() - started
    started = perf_counter()
    gaussian, rms, fit_count, lambdas = tune(
        grid, bounded_batches(feature_rows(source, features, ("val_fit",)))
    )
    timings["val_fit"] = perf_counter() - started
    fit = FittedReadouts(gaussian, logistic, rms, fit_count, lambdas)
    prior = Prior(SCREEN_HEADS, scalers)
    started = perf_counter()
    rows = [
        row
        for split_name in PRED_SETS
        for row in score_split(
            bounded_batches(feature_rows(source, features, (split_name,))), fit, prior, split_name
        )
    ]
    timings["score"] = perf_counter() - started
    estimate_s = estimated_seconds(source, timings, sample_size, workers)
    details = dict(
        stage_seconds=timings,
        elapsed_s=sum(timings.values()),
        estimated_full_run_s=estimate_s,
        feature_count=features.width - 1,
        stride_train_rows=masks.rows,
        logistic_sample_rows=sample_size,
        gaussian_mask_groups=len(inputs.groups),
        workers_used=len(jobs),
    )
    return rows, counts, details


def main() -> None:
    """Fit and score H1 readouts and print the full-run time estimate."""
    args = arguments(__doc__, parallel=True)
    torch.set_num_threads(1)
    source = Source(args)
    with (
        TemporaryDirectory(prefix=".ridge-", dir=args.out) as temporary,
        threadpool_limits(limits=min(args.workers, 4)),
    ):
        rows, counts, timings = run(source, Path(temporary), args.workers)
    estimate_min = timings["estimated_full_run_s"] / 60
    print(f"Estimated full run with {args.workers} workers: {estimate_min:.1f} min")
    write_csv(args.out / "ridge_baseline.csv", rows)
    write_summary(
        args.out,
        "ridge_baseline",
        counts,
        **timings,
        train_stride=TRAIN_STRIDE,
        lambda_grid=LAMBDAS.tolist(),
        logistic_epochs=LOGISTIC_EPOCHS,
        logistic_l2=LOGISTIC_L2,
        logistic_seed=LOGISTIC_SEED,
        gain_definition="baseline NLL minus matched prior NLL",
    )


if __name__ == "__main__":
    main()
