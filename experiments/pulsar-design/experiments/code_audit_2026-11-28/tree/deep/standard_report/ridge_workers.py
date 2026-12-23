"""Stream train shards into ridge normal equations and the logistic sample, one process each."""

import multiprocessing
from collections.abc import Collection, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from deep.standard_report.episode_source import EpisodeSource, scored_ticks
from deep.standard_report.logistic_fit import LOGISTIC_ROWS, LOGISTIC_SEED
from deep.standard_report.ridge_features import (
    BERN,
    TRAIN_STRIDE,
    FeatureBatch,
    H1Features,
    bounded_batches,
)
from deep.standard_report.ridge_fit import MaskGroup, NormalEquations, fit_grid
from deep.training.raw_sets import Scalers


@dataclass
class WorkerInputs:
    """Fit inputs shared by every ridge worker."""

    source: EpisodeSource
    scalers: Scalers
    groups: list[MaskGroup]
    scratch_dir: Path


@dataclass
class WorkerJob:
    """One worker's folders and its disjoint slice of the sorted logistic sample ranks."""

    inputs: WorkerInputs
    folders: list[str]
    worker_index: int
    global_start: int
    row_ranks: np.ndarray
    sample_start: int


def feature_rows(
    source: EpisodeSource,
    features: H1Features,
    sets: Collection[str],
    folders: Collection[str] | None = None,
) -> Iterator[FeatureBatch]:
    """Yield supervised rows on every fourth train tick, or the scored ticks of other sets."""
    for episode in source.episodes(sets, folders=folders):
        if episode.set_name == "train":
            ticks = np.flatnonzero(episode.is_supervised[::TRAIN_STRIDE]) * TRAIN_STRIDE
        else:
            ticks = scored_ticks(episode)
        if len(ticks):
            yield features.rows(episode, ticks)


def accumulate(job: WorkerJob) -> Path:
    """Stream one shard into Gram matrices and write its logistic sample slots."""
    torch.set_num_threads(1)
    inputs = job.inputs
    with threadpool_limits(limits=1):
        features = H1Features(inputs.scalers)
        equations = NormalEquations.empty(inputs.groups, features.width)
        sample_features = np.load(inputs.scratch_dir / "sample_x.npy", mmap_mode="r+")
        sample_labels = np.load(inputs.scratch_dir / "sample_y.npy", mmap_mode="r+")
        batch_start = job.global_start
        sample_cursor = 0
        stream = feature_rows(inputs.source, features, ("train",), job.folders)
        for batch, labels in bounded_batches(stream):
            equations.update(batch, labels)
            batch_end = batch_start + len(batch)
            sample_stop = int(np.searchsorted(job.row_ranks, batch_end))
            positions = job.row_ranks[sample_cursor:sample_stop] - batch_start
            slots = slice(job.sample_start + sample_cursor, job.sample_start + sample_stop)
            sample_features[slots] = batch[positions]
            sample_labels[slots] = labels[positions][:, BERN]
            sample_cursor, batch_start = sample_stop, batch_end
        if sample_cursor != len(job.row_ranks):
            raise RuntimeError("Worker did not visit every sampled train row")
        sample_features.flush()
        sample_labels.flush()
        return equations.save(inputs.scratch_dir / f"worker_{job.worker_index}")


def worker_jobs(
    inputs: WorkerInputs, width: int, worker_count: int, folder_rows: dict[str, int]
) -> tuple[list[WorkerJob], int]:
    """Allocate the logistic sample files and split its uniform row ranks across shards."""
    total_rows = sum(folder_rows.values())
    if not total_rows:
        raise ValueError("No supervised stride-4 train rows")
    sample_size = min(total_rows, LOGISTIC_ROWS)
    for name, column_count in (("sample_x", width), ("sample_y", len(BERN))):
        sample = np.lib.format.open_memmap(
            inputs.scratch_dir / f"{name}.npy",
            mode="w+",
            dtype=np.float32,
            shape=(sample_size, column_count),
        )
        del sample
    generator = np.random.default_rng(LOGISTIC_SEED)
    ranks = np.sort(generator.choice(total_rows, size=sample_size, replace=False))
    all_folders = list(inputs.source.directories)
    partitions = np.array_split(all_folders, min(worker_count, len(all_folders)))
    jobs, start, sample_start = [], 0, 0
    for index, folders in enumerate(partitions):
        stop = start + sum(folder_rows.get(folder, 0) for folder in folders)
        sample_stop = int(np.searchsorted(ranks, stop))
        job_ranks = ranks[sample_start:sample_stop].copy()
        jobs.append(WorkerJob(inputs, list(folders), index, start, job_ranks, sample_start))
        start, sample_start = stop, sample_stop
    return jobs, sample_size


def train_gaussian(jobs: list[WorkerJob], width: int) -> tuple[np.ndarray, float, float]:
    """Run the shard reducers, sum them and solve all lambdas; return grid and stage seconds."""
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
