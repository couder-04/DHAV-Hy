Do not use any tools or run any commands. Everything you need is in this message. Answer directly.

# Read-only code audit of the S2 round 2 job (28 Nov 2026)

You are auditing Python code that is running RIGHT NOW on a GPU cluster (job 812964, 2 x A100, 99 training runs
plus data collection on 32 CPU cores). The files below are an exact copy of that code (`COMMIT`:
`4b2aa6e+round2-batched-uncommitted diff:ea4295132ac7 + mps/probe 0600`). Only the pasted files are available; say
when a finding depends on code you cannot see.

## What the code is meant to do (brief text follows below)
- Stage 2 ("S2") is a guesser: from the robot's 60-number frames at 50 Hz it predicts 53 hidden world quantities
  (42 continuous as Gaussian mu, sigma; 11 yes/no as Bernoulli), trained with Gaussian NLL / cross-entropy.
- Round 2: bases tcn_store, tcn, lru; switches W1-W9, one per run, 3 seeds; controls K1 (oracle input), K2
  (shuffled labels), K5 (attn_full ceiling). 12 s episodes STITCHED into sequences of random length 24-60 s with the
  network state carried across seams; truncated backprop in 12 s chunks (D29). Robot values (payload, payload_z,
  motor, battery_r, bus_sag, cmd_delay_ms, obs_delay_ms, tick_s) scored only within one episode, never across a seam
  (D30). An update = 8 stitched sequences, batched on the GPU. Up to 3 runs per GPU with NVIDIA MPS. Collection of
  new data on spare CPUs.
- Known and already handled (do not report again): W2 surprise-reset threshold 3/sqrt(P) is mis-scaled and W2 is
  removed from round 2; one-at-a-time sequences were replaced by batching; collection `--episodes` divisibility and
  missing PyYAML were fixed.

## What to look for (in order of importance)
1. Bugs that silently change the numbers: wrong maths vs the brief, sign or unit errors, off-by-one in time or ticks,
   state not carried / wrongly carried across seams or chunks, padding or masks that let padded ticks into the loss or
   the score, label leaks (future or truth information reaching the inputs), train/val/test leaks between splits,
   batching that mixes sequences, RNG/seed reuse that makes "3 seeds" not independent, scaler fitted on the wrong set.
2. Silent failures: exceptions swallowed, exit code 0 on failure, endless retries, NaN/inf not caught, a run reported
   DONE when it is not, files overwritten by parallel processes, non-atomic writes.
3. Resource waste on the cluster: idle GPU, CPU oversubscription (BLAS threads x processes), memory growth.
Do NOT report style, naming, docstrings or formatting.

## Output format (Markdown, nothing else)
For each finding:
### F<n> [HIGH|MEDIUM|LOW] <one-line claim>
- Where: `path:line` (exact)
- What happens: the concrete failure, with a worked example (inputs -> wrong output)
- Evidence: the code lines quoted (short)
- How to confirm: one command or test that would show it
- Confidence: high / medium / low
End with "Checked and fine": the main things you verified as correct, one line each.
If nothing is real in your files, say so. Precision matters more than count: a false alarm costs a GPU day.

## Brief text
# Brief: S2 round 2 — switches on three bases, in parallel, plus new data on spare CPUs (design, 26 Nov 2026)

Decisions behind it: D24-D32 in design/LEDGER.md; design record design/stages/02-s2-final-design.md (steps 1-6).
For the implementer in `deep`: pipeline code, tests, then one job. Follow deep/STYLE.md; golden tests stay equal
for the old paths; every new thing behind a flag. Ask the user before submitting.

## A. Code (each with a test)
1. Stitched training and validation (brief_s2_stitching.md, D29, D30).
2. Switches (each a config flag, off by default):
   - W1 store leak `P <- lam P + w`, `b <- lam b + w z`, `lam = e^(-dt / 12 s)` on stores feeding ground heads (grip,
     rolling, resistance, sinkage, slope, side_slope, stickiness); for lru: gate floor `a_t <= e^(-dt / 12 s)` on units
     feeding those heads (design note: proposed mapping).
   - W2 surprise reset: per store, if `abs(z - b/P) > 3 / sqrt(P)` then `P <- P / 4`, `b <- b / 4`. **Changed by D34 (27 Nov): not run in round 2; in round 3 the test is `abs(z - b/P) > 3 sqrt(1/w + 1/P)`; see question_w2_2026-11-27.md.**
   - W3 fast + slow store per constant (fast lam = e^(-dt / 2 s)); the head reads both.
   - W4 one store per named constant (store k feeds head k only).
   - W5 `age_mode`: `capped_12s` (log(1 + min(t, 12))) and `none`; the screen's mode stays the default.
   - W6 physics inputs: leg-FK speed (fix the step 2 formula: joint angles relative to the default pose, signs),
     slip `r w - v` per wheel, step probe d_fr / d_lr; all from the 60 numbers only.
   - W7 driver adversary: a 2-layer judge on the trunk features predicts the driver id; gradient reversal with
     lambda 0.1; training drivers only.
   - W8 tick_s floor 0.0001 s.
   - W9 dropout 0.1 on trunk features, one mask per sequence.
3. Collector changes for round 3 data (flags): matched worlds (each world seed driven by K drivers, K = 3), exciting
   segments (hard brake, wheel spin, action steps, 1.5 s standstills) mixed into commands, OU noise on actions
   (sigma 0.1 of the action scale, tau 0.2 s), more mid-run patch changes, and robot values carried across stitched
   seams where a world is reused. Defaults unchanged.

## B. The job (one node, rpgpu009 or as the user says; 48 CPUs, 2 x A100 80 GB; see B3)
- Matrix: tcn_store {base, W1..W9}, tcn {base, W5..W9}, lru {base, W1(gate floor), W5..W9}; 3 seeds = 69 runs;
  69,660 updates each (3x, D31); same sampler order per seed for every config.
- Pack as many runs per GPU as fit without slowing each below ~70 % of its alone speed (measure in a smoke stage);
  slowest first.
- Reserve cores for the data loaders; run the round 3 collection on the remaining cores (~32) in the same job, into a
  new folder; it must not slow the training below the same 70 % line.
- After each run: the standard tables (D26: prior, baselines, K2, per-head gains, c_k) and the step 4 scorer with the
  seam and long-run slices; the 2-SE rule per switch vs its base on 3 seeds.

## B2. Controls in the same job (user, 26 Nov 22:45)
K1 (true values as extra inputs) and K2 (labels from another episode) once per base x 3 seeds, K5 (attn_full,
3x updates) x 3 seeds: 21 runs, scored like the others (brief_s2_ceilings.md task 3; formulas in
design/stages/02-s2-final-design.md, step 2 appendix).

## B3. Both GPUs full, CPUs collecting, spare room filled (user, 26 Nov 23:00; one node, corrected 23:10)
The user: max both GPUs of the one node, collect data on its CPUs at the same time, and add more useful
experiments **only if** VRAM / RAM / cores are left over. We have one node with two GPUs, not two nodes.
- **Split of the 90 runs** (69 + 21 controls) over the two GPUs by GPU time, not by count: one shared queue,
  slowest runs first, both GPUs busy from the start; rebalance after the smoke stage if one GPU would finish much
  later.
- **Packing** as in B (each run >= ~70 % of its alone speed); measure GPU memory, GPU use and step speed per GPU in
  the smoke stage and write them to the log.
- **CPUs:** loaders first, then round 3 collection on the rest (~32 cores), same 70 % line; RAM kept under ~85 %.
- **Fill queue** — starts only after every main run is placed and room is measured; any item that would push a main
  run below the 70 % line, or RAM above 85 %, waits; stop starting new fill items when the main runs are within
  ~1 h of the job's end. In this order (the user may strike or reorder any item before the job):
  1. Seeds 3 and 4 for every config whose 3-seed result is within 2 SE of its base (turns "unclear" into a verdict).
  2. The other arms the user named, base only on the stitched data, 3 seeds: tok, lru_wide, mtgru.
  3. lru base at 6x updates (it was still improving at the end of the screen).
  4. Long-run stress check: every finished checkpoint streamed over 60 s stitched val_score sequences; log the
     state norm per 1 s and the gain per 12 s block (D29 risk check).
  5. CPU only: the report module and the step 4 scorer on each finished run, as soon as it finishes.
  Fill results go into the same report, marked "fill", and never replace a main run.

## C. Report (REPORTS.md)
Per base and switch: gains on val_score and on the held-out driver, the seam / grip-change / long-run slices, wins by
the 2-SE rule; runs done / failed; GPU memory, GPU use and packing per GPU; fill items run or skipped (and why); collection: episodes per hour, total, checks. No verdicts.

# Brief: S2 training on stitched 24-60 s sequences (design session, 26 Nov 2026, decision D29)

For the implementer in `deep` (pipeline code); follow deep/STYLE.md; golden tests stay equal for the unstitched
path; ask the user before any job. Design choices below are decided (D29) unless marked open.

1. **Sampler**: build training sequences by concatenating whole train episodes (same split, same cleaning) to a
   random total length U[24, 60] s; never mix train with validation episodes; record per tick the sequence id, the
   episode id and `seam_age_s` (time since the last seam). Keep the 12 s path as the default (flag `--stitch`).
2. **State**: carry the recurrent / store / fade state across seams (no reset at a seam; reset only at a sequence
   start). Truncated backprop in chunks of 12 s with the state carried (detached) between chunks.
3. **Age input**: keep the current behaviour as a flag; add `age_mode` with `capped_12s` and `none` (open: which
   one the screen uses; the design session decides after seeing both cost nothing).
4. **Validation**: stitch val_score and val_heldout the same way with a fixed seed, so scores are comparable across
   arms; keep the unstitched sets too.
5. **Scoring**: extend the step 4 scorer (design session scripts `experiments/s2_reference_2026-11-26/`) or the
   standard report module with slices by `seam_age_s` (0-1, 1-3, 3-6, > 6 s) and by sequence time (0-12, 12-24,
   24-48, 48-60 s), and a state-norm-over-time table per arm.
6. **Tests**: a synthetic test that a stitched sequence equals its episodes concatenated; that state is carried at a
   seam and reset at a sequence start; that chunked backprop gives the same loss as one chunk for short sequences.
7. **Robot values scored inside one episode (D30)**: payload, payload_z, motor, battery_r, bus_sag, cmd_delay_ms,
   obs_delay_ms, tick_s are scored only from a seam to the next seam; ground values everywhere.
Report in REPORTS.md (tests, golden, a dry run); no training job until the user and the design session agree the
shortlist and the budget.

## YOUR AREA 6: files below

===== FILE deep/standard_report/ridge_features.py =====
"""Extract the screen H1 trunk inputs (before its MLP) as ridge and logistic features."""

from collections.abc import Iterator

import numpy as np
import torch

from deep.s2.networks import H1Sequence
from deep.s2.targets import HEAD_BY_NAME
from deep.standard_report.episode_source import SCREEN_HEADS, Episode, head_indices
from deep.training.preparation import Prepared, build_model
from deep.training.raw_sets import Scalers, StoreLayout, build_set_store
from deep.training.sources import packed_inputs

TRAIN_STRIDE = 4
ROW_BATCH = 2048
GAUSS = head_indices(SCREEN_HEADS, "gauss")
BERN = head_indices(SCREEN_HEADS, "bern")

type FeatureBatch = tuple[np.ndarray, np.ndarray]


class H1Features:
    """The trainer's H1 model with an empty MLP, so its output is the normalized trunk input."""

    def __init__(self, scalers: Scalers) -> None:
        self.build_inputs, input_names = packed_inputs({})
        prepared = Prepared()
        prepared.__dict__.update(
            guesses=SCREEN_HEADS,
            kinds=[HEAD_BY_NAME[head].kind for head in SCREEN_HEADS],
            names=input_names,
            device="cpu",
            ch_m=scalers.channel_mean.astype(np.float32),
            ch_s=scalers.channel_sd.astype(np.float32),
            y_m=scalers.label_mean,
            y_s=scalers.label_sd,
            base=scalers.base_rate,
        )
        model, _, _ = build_model(prepared, {"arch": "h1"})
        if not isinstance(model, H1Sequence):
            raise TypeError("The trainer did not build the requested H1Sequence")
        self.model = model
        self.model.net = torch.nn.Sequential()
        self.model.eval()
        self.layout = StoreLayout(np.arange(len(SCREEN_HEADS)), scalers.channel_mean, GAUSS, BERN)
        with torch.inference_mode():
            trunk_width = self.model.trunk(torch.zeros((1, 1, len(input_names)))).shape[-1]
        self.width = trunk_width + 1

    @torch.inference_mode()
    def rows(self, episode: Episode, ticks: np.ndarray) -> FeatureBatch:
        """Return H1 inputs and labels at the requested ticks.

        Returns
        -------
        features : ndarray
            Float32 (selected_tick_count, width); the last column is the intercept 1.
        labels : ndarray
            Float32 (selected_tick_count, screen_head_count), physical units, NaN missing.
        """
        record = episode.trainer_record()
        inputs, fill = self.build_inputs(record)
        labels = episode.get_labels(SCREEN_HEADS)
        raw_row = record, inputs, fill, labels, episode.is_supervised
        store = build_set_store([raw_row], self.layout, "cpu", is_resident=True)
        channels = store.x[: len(episode.tick_indices)][None]
        trunk_inputs = self.model.trunk(self.model.normalise_channels(channels))[0].numpy()
        features = np.ones((len(ticks), self.width), np.float32)
        features[:, :-1] = trunk_inputs[ticks]
        return features, labels[ticks]


def bounded_batches(rows: Iterator[FeatureBatch]) -> Iterator[FeatureBatch]:
    """Join episode chunks up to ROW_BATCH rows to amortize BLAS calls."""
    features, labels = [], []
    row_count = 0
    for episode_features, episode_labels in rows:
        features.append(episode_features)
        labels.append(episode_labels)
        row_count += len(episode_features)
        if row_count >= ROW_BATCH:
            yield np.concatenate(features), np.concatenate(labels)
            features, labels, row_count = [], [], 0
    if row_count:
        yield np.concatenate(features), np.concatenate(labels)

===== FILE deep/standard_report/ridge_fit.py =====
"""Accumulate and solve streamed ridge normal equations over a lambda grid."""

import hashlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
from scipy.linalg import eigh
from scipy.linalg.blas import get_blas_funcs

from deep.standard_report.episode_source import Episode
from deep.standard_report.ridge_features import GAUSS, TRAIN_STRIDE, FeatureBatch

LAMBDAS = np.array([1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6])
SYMMETRIC_RANK_UPDATE = cast("Callable[..., np.ndarray]", get_blas_funcs("syrk", dtype=np.float64))


@dataclass(frozen=True)
class MaskGroup:
    """Gaussian columns sharing one finite-label mask and train count."""

    columns: tuple[int, ...]
    is_subtracting_missing: bool
    count: int


class MaskGroups:
    """Find Gaussian heads with identical supervision on stride-4 train rows."""

    def __init__(self) -> None:
        self.digests = [hashlib.sha256() for _ in GAUSS]
        self.counts = np.zeros(len(GAUSS), np.int64)
        self.rows = 0

    def update(self, episode: Episode, labels: np.ndarray) -> None:
        """Hash each head's mask and count its finite labels during the scaler pass."""
        stride_labels = labels[::TRAIN_STRIDE, GAUSS][episode.is_supervised[::TRAIN_STRIDE]]
        is_finite = np.isfinite(stride_labels)
        self.rows += len(is_finite)
        self.counts += is_finite.sum(0)
        for digest, mask in zip(self.digests, is_finite.T, strict=True):
            digest.update(np.packbits(mask))

    def groups(self) -> list[MaskGroup]:
        """Group heads with labels; subtract missing rows from the total when that is cheaper."""
        grouped: dict[bytes, list[int]] = {}
        for index, digest in enumerate(self.digests):
            if self.counts[index]:
                grouped.setdefault(digest.digest(), []).append(index)
        return [
            MaskGroup(
                tuple(columns),
                2 * self.counts[columns[0]] > self.rows,
                int(self.counts[columns[0]]),
            )
            for columns in grouped.values()
        ]


@dataclass
class NormalEquations:
    """Lower-triangular float64 Gram matrices per mask group and cross-products.

    Attributes
    ----------
    total : ndarray
        (width, width) Gram of all rows (used by subtracting groups).
    grams : ndarray
        (width, width, group_count) Gram per mask group.
    cross : ndarray
        (width, gauss_head_count) features^T labels with missing labels as 0.
    """

    groups: list[MaskGroup]
    total: np.ndarray
    grams: np.ndarray
    cross: np.ndarray

    @classmethod
    def empty(cls, groups: list[MaskGroup], width: int) -> "NormalEquations":
        """Allocate zeroed equations for ``width`` features including the intercept."""
        return cls(
            groups,
            np.zeros((width, width), order="F"),
            np.zeros((width, width, len(groups)), order="F"),
            np.zeros((width, len(GAUSS))),
        )

    def update(self, features: np.ndarray, labels: np.ndarray) -> None:
        """Add one batch with one symmetric rank-k update per distinct mask."""
        matrix = np.asarray(features.T, dtype=np.float64, order="F")
        if any(group.is_subtracting_missing for group in self.groups):
            self.total = SYMMETRIC_RANK_UPDATE(
                1.0, matrix, beta=1.0, c=self.total, lower=1, overwrite_c=1
            )
        gaussian = labels[:, GAUSS].astype(np.float64)
        for index, group in enumerate(self.groups):
            is_known = np.isfinite(gaussian[:, group.columns[0]])
            restricted = matrix[:, ~is_known if group.is_subtracting_missing else is_known]
            if restricted.shape[1]:
                self.grams[:, :, index] = SYMMETRIC_RANK_UPDATE(
                    1.0, restricted, beta=1.0, c=self.grams[:, :, index], lower=1, overwrite_c=1
                )
            for column in group.columns:
                if not np.array_equal(is_known, np.isfinite(gaussian[:, column])):
                    raise ValueError("Gaussian heads in the same mask group have different rows")
            self.cross[:, group.columns] += matrix @ np.nan_to_num(
                gaussian[:, group.columns], nan=0.0, posinf=0.0, neginf=0.0
            )

    def save(self, prefix: Path) -> Path:
        """Write the arrays next to ``prefix`` for a later reduction; return ``prefix``."""
        np.save(prefix.with_suffix(".total.npy"), self.total)
        np.save(prefix.with_suffix(".gram.npy"), self.grams)
        np.save(prefix.with_suffix(".cross.npy"), self.cross)
        return prefix

    def add(self, prefix: Path) -> None:
        """Add one worker's saved arrays (memory-mapped)."""
        self.total += np.load(prefix.with_suffix(".total.npy"), mmap_mode="r")
        self.grams += np.load(prefix.with_suffix(".gram.npy"), mmap_mode="r")
        self.cross += np.load(prefix.with_suffix(".cross.npy"), mmap_mode="r")


def fit_grid(equations: NormalEquations) -> np.ndarray:
    """Solve sum-of-squares ridge with an unpenalized intercept for every lambda.

    Returns
    -------
    ndarray
        Float64 (width, gauss_head_count, lambda_count) weights, NaN for heads
        without train labels.
    """
    width = len(equations.total)
    coefficients = np.full((width, len(GAUSS), len(LAMBDAS)), np.nan)
    for index, group in enumerate(equations.groups):
        gram = equations.grams[:, :, index]
        if group.is_subtracting_missing:
            gram = equations.total - gram
        feature_mean = gram[-1, :-1] / group.count
        label_mean = equations.cross[-1, group.columns] / group.count
        centered_gram = gram[:-1, :-1] - group.count * np.outer(feature_mean, feature_mean)
        centered_cross = equations.cross[:-1, group.columns] - group.count * np.outer(
            feature_mean, label_mean
        )
        eigenvalues, vectors = eigh(centered_gram, lower=True, check_finite=False)
        projected = vectors.T @ centered_cross
        penalties = np.maximum(eigenvalues, 0)[:, None, None] + LAMBDAS[None, None, :]
        weights = projected[:, :, None] / penalties
        weights = (vectors @ weights.reshape(width - 1, -1)).reshape(
            width - 1, len(group.columns), -1
        )
        coefficients[:-1, group.columns, :] = weights
        coefficients[-1, group.columns, :] = label_mean[:, None] - np.einsum(
            "i,ijk->jk", feature_mean, weights
        )
    return coefficients


def tune(
    grid: np.ndarray, validation_batches: Iterable[FeatureBatch]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pick per-head lambda by val_fit MSE.

    Returns
    -------
    tuple of ndarray
        Float32 (width, gauss_head_count) picked weights, (gauss_head_count,)
        val_fit RMS, val_fit counts and picked lambda (NaN without rows).
    """
    width, head_count, lambda_count = grid.shape
    squared_error = np.zeros((head_count, lambda_count))
    counts = np.zeros(head_count, np.int64)
    flat_grid = np.ascontiguousarray(grid.reshape(width, -1), dtype=np.float32)
    for features, labels in validation_batches:
        truth = labels[:, GAUSS]
        predictions = (features @ flat_grid).reshape(-1, head_count, lambda_count)
        is_observed = np.isfinite(truth) & np.isfinite(predictions[:, :, 0])
        errors = np.where(is_observed[:, :, None], predictions - truth[:, :, None], 0)
        squared_error += np.square(errors.astype(np.float64)).sum(0)
        counts += is_observed.sum(0)
    best = squared_error.argmin(1)
    indices = np.arange(head_count)
    with np.errstate(invalid="ignore", divide="ignore"):
        rms = np.sqrt(squared_error[indices, best] / counts)
    picked = grid[:, indices, best].astype(np.float32)
    picked[:, counts == 0] = np.nan
    return picked, rms, counts, np.where(counts > 0, LAMBDAS[best], np.nan)

===== FILE deep/standard_report/ridge_workers.py =====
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

===== FILE deep/standard_report/run_tables.py =====
"""Tables runs.csv (one row per run) and head_gains.csv (one row per run and head).

Sources per run folder: the trainer's ``DONE.json`` (status, updates, weights,
best val_fit, c_k, dropped blow-up episodes) and the last ``{"update": ...}``
line of ``metrics.jsonl`` (final val_fit score, per-head gain, speed, GPU
memory). The better / tie / worse tallies against the reference arm come from
the job's ``screen_summary.json`` (``compare_vs_ref``) when the job folder has
one; otherwise those cells stay empty. Cheap: reads JSON only.
"""

import json
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from deep.s2 import targets
from deep.standard_report.tables_io import read_json, write_csv

DONE_FILE = "DONE.json"
METRICS_FILE = "metrics.jsonl"
SCREEN_SUMMARY_FILE = "screen_summary.json"
TALLY_METRICS = ("nll_gain", "r2", "logloss")
# Tally keys of deep.training.experiments.compare: A = this run better, B = reference better.
TALLY_OUTCOMES = {"better": "A", "tie": "tie", "worse": "B"}
TALLY_COLUMNS = tuple(
    f"{metric.split('_')[0]}_{outcome}" for metric in TALLY_METRICS for outcome in TALLY_OUTCOMES
)


@dataclass(frozen=True)
class RunRecord:
    """What the tables need from one run folder."""

    name: str
    done: dict
    last_metrics: dict
    tallies: object
    calibration: dict | None = None
    report: dict | None = None


def read_optional(path: Path) -> dict:
    """Return the JSON object at a path, or an empty object for a missing sidecar."""
    return read_json(path) if path.is_file() else {}


def find_run_folders(folder: Path) -> list[Path]:
    """Return ``folder`` when it is a run, else every run below it (sorted by name)."""
    if is_run(folder):
        return [folder]
    candidates = {
        path.parent
        for name in (DONE_FILE, METRICS_FILE, "calibration.json", "report.json")
        for path in folder.rglob(name)
    }
    return sorted(candidate for candidate in candidates if is_run(candidate))


def is_run(folder: Path) -> bool:
    """Recognize trainer folders among graph task markers and report output."""
    if any((folder / name).is_file() for name in (METRICS_FILE, "calibration.json")):
        return True
    if "updates" in read_optional(folder / DONE_FILE):
        return True
    return "guesses" in read_optional(folder / "report.json")


def last_update_line(metrics_path: Path) -> dict:
    """Return the last ``{"update": ...}`` record of a metrics.jsonl file."""
    if not metrics_path.is_file():
        return {}
    last_record = {}
    with metrics_path.open(encoding="utf-8") as metrics_file:
        for line in metrics_file:
            with suppress(json.JSONDecodeError):
                record = json.loads(line)
                if "update" in record:
                    last_record = record
    return last_record


def screen_summary(folder: Path) -> Mapping:
    """Return ``compare_vs_ref`` from the nearest screen_summary.json at or above ``folder``."""
    for candidate in (folder, *folder.parents[:2]):
        summary_path = candidate / SCREEN_SUMMARY_FILE
        if summary_path.exists():
            return read_json(summary_path)
    return {}


def run_identity(run_dir: Path, folder: Path, done: dict) -> str:
    """Use the trainer name, falling back to the directory relative to the job."""
    name = done.get("name")
    if name:
        return name
    return run_dir.name if run_dir == folder else run_dir.relative_to(folder).as_posix()


def load_runs(folder: Path, summary_path: Path | None = None) -> list[RunRecord]:
    """Read every run under a run or job folder."""
    summary = read_json(summary_path) if summary_path else screen_summary(folder)
    tallies = summary.get("compare_vs_ref", {})
    records = []
    for run_dir in find_run_folders(folder):
        done = read_optional(run_dir / DONE_FILE)
        name = run_identity(run_dir, folder, done)
        last_metrics = last_update_line(run_dir / METRICS_FILE)
        report = read_optional(run_dir / "report.json")
        calibration = read_optional(run_dir / "calibration.json")
        records.append(
            RunRecord(name, done, last_metrics, tallies.get(name, {}), calibration, report)
        )
    if not is_run(folder):
        completed = {record.name for record in records}
        for name, status in summary.get("status", {}).items():
            if name not in completed:
                records.append(RunRecord(name, {"status": status}, {}, tallies.get(name, {})))
    return sorted(records, key=lambda record: record.name)


def network_and_seed(name: str, metadata: dict | None = None) -> tuple[str, int | None]:
    """Split a run name ``<network>_s<seed>`` into its network and seed."""
    network, marker, seed = name.rpartition("_s")
    if not marker or not seed.isdecimal():
        return (metadata or {}).get("arch", name), (metadata or {}).get("seed")
    return network, int(seed)


def _rounded(value: float | None, digits: int) -> float | None:
    return round(value, digits) if value is not None else None


def tally_cells(tallies: object) -> dict:
    """Return the nine tally cells; empty when the comparison is missing or failed."""
    cells = {}
    for metric in TALLY_METRICS:
        counts = tallies.get(metric, {}) if isinstance(tallies, dict) else {}
        for column_outcome, tally_key in TALLY_OUTCOMES.items():
            cells[f"{metric.split('_')[0]}_{column_outcome}"] = counts.get(tally_key, "")
    return cells


def run_row(record: RunRecord) -> dict:
    """Return one runs.csv row (values rounded as in the design screen table)."""
    network, seed = network_and_seed(record.name, record.done)
    done, last = record.done, record.last_metrics
    best = done.get("best_val_fit") or {}
    report_run = (record.report or {}).get("run", {})
    return dict(
        run=record.name,
        network=network,
        seed=seed,
        status=done.get("status"),
        updates=done.get("updates", last.get("update")),
        weights=done.get("n_params", report_run.get("n_params")),
        elapsed_s=_rounded(done.get("elapsed_s", last.get("elapsed_s")), 1),
        updates_per_s=last.get("updates_per_s", done.get("ups")),
        gpu_mem_mb=last.get("gpu_mem_mb"),
        final_val_fit=_rounded(last.get("val_fit_score", done.get("val_fit_loss")), 4),
        best_val_fit=_rounded(best.get("score"), 4),
        best_at_update=best.get("update"),
        blowup_episodes_dropped=done.get("dropped_blowup_train", ""),
        **tally_cells(record.tallies),
    )


def loss_name(head: str) -> str:
    """Return the training loss of a head from its kind in deep.s2.targets."""
    head_spec = targets.HEAD_BY_NAME.get(head)
    is_binary = head_spec is not None and head_spec.kind == "bern"
    return "cross-entropy" if is_binary else "Gaussian NLL"


def head_gain_rows(record: RunRecord, head_groups: Mapping[str, str] | None) -> list[dict]:
    """Return the head_gains.csv rows of one run (final logged gain, nats per tick)."""
    network, seed = network_and_seed(record.name, record.done)
    calibration = {
        **((record.calibration or {}).get("c_k") or {}),
        **(record.done.get("c_k") or {}),
    }
    report = record.report or {}
    calibration = {**(report.get("c_k") or {}), **calibration}
    gains = {**(report.get("head_gain") or {}), **(record.last_metrics.get("head_gain") or {})}
    for head, scores in (report.get("guesses") or {}).items():
        overall = scores.get("slices", {}).get("all", {})
        if overall.get("nll_gain") is not None:
            gains.setdefault(head, overall["nll_gain"])
        if overall.get("calib_c") is not None:
            calibration.setdefault(head, overall["calib_c"])
    head_names = dict.fromkeys((*gains, *(record.done.get("guesses") or ()), *calibration))
    rows = []
    for head in head_names:
        row = dict(network=network, seed=seed, head=head)
        if head_groups is not None:
            row["group"] = head_groups.get(head, head_groups.get("*", ""))
        row["loss"] = loss_name(head)
        row["gain_nats"] = gains.get(head)
        row["calibration_c_k"] = _rounded(calibration.get(head), 4)
        row["run"] = record.name
        rows.append(row)
    return rows


def write_run_tables(
    folder: Path,
    out_dir: Path,
    *,
    head_groups: Mapping[str, str] | None = None,
    summary_path: Path | None = None,
) -> int:
    """Write runs.csv and head_gains.csv for every run under ``folder``; return the run count.

    ``head_groups`` maps a head to a label for the ``group`` column (key ``"*"``
    is the fallback); without it the column is left out.
    """
    records = load_runs(folder, summary_path)
    if not records:
        raise ValueError(f"{folder}: no run folder with {DONE_FILE}")
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "runs.csv", [run_row(record) for record in records])
    gain_rows = [row for record in records for row in head_gain_rows(record, head_groups)]
    write_csv(out_dir / "head_gains.csv", gain_rows)
    return len(records)

===== FILE deep/standard_report/saved_predictions.py =====
"""Stream original episode segments from a trainer prediction NPZ."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from deep.standard_report.episode_source import EpisodeSource
from deep.standard_report.prediction_rows import HeadRows, ScoreHeads, StitchRows, set_tick_losses
from deep.training.prediction_files import load_pred

STITCH_FIELDS = ("sequence_id", "seam_age_s", "sequence_time_s", "trunk_norm")
PREDICTION_FIELDS = ("tick", "Y", "mu", "sigma", "p")


def _check_stitch(predictions: dict) -> None:
    row_count = len(predictions["epi"])
    for name, dtype in zip(
        STITCH_FIELDS, (np.int64, np.float32, np.float32, np.float32), strict=True
    ):
        values = predictions.get(name)
        if values is None or values.shape != (row_count,) or values.dtype != dtype:
            raise ValueError(f"{predictions['path']}: unexpected {name} shape or dtype")
    for clock in ("seam_age_s", "sequence_time_s"):
        if not (np.isfinite(predictions[clock]) & (predictions[clock] >= 0)).all():
            raise ValueError(f"{predictions['path']}: invalid {clock}")


def _indices(predictions: dict, *, is_stitched: bool) -> dict:
    keys = predictions.get("epi_key")
    if keys is None:
        raise ValueError(f"{predictions['path']}: epi_key is required to join original episodes")
    if keys.shape != predictions["tick"].shape:
        raise ValueError(f"{predictions['path']}: epi_key and tick shapes differ")
    primary = predictions["sequence_id"] if is_stitched else predictions["epi"]
    order = np.lexsort((predictions["tick"], primary, keys))
    keys, primary = keys[order], primary[order]
    boundaries = np.flatnonzero((keys[1:] != keys[:-1]) | (primary[1:] != primary[:-1])) + 1
    indices: dict[str, list[np.ndarray]] = {}
    for segment in np.split(order, boundaries):
        if len(segment):
            key = str(predictions["epi_key"][segment[0]])
            indices.setdefault(key, []).append(segment)
    return indices


def saved_rows(
    run_dir: Path, split: str, source: EpisodeSource, heads: ScoreHeads
) -> Iterator[HeadRows]:
    """Join an NPZ to full label timelines on the original key and int64 tick.

    Stitched rows are reduced separately for each sequence and original episode.
    The caller can then bootstrap all segments of the same episode together.
    """
    is_stitched = split.endswith("_stitched")
    predictions = load_pred(run_dir, split, has_sequences=is_stitched)
    kinds = ["gauss" if head in heads.gaussian_heads else "bern" for head in heads.guesses]
    if predictions["guesses"] != heads.guesses or predictions["kinds"] != kinds:
        raise ValueError(f"{predictions['path']}: head layout differs from the run metadata")
    if is_stitched:
        _check_stitch(predictions)
    indices = _indices(predictions, is_stitched=is_stitched)
    for episode in source.episodes((split.removesuffix("_stitched"),)):
        for segment in indices.pop(episode.key, ()):
            values = [predictions[name][segment] for name in PREDICTION_FIELDS]
            ticks = values[0]
            if np.any(ticks >= len(episode.time_s)):
                raise ValueError(f"{episode.key}: scored tick is outside original episode")
            if not np.array_equal(predictions["t"][segment], episode.time_s[ticks]):
                raise ValueError(f"{episode.key}: prediction clock differs from original episode")
            stitched = (
                StitchRows(*(predictions[name][segment] for name in STITCH_FIELDS))
                if is_stitched
                else None
            )
            rows = HeadRows(episode, *values, stitched=stitched)
            set_tick_losses(heads, rows)
            yield rows
    if indices:
        raise ValueError(
            f"{predictions['path']}: {len(indices)} episode keys were not in the split"
        )

===== FILE deep/standard_report/screen_head_groups.py =====
"""Head groups the design session gave the screen_812102 heads (head_gains.csv ``group``).

Copied from the design's screen table script (s2screen/make_csv.py); they
describe how each head's label behaves in that screen, so they are a label
set for that screen's report, not a rule for other jobs.
"""

FAST_HEADS = (
    ["vx", "vy", "vz", "height", "vx_com", "vy_com"]
    + [f"slip_{wheel}" for wheel in ("FL", "FR", "RL", "RR")]
    + [f"contact_{wheel}" for wheel in ("FL", "FR", "RL", "RR")]
    + [f"slip_flag_{wheel}" for wheel in ("FL", "FR", "RL", "RR")]
    + ["sinkage", "bus_sag", "saturated"]
)
CONSTANT_HEADS = [
    "grip",
    "slope",
    "side_slope",
    "rolling",
    "resistance",
    "motor",
    "cmd_delay_ms",
    "obs_delay_ms",
]
PILED_HEADS = ["payload", "stickiness", "payload_z"]
NO_SIGNAL_HEADS = ["air_drag", "battery_r", "push_recent", "drop_recent"]

SCREEN_812102_HEAD_GROUPS: dict[str, str] = {
    **{head: "fast" for head in FAST_HEADS},
    **{head: "constant" for head in CONSTANT_HEADS},
    **{head: "piled" for head in PILED_HEADS},
    **{head: "no signal" for head in NO_SIGNAL_HEADS},
    "tick_s": "broken",
    "*": "effort",
}

HEAD_GROUP_SETS = {"screen_812102": SCREEN_812102_HEAD_GROUPS}

===== FILE deep/standard_report/slice_layout.py =====
"""Tick membership for the Step 4 scoring slices."""

from dataclasses import dataclass

import numpy as np

from deep.standard_report.episode_source import Episode

FIRST_EVENTS = {
    "grip": "event_slip",
    "motor": "event_saturation",
    "cmd_delay_ms": "event_action_step",
    "obs_delay_ms": "event_action_step",
}
ONSET_BINS = ("0-1s", "1-3s", "3-6s", "6-12s", ">12s")
CHANGE_BINS = ("0-1s", "1-3s", "3-6s", ">6s", "never_changed")
COMMON_SLICES = (
    ("overall", "all"),
    *(("episode_time", interval) for interval in ONSET_BINS),
    ("fall", "within_1s"),
    ("fall", "not_within_1s"),
    *((axis, interval) for axis in ("grip_change", "motor_change") for interval in CHANGE_BINS),
)
FAMILY_STARTS = (0, 1, 6, 8, 13)


@dataclass(frozen=True)
class SliceCell:
    """One scored head and one named tick subset."""

    head_index: int
    head: str
    family: str
    name: str


def slice_cells(guesses: list[str], *, is_stitched: bool = False) -> list[SliceCell]:
    """List the head and slice order used by the episodic archives."""
    result = []
    common = (*COMMON_SLICES, *STITCHED_SLICES) if is_stitched else COMMON_SLICES
    for index, head in enumerate(guesses):
        event_names = ("before", "after", "no_event") if head in FIRST_EVENTS else ("none",)
        result.extend(
            SliceCell(index, head, family, name)
            for family, name in (*common, *(("first_event", name) for name in event_names))
        )
    return result


def _last_change(clock_s: np.ndarray, values: np.ndarray) -> np.ndarray:
    known = np.isfinite(values)
    changed = np.r_[False, known[1:] & known[:-1] & (values[1:] != values[:-1])]
    latest_s = np.maximum.accumulate(np.where(changed, clock_s, -np.inf))
    elapsed_s = clock_s - latest_s
    codes = np.searchsorted([1.0, 3.0], elapsed_s, side="right")
    codes[elapsed_s > 6.0] = 3
    codes[~np.isfinite(latest_s)] = 4
    return codes


def tick_slices(episode: Episode, ticks: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return common family codes and three full-history first-event codes.

    Common codes have shape (5 families, scored ticks) and include -1 for
    a fall label censored by the end of a rollout.
    """
    clock_s = episode.time_s
    elapsed_s = clock_s[ticks] - clock_s[0]
    names = list(dict.fromkeys(FIRST_EVENTS.values()))
    labels = episode.get_labels(["fall_h10", "grip", "motor", *names])
    fall = labels[ticks, 0]
    fall_code = np.where(np.isfinite(fall), 1 - fall, -1)
    time_code = np.searchsorted([1.0, 3.0, 6.0], elapsed_s, side="right")
    time_code = np.where(elapsed_s > 12.0, 4, time_code)
    codes = np.stack(
        (
            np.zeros(len(ticks), int),
            time_code,
            fall_code,
            _last_change(clock_s, labels[:, 1])[ticks],
            _last_change(clock_s, labels[:, 2])[ticks],
        )
    ).astype(np.int8)
    event_codes = {}
    for index, name in enumerate(names, start=3):
        onset = np.flatnonzero(labels[:, index] > 0.5)
        event_codes[name] = (
            (ticks >= onset[0]).astype(np.int8) if onset.size else np.full(len(ticks), 2, np.int8)
        )
    return codes, event_codes


def common_masks(codes: np.ndarray) -> np.ndarray:
    """Expand common codes into a (slice, tick) membership matrix."""
    slices = (*FAMILY_STARTS, len(COMMON_SLICES))
    if len(codes) > len(FAMILY_STARTS):
        slices += (len(COMMON_SLICES) + len(SEAM_BINS), len(COMMON_SLICES) + len(STITCHED_SLICES))
    return np.concatenate(
        [
            family[None] == np.arange(stop - start)[:, None]
            for family, start, stop in zip(codes, slices[:-1], slices[1:], strict=True)
        ]
    )


SEAM_BINS = ("0-1s", "1-3s", "3-6s", ">6s")
SEQUENCE_BINS = ("0-12s", "12-24s", "24-48s", "48-60s")
STITCHED_SLICES = (
    *(("seam_age", interval) for interval in SEAM_BINS),
    *(("sequence_time", interval) for interval in SEQUENCE_BINS),
)


def sequence_bins(sequence_time_s: np.ndarray) -> np.ndarray:
    """Return int8 sequence-time bins for a float32 (scored_tick_count,) clock in seconds."""
    codes = np.searchsorted([12.0, 24.0, 48.0], sequence_time_s, side="right")
    return np.where((sequence_time_s >= 0) & (sequence_time_s <= 60), codes, -1).astype(np.int8)


def stitched_codes(seam_age_s: np.ndarray, sequence_time_s: np.ndarray) -> np.ndarray:
    """Return int8 (2, scored_tick_count) seam and sequence codes in that order."""
    seam = np.searchsorted([1.0, 3.0], seam_age_s, side="right")
    seam = np.where(seam_age_s > 6, 3, seam)
    return np.stack((seam, sequence_bins(sequence_time_s))).astype(np.int8)

===== FILE deep/standard_report/slices_score.py =====
"""Reduce Step 4 tick predictions to episode sums and sliced scores."""

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from deep.standard_report.bootstrap import interval_columns, ratio, weights
from deep.standard_report.precision_recall import PrecisionRecall
from deep.standard_report.slice_layout import (
    FIRST_EVENTS,
    common_masks,
    slice_cells,
    stitched_codes,
    tick_slices,
)

if TYPE_CHECKING:
    from deep.standard_report.prediction_rows import HeadRows, ScoreHeads

SUM_FIELDS = (
    "count",
    "model_loss",
    "prior_loss",
    "squared_error",
    "label_sum",
    "label_square_sum",
    "covered_count",
)


class SliceScorer:
    """Retain additive metrics per episode and Bernoulli data for PR-AUC."""

    def __init__(self, run: "ScoreHeads", *, is_stitched: bool = False) -> None:
        self.run = run
        self.cells = slice_cells(run.guesses, is_stitched=is_stitched)
        self.keys: list[str] = []
        self.moments: list[np.ndarray] = []
        self.ranking = PrecisionRecall(run)
        self.common_columns = np.array(
            [index for index, cell in enumerate(self.cells) if cell.family != "first_event"]
        )
        self.first_event_columns = [
            (index, cell) for index, cell in enumerate(self.cells) if cell.family == "first_event"
        ]

    def add(self, rows: "HeadRows") -> None:
        """Reduce one episode's sufficient statistics in checkpoint guess order."""
        codes, events = tick_slices(rows.episode, rows.ticks)
        if rows.stitched is not None:
            codes = np.concatenate(
                (codes, stitched_codes(rows.stitched.seam_age_s, rows.stitched.sequence_time_s))
            )
        self.keys.append(rows.episode.key)
        self.ranking.add(rows, codes)
        valid = np.isfinite(rows.values)
        tick_totals = self._tick_totals(rows, valid)
        masks = common_masks(codes)
        grouped = masks.astype(np.float64) @ tick_totals.reshape(
            len(rows.ticks), len(self.run.guesses) * len(SUM_FIELDS)
        )
        grouped = grouped.reshape(len(masks), len(self.run.guesses), len(SUM_FIELDS))
        moments = np.zeros((len(self.cells), len(SUM_FIELDS)))
        moments[self.common_columns] = grouped.transpose((1, 0, 2)).reshape(-1, len(SUM_FIELDS))
        event_codes = {"before": 0, "after": 1, "no_event": 2}
        for index, cell in self.first_event_columns:
            if cell.name == "none":
                moments[index] = grouped[0, cell.head_index]
            else:
                selected = events[FIRST_EVENTS[cell.head]] == event_codes[cell.name]
                moments[index] = tick_totals[selected, cell.head_index].sum(0)
        self.moments.append(moments)

    def _tick_totals(self, rows: "HeadRows", valid: np.ndarray) -> np.ndarray:
        gauss = self.run.gauss
        assert rows.model_loss is not None and rows.prior_loss is not None
        if not (
            np.isfinite(rows.model_loss[valid]).all() and np.isfinite(rows.prior_loss[valid]).all()
        ):
            raise ValueError(f"{rows.episode.key}: nonfinite loss on a finite label")
        totals = np.zeros((*rows.values.shape, len(SUM_FIELDS)))
        totals[:, :, 0] = valid
        totals[:, :, 1] = np.where(valid, rows.model_loss, 0)
        totals[:, :, 2] = np.where(valid, rows.prior_loss, 0)
        truth = rows.values[:, gauss].astype(np.float64)
        error = truth - rows.mean
        centered = truth - self.run.prior.scalers.label_mean[gauss]
        totals[:, gauss, 3] = np.where(valid[:, gauss], error**2, 0)
        totals[:, gauss, 4] = np.where(valid[:, gauss], centered, 0)
        totals[:, gauss, 5] = np.where(valid[:, gauss], centered**2, 0)
        totals[:, gauss, 6] = np.abs(error) <= rows.sigma
        return totals

    def results(self, directory: Path, split: str) -> tuple[list[dict], list[dict], list[dict]]:
        """Write sufficient statistics and return tabular metric results."""
        moments = np.asarray(self.moments).reshape(-1, len(self.cells), len(SUM_FIELDS))
        keys, episode_indices = np.unique(np.asarray(self.keys, dtype=str), return_inverse=True)
        episode_moments = np.zeros((len(keys), len(self.cells), len(SUM_FIELDS)))
        np.add.at(episode_moments, episode_indices, moments)
        moments = episode_moments
        self.moments.clear()
        bootstrap = weights(len(keys))
        ranking, events, event_details = self.ranking.results(bootstrap, episode_indices)
        del self.ranking
        self._archive(directory, split, moments, keys)
        counts = moments[:, :, 0]
        totals = moments.sum(0)
        draws = bootstrap @ moments.reshape(len(keys), len(self.cells) * len(SUM_FIELDS))
        draws = draws.reshape(len(bootstrap), len(self.cells), len(SUM_FIELDS))
        return self._rows(split, totals, draws, counts, ranking), events, event_details

    def _archive(self, directory: Path, split: str, moments: np.ndarray, keys: np.ndarray) -> None:
        np.savez_compressed(
            directory / f"{split}_episode_sums.npz",
            keys=keys,
            heads=np.array([cell.head for cell in self.cells]),
            families=np.array([cell.family for cell in self.cells]),
            slices=np.array([cell.name for cell in self.cells]),
            n_ticks=moments[:, :, 0].astype(np.uint32),
            gain_sum=moments[:, :, 1] - moments[:, :, 2],
            sum_fields=np.array(SUM_FIELDS[1:]),
            sums=moments[:, :, 1:],
        )

    def _rows(
        self, split: str, totals: np.ndarray, draws: np.ndarray, counts: np.ndarray, ranking: dict
    ) -> list[dict]:
        result = []
        total_metrics = _metrics(totals)
        draw_metrics = _metrics(draws)
        for index, cell in enumerate(self.cells):
            row = dict(
                split=split,
                head=cell.head,
                family=cell.family,
                slice=cell.name,
                n_episodes=int(np.count_nonzero(counts[:, index])),
                n_ticks=int(totals[index, 0]),
                gain_nats=total_metrics["gain_nats"][index],
                model_loss_nats=ratio(totals[index, 1], totals[index, 0]).item(),
                prior_loss_nats=ratio(totals[index, 2], totals[index, 0]).item(),
                **interval_columns(draw_metrics["gain_nats"][:, index], "gain_nats"),
            )
            if cell.head_index in self.run.gauss:
                for name in ("r2", "coverage_1sigma"):
                    row[name] = total_metrics[name][index]
                    row.update(interval_columns(draw_metrics[name][:, index], name))
            elif (key := (cell.head, cell.family, cell.name)) in ranking:
                point, low, high, bin_error = ranking[key]
                row.update(
                    pr_auc=point,
                    pr_auc_lo95=low,
                    pr_auc_hi95=high,
                    pr_auc_binning_abs_error=bin_error,
                )
            result.append(row)
        return result


def _metrics(totals: np.ndarray) -> dict[str, np.ndarray]:
    count, model, prior, squared_error, centered, centered_square, covered = np.moveaxis(
        totals, -1, 0
    )
    variance_sum = centered_square - ratio(centered**2, count)
    tolerance = np.finfo(np.float64).eps * 32 * centered_square
    variance_sum = np.where(variance_sum > tolerance, variance_sum, np.nan)
    return {
        "gain_nats": ratio(model - prior, count),
        "r2": 1 - ratio(squared_error, variance_sum),
        "coverage_1sigma": ratio(covered, count),
    }

===== FILE deep/standard_report/state_norm.py =====
"""Summarize the stitched trunk state norm over the sequence clock."""

from dataclasses import dataclass, field

import numpy as np

from deep.standard_report.prediction_rows import StitchRows
from deep.standard_report.slice_layout import SEQUENCE_BINS, sequence_bins

PERCENTILES = (5, 50, 95)


@dataclass
class StateNorm:
    """Retain unitless float32 per-tick norms for exact within-bin quantiles."""

    percentiles: tuple[float, ...] = PERCENTILES
    norms_by_bin: list[list[np.ndarray]] = field(
        default_factory=lambda: [[] for _ in SEQUENCE_BINS]
    )

    def add(self, rows: StitchRows) -> None:
        """Append finite norms from the current segment."""
        bins = sequence_bins(rows.sequence_time_s)
        for index, chunks in enumerate(self.norms_by_bin):
            chunks.append(rows.trunk_norm[(bins == index) & np.isfinite(rows.trunk_norm)])

    def results(self) -> list[dict]:
        """Return one row per sequence-time bin for the current run and split."""
        results = []
        for name, chunks in zip(SEQUENCE_BINS, self.norms_by_bin, strict=True):
            values = np.concatenate(chunks) if chunks else np.empty(0, np.float32)
            percentiles = (
                np.percentile(values, self.percentiles)
                if len(values)
                else [None] * len(self.percentiles)
            )
            names = [f"p{value:02g}" for value in self.percentiles]
            results.append(
                {
                    "slice": name,
                    "n_ticks": len(values),
                    "mean": values.mean(dtype=np.float64) if len(values) else None,
                    **dict(zip(names, percentiles, strict=True)),
                }
            )
        return results

===== FILE deep/standard_report/step4.py =====
"""Write one run's Step 4 scores and episode sums.

Checkpoint inference holds one padded batch plus the trainer fit subset. Slice
scoring holds per-episode sums and Bernoulli scores for each active split.
For legacy CPU inference, attention batch caps bound the padded activations.
The one-folder h1 smoke used about 17 seconds and 820 MiB on a CPU thread.
"""

from dataclasses import dataclass
from pathlib import Path

from deep.standard_report.checkpoint_scoring import CheckpointScoring
from deep.standard_report.episode_source import EpisodeSource
from deep.standard_report.prediction_rows import ScoreHeads
from deep.standard_report.prior_model import Prior, fit_prior_scalers, load_prior
from deep.standard_report.repredict import CheckpointOptions, CheckpointRun
from deep.standard_report.run_tables import network_and_seed
from deep.standard_report.saved_predictions import saved_rows
from deep.standard_report.slices_score import SliceScorer
from deep.standard_report.state_norm import PERCENTILES, StateNorm
from deep.standard_report.tables_io import read_json, write_csv, write_summary
from deep.training.prediction import PRED_SETS

SCORE_TABLES = ("slices_score.csv", "events_score.csv", "event_windows.csv", "state_norm.csv")


@dataclass(frozen=True)
class ScoreOptions:
    """Inference options and an optional independent training-prior CSV."""

    checkpoint: CheckpointOptions = CheckpointOptions()
    prior_path: Path | None = None
    state_percentiles: tuple[float, ...] = PERCENTILES


def prediction_splits() -> tuple[str, ...]:
    """Return ordinary and stitched validation prediction file prefixes."""
    return (*PRED_SETS, *(f"{split}_stitched" for split in PRED_SETS))


def _prior(source: EpisodeSource, guesses: list[str], path: Path | None) -> Prior:
    if path is not None:
        return load_prior(path, guesses)
    return Prior(guesses, fit_prior_scalers(source, guesses))


def _collect_saved(
    paths: tuple[Path, Path],
    split: str,
    source: EpisodeSource,
    heads: ScoreHeads,
    percentiles: tuple[float, ...],
) -> tuple:
    run_dir, out_dir = paths
    is_stitched = split.endswith("_stitched")
    scorer = SliceScorer(heads, is_stitched=is_stitched)
    norm = StateNorm(percentiles) if is_stitched else None
    for rows in saved_rows(run_dir, split, source, heads):
        scorer.add(rows)
        if norm is not None and rows.stitched is not None:
            norm.add(rows.stitched)
    return (*scorer.results(out_dir, split), norm.results() if norm is not None else [])


def _collect_checkpoint(
    paths: tuple[Path, Path],
    source: EpisodeSource,
    prior: Prior,
    missing_splits: set[str],
    options: CheckpointOptions,
) -> tuple[dict, dict]:
    run_dir, out_dir = paths
    checkpoint = CheckpointRun(run_dir, prior, options)
    scoring = CheckpointScoring(source, checkpoint)
    scorers = {split: SliceScorer(checkpoint.heads) for split in missing_splits}
    for rows in scoring.rows(missing_splits):
        scorers[rows.episode.set_name].add(rows)
    tables = {split: (*scorer.results(out_dir, split), []) for split, scorer in scorers.items()}
    return tables, scoring.diagnostics


def score_run(
    run_dir: Path,
    out_dir: Path,
    source: EpisodeSource,
    options: ScoreOptions,
    *,
    prior_cache: dict[tuple[str, ...], Prior] | None = None,
) -> dict:
    """Score eligible validation sets, preferring the trainer's saved prediction archives."""
    done = read_json(run_dir / "DONE.json")
    if done.get("split") and done["split"] != source.manifest["split_hash"]:
        raise ValueError(f"{run_dir}: split differs from DONE.json")
    guesses = done["guesses"]
    priors = {} if prior_cache is None else prior_cache
    key = tuple(guesses)
    if key not in priors:
        priors[key] = _prior(source, guesses, options.prior_path)
    prior = priors[key]
    heads = ScoreHeads(guesses, prior)
    backup = {split for split in PRED_SETS if not (run_dir / f"{split}_pred.npz").is_file()}
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = run_dir, out_dir
    by_split, diagnostics = {}, {}
    available = done.get("sets") or {}
    backup = {
        split
        for split in backup
        if split not in available or (available[split].get("rows") or 0) > 0
    }
    if backup and (run_dir / "checkpoint" / "final.pt").is_file():
        by_split, diagnostics = _collect_checkpoint(
            paths, source, prior, backup, options.checkpoint
        )
    for split in prediction_splits():
        if (run_dir / f"{split}_pred.npz").is_file():
            by_split[split] = _collect_saved(paths, split, source, heads, options.state_percentiles)
    run_name = done.get("name") or run_dir.name
    arm, seed = network_and_seed(run_name, done)
    identity = dict(arm=arm, seed=seed, run=run_name)
    for index, table in enumerate(SCORE_TABLES):
        rows = [
            {**identity, "split": split, **row}
            for split in prediction_splits()
            if split in by_split
            for row in by_split[split][index]
        ]
        write_csv(out_dir / table, rows)
    summary = dict(
        split_hash=source.manifest["split_hash"],
        folders=list(source.directories),
        full_screen=source.is_full,
        sets=list(by_split),
        **identity,
        **diagnostics,
    )
    write_summary(out_dir, "repredict", summary)
    return summary

===== FILE deep/standard_report/tables_io.py =====
"""Write the standard report's CSV tables and JSON summaries."""

import csv
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, TextIO

import numpy as np


def make_writer(table_file: TextIO, field_names: Sequence[str]) -> csv.DictWriter:
    """Write the column header and return the CSV writer."""
    writer = csv.DictWriter(table_file, fieldnames=field_names)
    writer.writeheader()
    return writer


def csv_row(row: dict[str, Any]) -> dict[str, Any]:
    """Write undefined floating cells as empty fields."""
    return {
        name: None if isinstance(value, (float, np.floating)) and not np.isfinite(value) else value
        for name, value in row.items()
    }


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    """Write a table whose columns are the union of every row's keys, in first-seen order."""
    records = list(rows)
    field_names = list(dict.fromkeys(name for row in records for name in row))
    with path.open("w", newline="", encoding="utf-8") as table_file:
        make_writer(table_file, field_names).writerows(csv_row(row) for row in records)


def write_summary(directory: Path, name: str, counts: dict, **details: object) -> None:
    """Write `<name>_summary.json` next to the tables it describes."""
    path = directory / f"{name}_summary.json"
    text = json.dumps({**counts, **details}, indent=2, allow_nan=False, default=_json_value)
    path.write_text(text + "\n", encoding="utf-8")


def read_json(path: Path) -> dict | list:
    """Read one JSON file whose top level is an object or a list."""
    with path.open(encoding="utf-8") as json_file:
        return json.load(json_file)


def _json_value(value: object) -> object:
    """Convert NumPy scalars, which the JSON encoder does not know."""
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")

===== FILE deep/s2/baselines.py =====
"""Score frame-only speed and payload baselines on unseen episodes.

The CLI reads collected datasets and emits the original baseline report JSON.
Usage is python -m deep.s2.baselines --data <dir>[,<dir>...] [--out FILE] [--final].
"""

import argparse
import json
from collections.abc import Collection, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from deep.data import episodes, split
from deep.data.episodes import Data
from deep.s1.physics_channels import PhysicsCalibration, physics_channels
from deep.s2 import targets

WHEEL_RADIUS_M, THIGH_LENGTH_M, CALF_LENGTH_M = 0.086, 0.25, 0.221
THIGH_REST_ANGLES_RAD = np.array([0.65, 0.65, 0.87, 0.87])
CALF_REST_ANGLES_RAD = np.array([-1.44, -1.44, -1.37528, -1.37528])
THIGH_COLUMNS, CALF_COLUMNS, WHEEL_COLUMNS = [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15]
SMOOTHING_ALPHA = 0.04


def exponential_average(values: np.ndarray, alpha: float = SMOOTHING_ALPHA) -> np.ndarray:
    """Smooth a floating (tick_count,) series and preserve its dtype."""
    averages, average = np.empty_like(values), values[0]
    for index, value in enumerate(values):
        average = average + alpha * (value - average)
        averages[index] = average
    return averages


def estimate_leg_speed(frames: np.ndarray) -> np.ndarray:
    """Estimate the smoothed maximum leg speed in m/s.

    Frames are floating (tick_count, 60) observations from one episode.
    The floating result has shape (tick_count,).
    """
    positions_rad, speeds_rad_s = frames[:, 9:25], frames[:, 25:41] / 0.05
    thigh_rad, calf_rad = (
        positions_rad[:, THIGH_COLUMNS] + THIGH_REST_ANGLES_RAD,
        positions_rad[:, CALF_COLUMNS] + CALF_REST_ANGLES_RAD,
    )
    leg_speeds_m_s = (
        WHEEL_RADIUS_M * speeds_rad_s[:, WHEEL_COLUMNS]
        + THIGH_LENGTH_M * np.cos(thigh_rad) * speeds_rad_s[:, THIGH_COLUMNS]
        + CALF_LENGTH_M
        * np.cos(thigh_rad + calf_rad)
        * (speeds_rad_s[:, THIGH_COLUMNS] + speeds_rad_s[:, CALF_COLUMNS])
    )
    return exponential_average(leg_speeds_m_s.max(1))


def estimate_knee_load(frames: np.ndarray, calibration: dict[str, Any]) -> np.ndarray:
    """Estimate mean absolute knee torque in N m during standing steps.

    Frames are floating (tick_count, 60) observations. The float64 result
    has shape (tick_count,) and is NaN until the first standing step.
    """
    mean_torque_nm = np.abs(
        physics_channels(frames, PhysicsCalibration.from_dict(calibration))[:, :4]
    ).mean(1)
    is_still = (np.abs(frames[:, 0:3]).max(1) < 0.05) & (
        np.abs(frames[:, 25:41] / 0.05).max(1) < 0.5
    )
    loads_nm, average_nm = np.full(len(frames), np.nan), np.nan
    for tick_index in range(len(frames)):
        if is_still[tick_index]:
            average_nm = (
                mean_torque_nm[tick_index]
                if np.isnan(average_nm)
                else average_nm + SMOOTHING_ALPHA * (mean_torque_nm[tick_index] - average_nm)
            )
        loads_nm[tick_index] = average_nm
    return loads_nm


def _episode_samples(
    data: Data, episode_ids: Collection[int], stride: int = 4
) -> Iterator[tuple[int, int, int, np.ndarray]]:
    """Yield episode bounds and every stride-th tick before the first fall."""
    for start, stop in episodes.episode_slices(data.epi):
        episode_id = int(data.epi[start])
        if episode_id not in episode_ids:
            continue
        kept_ticks = np.arange(0, stop - start, stride)
        fall_ticks = np.flatnonzero(episodes.bad_tick_mask(data.truth[start:stop]))
        if len(fall_ticks):
            kept_ticks = kept_ticks[kept_ticks < fall_ticks[0]]
        yield episode_id, start, stop, kept_ticks


def baseline_r2(truths: np.ndarray, predictions: np.ndarray) -> float | None:
    """Score finite floating vectors of shape (sample_count,) in target units."""
    has_pair = np.isfinite(truths) & np.isfinite(predictions)
    if has_pair.sum() < 3:
        return None
    truths, predictions = truths[has_pair], predictions[has_pair]
    return float(
        1 - np.sum((truths - predictions) ** 2) / max(np.sum((truths - truths.mean()) ** 2), 1e-12)
    )


def _collect(data: Data, episode_ids: Collection[int]) -> dict[str, np.ndarray]:
    rows: dict[str, list[np.ndarray]] = {
        "speed": [],
        "load": [],
        "vx": [],
        "vx_com": [],
        "payload": [],
    }
    for episode_id, start, stop, ticks in _episode_samples(data, episode_ids):
        frames = data.seen[start:stop].astype(np.float64)
        calibration = data.phys.get(episodes.driver_of(data, episode_id), {})
        rows["speed"].append(estimate_leg_speed(frames)[ticks])
        rows["load"].append(estimate_knee_load(frames, calibration)[ticks])
        for name in ("vx", "vx_com", "payload"):
            rows[name].append(data.truth[start:stop][ticks, targets.RECORDED_COLUMN_BY_NAME[name]])
    return {name: np.concatenate(values) for name, values in rows.items()}


def _speed_scores(
    train: dict[str, np.ndarray], evaluation: dict[str, np.ndarray], target: str
) -> dict[str, Any]:
    has_pair = np.isfinite(train["speed"]) & np.isfinite(train[target])
    if has_pair.sum() < 10:
        return {"r2": None, "samples": 0, "note": "no labels (older data)"}
    slope, offset_m_s = np.polyfit(train["speed"][has_pair], train[target][has_pair], 1)
    return {
        "r2_raw": baseline_r2(evaluation[target], evaluation["speed"]),
        "r2": baseline_r2(evaluation[target], slope * evaluation["speed"] + offset_m_s),
        "bias_raw_m_s": float(np.nanmean(evaluation["speed"] - evaluation[target])),
        "k": float(slope),
        "c_m_s": float(offset_m_s),
        "samples": int(np.isfinite(evaluation[target]).sum()),
    }


def _payload_scores(
    train: dict[str, np.ndarray], evaluation: dict[str, np.ndarray]
) -> dict[str, Any] | None:
    has_pair = np.isfinite(train["load"]) & np.isfinite(train["payload"])
    if has_pair.sum() <= 10:
        return None
    slope_kg_per_nm, offset_kg = np.polyfit(train["load"][has_pair], train["payload"][has_pair], 1)
    predictions_kg = slope_kg_per_nm * evaluation["load"] + offset_kg
    return {
        "r2": baseline_r2(evaluation["payload"], predictions_kg),
        "kg_per_Nm": float(slope_kg_per_nm),
        "offset_kg": float(offset_kg),
        "covered": float(np.isfinite(evaluation["load"]).mean()),
        "samples": int(
            (np.isfinite(evaluation["load"]) & np.isfinite(evaluation["payload"])).sum()
        ),
    }


def score_baselines(data: Data, seed: int = 0, *, is_final: bool = False) -> dict[str, Any]:
    """Fit on train episodes and score on the requested held-out split."""
    episode_splits = split.split_episode_ids(data.epi, seed=seed)
    scored_split = "test" if is_final else "val"
    train = _collect(data, episode_splits["train"])
    evaluation = _collect(data, episode_splits[scored_split])
    report: dict[str, Any] = {
        f"{name}_from_leg_speed": _speed_scores(train, evaluation, name)
        for name in ("vx", "vx_com")
    }
    payload = _payload_scores(train, evaluation)
    if payload is not None:
        report["payload_from_knee_load"] = payload
    report["split"] = {name: len(episodes) for name, episodes in episode_splits.items()}
    report["scored_split"] = scored_split
    return report


def main() -> None:
    """Run the baseline scoring CLI."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default="")
    parser.add_argument(
        "--final", action="store_true", help="score the test split (frozen picks only)"
    )
    args = parser.parse_args()
    result = score_baselines(episodes.load(args.data.split(",")), is_final=args.final)
    print(json.dumps(result, indent=1))
    if args.out:
        with Path(args.out).open("w", encoding="utf-8") as output_file:
            json.dump(result, output_file, indent=1)


if __name__ == "__main__":
    main()
