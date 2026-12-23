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

===== FILE deep/s2/evaluation/__init__.py =====
"""Score aligned prediction arrays and bundle labels by head and episode.

Outputs include report JSON, paired score differences and layer diagnostics.
MemoryProfileOptions controls the gradient profile's feature layout and sampling.

    from deep.s2.evaluation import build_report, save_report
    report = build_report(predictions, bundle, data, priors)
    save_report(report, "report.json")
"""

from deep.s2.evaluation.calibration import calibration_curve, kl_hist_vs_normal
from deep.s2.evaluation.compare import SCORES, compare_predictions
from deep.s2.evaluation.metrics_binary import average_precision_score, binary, roc_auc_score
from deep.s2.evaluation.metrics_continuous import (
    SettlingThresholds,
    continuous,
    crps_gauss,
    detection_delay,
    lag,
    r2,
    r2_se_formula,
    settle_time,
)
from deep.s2.evaluation.mixing import (
    MixingColumns,
    bootstrap,
    mahalanobis,
    mutual_info,
    partial_corr,
    shift,
)
from deep.s2.evaluation.report import (
    MemoryProfileOptions,
    build_report,
    layer_permutation,
    memory_profile,
    nll_per_guess,
    save_report,
)
from deep.s2.evaluation.slices import slice_masks

__all__ = [
    "SCORES",
    "MemoryProfileOptions",
    "MixingColumns",
    "SettlingThresholds",
    "average_precision_score",
    "binary",
    "bootstrap",
    "build_report",
    "calibration_curve",
    "compare_predictions",
    "continuous",
    "crps_gauss",
    "detection_delay",
    "kl_hist_vs_normal",
    "lag",
    "layer_permutation",
    "mahalanobis",
    "memory_profile",
    "mutual_info",
    "nll_per_guess",
    "partial_corr",
    "r2",
    "r2_se_formula",
    "roc_auc_score",
    "save_report",
    "settle_time",
    "shift",
    "slice_masks",
]

===== FILE deep/s2/evaluation/calibration.py =====
"""Calibration of standardized Gaussian prediction errors."""

from collections.abc import Sequence

import numpy as np
from scipy import stats


def calibration_curve(
    standardized_errors: np.ndarray,
    levels: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
) -> dict[str, float]:
    """Return coverage by nominal level for unitless floating residuals."""
    return {
        f"{level:.1f}": float(
            np.mean(np.abs(standardized_errors) <= stats.norm.ppf(0.5 + level / 2))
        )
        for level in levels
    }


def kl_hist_vs_normal(
    standardized_errors: np.ndarray, bin_count: int = 40, limit: float = 6.0
) -> float:
    """Measure histogram KL in nats against the truncated standard normal."""
    standardized_errors = np.clip(standardized_errors, -limit, limit)
    counts, edges = np.histogram(standardized_errors, bins=bin_count, range=(-limit, limit))
    observed_mass = counts / max(counts.sum(), 1)
    normal_mass = np.diff(stats.norm.cdf(edges))
    normal_mass = normal_mass / normal_mass.sum()
    has_observations = observed_mass > 0
    return float(
        np.sum(
            observed_mass[has_observations]
            * np.log(
                observed_mass[has_observations] / np.maximum(normal_mass[has_observations], 1e-12)
            )
        )
    )

===== FILE deep/s2/evaluation/compare.py =====
"""Paired score differences and episode-bootstrap win rules."""

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from deep.s2.evaluation.rows import Predictions, heads_of_kind

SCORES = ("nll_gain", "r2", "logloss")


class ComparisonRows(Protocol):
    """Aligned truths and episode IDs in the declared head order."""

    Y: np.ndarray
    epi: np.ndarray
    guesses: list[str]
    kinds: list[str]


@dataclass(frozen=True)
class EpisodeResamples:
    """Episode index by sample and multiplicities by draw and episode."""

    indices: np.ndarray
    count: int
    resample_counts: np.ndarray


def compare_predictions(
    candidate: Predictions,
    reference: Predictions,
    bundle: ComparisonRows,
    draw_count: int = 200,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare predictions on the same rows using paired episode bootstrap.

    Candidate and reference hold floating means and sigmas of shape
    (sample_count, continuous_count) in physical units and unitless
    probabilities of shape (sample_count, binary_count). Positive score
    differences favor the candidate. A win requires more than two SEs.
    """
    continuous_heads = heads_of_kind(bundle.kinds, "gauss")
    binary_heads = heads_of_kind(bundle.kinds, "bern")
    episode_ids = np.asarray(bundle.epi)
    unique_episodes, episode_indices = np.unique(episode_ids, return_inverse=True)
    rng = np.random.default_rng(
        seed
    )  # Match the draws used by bootstrap: whole episodes, with replacement
    resample_counts = (
        np.stack(
            [
                np.bincount(
                    rng.choice(len(unique_episodes), len(unique_episodes), replace=True),
                    minlength=len(unique_episodes),
                )
                for _ in range(draw_count)
            ]
        )
        if draw_count
        else np.zeros((0, len(unique_episodes)))
    )
    episodes = EpisodeResamples(episode_indices, len(unique_episodes), resample_counts)
    by_head, skipped = {}, []
    for prediction_index, head_index in enumerate(continuous_heads):
        name, truths = bundle.guesses[head_index], np.asarray(bundle.Y[:, head_index], float)
        has_truth = np.isfinite(truths)
        candidate_mean, reference_mean = _prediction_column(
            candidate, "mu", prediction_index, has_truth, name
        ), _prediction_column(reference, "mu", prediction_index, has_truth, name)
        scores = {
            "kind": "gauss",
            "rows": int(has_truth.sum()),
            "episodes": int(len(np.unique(episode_ids[has_truth]))),
        }
        if "sigma" in candidate and "sigma" in reference:
            candidate_sigma, reference_sigma = _prediction_column(
                candidate, "sigma", prediction_index, has_truth, name
            ), _prediction_column(reference, "sigma", prediction_index, has_truth, name)
            if (candidate_sigma[has_truth] <= 0).any() or (reference_sigma[has_truth] <= 0).any():
                raise ValueError(f"{name}: sigma <= 0")
            candidate_nll = 0.5 * (
                (truths - candidate_mean) / np.where(has_truth, candidate_sigma, 1)
            ) ** 2 + np.log(
                np.where(has_truth, candidate_sigma, 1)
            )  # + 0.5 ln 2pi cancels
            reference_nll = 0.5 * (
                (truths - reference_mean) / np.where(has_truth, reference_sigma, 1)
            ) ** 2 + np.log(np.where(has_truth, reference_sigma, 1))
            scores["nll_gain"] = _loss_difference(
                reference_nll,
                candidate_nll,
                has_truth,
                episodes,
                reported_offset=0.5 * np.log(2 * np.pi),
            )
        else:
            skipped.append((name, "nll_gain"))
        scores["r2"] = _r2_difference(truths, candidate_mean, reference_mean, has_truth, episodes)
        by_head[name] = scores
    if "p" in candidate and "p" in reference:
        for prediction_index, head_index in enumerate(binary_heads):
            name, truths = bundle.guesses[head_index], np.asarray(bundle.Y[:, head_index], float)
            has_truth = np.isfinite(truths)
            candidate_probability, reference_probability = _prediction_column(
                candidate, "p", prediction_index, has_truth, name
            ), _prediction_column(reference, "p", prediction_index, has_truth, name)
            if (
                (candidate_probability[has_truth] < 0)
                | (candidate_probability[has_truth] > 1)
                | (reference_probability[has_truth] < 0)
                | (reference_probability[has_truth] > 1)
            ).any():
                raise ValueError(f"{name}: p outside [0, 1]")
            is_positive = truths > 0.5
            scores = {
                "kind": "bern",
                "rows": int(has_truth.sum()),
                "episodes": int(len(np.unique(episode_ids[has_truth]))),
            }
            scores["logloss"] = _loss_difference(
                _binary_loss(reference_probability, is_positive),
                _binary_loss(candidate_probability, is_positive),
                has_truth,
                episodes,
            )
            by_head[name] = scores
    else:
        skipped += [(bundle.guesses[head_index], "logloss") for head_index in binary_heads]
    tallies = {
        score: {
            verdict: sum(
                head[score]["verdict"] == verdict for head in by_head.values() if score in head
            )
            for verdict in ("A", "tie", "B")
        }
        for score in SCORES
    }
    legacy = {
        name: value["r2"] for name, value in by_head.items() if "r2" in value
    }  # The paired plot reads the original R² schema.
    return {
        "per_head": by_head,
        "tallies": tallies,
        "skipped": skipped,
        "bootstrap": {"B": int(draw_count), "seed": seed},
        "per_guess": legacy,
        "tally": tallies["r2"],
    }


def _prediction_column(
    predictions: Predictions, key: str, prediction_index: int, has_truth: np.ndarray, name: str
) -> np.ndarray:
    values = np.asarray(predictions[key][:, prediction_index], float)
    if not np.isfinite(values[has_truth]).all():
        raise ValueError(
            f"{name}: non-finite {key} on {int((~np.isfinite(values[has_truth])).sum())} rows"
            " with a truth"
        )
    return values


def _verdict(estimate: float | None, standard_error: float | None) -> str:
    if estimate is None or standard_error is None:
        return "tie"
    return (
        "A"
        if estimate > 2 * standard_error + 1e-12
        else "B" if estimate < -2 * standard_error - 1e-12 else "tie"
    )


def _bootstrap_result(
    estimate: float | None, estimates: np.ndarray, scored_episodes: int, scored_rows: int
) -> dict[str, Any]:
    estimates = estimates[np.isfinite(estimates)]
    # One episode: every resample holds the same episode, so SE = 0 by construction. That is not
    # evidence, so there is no SE and the result is a tie.
    if estimate is None or not np.isfinite(estimate) or not len(estimates) or scored_episodes < 2:
        return {
            "est": None if estimate is None or not np.isfinite(estimate) else float(estimate),
            "se": None,
            "lo": None,
            "hi": None,
            "episodes": scored_episodes,
            "rows": scored_rows,
            "verdict": "tie",
        }
    standard_error = float(estimates.std())
    return {
        "est": float(estimate),
        "se": standard_error,
        "lo": float(np.percentile(estimates, 2.5)),
        "hi": float(np.percentile(estimates, 97.5)),
        "episodes": scored_episodes,
        "rows": scored_rows,
        "verdict": _verdict(float(estimate), standard_error),
    }


def _loss_difference(
    reference_loss: np.ndarray,
    candidate_loss: np.ndarray,
    has_truth: np.ndarray,
    episodes: EpisodeResamples,
    reported_offset: float = 0.0,
) -> dict[str, Any]:
    loss_difference = np.where(has_truth, reference_loss - candidate_loss, 0.0)
    episode_sums, episode_rows = np.bincount(
        episodes.indices, loss_difference, episodes.count
    ), np.bincount(episodes.indices, has_truth.astype(float), episodes.count)
    estimate = episode_sums.sum() / episode_rows.sum() if episode_rows.sum() else None
    with np.errstate(invalid="ignore", divide="ignore"):
        estimates = (episodes.resample_counts @ episode_sums) / (
            episodes.resample_counts @ episode_rows
        )
    result = _bootstrap_result(
        estimate, estimates, int((episode_rows > 0).sum()), int(episode_rows.sum())
    )
    result["a"], result["b"] = [
        (
            float(np.where(has_truth, loss, 0).sum() / episode_rows.sum() + reported_offset)
            if episode_rows.sum()
            else None
        )
        for loss in (candidate_loss, reference_loss)
    ]
    return result


def _r2_difference(
    truths: np.ndarray,
    candidate_mean: np.ndarray,
    reference_mean: np.ndarray,
    has_truth: np.ndarray,
    episodes: EpisodeResamples,
) -> dict[str, Any]:
    centered_truths = np.where(
        has_truth, truths - (truths[has_truth].mean() if has_truth.any() else 0.0), 0.0
    )
    weights = has_truth.astype(float)
    sums = [
        np.bincount(episodes.indices, values, episodes.count)
        for values in (
            weights,
            centered_truths,
            centered_truths**2,
            np.where(has_truth, (candidate_mean - truths) ** 2, 0),
            np.where(has_truth, (reference_mean - truths) ** 2, 0),
        )
    ]
    episode_totals = np.stack(sums)  # (5, episodes)

    def r2_scores(
        totals: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:  # t: (5, ...) -> R2_A, R2_B (NaN where var too small)
        with np.errstate(invalid="ignore", divide="ignore"):
            variance = totals[2] / totals[0] - (totals[1] / totals[0]) ** 2
            has_variance = variance > 1e-12
            return np.where(has_variance, 1 - totals[3] / totals[0] / variance, np.nan), np.where(
                has_variance, 1 - totals[4] / totals[0] / variance, np.nan
            )

    candidate_r2, reference_r2 = r2_scores(episode_totals.sum(1))
    estimate = (
        float(candidate_r2 - reference_r2) if np.isfinite(candidate_r2 - reference_r2) else None
    )
    candidate_resamples, reference_resamples = r2_scores(
        episode_totals @ episodes.resample_counts.T
    )
    result = _bootstrap_result(
        estimate,
        candidate_resamples - reference_resamples,
        int((sums[0] > 0).sum()),
        int(sums[0].sum()),
    )
    result["a"], result["b"] = [
        float(value) if np.isfinite(value) else None for value in (candidate_r2, reference_r2)
    ]
    return result


def _binary_loss(probabilities: np.ndarray, is_positive: np.ndarray) -> np.ndarray:
    return -np.log(
        np.where(
            is_positive,
            np.clip(probabilities, 1e-7, 1 - 1e-7),
            1 - np.clip(probabilities, 1e-7, 1 - 1e-7),
        )
    )

===== FILE deep/s2/evaluation/metrics_binary.py =====
"""Classification and calibration scores for binary predictions."""

import numpy as np
from scipy import stats

from deep.s2.evaluation.rows import finite_rows


def roc_auc_score(truths: np.ndarray, probabilities: np.ndarray) -> np.floating:
    """Return rank-based ROC AUC for aligned labels and scores.

    Boolean truths and floating scores have shape (sample_count,).
    Tied scores contribute half.
    """
    truths = np.asarray(truths, bool)
    ranks = stats.rankdata(probabilities)
    positive_count, negative_count = truths.sum(), (~truths).sum()
    return (ranks[truths].sum() - positive_count * (positive_count + 1) / 2) / (
        positive_count * negative_count
    )


def average_precision_score(truths: np.ndarray, probabilities: np.ndarray) -> float:
    """Average precision at the rank of each positive sample.

    Boolean truths and floating scores have shape (sample_count,).
    """
    truths = np.asarray(truths, bool)[np.argsort(-np.asarray(probabilities), kind="stable")]
    cumulative_hits = np.cumsum(truths)
    return float(np.mean(cumulative_hits[truths] / (np.flatnonzero(truths) + 1)))


def binary(
    truths: np.ndarray, probabilities: np.ndarray, threshold: float = 0.5, bin_count: int = 10
) -> dict[str, float | int | None]:
    """Score the classification and calibration of a binary guess.

    Truths and probabilities are boolean or floating (sample_count,)
    vectors. Non-finite pairs are excluded.
    """
    is_observed = finite_rows(truths, probabilities)
    truths, probabilities = truths[is_observed] > 0.5, np.clip(
        probabilities[is_observed], 1e-7, 1 - 1e-7
    )
    if len(truths) < 3:
        return {"n": int(len(truths))}
    is_predicted_positive = probabilities >= threshold
    true_positives, false_positives = int(np.sum(is_predicted_positive & truths)), int(
        np.sum(is_predicted_positive & ~truths)
    )
    false_negatives, true_negatives = int(np.sum(~is_predicted_positive & truths)), int(
        np.sum(~is_predicted_positive & ~truths)
    )
    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives
        else None
    )
    recall = (
        true_positives / (true_positives + false_negatives)
        if true_positives + false_negatives
        else None
    )
    has_both_classes = truths.any() and (~truths).any()
    bin_edges = np.linspace(0, 1, bin_count + 1)
    bin_indices = np.clip(np.digitize(probabilities, bin_edges) - 1, 0, bin_count - 1)
    expected_calibration_error = sum(
        abs(
            probabilities[bin_indices == bin_index].mean() - truths[bin_indices == bin_index].mean()
        )
        * np.mean(bin_indices == bin_index)
        for bin_index in range(bin_count)
        if np.any(bin_indices == bin_index)
    )
    return {
        "n": int(len(truths)),
        "base_rate": float(truths.mean()),
        "tp": true_positives,
        "fp": false_positives,
        "fn": false_negatives,
        "tn": true_negatives,
        "accuracy": float((true_positives + true_negatives) / len(truths)),
        "precision": precision,
        "recall": recall,
        "f1": (2 * precision * recall / (precision + recall)) if precision and recall else None,
        "false_alarm": (
            false_positives / (false_positives + true_negatives)
            if false_positives + true_negatives
            else None
        ),
        "roc_auc": float(roc_auc_score(truths, probabilities)) if has_both_classes else None,
        "pr_auc": (
            float(average_precision_score(truths, probabilities)) if has_both_classes else None
        ),
        "brier": float(np.mean((probabilities - truths) ** 2)),
        "logloss": float(
            -np.mean(truths * np.log(probabilities) + (~truths) * np.log(1 - probabilities))
        ),
        "ece": float(expected_calibration_error),
    }

===== FILE deep/s2/evaluation/metrics_continuous.py =====
"""Scores for continuous predictions and episode response times."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats

from deep.s2.evaluation.calibration import calibration_curve, kl_hist_vs_normal
from deep.s2.evaluation.rows import finite_rows

Z68, Z95 = 1.0, 1.959964


@dataclass(frozen=True)
class SettlingThresholds:
    """Target-unit tolerances for jumps and recovery."""

    error_tolerance: float
    jump_threshold: float


def continuous(
    truths: np.ndarray,
    means: np.ndarray,
    sigmas: np.ndarray,
    prior: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Score one amount guess and its uncertainty.

    Parameters
    ----------
    truths, means, sigmas : np.ndarray
        Floating (sample_count,) vectors in the target's physical units.
    prior : tuple of float, optional
        Mean and standard deviation of training labels in those units.
    """
    is_observed = finite_rows(truths, means, sigmas)
    truths, means, sigmas = (
        truths[is_observed],
        means[is_observed],
        np.maximum(sigmas[is_observed], 1e-9),
    )
    if len(truths) < 3:
        return {"n": int(len(truths))}
    errors = means - truths
    truth_variance = truths.var()
    standardized_errors = errors / sigmas
    absolute_errors = np.abs(errors)
    scores = {
        "n": int(len(truths)),
        "rmse": float(np.sqrt((errors**2).mean())),
        "mae": float(absolute_errors.mean()),
        "bias": float(errors.mean()),
        "r2": float(1 - (errors**2).mean() / truth_variance) if truth_variance > 1e-12 else None,
        "pearson": (
            float(np.corrcoef(truths, means)[0, 1])
            if truth_variance > 1e-12 and means.std() > 1e-12
            else None
        ),
        "spearman": (
            float(stats.spearmanr(truths, means)[0])  # pyright: ignore[reportArgumentType]
            if truth_variance > 1e-12 and means.std() > 1e-12
            else None
        ),
        "err_p50": float(np.percentile(absolute_errors, 50)),
        "err_p90": float(np.percentile(absolute_errors, 90)),
        "err_p99": float(np.percentile(absolute_errors, 99)),
        "err_max": float(absolute_errors.max()),
        "nll": float(
            np.mean(0.5 * standardized_errors**2 + np.log(sigmas) + 0.5 * np.log(2 * np.pi))
        ),
        "z_mean": float(standardized_errors.mean()),
        "z_var": float(standardized_errors.var()),
        "cover_1sigma": float(np.mean(np.abs(standardized_errors) <= Z68)),
        "cover_2sigma": float(np.mean(np.abs(standardized_errors) <= Z95)),
        "crps": float(np.mean(crps_gauss(truths, means, sigmas))),
        "sharpness": float(sigmas.mean()),
        "calib_c": float(np.sqrt(np.mean(standardized_errors**2))),
        "kl_z_vs_normal": kl_hist_vs_normal(standardized_errors),
        "wasserstein_mu_vs_y": float(stats.wasserstein_distance(means, truths)),
        "calibration_curve": calibration_curve(standardized_errors),
    }
    if prior is not None:
        prior_mean, prior_sigma = prior
        prior_sigma = max(prior_sigma, 1e-9)
        relative_entropy = (
            np.log(prior_sigma / sigmas)
            + (sigmas**2 + (means - prior_mean) ** 2) / (2 * prior_sigma**2)
            - 0.5
        )
        scores["kl_posterior_vs_prior"] = float(
            relative_entropy.mean()
        )  # information gained, nats per sample
    return scores


def crps_gauss(truths: np.ndarray, means: np.ndarray, sigmas: np.ndarray) -> np.ndarray:
    """Return Gaussian CRPS for each floating sample, in target units."""
    standardized_residual = (truths - means) / sigmas
    return sigmas * (
        standardized_residual * (2 * stats.norm.cdf(standardized_residual) - 1)
        + 2 * stats.norm.pdf(standardized_residual)
        - 1 / np.sqrt(np.pi)
    )


def settle_time(
    truths: np.ndarray,
    means: np.ndarray,
    times_s: np.ndarray,
    episode_ids: np.ndarray,
    options: SettlingThresholds,
) -> dict[str, int | float | None]:
    """Measure elapsed seconds from a truth jump until prediction recovers.

    Truths and means are floating (sample_count,) vectors in target
    units. Each row has a floating time in seconds and an integer
    episode ID.
    """
    delays_s = []
    error_tolerance, jump_threshold = options.error_tolerance, options.jump_threshold
    for episode_id in np.unique(episode_ids):
        is_episode = episode_ids == episode_id
        episode_truths, episode_means, episode_times_s = (
            truths[is_episode],
            means[is_episode],
            times_s[is_episode],
        )
        for jump_index in np.flatnonzero(np.abs(np.diff(episode_truths)) > jump_threshold) + 1:
            settled_offsets = np.flatnonzero(
                np.abs(episode_means[jump_index:] - episode_truths[jump_index:]) < error_tolerance
            )
            delays_s.append(
                float(
                    episode_times_s[jump_index + settled_offsets[0]] - episode_times_s[jump_index]
                )
                if len(settled_offsets)
                else np.nan
            )
    delays_s = np.array(delays_s)
    return {
        "changes": int(len(delays_s)),
        "settled": int(np.sum(np.isfinite(delays_s))),
        "median_s": float(np.nanmedian(delays_s)) if np.isfinite(delays_s).any() else None,
        "p90_s": float(np.nanpercentile(delays_s, 90)) if np.isfinite(delays_s).any() else None,
    }


def detection_delay(
    truths: np.ndarray,
    probabilities: np.ndarray,
    times_s: np.ndarray,
    episode_ids: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, int | float | None]:
    """Measure seconds to first threshold crossing in each positive event.

    Truths and probabilities are boolean or floating (sample_count,)
    vectors. Floating times in seconds and integer episode IDs align
    with the same rows.
    """
    delays_s, miss_count = [], 0
    for episode_id in np.unique(episode_ids):
        is_episode = episode_ids == episode_id
        is_positive, episode_probabilities, episode_times_s = (
            truths[is_episode] > 0.5,
            probabilities[is_episode],
            times_s[is_episode],
        )
        starts = np.flatnonzero(is_positive & ~np.r_[False, is_positive[:-1]])
        for start_index in starts:
            end_index = (
                start_index + np.argmax(~is_positive[start_index:])
                if (~is_positive[start_index:]).any()
                else len(is_positive)
            )
            hit_offsets = np.flatnonzero(episode_probabilities[start_index:end_index] >= threshold)
            if len(hit_offsets):
                delays_s.append(
                    float(
                        episode_times_s[start_index + hit_offsets[0]] - episode_times_s[start_index]
                    )
                )
            else:
                miss_count += 1
    return {
        "events": len(delays_s) + miss_count,
        "missed": miss_count,
        "median_s": float(np.median(delays_s)) if delays_s else None,
    }


def lag(
    truths: np.ndarray, means: np.ndarray, episode_ids: np.ndarray, max_lag_ticks: int = 25
) -> dict[str, int | float | None]:
    """Find the lag in ticks that maximizes correlation of changes.

    Floating truths and means share target units and (sample_count,)
    shape with the integer episode IDs.
    """
    best_lags_ticks = []
    for episode_id in np.unique(episode_ids):
        is_valid = (
            (episode_ids == episode_id) & np.isfinite(truths) & np.isfinite(means)
        )  # labels may be NaN (undefined use_*)
        truth_changes, mean_changes = np.diff(truths[is_valid]), np.diff(means[is_valid])
        if (
            len(truth_changes) < 2 * max_lag_ticks
            or truth_changes.std() < 1e-12
            or mean_changes.std() < 1e-12
        ):
            continue
        correlations = [
            np.corrcoef(truth_changes[: len(truth_changes) - lag_ticks], mean_changes[lag_ticks:])[
                0, 1
            ]
            for lag_ticks in range(max_lag_ticks)
        ]
        if np.all(np.isnan(correlations)):
            continue
        best_lags_ticks.append(int(np.nanargmax(correlations)))
    return {
        "episodes": len(best_lags_ticks),
        "median_ticks": float(np.median(best_lags_ticks)) if best_lags_ticks else None,
    }


def r2(truths: np.ndarray, means: np.ndarray) -> float | None:
    """Return R² for finite pairs of floating truths and means."""
    is_observed = finite_rows(truths, means)
    truths, means = truths[is_observed], means[is_observed]
    truth_variance = truths.var()
    return (
        float(1 - ((means - truths) ** 2).mean() / truth_variance)
        if truth_variance > 1e-12
        else None
    )


def r2_se_formula(r2_value: float, episode_count: int) -> float:
    """Approximate the standard error of R² from the episode count."""
    return float(np.sqrt(4 * r2_value * (1 - r2_value) ** 2 / episode_count))

===== FILE deep/s2/evaluation/mixing.py =====
"""Dependence, distribution shift and episode bootstrap statistics."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class MixingColumns:
    """Names of the columns in the aligned error and truth matrices."""

    guess_names: Sequence[str]
    truth_names: Sequence[str]


def mutual_info(first_values: np.ndarray, second_values: np.ndarray, bin_count: int = 20) -> float:
    """Measure mutual information in nats on quantile histogram bins.

    Inputs are aligned floating (sample_count,) vectors.
    """
    first_edges = np.unique(np.quantile(first_values, np.linspace(0, 1, bin_count + 1)))
    second_edges = np.unique(np.quantile(second_values, np.linspace(0, 1, bin_count + 1)))
    if len(first_edges) < 3 or len(second_edges) < 3:
        return 0.0
    counts, _, _ = np.histogram2d(first_values, second_values, bins=[first_edges, second_edges])
    joint_mass = counts / counts.sum()
    first_mass, second_mass = joint_mass.sum(1, keepdims=True), joint_mass.sum(0, keepdims=True)
    has_mass = joint_mass > 0
    return float(
        np.sum(
            joint_mass[has_mass]
            * np.log(joint_mass[has_mass] / (first_mass @ second_mass)[has_mass])
        )
    )


def mixing(
    errors: np.ndarray,
    truths: np.ndarray,
    columns: MixingColumns,
    *,
    max_rows: int = 200000,
    seed: int = 0,
) -> dict[str, Any]:
    """Measure dependence between errors and true world parameters.

    Errors and truths are floating arrays (sample_count, guess_count)
    and (sample_count, truth_count), in the associated target units.
    Columns identifies the guess and world parameter names in order.
    """
    guess_names, truth_names = columns.guess_names, columns.truth_names
    is_observed = np.all(np.isfinite(errors), 1) & np.all(np.isfinite(truths), 1)
    errors, truths = errors[is_observed], truths[is_observed]
    if len(errors) > max_rows:
        selected_rows = np.random.default_rng(seed).choice(len(errors), max_rows, replace=False)
        errors, truths = errors[selected_rows], truths[selected_rows]
    scores = {
        "n": int(len(errors)),
        "names": guess_names,
        "truth_names": truth_names,
        "error_cov": np.cov(errors, rowvar=False).tolist(),
        "error_corr": _correlation_matrix(errors).tolist(),
        "truth_corr": _correlation_matrix(truths).tolist(),
    }
    partial_correlations, mutual_information = {}, {}
    for guess_index, guess_name in enumerate(guess_names):
        partial_correlations[guess_name], mutual_information[guess_name] = {}, {}
        for truth_index, truth_name in enumerate(truth_names):
            partial_correlations[guess_name][truth_name] = partial_corr(
                errors[:, guess_index],
                truths[:, truth_index],
                np.delete(truths, truth_index, axis=1),
            )
            mutual_information[guess_name][truth_name] = mutual_info(
                truths[:, truth_index], errors[:, guess_index]
            )
    scores["partial_corr_error_vs_truth"], scores["mutual_info_error_vs_truth"] = (
        partial_correlations,
        mutual_information,
    )
    return scores


def _correlation_matrix(values: np.ndarray) -> np.ndarray:
    scales = values.std(0)
    scales[scales < 1e-12] = np.inf
    standardized_values = (values - values.mean(0)) / scales
    return (standardized_values.T @ standardized_values) / len(values)


def partial_corr(
    first_values: np.ndarray, second_values: np.ndarray, controls: np.ndarray
) -> float | None:
    """Correlate two vectors after regressing out the control columns.

    Inputs are floating (sample_count,) vectors and a floating design
    of shape (sample_count, control_count).
    """
    design = np.c_[np.ones(len(first_values)), controls]
    first_residuals = first_values - design @ np.linalg.lstsq(design, first_values, rcond=None)[0]
    second_residuals = (
        second_values - design @ np.linalg.lstsq(design, second_values, rcond=None)[0]
    )
    if first_residuals.std() < 1e-12 or second_residuals.std() < 1e-12:
        return None
    return float(np.corrcoef(first_residuals, second_residuals)[0, 1])


def mahalanobis(errors: np.ndarray, sigmas: np.ndarray | None = None) -> dict[str, int | float]:
    """Summarize squared Mahalanobis distances against chi-square cutoffs.

    Errors and optional sigmas are floating (sample_count, head_count)
    arrays in target units. With sigmas omitted, use the empirical
    error covariance.
    """
    is_observed = np.all(np.isfinite(errors), 1)
    errors = errors[is_observed]
    head_count = errors.shape[1]
    if sigmas is None:
        precision_matrix = np.linalg.pinv(np.cov(errors, rowvar=False))
        squared_distances = np.einsum("ni,ij,nj->n", errors, precision_matrix, errors)
    else:
        squared_distances = np.sum((errors / np.maximum(sigmas[is_observed], 1e-9)) ** 2, 1)
    cutoff_68, cutoff_95 = stats.chi2.ppf(0.68, head_count), stats.chi2.ppf(0.95, head_count)
    return {
        "K": head_count,
        "mean_d2": float(squared_distances.mean()),
        "expected_mean": head_count,
        "inside_68": float(np.mean(squared_distances <= cutoff_68)),
        "inside_95": float(np.mean(squared_distances <= cutoff_95)),
    }


def shift(
    reference_features: np.ndarray,
    shifted_features: np.ndarray,
    bin_count: int = 30,
    max_columns: int = 2000,
) -> dict[str, float | int]:
    """Measure histogram Jensen-Shannon and KL shifts in nats.

    Inputs are floating (sample_count, feature_count) arrays aligned
    by feature. Sample counts may differ.
    """
    js_divergences, kl_divergences = [], []
    for column_index in range(min(reference_features.shape[1], max_columns)):
        reference, shifted = reference_features[:, column_index], shifted_features[:, column_index]
        lower, upper = np.nanpercentile(np.r_[reference, shifted], [0.5, 99.5])
        if upper - lower < 1e-12:
            continue
        reference_mass, _ = np.histogram(reference, bin_count, (lower, upper))
        shifted_mass, _ = np.histogram(shifted, bin_count, (lower, upper))
        reference_mass, shifted_mass = (reference_mass + 1e-6) / (
            reference_mass.sum() + 1e-6 * bin_count
        ), (shifted_mass + 1e-6) / (shifted_mass.sum() + 1e-6 * bin_count)
        mixture_mass = 0.5 * (reference_mass + shifted_mass)
        js_divergences.append(
            0.5 * np.sum(reference_mass * np.log(reference_mass / mixture_mass))
            + 0.5 * np.sum(shifted_mass * np.log(shifted_mass / mixture_mass))
        )
        kl_divergences.append(np.sum(shifted_mass * np.log(shifted_mass / reference_mass)))
    js_divergences, kl_divergences = np.array(js_divergences), np.array(kl_divergences)
    return {
        "js_mean": float(js_divergences.mean()),
        "js_max": float(js_divergences.max()),
        "kl_mean": float(kl_divergences.mean()),
        "kl_max": float(kl_divergences.max()),
        "columns": int(len(js_divergences)),
    }


def bootstrap(
    statistic: Callable[[np.ndarray], float | None],
    episode_ids: np.ndarray,
    draw_count: int = 200,
    seed: int = 0,
) -> dict[str, Any]:
    """Resample whole episodes and report the estimate, SE and 95% CI.

    Each integer ID identifies the episode of one sample. The
    statistic accepts integer row indices in resampled episode order.
    """
    unique_ids = np.unique(episode_ids)
    episode_rows = {
        episode_id: np.flatnonzero(episode_ids == episode_id) for episode_id in unique_ids
    }
    rng = np.random.default_rng(seed)
    estimate = statistic(np.arange(len(episode_ids)))
    estimates = []
    for _ in range(draw_count):
        sampled_ids = rng.choice(unique_ids, len(unique_ids), replace=True)
        value = statistic(np.concatenate([episode_rows[episode_id] for episode_id in sampled_ids]))
        if value is not None and np.isfinite(value):
            estimates.append(value)
    estimates = np.array(estimates)
    if not len(estimates) or estimate is None:
        return {
            "est": estimate,
            "se": None,
            "lo": None,
            "hi": None,
            "episodes": int(len(unique_ids)),
        }
    return {
        "est": float(estimate),
        "se": float(estimates.std()),
        "lo": float(np.percentile(estimates, 2.5)),
        "hi": float(np.percentile(estimates, 97.5)),
        "episodes": int(len(unique_ids)),
    }

===== FILE deep/s2/evaluation/report.py =====
"""Guess metrics, layer diagnostics, and report serialization."""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from deep.data import episodes
from deep.data.bundles import Bundle
from deep.data.episodes import Data
from deep.s1.history import HistoryConfig
from deep.s2 import targets
from deep.s2.evaluation.metrics_binary import binary
from deep.s2.evaluation.metrics_continuous import (
    SettlingThresholds,
    continuous,
    detection_delay,
    lag,
    r2,
    settle_time,
)
from deep.s2.evaluation.mixing import MixingColumns, bootstrap, mahalanobis, mixing
from deep.s2.evaluation.rows import Predictions, heads_of_kind
from deep.s2.evaluation.slices import slice_masks


@dataclass(frozen=True)
class MemoryProfileOptions:
    """History layout and deterministic sampling for the gradient profile."""

    channel_count: int
    raw_frame_count: int = 10
    thinned_frame_count: int = 8
    fades_s: tuple[float, ...] = (1.0, 3.0)
    sample_count: int = 4096
    seed: int = 0

    @classmethod
    def from_dict(cls, settings: Mapping[str, Any]) -> "MemoryProfileOptions":
        """Read the original history and sampling option names."""
        return cls(
            channel_count=settings["n_ch"],
            raw_frame_count=settings.get("n_raw", 10),
            thinned_frame_count=settings.get("n_thin", 8),
            fades_s=tuple(settings.get("fades_s", (1.0, 3.0))),
            sample_count=settings.get("n", 4096),
            seed=settings.get("seed", 0),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize history and sampling settings with the original names."""
        return {
            "n_ch": self.channel_count,
            "n_raw": self.raw_frame_count,
            "n_thin": self.thinned_frame_count,
            "fades_s": list(self.fades_s),
            "n": self.sample_count,
            "seed": self.seed,
        }


MIN_SLICE_ROWS = 50


def nll_per_guess(predictions: Predictions, bundle: Bundle) -> dict[str, float]:
    """Return mean NLL by guess for aligned feature-bundle predictions."""
    continuous_heads = heads_of_kind(bundle.kinds, "gauss")
    binary_heads = heads_of_kind(bundle.kinds, "bern")
    scores = {}
    for prediction_index, head_index in enumerate(continuous_heads):
        truths, means, sigmas = (
            bundle.Y[:, head_index],
            predictions["mu"][:, prediction_index],
            np.maximum(predictions["sigma"][:, prediction_index], 1e-9),
        )
        has_truth = np.isfinite(truths)
        scores[bundle.guesses[head_index]] = float(
            np.mean(
                0.5 * ((truths[has_truth] - means[has_truth]) / sigmas[has_truth]) ** 2
                + np.log(sigmas[has_truth])
            )
        )
    for prediction_index, head_index in enumerate(binary_heads):
        has_truth = np.isfinite(
            bundle.Y[:, head_index]
        )  # NaN = unknown (censored), never a negative
        truths, probabilities = bundle.Y[has_truth, head_index] > 0.5, np.clip(
            predictions["p"][has_truth, prediction_index], 1e-7, 1 - 1e-7
        )
        scores[bundle.guesses[head_index]] = (
            float(-np.mean(truths * np.log(probabilities) + (~truths) * np.log(1 - probabilities)))
            if has_truth.any()
            else float("nan")
        )
    return scores


def layer_permutation(
    predict: Callable[[np.ndarray], Predictions], bundle: Bundle, seed: int = 0
) -> dict[str, dict[str, float]]:
    """Measure NLL increase after shuffling each feature layer across samples.

    Predict maps floating (sample_count, feature_count) arrays to physical
    prediction arrays in the bundle's head order.
    """
    rng = np.random.default_rng(seed)
    baseline_scores = nll_per_guess(predict(bundle.X), bundle)
    score_increases = {}
    for layer, columns in bundle.layer_cols.items():
        features = bundle.X.copy()
        features[:, columns] = features[rng.permutation(len(features))][:, columns]
        permuted_scores = nll_per_guess(predict(features), bundle)
        score_increases[layer] = {
            name: permuted_scores[name] - baseline_scores[name] for name in baseline_scores
        }
    return score_increases


def memory_profile(
    model: torch.nn.Module, bundle: Bundle, options: MemoryProfileOptions
) -> dict[str, Any]:
    """Sum the mean absolute input gradients by history row for each guess.

    Bundle features have floating shape (sample_count, feature_count). The
    model returns a floating mean matrix in its continuous head order.
    """
    channel_count = options.channel_count
    raw_frame_count = options.raw_frame_count
    thinned_frame_count = options.thinned_frame_count
    rng = np.random.default_rng(options.seed)
    sample_rows = rng.choice(len(bundle.X), min(options.sample_count, len(bundle.X)), replace=False)
    sample_features = torch.tensor(bundle.X[sample_rows], requires_grad=True)
    outputs = model(sample_features)
    rows = []
    for name in ("F1", "F2", "F3"):
        if name in bundle.layer_cols:
            columns = bundle.layer_cols[name]
            rows += [
                (
                    name,
                    frame_index,
                    columns[frame_index * channel_count : (frame_index + 1) * channel_count],
                )
                for frame_index in range(len(columns) // channel_count)
            ]
    ages = HistoryConfig(
        raw_frame_count=raw_frame_count, thinned_frame_count=thinned_frame_count
    ).frame_ages
    labels = []
    for name, frame_index, _ in rows:
        if name == "F1":
            labels.append(f"age {ages[frame_index]}")
        elif name == "F2":
            labels.append(f"age {ages[raw_frame_count + frame_index]}")
        else:
            labels.append(f"fade {options.fades_s[frame_index]:g} s")
    continuous_heads = heads_of_kind(bundle.kinds, "gauss")
    profile = {"rows": labels, "profile": {}}
    for prediction_index, head_index in enumerate(continuous_heads):
        (gradient,) = torch.autograd.grad(
            outputs["mu"][:, prediction_index].sum(), sample_features, retain_graph=True
        )
        feature_sensitivity = gradient.abs().mean(0).numpy()
        profile["profile"][bundle.guesses[head_index]] = [
            float(feature_sensitivity[columns].sum()) for _, _, columns in rows
        ]
    return profile


def save_report(report: Mapping[str, Any], path: str | Path) -> None:
    """Write the report using the existing JSON field and numeric encoding."""
    with open(path, "w") as report_file:
        json.dump(
            report,
            report_file,
            indent=1,
            default=lambda value: value.tolist() if hasattr(value, "tolist") else str(value),
        )


def build_report(
    predictions: Predictions,
    bundle: Bundle,
    data: Data,
    priors: Mapping[str, tuple[float, float]],
    draw_count: int = 200,
) -> dict[str, Any]:
    """Score aligned predictions by guess and by slice and summarize joint errors.

    Predictions contain floating arrays mu and sigma in target units,
    each shaped (sample_count, continuous_count), and unitless
    probabilities p shaped (sample_count, binary_count).
    """
    continuous_heads = heads_of_kind(bundle.kinds, "gauss")
    binary_heads = heads_of_kind(bundle.kinds, "bern")
    masks = slice_masks(data, bundle)
    report: dict[str, Any] = {
        "episodes": int(len(np.unique(bundle.epi))),
        "samples": int(len(bundle.epi)),
        "guesses": {},
    }
    for prediction_index, head_index in enumerate(continuous_heads):
        name = bundle.guesses[head_index]
        head = _HeadRows(bundle.Y[:, head_index], bundle.t, bundle.epi)
        scores = _continuous_scores(
            head,
            _GaussianColumns(
                predictions["mu"][:, prediction_index], predictions["sigma"][:, prediction_index]
            ),
            masks,
            priors.get(name),
            draw_count,
        )
        report["guesses"][name] = _guess_report(name, "gauss", scores)
    for prediction_index, head_index in enumerate(binary_heads):
        name = bundle.guesses[head_index]
        head = _HeadRows(bundle.Y[:, head_index], bundle.t, bundle.epi)
        scores = _binary_scores(head, predictions["p"][:, prediction_index], masks, draw_count)
        report["guesses"][name] = _guess_report(name, "bern", scores)
    if continuous_heads:
        report.update(_joint_scores(predictions, bundle, data, continuous_heads))
    return report


@dataclass(frozen=True)
class _HeadRows:
    truths: np.ndarray
    times_s: np.ndarray
    episode_ids: np.ndarray


@dataclass(frozen=True)
class _GaussianColumns:
    means: np.ndarray
    sigmas: np.ndarray


def _guess_report(name: str, kind: str, scores: dict[str, Any]) -> dict[str, Any]:
    return {"kind": kind, "reader": " ".join(targets.HEAD_BY_NAME[name].read_by), **scores}


def _continuous_scores(
    head: _HeadRows,
    predictions: _GaussianColumns,
    masks: Mapping[str, np.ndarray],
    prior: tuple[float, float] | None,
    draw_count: int,
) -> dict[str, Any]:
    truths, means, sigmas = head.truths, predictions.means, predictions.sigmas
    slices = {
        name: continuous(truths[mask], means[mask], sigmas[mask], prior)
        for name, mask in masks.items()
        if mask.sum() >= MIN_SLICE_ROWS
    }
    r2_boot = bootstrap(lambda rows: r2(truths[rows], means[rows]), head.episode_ids, draw_count)
    jump_threshold = 0.1 * np.nanstd(truths)
    error_tolerance = max(0.1 * np.nanstd(truths), slices.get("all", {}).get("rmse") or 0.0)
    return {
        "slices": slices,
        "r2_boot": r2_boot,
        "settle": settle_time(
            truths,
            means,
            head.times_s,
            head.episode_ids,
            SettlingThresholds(float(error_tolerance), float(jump_threshold)),
        ),
        "lag": lag(truths, means, head.episode_ids),
    }


def _binary_scores(
    head: _HeadRows,
    probabilities: np.ndarray,
    masks: Mapping[str, np.ndarray],
    draw_count: int,
) -> dict[str, Any]:
    def bootstrap_score(key: str) -> dict[str, Any]:
        return bootstrap(
            lambda rows: binary(head.truths[rows], probabilities[rows]).get(key),
            head.episode_ids,
            draw_count,
        )

    return {
        "slices": {
            name: binary(head.truths[mask], probabilities[mask])
            for name, mask in masks.items()
            if mask.sum() >= MIN_SLICE_ROWS
        },
        "auc_boot": bootstrap_score("roc_auc"),
        "prauc_boot": bootstrap_score("pr_auc"),
        "detection": detection_delay(head.truths, probabilities, head.times_s, head.episode_ids),
    }


def _joint_scores(
    predictions: Predictions, bundle: Bundle, data: Data, continuous_heads: list[int]
) -> dict[str, Any]:
    errors = predictions["mu"] - bundle.Y[:, continuous_heads]
    world_columns = [
        "slope_deg",
        "surf_mu",
        "payload_kg",
        "kt",
        "voltage",
        "surf_c_r",
        "surf_sink_m",
    ]
    world_truths = np.array(
        [
            [episodes.world_of(data, episode_id).get(column, np.nan) for column in world_columns]
            for episode_id in bundle.epi
        ]
    )
    has_errors = np.all(np.isfinite(errors), 1)
    error_count = int(has_errors.sum())
    complete_count = int((has_errors & np.all(np.isfinite(world_truths), 1)).sum())
    columns = MixingColumns([bundle.guesses[index] for index in continuous_heads], world_columns)
    return {
        "mixing": (
            mixing(errors, world_truths, columns) if complete_count >= MIN_SLICE_ROWS else None
        ),
        "joint": {
            "model_sigma": mahalanobis(errors, predictions["sigma"]) if error_count else None,
            # A single head gives a scalar covariance, and undersampled covariances are singular.
            "error_cov": (
                mahalanobis(errors)
                if len(continuous_heads) >= 2 and error_count > len(continuous_heads)
                else None
            ),
        },
    }

===== FILE deep/s2/evaluation/rows.py =====
"""Shared masks and head ordering for Stage 2 scoring."""

from collections.abc import Mapping, Sequence

import numpy as np

Predictions = Mapping[str, np.ndarray]


def finite_rows(*values: np.ndarray) -> np.ndarray:
    """Return the rows where every aligned (sample_count,) vector is finite."""
    is_finite = np.ones(len(values[0]), bool)
    for vector in values:
        is_finite &= np.isfinite(vector)
    return is_finite


def heads_of_kind(head_kinds: Sequence[str], kind: str) -> list[int]:
    """Return label column positions in the model's order."""
    return [index for index, head_kind in enumerate(head_kinds) if head_kind == kind]

===== FILE deep/s2/evaluation/slices.py =====
"""World, episode and event slices for evaluation."""

import numpy as np

from deep.data import episodes
from deep.data.bundles import Bundle
from deep.data.episodes import Data


def slice_masks(data: Data, bundle: Bundle) -> dict[str, np.ndarray]:
    """Return boolean (sample_count,) masks for world conditions and events."""
    worlds_by_episode = {
        episode_id: episodes.world_of(data, episode_id) for episode_id in np.unique(bundle.epi)
    }

    def world_field(field: str) -> np.ndarray:
        return np.array(
            [worlds_by_episode[episode_id].get(field, np.nan) for episode_id in bundle.epi]
        )

    sensor_errors, soft_soil, slope_deg, surface_friction = (
        world_field("errors_on"),
        world_field("soil_on"),
        np.abs(world_field("slope_deg")),
        world_field("surf_mu"),
    )
    speed_m_s = (
        np.abs(bundle.Y[:, bundle.guesses.index("vx")])
        if "vx" in bundle.guesses
        else np.full(len(bundle.epi), np.nan)
    )
    # Events: full-rate tags by name (labels.EVENT_NAMES); old bundles had slip and saturation in
    # columns 0 and 1.
    event_names = list(getattr(bundle, "event_names", None) or ["slip_seen", "sat_seen"])

    def event_column(event_name: str) -> np.ndarray:
        return (
            bundle.events[:, event_names.index(event_name)]
            if event_name in event_names
            else np.full(len(bundle.epi), np.nan)
        )

    has_slipped = np.zeros(len(bundle.epi), bool)
    has_saturated = np.zeros(len(bundle.epi), bool)
    for episode_id in np.unique(bundle.epi):
        rows = np.flatnonzero(bundle.epi == episode_id)
        has_slipped[rows] = np.maximum.accumulate(event_column("slip_seen")[rows] > 0.5)
        has_saturated[rows] = np.maximum.accumulate(event_column("sat_seen")[rows] > 0.5)
    time_to_fall_s = event_column("t_to_fall")  # NaN = never falls; < 0 after the first bad step
    age_s = (
        event_column("t_since_start")
        if "t_since_start" in event_names
        else np.asarray(bundle.t, float)
    )
    is_near_fall = np.isfinite(time_to_fall_s) & (time_to_fall_s >= 0) & (time_to_fall_s <= 1.0)
    # "No fall within 1 s" only where that second was seen: a fall more than 1 s away, or no fall
    # and >= 1 s of the episode still to come (the last kept row bounds the end). Censored ends and
    # old bundles go in neither slice.
    remaining_s = np.zeros(len(bundle.epi))
    for episode_id in np.unique(bundle.epi):
        rows = bundle.epi == episode_id
        remaining_s[rows] = age_s[rows].max() - age_s[rows]
    is_far_from_fall = (np.isfinite(time_to_fall_s) & (time_to_fall_s > 1.0)) | (
        np.isnan(time_to_fall_s) & ("t_to_fall" in event_names) & (remaining_s >= 1.0)
    )
    return {
        "age_0_1": age_s < 1,
        "age_1_3": (age_s >= 1) & (age_s < 3),
        "age_3_6": (age_s >= 3) & (age_s < 6),
        "age_6_12": age_s >= 6,
        "fall_within_1s": is_near_fall,
        "fall_not_within_1s": is_far_from_fall,
        "all": np.ones(len(bundle.epi), bool),
        "errors_on": sensor_errors > 0.5,
        "errors_off": sensor_errors < 0.5,
        "hard_ground": soft_soil < 0.5,
        "soft_ground": soft_soil > 0.5,
        "slope_lt5": slope_deg < 5,
        "slope_5_15": (slope_deg >= 5) & (slope_deg < 15),
        "slope_ge15": slope_deg >= 15,
        "mu_lt0.2": surface_friction < 0.2,
        "mu_0.2_0.6": (surface_friction >= 0.2) & (surface_friction < 0.6),
        "mu_ge0.6": surface_friction >= 0.6,
        "speed_lt2": speed_m_s < 2,
        "speed_2_5": (speed_m_s >= 2) & (speed_m_s < 5),
        "speed_ge5": speed_m_s >= 5,
        "first_second": age_s < 1.0,
        "after_first_second": age_s >= 1.0,
        "slip_seen": has_slipped,
        "slip_not_seen": ~has_slipped,
        "saturation_seen": has_saturated,
        "saturation_not_seen": ~has_saturated,
    }

===== FILE deep/standard_report/__init__.py =====
"""Reusable end-of-job tables for S2 training and validation."""

===== FILE deep/standard_report/__main__.py =====
"""Write standard S2 tables for a trainer run directory or a training job directory."""

import argparse
from pathlib import Path

from deep.standard_report.data_steps import DataStepOptions
from deep.standard_report.report import REPORT_STEPS, ReportOptions, report_source, write_report
from deep.standard_report.repredict import CheckpointOptions
from deep.standard_report.screen_head_groups import HEAD_GROUP_SETS
from deep.standard_report.state_norm import PERCENTILES
from deep.standard_report.step4 import ScoreOptions


def positive_int(text: str) -> int:
    """Parse a positive count."""
    count = int(text)
    if count < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return count


def parse_bases(pairs: list[str]) -> dict[str, str]:
    """Parse switch=base mappings, rejecting duplicate or malformed entries."""
    bases = {}
    for pair in pairs:
        switch, _, base = pair.partition("=")
        if not switch or not base or "=" in base or switch == base or switch in bases:
            raise ValueError(f"expected a unique switch=base mapping, got {pair!r}")
        bases[switch] = base
    return bases


def build_parser() -> argparse.ArgumentParser:
    """Return arguments shared by report users, including the available table steps."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="A run or job directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--data", type=Path, nargs="+", help="Pack, collect root or collect folders"
    )
    parser.add_argument("--split", type=Path)
    parser.add_argument("--steps", choices=REPORT_STEPS, nargs="+", default=REPORT_STEPS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch", type=positive_int, default=CheckpointOptions().batch_size)
    parser.add_argument("--workers", type=positive_int, default=1)
    parser.add_argument("--prior", type=Path, help="Independent train priors.csv for Step 4")
    parser.add_argument("--no-episode-audit", action="store_true")
    parser.add_argument("--state-percentiles", type=float, nargs="+", default=PERCENTILES)
    parser.add_argument("--pair", action="append", default=[], metavar="SWITCH=BASE")
    parser.add_argument("--head-groups", choices=HEAD_GROUP_SETS)
    parser.add_argument("--screen-summary", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Resolve report options and run the selected steps."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if (args.data is None) != (args.split is None):
        parser.error("--data and --split must be supplied together")
    if args.data is None and set(args.steps) - {"runs"}:
        parser.error("selected steps require --data and --split")
    try:
        bases = parse_bases(args.pair)
    except ValueError as error:
        parser.error(str(error))
    percentiles = tuple(args.state_percentiles)
    if any(not 0 <= value <= 100 for value in percentiles) or len(set(percentiles)) != len(
        percentiles
    ):
        parser.error("--state-percentiles must be distinct values between 0 and 100")
    source = report_source(tuple(args.data), args.split) if args.data else None
    options = ReportOptions(
        steps=tuple(args.steps),
        data=DataStepOptions(args.workers, not args.no_episode_audit),
        scoring=ScoreOptions(CheckpointOptions(args.device, args.batch), args.prior, percentiles),
        bases=bases,
        head_groups=HEAD_GROUP_SETS.get(args.head_groups),
        screen_summary=args.screen_summary,
    )
    write_report(args.folder, args.out, source, options)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

===== FILE deep/standard_report/baseline_scoring.py =====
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

===== FILE deep/standard_report/bootstrap.py =====
"""Episode resampling and ratio estimates for Step 4."""

import numpy as np

DRAWS = 1000


def weights(episode_count: int) -> np.ndarray:
    """Return (draw, episode) multiplicities for the shared paired draws."""
    generator = np.random.default_rng(812102)
    if not episode_count:
        return np.zeros((DRAWS, 0), np.float32)
    probabilities = np.full(episode_count, 1.0 / episode_count)
    return generator.multinomial(episode_count, probabilities, size=DRAWS).astype(np.float32)


def ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Divide where the denominator is positive, returning NaN elsewhere."""
    numerator, denominator = np.broadcast_arrays(numerator, denominator)
    return np.divide(
        numerator, denominator, out=np.full(numerator.shape, np.nan), where=denominator > 0
    )


def interval(draws: np.ndarray) -> tuple[float, float]:
    """Return a percentile interval over defined draws, or two NaNs."""
    finite = draws[np.isfinite(draws)]
    if not len(finite):
        return np.nan, np.nan
    lower, upper = np.quantile(finite, [0.025, 0.975])
    return float(lower), float(upper)


def interval_columns(draws: np.ndarray, name: str) -> dict[str, float]:
    """Return labeled interval bounds for a CSV row."""
    low, high = interval(draws)
    return {f"{name}_lo95": low, f"{name}_hi95": high}

===== FILE deep/standard_report/check_reference.py =====
r"""Rerun the standard report on the design reference cases and diff it with their CSVs.

Usage (one case or step per process keeps memory low)::

    python -m deep.standard_report.check_reference data --steps priors ridge \\
        --data /path/data_s2/s2_32k --folders s2_collect_5399_full \\
        --split split.json --reference out/smoke --out /tmp/check

Every numeric column the reference has is compared; the case fails when a
row count or a text cell differs, or when ``|a - b| / max(1, |b|)`` exceeds
the tolerance (default 1e-6). Exit code 1 on any failure.
"""

import argparse
import sys
from pathlib import Path

from deep.standard_report.csv_diff import DEFAULT_TOLERANCE, TableDiff, compare_tables
from deep.standard_report.data_steps import (
    DATA_STEP_TABLES,
    DATA_STEPS,
    DataStepOptions,
    run_data_steps,
)
from deep.standard_report.episode_source import EpisodeSource, SourceOptions, collect_folders
from deep.standard_report.reference_details import compare_archive, compare_diagnostics
from deep.standard_report.repredict import CheckpointOptions
from deep.standard_report.run_tables import write_run_tables
from deep.standard_report.screen_head_groups import HEAD_GROUP_SETS
from deep.standard_report.step4 import SCORE_TABLES, ScoreOptions, score_run

MAX_PRINTED_PROBLEMS = 5


def compare_folder(
    out_dir: Path,
    reference_dir: Path,
    table_names: list[str],
    ignored_columns: tuple[str, ...] = (),
) -> list[TableDiff]:
    """Diff each named table and flag a missing file on either side."""
    diffs = []
    for table_name in table_names:
        reference_path = reference_dir / table_name
        if not reference_path.exists():
            diffs.append(TableDiff(table_name, problems=["reference missing"]))
            continue
        produced_path = out_dir / table_name
        if not produced_path.exists():
            diffs.append(TableDiff(table_name, problems=["not produced"]))
            continue
        diffs.append(compare_tables(produced_path, reference_path, ignored_columns))
    return diffs


def check_runs(arguments: argparse.Namespace) -> list[TableDiff]:
    """Rebuild both run tables and compare all reference columns."""
    head_groups = HEAD_GROUP_SETS[arguments.head_groups]
    write_run_tables(
        arguments.runs,
        arguments.out,
        head_groups=head_groups,
        summary_path=arguments.screen_summary,
    )
    table_names = ["runs.csv", "head_gains.csv"]
    ignored_columns = tuple(arguments.ignore_columns)
    return compare_folder(arguments.out, arguments.reference, table_names, ignored_columns)


def print_diffs(diffs: list[TableDiff], tolerance: float) -> bool:
    """Print one line per table and return True when every table passes."""
    is_all_passing = bool(diffs)
    for diff in diffs:
        is_passing = diff.is_passing(tolerance)
        is_all_passing &= is_passing
        status = "pass" if is_passing else "FAIL"
        print(
            f"{status} {diff.name}: max_abs_diff={diff.max_abs_diff:.3e} "
            f"max_scaled_diff={diff.max_scaled_diff:.3e} problems={len(diff.problems)}"
        )
        for problem in diff.problems[:MAX_PRINTED_PROBLEMS]:
            print(f"    {problem}")
    if not diffs:
        print("FAIL: no reference table found to compare")
    return is_all_passing


def check_data(arguments: argparse.Namespace) -> list[TableDiff]:
    """Run the data steps on the reference folders and diff their tables."""
    folders = collect_folders(arguments.data, arguments.folders)
    source = EpisodeSource(SourceOptions(arguments.split, folders))
    options = DataStepOptions(worker_count=arguments.workers)
    run_data_steps(source, arguments.out, arguments.steps, options)
    table_names = [name for step in arguments.steps for name in DATA_STEP_TABLES[step]]
    return compare_folder(arguments.out, arguments.reference, table_names)


def check_step4(arguments: argparse.Namespace) -> list[TableDiff]:
    """Rerun checkpoint or saved-prediction scoring on the given reference case."""
    folders = collect_folders(arguments.data, arguments.folders)
    source = EpisodeSource(SourceOptions(arguments.split, folders))
    options = ScoreOptions(CheckpointOptions(arguments.device, arguments.batch), arguments.prior)
    score_run(arguments.run, arguments.out, source, options)
    tables = list(SCORE_TABLES[:3])
    if (arguments.reference / SCORE_TABLES[3]).exists():
        tables.append(SCORE_TABLES[3])
    diffs = compare_folder(arguments.out, arguments.reference, tables)
    for archive in sorted(arguments.reference.glob("*_episode_sums.npz")):
        diffs.append(compare_archive(arguments.out / archive.name, archive))
    summary = arguments.reference / "repredict_summary.json"
    if summary.is_file():
        diffs.append(compare_diagnostics(arguments.out / summary.name, summary))
    return diffs


def _data_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data", type=Path, required=True, help="Root with s2_collect_* folders")
    parser.add_argument("--folders", nargs="+", help="Collect folder names (default: all)")
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, help="Folder of reference CSVs")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1,), default=1)


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser with one sub-command per reference case."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    cases = parser.add_subparsers(dest="case", required=True)
    data = cases.add_parser("data", help="priors, label_stats and baselines")
    data.add_argument("--steps", nargs="+", choices=list(DATA_STEPS), default=list(DATA_STEPS))
    _data_arguments(data)
    data.set_defaults(check=check_data)
    runs = cases.add_parser("runs", help="runs.csv and head_gains.csv")
    runs.add_argument("--runs", type=Path, required=True, help="Run or job folder")
    runs.add_argument("--head-groups", choices=list(HEAD_GROUP_SETS), default="screen_812102")
    runs.add_argument("--screen-summary", type=Path, help="Screen summary, when saved elsewhere")
    runs.add_argument("--reference", type=Path, required=True, help="Folder of reference CSVs")
    runs.add_argument(
        "--ignore-columns",
        nargs="+",
        default=[],
        help="Reference columns to skip, e.g. tallies whose screen summary is not on disk",
    )
    runs.add_argument("--out", type=Path, required=True)
    runs.add_argument("--workers", type=int, choices=(1,), default=1)
    runs.set_defaults(check=check_runs)
    scores = cases.add_parser("step4", help="slices, events and event windows")
    _data_arguments(scores)
    scores.add_argument("--run", type=Path, required=True)
    scores.add_argument("--prior", type=Path, required=True)
    scores.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    scores.add_argument("--batch", type=int, default=16)
    scores.set_defaults(check=check_step4)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one reference case; return 0 when every table matches."""
    arguments = build_parser().parse_args(argv)
    diffs = arguments.check(arguments)
    return 0 if print_diffs(diffs, arguments.tolerance) else 1


if __name__ == "__main__":
    sys.exit(main())

===== FILE deep/standard_report/checkpoint_calibration.py =====
"""Stream the trainer's calibration report and verify final fit-subset gains."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from deep.s2.losses import prior_losses
from deep.training.accumulation import FIT_SUBSET_SEED
from deep.training.prediction import (
    CALIBRATION_FLOOR,
    PRED_SETS,
    SIGMA_FLOOR,
    Z_95,
    head_eval,
)
from deep.training.run_config import TRAIN

if TYPE_CHECKING:
    from deep.standard_report.episode_source import Episode
    from deep.standard_report.prediction_rows import HeadRows
    from deep.standard_report.repredict import CheckpointRun

FIT_SET = "val_fit"


def fit_keys(assignments: dict[str, str]) -> list[str]:
    """Select the same 64 ordered validation episodes as the trainer."""
    ordered = sorted(key for key, split in assignments.items() if split == FIT_SET)
    subset_size = TRAIN["fit_subset"]
    assert isinstance(subset_size, int)
    if len(ordered) <= subset_size:
        return ordered
    indices = np.random.default_rng(FIT_SUBSET_SEED).choice(
        len(ordered), subset_size, replace=False
    )
    return [ordered[index] for index in sorted(indices)]


def fit_totals(run: "CheckpointRun", episodes: list["Episode"]) -> np.ndarray:
    """Return model and prior loss sums and counts for the chosen keys."""
    if not episodes:
        return np.zeros((3, len(run.guesses)))
    ordered = sorted(episodes, key=lambda episode: episode.key)
    store = run.store(ordered)
    sums, counts = head_eval(
        run.model, store, np.arange(len(store)), run.done["precision"], chunk=run.batch_size(8)
    )
    run.model.eval()
    prior = prior_losses(run.prior.trainer_model(), store.Y_host[:-1])
    return np.stack(
        (sums.cpu().numpy(), np.nan_to_num(prior) * counts.cpu().numpy(), counts.cpu().numpy())
    )


def fit_gain(run: "CheckpointRun", totals: np.ndarray) -> dict[str, float | None]:
    """Compute uncalibrated head gains from the trainer's fit-subset totals."""
    net, prior, counts = totals
    gain = (net - prior) / np.maximum(counts, 1)
    gain[counts == 0] = np.nan
    names = run.gaussian_heads + run.bernoulli_heads
    return {
        head: float(value) if np.isfinite(value) else None
        for head, value in zip(names, gain, strict=True)
    }


def _gaussian_totals(rows: "HeadRows", run: "CheckpointRun", sigma: np.ndarray) -> np.ndarray:
    values = rows.values[:, run.gauss].astype(np.float64)
    valid = np.isfinite(values)
    z = (values - rows.mean) / np.maximum(sigma, SIGMA_FLOOR)
    return np.stack(
        (
            valid.sum(0),
            np.where(valid, z**2, 0).sum(0),
            (np.abs(z) <= 1).sum(0),
            (np.abs(z) <= Z_95).sum(0),
        )
    )


def _head_report(
    sums: np.ndarray, names: list[str], measures: tuple[str, ...]
) -> dict[str, dict[str, float | int | None]]:
    return {
        head: {
            "rows": int(count),
            **{
                name: float(total / count) if count else None
                for name, total in zip(measures, totals, strict=True)
            },
        }
        for head, (count, *totals) in zip(names, sums.T, strict=True)
    }


@dataclass
class Calibration:
    """Finite counts and additive moments for the trainer's report."""

    run: "CheckpointRun"

    def __post_init__(self) -> None:
        """Allocate row counts and per-head moments for each set."""
        self.fit = np.zeros((4, len(self.run.gauss)))
        self.sets = {
            split: {
                "before": np.zeros_like(self.fit),
                "after": np.zeros_like(self.fit),
                "bern": np.zeros((3, len(self.run.bern))),
            }
            for split in PRED_SETS
        }

    def add(self, rows: "HeadRows") -> None:
        """Accumulate float64 reductions with the trainer's physical sigma floor."""
        before = _gaussian_totals(rows, self.run, rows.raw_sigma)
        if rows.episode.set_name == FIT_SET:
            self.fit += before
            return
        sums = self.sets[rows.episode.set_name]
        sums["before"] += before
        sums["after"] += _gaussian_totals(rows, self.run, rows.sigma)
        bernoulli = rows.values[:, self.run.bern]
        valid = np.isfinite(bernoulli)
        sums["bern"] += np.stack(
            (valid.sum(0), np.where(valid, rows.probability, 0).sum(0), np.nansum(bernoulli, 0))
        )

    def snapshot(self) -> dict[str, Any]:
        """Return JSON-ready totals for a bounded folder shard."""
        return {
            "fit": self.fit.tolist(),
            "sets": {
                split: {phase: total.tolist() for phase, total in sums.items()}
                for split, sums in self.sets.items()
            },
        }

    def merge(self, snapshot: dict) -> None:
        """Add totals from a disjoint folder shard."""
        self.fit += np.asarray(snapshot["fit"])
        for split, sums in self.sets.items():
            for phase in sums:
                sums[phase] += np.asarray(snapshot["sets"][split][phase])

    def report(self) -> dict[str, Any]:
        """Return a report with the same shape as calibration.json."""
        count, squared, *_ = self.fit
        scales = np.sqrt(np.divide(squared, count, out=np.ones_like(squared), where=count > 0))
        scales = np.maximum(np.nan_to_num(scales, nan=1.0), CALIBRATION_FLOOR)
        sets = {}
        for split, sums in self.sets.items():
            sets[split] = {
                phase: _head_report(
                    sums[phase], self.run.gaussian_heads, ("mean_z2", "cover_1s", "cover_95")
                )
                for phase in ("before", "after")
            }
            sets[split]["bern"] = _head_report(
                sums["bern"], self.run.bernoulli_heads, ("mean_p", "rate")
            )
        return {
            "fit_set": FIT_SET,
            "c_k": dict(zip(self.run.gaussian_heads, scales.tolist(), strict=True)),
            "sets": sets,
        }


def compare(
    actual: dict, expected: dict, *, gain: bool = False
) -> tuple[dict[str, Any], list[str]]:
    """Report the largest absolute difference and paths outside tolerances."""
    biggest: dict[str, Any] = {"absolute_difference": 0.0, "field": None}
    mismatches = []
    pending = [("", actual, expected)]
    while pending:
        field, observed, stored = pending.pop()
        if isinstance(stored, dict):
            if observed.keys() != stored.keys():
                mismatches.append(f"{field}: keys differ")
            pending.extend(
                (f"{field}/{key}", observed[key], stored[key])
                for key in observed.keys() & stored.keys()
            )
        elif isinstance(stored, float) and observed is not None:
            difference = abs(observed - stored)
            if difference > biggest["absolute_difference"]:
                biggest = {
                    "absolute_difference": difference,
                    "field": field,
                    "local": observed,
                    "stored": stored,
                }
            tolerance = 2e-5 if gain else 1e-5
            if not np.isfinite(difference) or difference > tolerance:
                mismatches.append(f"{field}: local {observed}, stored {stored}")
        elif observed != stored:
            mismatches.append(f"{field}: local {observed}, stored {stored}")
    return biggest, sorted(mismatches)

===== FILE deep/standard_report/checkpoint_scoring.py =====
"""Stream legacy checkpoint rows and verify trainer calibration and fit gain."""

from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np

from deep.standard_report.checkpoint_calibration import (
    Calibration,
    compare,
    fit_gain,
    fit_keys,
    fit_totals,
)
from deep.standard_report.episode_source import FIT_SET, Episode, EpisodeSource
from deep.standard_report.prediction_rows import HeadRows
from deep.standard_report.repredict import CheckpointRun, batches
from deep.training.prediction import PRED_SETS

VALIDATION_SETS = (FIT_SET, *PRED_SETS)


@dataclass
class CheckpointScoring:
    """Hold only fit-subset episodes and additive validation statistics."""

    source: EpisodeSource
    checkpoint: CheckpointRun
    counts: dict = field(init=False)
    diagnostics: dict = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        """Initialize observed validation counts."""
        self.counts = {name: {"episodes": 0, "rows": 0} for name in VALIDATION_SETS}

    def rows(self, missing_sets: set[str]) -> Iterator[HeadRows]:
        """Feed requested scored sets and compute the checkpoint diagnostics."""
        run = self.checkpoint
        calibration = Calibration(run)
        selected = set(fit_keys(self.source.manifest["set_of"]))
        subset = []
        size = run.batch_size(run.options.batch_size)
        for batch_index, batch in enumerate(batches(self.source.episodes(VALIDATION_SETS), size)):
            if batch_index == 0:
                run.verify_forward(batch[:4])
            subset.extend(_fit_episode(episode) for episode in batch if episode.key in selected)
            should_score = any(episode.set_name in missing_sets for episode in batch)
            for rows in run.predict(batch, is_scoring=should_score):
                split = rows.episode.set_name
                self.counts[split]["episodes"] += 1
                self.counts[split]["rows"] += len(rows.ticks)
                calibration.add(rows)
                if split in missing_sets:
                    yield rows
        self._finish(calibration, subset, selected)

    def _finish(self, calibration: Calibration, subset: list[Episode], keys: set[str]) -> None:
        run = self.checkpoint
        totals = fit_totals(run, subset)
        local = calibration.report()
        self.diagnostics = {
            "counts": self.counts,
            "calibration": local,
            "fit_gain": fit_gain(run, totals),
            "fit_totals": totals.tolist(),
            "fit_keys": [episode.key for episode in subset],
        }
        if self.source.is_full:
            if keys != {episode.key for episode in subset}:
                raise ValueError(f"{run.name}: could not recover the trainer's fit subset")
            self._verify(local)
        else:
            self.diagnostics["comparisons"] = {"status": "partial split"}

    def _verify(self, calibration: dict) -> None:
        run = self.checkpoint
        comparisons = {}
        comparisons["calibration"], errors = compare(calibration, run.calibration)
        if errors:
            raise ValueError(f"{run.name}: calibration mismatch: {errors[:10]}")
        if run.last_metrics["update"] == run.done["updates"]:
            comparisons["fit_gain"], errors = compare(
                self.diagnostics["fit_gain"], run.last_metrics["head_gain"], gain=True
            )
            if errors:
                raise ValueError(f"{run.name}: fit gain mismatch: {errors[:10]}")
        else:
            comparisons["fit_gain"] = {"status": "last metrics update differs from checkpoint"}
        self.diagnostics["comparisons"] = comparisons


def _fit_episode(episode: Episode) -> Episode:
    """Detach retained frame and label arrays from the source shard."""
    from dataclasses import replace  # noqa: PLC0415

    raw = {**episode.raw}
    for name in ("seen", "truth"):
        raw[name] = np.array(raw[name], copy=True)
    return replace(episode, raw=raw)

===== FILE deep/standard_report/csv_diff.py =====
"""Compare two CSV tables cell by cell: text cells exactly, numeric cells by a tolerance."""

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_TOLERANCE = 1e-6
COUNT_COLUMNS = {
    "n",
    "updates",
    "weights",
    "best_at_update",
    "blowup_episodes_dropped",
    "seed",
    "finite_labels",
    "val_fit_n",
    "val_fit_finite_labels",
    "defined_draws",
    "seeds_present",
}


@dataclass
class TableDiff:
    """Result of comparing one produced table with its reference.

    Attributes
    ----------
    name : str
        Table file name.
    max_abs_diff : float
        Largest absolute difference over numeric cells (0 when none differ).
    max_scaled_diff : float
        Largest ``|a - b| / max(1, |b|)``; the pass test uses this, so the
        tolerance is absolute near zero and relative for large values.
    problems : list of str
        Structural mismatches (missing columns, row counts, text cells).
    """

    name: str
    max_abs_diff: float = 0.0
    max_scaled_diff: float = 0.0
    problems: list[str] = field(default_factory=list)

    def is_passing(self, tolerance: float = DEFAULT_TOLERANCE) -> bool:
        """Return True when the structure matches and every numeric cell is within tolerance."""
        return not self.problems and self.max_scaled_diff <= tolerance


def read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read a CSV into its header and rows of raw strings."""
    with path.open(encoding="utf-8", newline="") as table_file:
        reader = csv.DictReader(table_file)
        return list(reader.fieldnames or []), list(reader)


def parse_number(text: str) -> float | None:
    """Return the cell as a float, NaN for an empty cell, or None when it is text."""
    if text == "":
        return math.nan
    try:
        return float(text)
    except ValueError:
        return None


def compare_cell(
    diff: TableDiff, location: str, produced: str, reference: str, *, is_exact: bool = False
) -> None:
    """Update ``diff`` with one cell pair."""
    produced_value, reference_value = parse_number(produced), parse_number(reference)
    if produced_value is None or reference_value is None:
        if produced != reference:
            diff.problems.append(f"{location}: {produced!r} != {reference!r}")
        return
    if math.isnan(produced_value) or math.isnan(reference_value):
        if math.isnan(produced_value) != math.isnan(reference_value):
            diff.problems.append(f"{location}: {produced!r} != {reference!r} (missing value)")
        return
    if math.isinf(produced_value) or math.isinf(reference_value):
        if produced_value != reference_value:
            diff.problems.append(f"{location}: {produced!r} != {reference!r}")
        return
    abs_diff = abs(produced_value - reference_value)
    if is_exact and abs_diff:
        diff.problems.append(f"{location}: {produced!r} != {reference!r} (exact count)")
    diff.max_abs_diff = max(diff.max_abs_diff, abs_diff)
    diff.max_scaled_diff = max(diff.max_scaled_diff, abs_diff / max(1.0, abs(reference_value)))


def compare_tables(
    produced_path: Path, reference_path: Path, ignored_columns: tuple[str, ...] = ()
) -> TableDiff:
    """Compare a produced CSV with its reference, row by row in file order.

    Only the reference's columns are compared, so a port may add columns;
    ``ignored_columns`` are skipped (for inputs the reference case lacks).
    """
    diff = TableDiff(reference_path.name)
    produced_header, produced_rows = read_rows(produced_path)
    reference_header, reference_rows = read_rows(reference_path)
    reference_header = [name for name in reference_header if name not in ignored_columns]
    missing = [name for name in reference_header if name not in produced_header]
    if missing:
        diff.problems.append(f"missing columns {missing}")
    if len(produced_rows) != len(reference_rows):
        diff.problems.append(f"row count {len(produced_rows)} != {len(reference_rows)}")
    shared_columns = [name for name in reference_header if name in produced_header]
    count_columns = {
        name
        for name in shared_columns
        if name in COUNT_COLUMNS
        or name.startswith("n_")
        or name.endswith(("_count", "_ticks", "_better", "_tie", "_worse"))
    }
    for row_index, (produced, reference) in enumerate(
        zip(produced_rows, reference_rows, strict=False)
    ):
        for column in shared_columns:
            location = f"row {row_index} {column}"
            compare_cell(
                diff,
                location,
                produced[column] or "",
                reference[column] or "",
                is_exact=column in count_columns,
            )
    return diff

===== FILE deep/standard_report/data_steps.py =====
"""The report steps that read only collect data and the split (no run folder).

Ridge is the heavy step: it holds one float64 Gram matrix per mask group per
worker plus a memory-mapped logistic sample of at most 300,000 rows.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from deep.standard_report.episode_source import EpisodeSource
from deep.standard_report.hand_stores import write_hand_stores
from deep.standard_report.kinematic import write_kinematic
from deep.standard_report.label_stats import write_label_stats
from deep.standard_report.priors import write_priors
from deep.standard_report.ridge import write_ridge


@dataclass(frozen=True)
class DataStepOptions:
    """Options shared by the data steps.

    Attributes
    ----------
    worker_count : int
        Spawned processes for the ridge Gram accumulation.
    has_episode_table : bool
        Also write label_stats_episodes.csv (one row per episode).
    """

    worker_count: int = 4
    has_episode_table: bool = True


def _priors(source: EpisodeSource, out_dir: Path, options: DataStepOptions) -> None:
    write_priors(source, out_dir)


def _label_stats(source: EpisodeSource, out_dir: Path, options: DataStepOptions) -> None:
    write_label_stats(source, out_dir, include_episodes=options.has_episode_table)


def _kinematic(source: EpisodeSource, out_dir: Path, options: DataStepOptions) -> None:
    write_kinematic(source, out_dir)


def _hand_stores(source: EpisodeSource, out_dir: Path, options: DataStepOptions) -> None:
    write_hand_stores(source, out_dir)


def _ridge(source: EpisodeSource, out_dir: Path, options: DataStepOptions) -> None:
    write_ridge(source, out_dir, worker_count=options.worker_count)


DataStep = Callable[[EpisodeSource, Path, DataStepOptions], None]

DATA_STEPS: dict[str, DataStep] = {
    "priors": _priors,
    "label_stats": _label_stats,
    "kinematic": _kinematic,
    "hand_stores": _hand_stores,
    "ridge": _ridge,
}

# Table files each data step writes, used by check_reference to know what to diff.
DATA_STEP_TABLES: dict[str, tuple[str, ...]] = {
    "priors": ("priors.csv",),
    "label_stats": ("label_stats.csv", "label_stats_episodes.csv"),
    "kinematic": ("kinematic_baselines.csv",),
    "hand_stores": ("hand_stores.csv",),
    "ridge": ("ridge_baseline.csv",),
}


def run_data_steps(
    source: EpisodeSource, out_dir: Path, step_names: list[str], options: DataStepOptions
) -> None:
    """Run the named data steps in the given order, writing their tables into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for step_name in step_names:
        DATA_STEPS[step_name](source, out_dir, options)
