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
