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
