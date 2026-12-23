"""Stream the trainer's calibration report and verify final fit-subset gains."""

import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from deep.s2.losses import prior_losses
from deep.s2.networks.config import LOG_SIGMA_RANGE
from deep.s2.sigma_floors import logsig_lo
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


def _trainer_prior_model(run: "CheckpointRun") -> Any:  # noqa: ANN401 (PriorModel)
    prior_model = run.prior.trainer_model()
    if run.heads.spike is not None or run.heads.quantile is not None:
        # A shallow copy keeps run.model unchanged (REPORTS Q14: which scalers the prior uses).
        prior_model = copy.copy(run.model)
        prior_model.base_rate = run.prior.scalers.base_rate
    return prior_model


def fit_totals_by_prior(
    run: "CheckpointRun", episodes: list["Episode"], *, is_independent_prior: bool = False
) -> dict[str, np.ndarray]:
    """Return model / prior loss sums and counts per prior, sharing one forward pass.

    Key ``"trainer"`` is the trainer's convention; with ``is_independent_prior``
    also ``"independent"`` (every scaler from the ``--prior`` record, Q14).
    """
    names = ("trainer", "independent") if is_independent_prior else ("trainer",)
    if not episodes:
        return {name: np.zeros((3, len(run.guesses))) for name in names}
    ordered = sorted(episodes, key=lambda episode: episode.key)
    store = run.store(ordered)
    sums, counts = head_eval(
        run.model, store, np.arange(len(store)), run.done["precision"], chunk=run.batch_size(8)
    )
    run.model.eval()
    sums_host, counts_host = sums.cpu().numpy(), counts.cpu().numpy()
    prior_models = {"trainer": _trainer_prior_model(run)}
    if is_independent_prior:
        from deep.standard_report.independent_prior import (  # noqa: PLC0415
            independent_prior_model,
        )

        prior_models["independent"] = independent_prior_model(run)
    return {
        name: np.stack(
            (
                sums_host,
                np.nan_to_num(prior_losses(model, store.Y_host[:-1])) * counts_host,
                counts_host,
            )
        )
        for name, model in prior_models.items()
    }


def fit_totals(run: "CheckpointRun", episodes: list["Episode"]) -> np.ndarray:
    """Return model and prior loss sums and counts for the chosen keys."""
    return fit_totals_by_prior(run, episodes)["trainer"]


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


def physical_sigma_floor(model: Any) -> np.ndarray:  # noqa: ANN401 (a loaded S2 guesser)
    """Return the trainer's sigma floor per Gaussian head, float (gauss_count,), label units."""
    bound = logsig_lo(model)
    deviations = model.sc.y_s[model.gauss_indices]
    return (
        (deviations * (np.exp(LOG_SIGMA_RANGE[0]) if bound is None else bound.exp()))
        .detach()
        .cpu()
        .numpy()
    )


def sigma_floor_counts(values: np.ndarray, sigma: np.ndarray, floor: np.ndarray) -> np.ndarray:
    """Return valid counts and counts within 1% of each physical sigma floor."""
    valid = np.isfinite(values) & np.isfinite(sigma)
    at_floor = np.abs(sigma - floor) <= 0.01 * floor
    return np.stack((valid.sum(0), (valid & at_floor).sum(0)))


@dataclass
class Calibration:
    """Finite counts and additive moments for the trainer's report."""

    run: "CheckpointRun"
    is_floor_counted: bool = False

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

        model = getattr(self.run, "model", None)
        self.floor = None if model is None else physical_sigma_floor(model)
        self.floor_totals = {
            split: np.zeros((2, len(self.run.gauss))) for split in (FIT_SET, *PRED_SETS)
        }

    def floor_report(self) -> dict:
        """Summarize pre-calibration floor occupancy for each scoring set."""
        if self.floor is None:
            return {}
        return {
            split: {
                name: {
                    "floor_physical": float(floor),
                    "rows": int(count),
                    "share_within_one_percent": float(near / count) if count else None,
                }
                for name, floor, (count, near) in zip(
                    self.run.gaussian_heads, self.floor, totals.T, strict=True
                )
            }
            for split, totals in self.floor_totals.items()
        }

    def add(self, rows: "HeadRows") -> None:
        """Accumulate float64 reductions with the trainer's physical sigma floor."""
        if self.is_floor_counted and self.floor is not None:
            self.floor_totals[rows.episode.set_name] += sigma_floor_counts(
                rows.values[:, self.run.gauss], rows.raw_sigma, self.floor
            )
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
        snapshot = {
            "fit": self.fit.tolist(),
            "sets": {
                split: {phase: total.tolist() for phase, total in sums.items()}
                for split, sums in self.sets.items()
            },
        }
        if self.is_floor_counted:
            snapshot["floor_totals"] = {
                split: totals.tolist() for split, totals in self.floor_totals.items()
            }
        return snapshot

    def merge(self, snapshot: dict) -> None:
        """Add totals from a disjoint folder shard."""
        self.fit += np.asarray(snapshot["fit"])
        for split, totals in snapshot.get("floor_totals", {}).items():
            self.floor_totals[split] += np.asarray(totals)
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
