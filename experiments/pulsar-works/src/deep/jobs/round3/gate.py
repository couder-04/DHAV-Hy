"""Evaluate a completed Step 0 check from the trainer's validation history."""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MIN_BEST_FRACTION = 0.70
MAX_REGRESSION_NATS = 0.1
REQUIRED_IMPROVEMENTS = ("payload", "stickiness")


@dataclass(frozen=True)
class BestTiming:
    """The best update's fraction of the cap and the early-stop update, if any."""

    best_update: int | None
    best_fraction: float | None
    stopped_early_at: int | None

    @property
    def passed(self) -> bool:
        """Return whether the best was late enough or followed by early stopping."""
        return (self.best_fraction is not None and self.best_fraction > MIN_BEST_FRACTION) or (
            self.best_update is not None
            and self.stopped_early_at is not None
            and self.best_update < self.stopped_early_at
        )


@dataclass(frozen=True)
class Criterion:
    """An observed gate value and its decision."""

    value: object
    passed: bool


@dataclass(frozen=True)
class GateResult:
    """Each criterion and the overall decision for one check run."""

    timing: Criterion
    regression_nats: Criterion
    gains_nats: Criterion
    finite_head_losses: Criterion
    final_metrics_no_nan: Criterion
    passed: bool


def read_object(path: Path) -> dict[str, Any]:
    """Read a JSON object, returning an empty object if the file is absent."""
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def metric_rows(run_dir: Path) -> list[dict[str, Any]]:
    """Read update records; a partial final line is invalid for the gate."""
    path = run_dir / "metrics.jsonl"
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def finite_number(value: object) -> float | None:
    """Return a finite scalar, treating undefined trainer metrics as missing."""
    return float(value) if type(value) in (int, float) and math.isfinite(value) else None


def best_timing(done: dict, final: dict) -> BestTiming:
    """Read summary fields with a cap-based fallback for earlier trainer records."""
    best_update = done.get("best_update", (done.get("best_val_fit") or {}).get("update"))
    best_fraction = finite_number(done.get("best_fraction"))
    cap = final.get("of")
    if best_fraction is None and best_update is not None and cap:
        best_fraction = best_update / cap
    return BestTiming(best_update, best_fraction, done.get("stopped_early_at"))


def _has_nan(value: object) -> bool:
    if isinstance(value, dict):
        return any(_has_nan(item) for item in value.values())
    if isinstance(value, list):
        return any(_has_nan(item) for item in value)
    return isinstance(value, float) and math.isnan(value)


def _head_criteria(done: dict, best: dict) -> tuple[Criterion, Criterion]:
    gains = best.get("head_gain") or {}
    required = {name: finite_number(gains.get(name)) for name in REQUIRED_IMPROVEMENTS}
    gain_check = Criterion(
        required, all(value is not None and value < 0 for value in required.values())
    )
    # In the original logger, finite gain certifies finite loss and prior.
    # Prefer raw loss if the trainer provides it alongside the gain.
    losses = best.get("head_loss", gains)
    expected = done.get("guesses") or list(losses)
    invalid = sorted(
        name for name in set(expected) | set(losses) if finite_number(losses.get(name)) is None
    )
    return gain_check, Criterion(invalid, bool(expected) and not invalid)


def evaluate_gate(run_dir: Path) -> GateResult:
    """Evaluate all five criteria using the metric row at the saved best update."""
    done = read_object(run_dir / "DONE.json")
    done.update(read_object(run_dir / "summary.json"))
    try:
        rows = metric_rows(run_dir)
    except json.JSONDecodeError:
        rows = []
    final = rows[-1] if rows else {}
    timing = best_timing(done, final)
    best = next((row for row in reversed(rows) if row.get("update") == timing.best_update), {})
    final_score = finite_number(final.get("val_fit_score"))
    best_score = finite_number(best.get("val_fit_score"))
    regression_nats = (
        None if final_score is None or best_score is None else final_score - best_score
    )
    gain_check, loss_check = _head_criteria(done, best)
    criteria = (
        Criterion(vars(timing), timing.passed),
        Criterion(
            regression_nats,
            regression_nats is not None and regression_nats <= MAX_REGRESSION_NATS + 1e-12,
        ),
        gain_check,
        loss_check,
        Criterion(_has_nan(final) if final else None, bool(final) and not _has_nan(final)),
    )
    return GateResult(*criteria, passed=all(criterion.passed for criterion in criteria))
