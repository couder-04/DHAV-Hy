"""The dry run's fake trainer (contract C signature): run dirs with predictions, metrics, DONE.json.

A run's quality is a stable number per arm with a little seed jitter; its predictions are drawn
from a generator seeded by seed and arm, so every dry run writes the same numbers.
"""

import hashlib
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from deep.jobs.graph.rules_loader import sha256_file

DRY_HEADS_PER_GROUP = 2
TICK_S = 0.4  # 30 ticks span 12 s: every time bin gets rows
SLIP_AFTER_S = 4.0
METRIC_ROWS = 10
BASE_UPS = 100.0
EVENT_NAMES = ["t_since_start", "slip_seen", "sat_seen", "t_to_fall"]


def heads_of(rules: dict[str, Any]) -> list[str]:
    """Return the dry heads: the first two of each guess group."""
    return [
        head for heads in rules["guess_groups"].values() for head in heads[:DRY_HEADS_PER_GROUP]
    ]


def kind_of(head: str) -> str:
    """Return "gauss" or "bern" for a head (unknown heads are Gaussian)."""
    from deep.s2 import targets  # noqa: PLC0415 - the head table loads only in the dry run

    target = targets.HEAD_BY_NAME.get(head)
    return target.kind if target is not None else "gauss"


def arm_hash(arm: str, hex_digits: int) -> int:
    """Return the first hex digits of the arm name's SHA-256 as an integer."""
    return int(hashlib.sha256(arm.encode()).hexdigest()[:hex_digits], 16)


def quality(arm: str, seed: int, variant: str) -> float:
    """Return how good the fake run is: a stable number per arm (0.3-0.8), a little seed jitter.

    Oracle runs are near 1, shuffled ones 0.
    """
    if variant == "oracle":
        return 0.995
    if variant == "shuffle":
        return 0.0
    arm_share = arm_hash(arm, 6) / 0xFFFFFF
    return 0.3 + 0.5 * arm_share + 0.02 * math.sin(seed + 1)


def fake_predictions(
    heads: list[str], kinds: list[str], run_quality: float, generator: np.random.Generator,
    shape: tuple[int, int],
) -> dict[str, np.ndarray]:  # fmt: skip
    """Return contract-(a) val_pred arrays for (episodes, ticks) rows of a run of this quality.

    Gaussian heads are calibrated: mu = E[y | y + c n] = q^2 (y + c n) with c = s / q, so y - mu
    has sd s = sqrt(1 - q^2). The random draws keep their order (two per head).
    """
    episode_count, tick_count = shape
    row_count = episode_count * tick_count
    episodes = np.repeat(np.arange(episode_count), tick_count).astype(np.int64)
    ticks = np.tile(np.arange(tick_count), episode_count).astype(np.int64)
    time_s = ticks * TICK_S
    truth = np.zeros((row_count, len(heads)), np.float32)
    means, sigmas, probabilities = [], [], []
    q = run_quality
    residual_sd = math.sqrt(max(1 - q * q, 1e-4))
    for index, kind in enumerate(kinds):
        if kind == "gauss":
            values = generator.normal(size=row_count)
            truth[:, index] = values
            means.append(
                q * q * (values + residual_sd / q * generator.normal(size=row_count))
                if q > 0
                else 0.01 * generator.normal(size=row_count)
            )
            sigmas.append(np.full(row_count, residual_sd))
        else:
            values = (generator.random(row_count) < 0.3).astype(np.float64)
            truth[:, index] = values
            noise = 0.05 * (q > 0) * generator.normal(size=row_count)
            probabilities.append(np.clip(0.3 + q * (values - 0.3) * 0.9 + noise, 0.01, 0.99))
    slip = (time_s > SLIP_AFTER_S).astype(np.float32)
    events = np.stack([time_s, slip, np.zeros(row_count), np.full(row_count, np.nan)], 1)

    def stacked(columns: list[np.ndarray]) -> np.ndarray:
        if not columns:
            return np.zeros((row_count, 0), np.float32)
        return np.stack(columns, 1).astype(np.float32)

    return {
        "epi": episodes, "tick": ticks, "t": time_s.astype(np.float64),
        "guesses": np.array(heads), "kinds": np.array(kinds), "Y": truth,
        "mu": stacked(means), "sigma": stacked(sigmas), "p": stacked(probabilities),
        "events": events.astype(np.float32), "event_names": np.array(EVENT_NAMES),
    }  # fmt: skip


@dataclass(frozen=True)
class FakeRun:
    """One fake run: updates done, quality (0-1), the config's lr, the arm's cost factor."""

    updates: int
    quality: float
    learning_rate: float
    arm_cost: float


def write_metrics(out_dir: Path, run: FakeRun, heads: list[str]) -> None:
    """Write 10 metrics.jsonl rows whose loss falls with the run quality."""
    q, updates = run.quality, run.updates
    with open(out_dir / "metrics.jsonl", "w") as file:
        for index in range(METRIC_ROWS):
            row = {
                "update": int(updates * (index + 1) / METRIC_ROWS),
                "loss": 2.0 - q * index / 9,
                "loss_parts": {"gauss": 1.5 - q * index / 9, "bern": 0.5},
                "gain": {head: q * index / 9 for head in heads[:4]},
                "lr": run.learning_rate,
                "grad_norm": 1.0 / (index + 1),
                "ups": BASE_UPS / run.arm_cost,
            }
            file.write(json.dumps(row) + "\n")


def fake_done(run: FakeRun, ups: float, checkpoint: Path) -> dict[str, Any]:
    """Return the DONE.json record of a fake run (contract C fields)."""
    q, updates = run.quality, run.updates
    return {
        "status": "done",
        "updates": updates,
        "supervised_ticks": updates * 8 * 600,
        "batch_episodes": 8,
        "h5": False,
        "loss_first": 2.0,
        "loss_last": 2.0 - q,
        "finite": True,
        "val_fit_loss": 1.0 + 0.1 * (math.log10(float(run.learning_rate)) + 3) ** 2 - 0.1 * q,
        "ups": ups,
        "parity_max": 1e-6,
        "overfit_gap": 0.01,
        "checkpoint": "checkpoint.pt",
        "checkpoint_sha256": sha256_file(checkpoint),
        "probe": {
            "rmse_4s": 0.25 - 0.2 * q,
            "rmse_8s": 0.3 - 0.2 * q,
            "nopulse_mu": 0.0,
            "nopulse_sigma": 1.0,
        },
    }


def make_trainer(
    rules: dict[str, Any], sleep_per_update_s: float = 2e-4, episode_count: int = 40,
    tick_count: int = 30,
) -> Callable:  # fmt: skip
    """Return a function with the contract C signature that writes a valid run dir.

    It sleeps updates x arm cost x sleep_per_update_s; its reported speed drops with the runs it
    shares the process with (busy count), as packed runs do.
    """
    heads = heads_of(rules)
    kinds = [kind_of(head) for head in heads]
    arm_costs = rules["arm_cost"]

    def train_run(config: dict, data_view: object, out_dir: str | Path, device: str,
                  stream: object = None) -> Path:  # fmt: skip
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        arm, seed, variant = config["arch"], int(config["seed"]), config["variant"]
        fraction = config.get("frac", 1.0) if variant == "curve" else 1.0
        updates = int(config["updates"] * fraction)
        busy = getattr(train_run, "busy", 0)
        train_run.busy = busy + 1
        arm_cost = arm_costs.get(arm, 1.0)
        try:
            time.sleep(updates * float(arm_cost) * sleep_per_update_s)
        finally:
            train_run.busy -= 1
        run_quality = quality(arm, seed, variant)
        generator = np.random.default_rng(seed * 1000 + arm_hash(arm, 4))
        predictions = fake_predictions(
            heads, kinds, run_quality, generator, (episode_count, tick_count)
        )
        np.savez_compressed(out / "val_pred.npz", **predictions)
        run = FakeRun(updates, run_quality, config["lr"], arm_cost)
        write_metrics(out, run, heads)
        checkpoint = out / "checkpoint.pt"
        checkpoint.write_bytes(json.dumps(config, sort_keys=True).encode())
        ups = BASE_UPS / arm_cost / max(1, busy * 0.3 + 1)
        done = fake_done(run, ups, checkpoint)
        with open(out / "DONE.json", "w") as file:
            json.dump(done, file, indent=1)
        return out

    train_run.busy = 0
    return train_run
