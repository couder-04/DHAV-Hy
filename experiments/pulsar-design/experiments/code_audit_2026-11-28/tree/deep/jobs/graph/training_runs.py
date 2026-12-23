"""The trainer adapter (contract C): one run config, the LR rule, a resumable training call."""

import contextlib
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from deep.jobs.graph.context import GraphContext
from deep.jobs.graph.rules_loader import family_of
from deep.jobs.graph.task_model import NotWired, key
from deep.jobs.scheduling.call import Call
from deep.training.run_config import config_for_hash

# DONE.json keys the job reads (contract C run dir); missing ones fail only the rule that reads them
DONE_FIELDS = {
    "status": "'done' when training ended normally",
    "updates": "updates done (N6)",
    "supervised_ticks": "label ticks seen in training (N6)",
    "batch_episodes": "logical batch in whole episodes (8)",
    "h5": "next-frame head on (must be false)",
    "loss_first": "train loss at the first log step",
    "loss_last": "train loss at the end",
    "finite": "no NaN/inf",
    "val_fit_loss": "loss on val_fit at the end (LR rule, bf16 branch)",
    "ups": "updates per second",
    "parity_max": "max |stream - batch| on real val episodes (S1A; arms in parity_exempt skip it)",
    "overfit_gap": "K3: train loss minus its floor estimate",
    "checkpoint": "relative path of the final checkpoint",
    "checkpoint_sha256": "its SHA-256",
    "probe": "K4: {rmse_4s, rmse_8s, nopulse_mu, nopulse_sigma}",
}
# Variants that train for rules["smoke_updates"] instead of rules["updates"].
SMOKE_VARIANTS = (
    "smoke",
    "lr",
    "bf16",
    "oracle",
    "shuffle",
    "overfit50",
    "probe",
    "pk",
    "synthetic",
)
CONFIG_SHA_CHARS = 16


def train_config(
    ctx: GraphContext, arm: str, seed: int, variant: str, **overrides: object
) -> dict[str, Any]:
    """Return one run's config: the same sampler, batch, updates and schedule for every arm (N6).

    Callers pass seed and variant as literal positional arguments; deep.experiments.controls reads
    them from the adapter source.
    """
    rules = ctx.rules
    family = family_of(rules, arm)
    learning_rate = lr_of_family(ctx, family) or rules["lr"]["default"]
    is_smoke = variant in SMOKE_VARIANTS
    config = {
        "arch": arm,
        "seed": int(seed),
        "variant": variant,
        "family": family,
        "lr": float(learning_rate),
        "updates": int(rules["smoke_updates"] if is_smoke else rules["updates"]),
        "batch_episodes": 8,
        "warmup": 0.05,
        "lr_end": 0.05,
        "h5": False,
        "precision": precision_of(ctx, arm),
        "sets": {"train": "train", "fit": "val_fit", "score": ["val_score", "val_heldout"]},
        "masks": {"heads": sorted(ctx.masks["heads"])},
    }
    config.update(overrides)
    return config


def lr_of_family(ctx: GraphContext, family: str) -> float | None:
    """Return the family LR (rule M37), or None before any of its arms passed S1A.

    Per family, best of 3 on val_fit, applied to all its arms: the grid value with the lowest mean
    val_fit loss over the family's arms that passed S1A.
    """
    losses_by_lr = {}
    for arm in ctx.rules["families"][family]:
        if ctx.state.get(key("S1A", arm)) == "PASS":
            for learning_rate, loss in ctx.result(key("S1A", arm)).get("lr_loss", {}).items():
                losses_by_lr.setdefault(learning_rate, []).append(loss)
    if not losses_by_lr:
        return None
    return float(min(losses_by_lr, key=lambda rate: float(np.mean(losses_by_lr[rate]))))


def precision_of(ctx: GraphContext, arm: str) -> str:
    """Return the precision S1A kept for an arm (bf16 only if its branch matched fp32)."""
    return ctx.result(key("S1A", arm)).get("precision", "fp32")


def read_json(path: Path) -> dict[str, Any]:
    """Return the JSON content of one file."""
    with open(path) as file:
        return json.load(file)


def write_json(path: Path, payload: dict[str, Any], *, sort_keys: bool = False) -> None:
    """Write payload as indented JSON."""
    with open(path, "w") as file:
        json.dump(payload, file, indent=1, sort_keys=sort_keys)


def train(call: Call, config: dict[str, Any], name: str | None = None) -> tuple[Path, dict]:
    """Run one training through the GPU pool on call.gpu; return (run dir, DONE dict).

    A run whose DONE.json says done with the same config is skipped (resume).
    """
    ctx = call.ctx
    run_dir = Path(call.dir) / (name or "run")
    done_path = run_dir / "DONE.json"
    if done_path.exists():
        done = read_json(done_path)
        if done.get("status") == "done" and done.get("config_sha") == config_sha(config):
            return run_dir, done
    if ctx.pool is None:
        raise NotWired("no GPU pool (trainer.py not connected)")
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "config.json", config, sort_keys=True)
    call.note_run(run_dir)
    ctx.pool.run(call.gpu, config, run_dir, stop=call.stop)
    if not done_path.exists():
        raise RuntimeError(f"{run_dir}: no DONE.json after training")
    done = read_json(done_path)
    if done.get("status") != "done":
        raise RuntimeError(f"{run_dir}: DONE.json status {done.get('status')}")
    done["config_sha"] = config_sha(config)
    write_json(done_path, done)
    for file_name in ("metrics.jsonl", "val_pred.npz"):
        if not (run_dir / file_name).exists():
            raise RuntimeError(f"{run_dir}: {file_name} missing (contract C)")
    return run_dir, done


def config_sha(config: dict[str, Any]) -> str:
    """Return the first 16 hex characters of the SHA-256 of the canonical config JSON."""
    config_text = json.dumps(config_for_hash(config), sort_keys=True, default=str)
    return hashlib.sha256(config_text.encode()).hexdigest()[:CONFIG_SHA_CHARS]


def metrics(run_dir: str | Path) -> list[dict[str, Any]]:
    """Return the rows of metrics.jsonl ([] before the first log step)."""
    rows = []
    path = Path(run_dir) / "metrics.jsonl"
    if path.exists():
        with open(path) as file:
            for raw_line in file:
                line = raw_line.strip()
                if not line:
                    continue
                # A half-written last line while the run is live is skipped.
                with contextlib.suppress(json.JSONDecodeError):
                    rows.append(json.loads(line))
    return rows


def finite_and_falls(done: dict[str, Any]) -> tuple[bool, bool]:
    """Return (losses finite, last loss below the first) of one DONE record."""
    is_finite = bool(done.get("finite", True)) and all(
        math.isfinite(float(done.get(name, 0.0))) for name in ("loss_first", "loss_last")
    )
    return is_finite, is_finite and float(done["loss_last"]) < float(done["loss_first"])


def load_prediction(run_dir: str | Path, split: str = "val") -> dict[str, Any]:
    """Return a run's predictions (contract a), checked by experiments.load_pred."""
    # deep.training.experiments imports deep.experiments, which reads this graph (import cycle).
    from deep.training import experiments  # noqa: PLC0415

    return experiments.load_pred(run_dir, split)


def c2_prior(ctx: GraphContext) -> dict[str, Any]:
    """Return the C2 prior per guess (raises NotWired before C2 is wired)."""
    prior = ctx.result("C2").get("prior")
    if not prior:
        raise NotWired("no prior from C2 (baselines on the packed view not wired)")
    return prior
