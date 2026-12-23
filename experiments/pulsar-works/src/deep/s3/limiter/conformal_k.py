"""Conformal k per Gaussian S2 head for the S3 limiter's lower bounds (D38), from a frozen S2 run.

D38 (28 Nov 2026): on episodes never used in training (val_score and val_heldout, so the held-out
drivers are included), take one error per episode, its worst tick of the standardised
over-prediction ``(mu - truth) / sigma``, and set k to the ``ceil((n + 1)(1 - delta))``-th smallest
of the n episode errors (split conformal, Lindemann et al. 2023). Two-part heads use the
moment-matched mean and spread the limiter itself reads (``LimiterBeliefView``). The run's spike
values are written too: S4 needs them for the same view (``stages.spike_values``).

``python -m deep.s3.limiter.conformal_k --pack P --split S --run-dir R --output k.json``
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import cast

import numpy as np

from deep.s3.limiter.belief_layout import GAUSS_HEAD_NAMES, TWO_PART_HEAD_NAMES
from deep.standard_report.packed_source import PackedEpisodeSource
from deep.standard_report.prediction_rows import HeadRows, ScoreHeads
from deep.standard_report.prior_model import Prior
from deep.standard_report.repredict import CheckpointOptions, CheckpointRun, batches
from deep.training.hashing import sha_file
from deep.training.prediction import PRED_SETS

SIGMA_FLOOR = 1e-6  # Same floor as the grip comparison: a zero spread cannot standardise.


def conformal_rank(episode_count: int, delta: float) -> int:
    """Return the 1-based rank ceil((n + 1)(1 - delta)); above n means k is unbounded."""
    return math.ceil((episode_count + 1) * (1 - delta))


def conformal_k(worst_errors: np.ndarray, delta: float) -> float:
    """Return k from float (episodes,) worst standardised errors; inf when n is too small."""
    rank = conformal_rank(len(worst_errors), delta)
    if rank > len(worst_errors):
        return math.inf
    return float(np.sort(worst_errors)[rank - 1])


def head_moments(heads: ScoreHeads, rows: HeadRows, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Return float64 (ticks,) mean and spread of one head as the limiter reads them."""
    column = heads.gaussian_heads.index(name)
    mean = rows.mean[:, column].astype(np.float64)
    sigma = rows.sigma[:, column].astype(np.float64)
    if heads.spike is not None and rows.spike_p is not None:
        positions = heads.spike.positions.tolist()
        if column in positions:
            index = positions.index(column)
            spike_probability = rows.spike_p[:, index].astype(np.float64).clip(0.0, 1.0)
            point = float(heads.spike.value[index])
            variance = (1 - spike_probability) * sigma**2
            variance += spike_probability * (1 - spike_probability) * (point - mean) ** 2
            mean = (1 - spike_probability) * mean + spike_probability * point
            sigma = np.sqrt(variance)
    return mean, sigma


def worst_episode_error(truth: np.ndarray, mean: np.ndarray, sigma: np.ndarray) -> float | None:
    """Return the episode's largest (mu - truth) / sigma over labelled ticks, or None."""
    valid = np.isfinite(truth)
    if not valid.any():
        return None
    errors = (mean[valid] - truth[valid]) / np.maximum(sigma[valid], SIGMA_FLOOR)
    return float(errors.max())


def spike_values(heads: ScoreHeads) -> list[float]:
    """Return the run's point-mass value per two-part head in TWO_PART_HEAD_NAMES order."""
    if heads.spike is None:
        raise ValueError("the run has no two-part heads, but the belief needs their values")
    names = [heads.gaussian_heads[int(position)] for position in heads.spike.positions]
    return [float(heads.spike.value[names.index(name)]) for name in TWO_PART_HEAD_NAMES]


def measure(pack: Path, split: Path, run_dir: Path, delta: float, batch_size: int) -> dict:
    """Score every validation episode once and return k per head with its provenance."""
    source = PackedEpisodeSource(pack, split)
    best = "checkpoint/best.pt" if (run_dir / "best/DONE.json").is_file() else None
    run = CheckpointRun(run_dir, cast(Prior, None), CheckpointOptions(best_checkpoint=best))
    if source.packed.split_id != run.done.get("split"):
        raise ValueError(f"{run_dir}: checkpoint was trained against a different split")
    missing = [name for name in GAUSS_HEAD_NAMES if name not in run.heads.gaussian_heads]
    if missing:
        raise ValueError(f"{run_dir}: the run lacks limiter heads {missing}")
    worst = defaultdict(list)
    for group in batches(source.episodes(PRED_SETS), run.batch_size(batch_size)):
        for rows in run.predict(group, is_scoring=False):
            for name in GAUSS_HEAD_NAMES:
                truth = rows.values[:, run.guesses.index(name)].astype(np.float64)
                error = worst_episode_error(truth, *head_moments(run.heads, rows, name))
                if error is not None:
                    worst[name].append(error)
    return {
        "rule": "D38: per episode the worst tick of (mu - truth) / sigma on val_score + "
        "val_heldout; k = the ceil((n + 1)(1 - delta))-th smallest episode error",
        "delta": delta,
        "run": str(run_dir.resolve()),
        "checkpoint_sha256": sha_file(run_dir / (best or "checkpoint/final.pt")),
        "split_sha256": sha_file(split),
        "head_order": list(GAUSS_HEAD_NAMES),
        "conformal_k": [conformal_k(np.asarray(worst[name]), delta) for name in GAUSS_HEAD_NAMES],
        "episodes": [len(worst[name]) for name in GAUSS_HEAD_NAMES],
        "spike_head_order": list(TWO_PART_HEAD_NAMES),
        "spike_values": spike_values(run.heads),
    }


def main() -> None:
    """Write conformal k, episode counts and spike values as JSON."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--delta", type=float, default=0.01, help="D38 / T6: 1 %% per episode")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    values = measure(args.pack, args.split, args.run_dir, args.delta, args.batch_size)
    args.output.write_text(json.dumps(values, indent=1))
    by_head = dict(zip(values["head_order"], values["conformal_k"], strict=True))
    print(f"wrote {args.output}: k = {by_head}")


if __name__ == "__main__":
    main()
