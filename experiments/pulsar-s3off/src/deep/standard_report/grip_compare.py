"""Compare the round-4 and Sai grip estimates on the same held-out CPU scoring rows."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist
from typing import cast

import numpy as np
import torch

from deep.s1.frame_layout import FRAME_PERIOD_S
from deep.s2.combined import GripEnsemble, load_grip
from deep.standard_report.packed_source import PackedEpisodeSource
from deep.standard_report.prediction_rows import HeadRows, ScoreHeads
from deep.standard_report.prior_model import Prior, gaussian_nll
from deep.standard_report.repredict import CheckpointOptions, CheckpointRun, batches
from deep.training.hashing import sha_file
from deep.training.prediction import PRED_SETS

TAU = 0.10
MOMENT_SCALE_FLOOR = 1e-6
TIME_TOLERANCE_S = 1e-6  # Stored clocks can be float32.


def our_predictions(heads: ScoreHeads, rows: HeadRows) -> tuple[np.ndarray, ...]:
    """Recover full-distribution moments and the round-4 lower-bound head."""
    column = heads.gaussian_heads.index("grip")
    mean = rows.mean[:, column].astype(np.float64)
    sigma = rows.sigma[:, column].astype(np.float64)
    if heads.spike is not None and rows.spike_p is not None:
        positions = heads.spike.positions.tolist()
        if column in positions:
            index = positions.index(column)
            p = rows.spike_p[:, index].astype(np.float64)
            point = heads.spike.value[index]
            sigma = np.sqrt((1 - p) * sigma**2 + p * (1 - p) * (point - mean) ** 2)
            mean = (1 - p) * mean + p * point
    if "grip_lower_bound" in heads.gaussian_heads:
        bound = rows.mean[:, heads.gaussian_heads.index("grip_lower_bound")]
    else:
        bound = mean + NormalDist().inv_cdf(TAU) * sigma
    return mean, sigma, bound


@torch.inference_mode()
def sai_predictions(grip: GripEnsemble, rows: HeadRows) -> tuple[np.ndarray, ...]:
    """Use full reset-to-current history, including ticks excluded from scoring."""
    frames = np.asarray(rows.episode.raw["seen"])
    time = rows.episode.time_s - rows.episode.time_s[0]
    if not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
        raise ValueError(f"{rows.episode.key}: invalid S1 episode clock")
    # Replay on the export's fixed clock. Each 50 Hz tick sees only the latest recorded frame.
    tick_index = np.floor((time + TIME_TOLERANCE_S) / FRAME_PERIOD_S).astype(np.int64)
    regular = np.arange(tick_index[-1] + 1) * FRAME_PERIOD_S
    observed = np.searchsorted(time, regular + TIME_TOLERANCE_S, side="right") - 1
    # Hold missing channels at their last finite observation, starting at zero.
    valid = np.isfinite(frames)
    last = np.maximum.accumulate(np.where(valid, np.arange(len(frames))[:, None], -1), axis=0)
    filled = np.where(last >= 0, np.take_along_axis(frames, last.clip(min=0), axis=0), 0.0)
    ticks = torch.as_tensor(tick_index[rows.ticks])
    predictions = grip.sequence(torch.tensor(filled[observed], dtype=torch.float32).unsqueeze(0))
    return tuple(value[0, ticks].numpy().astype(np.float64) for value in predictions)


def _accumulate(
    totals: dict, rows: HeadRows, model: str, truth: np.ndarray, predictions: tuple[np.ndarray, ...]
) -> None:
    mean, sigma, lower = predictions
    error2 = (truth - mean) ** 2
    nll = gaussian_nll(error2, np.maximum(sigma, MOMENT_SCALE_FLOOR))
    covered = truth >= lower
    valid = np.isfinite(truth)
    if not all(np.isfinite(value[valid]).all() for value in predictions):
        raise ValueError(f"{rows.episode.key}: {model} produced nonfinite grip predictions")
    first = rows.episode.time_s[rows.ticks] - rows.episode.time_s[0] < 1.0
    driver = str(rows.episode.raw["driver"])
    for split in ("both", rows.episode.set_name):
        for grouping, name in (("overall", "all"), ("driver", driver)):
            for window, mask in (("all", valid), ("first_1s", valid & first)):
                totals[split, grouping, name, window, model] += (
                    mask.sum(), error2[mask].sum(), nll[mask].sum(), covered[mask].sum(),
                )


def compare(pack: Path, split: Path, run_dir: Path, sai: Path, batch_size: int) -> dict:
    """Score both models without opening the sealed set or refitting their calibration."""
    source = PackedEpisodeSource(pack, split)
    best = "checkpoint/best.pt" if (run_dir / "best/DONE.json").is_file() else None
    # The prediction path uses the checkpoint scalers. Report priors are only used for fit scores.
    run = CheckpointRun(run_dir, cast(Prior, None), CheckpointOptions(best_checkpoint=best))
    if source.packed.split_id != run.done.get("split"):
        raise ValueError(f"{run_dir}: checkpoint was trained against a different split")
    grip = load_grip(sai)
    totals = defaultdict(lambda: np.zeros(4, np.float64))
    column = run.guesses.index("grip")
    for group in batches(source.episodes(PRED_SETS), run.batch_size(batch_size)):
        for rows in run.predict(group, is_scoring=False):
            truth = rows.values[:, column].astype(np.float64)
            _accumulate(totals, rows, "round4", truth, our_predictions(run.heads, rows))
            _accumulate(totals, rows, "sai", truth, sai_predictions(grip, rows))
    counts = [totals[name, "overall", "all", "all", "round4"][0] for name in PRED_SETS]
    if not all(counts):
        raise ValueError("each held-out split must contain supervised grip labels")
    return {
        "pack": str(pack.resolve()),
        "split": {"path": str(split.resolve()), "sha256": sha_file(split)},
        "round4_run": str(run_dir.resolve()),
        "round4_update": run.checkpoint_update,
        "round4_checkpoint_sha256": sha_file(run_dir / (best or "checkpoint/final.pt")),
        "sai_sha256": sha_file(sai / "policy/final.pt"),
        "metrics": {
            "nll": "Gaussian NLL in grip units using each model's full predictive mean and "
                   "variance, floored at 1e-6 standard deviation",
            "coverage": "fraction with measured grip at or above each model's lower bound",
            "round4_bound": (
                "grip_lower_bound head" if "grip_lower_bound" in run.gaussian_heads
                else "Q10 of the moment-matched Gaussian"
            ),
            "sai_bound": "deploy artifact's calibrated claude_grip_lower",
            "sai_clock": "causal 50 Hz replay from reset, holding the latest recorded S1 frame; "
                         "at each scoring row use the latest available 50 Hz prediction; "
                         "nonfinite channels hold their last finite value, starting at zero",
            "first_1s": "clock < 1 second elapsed from episode reset",
        },
        "scores": [
            {
                "split": key[0], "group": key[1], "name": key[2], "window": key[3], "model": key[4],
                "ticks": int(n),
                "rmse": float(np.sqrt(se / n)) if n else None,
                "nll": float(nll / n) if n else None,
                "lower_coverage": float(covered / n) if n else None,
            }
            for key, (n, se, nll, covered) in sorted(totals.items())
        ],
    }


def main() -> None:
    """Run the comparison on CPU and write the score report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--sai-repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    report = compare(args.pack, args.split, args.run_dir, args.sai_repo, args.batch_size)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
