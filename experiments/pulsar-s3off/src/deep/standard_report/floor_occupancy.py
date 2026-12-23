"""Sigma-floor occupancy of saved predictions, per Gaussian head (Q2, D109).

    python -m deep.standard_report.floor_occupancy RUN_DIR --out TABLE.csv
        [--checkpoint checkpoint/best.pt] [--splits val_score val_heldout]

Reads the run's saved ``{split}_pred.npz`` and the checkpoint the
predictions came from (no data pack, no forward pass). Saved sigma carries
the conformal scale c_k (``PredictionOptions.is_calibrated``), so the raw
sigma is ``sigma / c_k``; the floor is the trainer's own (log-sigma bound
times the label scale, ``physical_sigma_floor``). A tick counts as "on the
floor" when its raw sigma is within 1 % of the floor, as the standard
report's ``--sigma-floor-diagnostic``.
"""

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np
import torch

from deep.s2 import networks
from deep.standard_report.best_checkpoint import best_state
from deep.standard_report.checkpoint_calibration import physical_sigma_floor, sigma_floor_counts
from deep.standard_report.tables_io import read_json
from deep.training.prediction_files import load_pred

TABLE_FIELDS = ("split", "head", "floor_physical", "c_k", "rows", "rows_on_floor", "share_on_floor")


def load_guesser(checkpoint_path: Path) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Build the saved guesser on CPU and return it with its checkpoint record."""
    snapshot = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if "state_dict" not in snapshot and "model" in snapshot:
        run_dir = checkpoint_path.resolve().parent.parent
        final = torch.load(run_dir / "checkpoint/final.pt", map_location="cpu", weights_only=True)
        checkpoint = best_state(
            checkpoint_path, networks.migrate_checkpoint(final), read_json(run_dir / "DONE.json")
        )
    else:
        checkpoint = networks.migrate_checkpoint(snapshot)
    config = networks.GuesserConfig.from_dict(checkpoint["cfg"])
    model = (
        networks.H1Sequence(config, 0) if checkpoint["arch"] == "h1" else networks.build(config, 0)
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval(), checkpoint


def occupancy_rows(
    predictions: dict[str, Any], floor: np.ndarray, scale_by_head: dict[str, float], split: str
) -> list[dict[str, Any]]:
    """Return one table row per Gaussian head of one prediction file.

    Parameters
    ----------
    predictions
        A checked prediction file (``load_pred``): ``Y`` (rows, guesses),
        calibrated ``sigma`` (rows, gauss_count) in label units.
    floor
        float (gauss_count,) physical floor per Gaussian head.
    scale_by_head
        The checkpoint's c_k per Gaussian head.
    """
    gaussian_heads = [
        head
        for head, kind in zip(predictions["guesses"], predictions["kinds"], strict=True)
        if kind == "gauss"
    ]
    columns = [predictions["guesses"].index(head) for head in gaussian_heads]
    scales = np.array([scale_by_head[head] for head in gaussian_heads])
    raw_sigma = predictions["sigma"].astype(np.float64) / scales
    totals = sigma_floor_counts(predictions["Y"][:, columns], raw_sigma, floor)
    return [
        {
            "split": split,
            "head": head,
            "floor_physical": float(floor[index]),
            "c_k": float(scales[index]),
            "rows": int(totals[0, index]),
            "rows_on_floor": int(totals[1, index]),
            "share_on_floor": (
                float(totals[1, index] / totals[0, index]) if totals[0, index] else None
            ),
        }
        for index, head in enumerate(gaussian_heads)
    ]


def floor_table(run_dir: Path, checkpoint_path: Path, splits: list[str]) -> list[dict[str, Any]]:
    """Return the occupancy rows of every requested split of one run."""
    model, checkpoint = load_guesser(checkpoint_path)
    if "best_predictions" in checkpoint:
        run_dir = checkpoint["best_predictions"]
    floor = physical_sigma_floor(model)
    rows = []
    for split in splits:
        predictions = load_pred(run_dir, split, has_sequences=split.endswith("_stitched"))
        if predictions["guesses"] != list(checkpoint["guesses"]):
            raise ValueError(f"{predictions['path']}: guesses differ from {checkpoint_path}")
        rows += occupancy_rows(predictions, floor, dict(checkpoint["calib"]), split)
    return rows


def main(argv: list[str] | None = None) -> int:
    """Write the per-head occupancy table of one run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", default="checkpoint/best.pt", help="relative to RUN_DIR")
    parser.add_argument("--splits", nargs="+", default=["val_score", "val_heldout"])
    arguments = parser.parse_args(argv)
    rows = floor_table(
        arguments.run_dir, arguments.run_dir / arguments.checkpoint, arguments.splits
    )
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    with arguments.out.open("w", encoding="utf-8", newline="") as table_file:
        writer = csv.DictWriter(table_file, fieldnames=TABLE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
