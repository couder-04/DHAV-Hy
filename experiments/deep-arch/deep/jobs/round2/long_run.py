"""Fill item 4: stream a finished checkpoint over 60 s stitched val_score sequences (D29 check).

usage: python -m deep.jobs.round2.long_run --run RUN_DIR --pack DIR --split split.json --out DIR
           [--device cuda:0]
Writes `long_run_state_norm.csv` (trunk L2 norm per 1 s of sequence time: n, mean, p50, p95) and
`long_run_gain_blocks.csv` (per head and 12 s block: n and gain = model loss - trainer prior loss,
nats per tick; Gaussian heads in physical units, yes/no heads as log loss against the train rate).
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

LONG_SEQUENCE_S = 60.0
BLOCK_S = 12.0
EDGE_PROBABILITY = 1e-6


def state_norm_rows(sequence_time_s: np.ndarray, trunk_norm: np.ndarray) -> list[dict]:
    """Return one row per whole second of sequence time: n, mean, p50 and p95 of trunk_norm."""
    seconds = np.floor(sequence_time_s).astype(np.int64)
    rows = []
    for second in np.unique(seconds):
        values = trunk_norm[seconds == second]
        rows.append(
            dict(
                second=int(second),
                n=len(values),
                mean=float(values.mean()),
                p50=float(np.percentile(values, 50)),
                p95=float(np.percentile(values, 95)),
            )
        )
    return rows


def gain_block_rows(predictions: dict, prior: dict, sequence_time_s: np.ndarray) -> list[dict]:
    """Return per head and 12 s block the tick count and the gain over the trainer prior.

    predictions: Y (tick, guess), mu / sigma (tick, Gaussian head), p (tick, yes/no head);
    prior: guesses, kinds, gauss / bern index lists, mean / sd (guess,), base rate (yes/no head,).
    """
    blocks = np.floor(sequence_time_s / BLOCK_S).astype(np.int64)
    rows = []
    for column, guess_index in enumerate(prior["gauss"]):
        truth = predictions["Y"][:, guess_index]
        mean, sigma = predictions["mu"][:, column], predictions["sigma"][:, column]
        model_loss = 0.5 * np.log(2 * np.pi * sigma**2) + (truth - mean) ** 2 / (2 * sigma**2)
        prior_sd = prior["sd"][guess_index]
        prior_loss = 0.5 * np.log(2 * np.pi * prior_sd**2) + (
            truth - prior["mean"][guess_index]
        ) ** 2 / (2 * prior_sd**2)
        rows += _block_rows(prior["guesses"][guess_index], blocks, truth, model_loss - prior_loss)
    for column, guess_index in enumerate(prior["bern"]):
        truth = predictions["Y"][:, guess_index]
        probability = np.clip(predictions["p"][:, column], EDGE_PROBABILITY, 1 - EDGE_PROBABILITY)
        rate = float(np.clip(prior["base"][column], EDGE_PROBABILITY, 1 - EDGE_PROBABILITY))
        model_loss = -(truth * np.log(probability) + (1 - truth) * np.log(1 - probability))
        prior_loss = -(truth * np.log(rate) + (1 - truth) * np.log(1 - rate))
        rows += _block_rows(prior["guesses"][guess_index], blocks, truth, model_loss - prior_loss)
    return rows


def _block_rows(head: str, blocks: np.ndarray, truth: np.ndarray, gain: np.ndarray) -> list[dict]:
    is_finite = np.isfinite(truth) & np.isfinite(gain)
    rows = []
    for block in np.unique(blocks):
        selected = is_finite & (blocks == block)
        start_s = int(block * BLOCK_S)
        rows.append(
            dict(
                head=head,
                block=f"{start_s}-{start_s + int(BLOCK_S)}",
                n=int(selected.sum()),
                gain=float(gain[selected].mean()) if selected.any() else "",
            )
        )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write rows (dicts with the same keys) as a CSV file."""
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]) if rows else ["empty"])
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    """Re-predict one finished run on 60 s stitched val_score sequences and write the tables."""
    parser = argparse.ArgumentParser()
    for name in ("--run", "--pack", "--split", "--out"):
        parser.add_argument(name, required=True)
    parser.add_argument("--device", default="cpu")
    arguments = parser.parse_args(argv)
    import torch  # noqa: PLC0415 - torch loads in this process only

    from deep.training import preparation, sources  # noqa: PLC0415
    from deep.training.prediction import PredictionOptions  # noqa: PLC0415
    from deep.training.run_config import StitchSettings  # noqa: PLC0415
    from deep.training.stitched_prediction import predict_stitched  # noqa: PLC0415

    run_dir, out_dir = Path(arguments.run), Path(arguments.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "run_config.json") as file:
        config = json.load(file)
    source = sources.PackedSource(arguments.pack, arguments.split, verify_hashes=False)
    prep = preparation.prepare(source, config, arguments.device)
    model, _, _ = preparation.build_model(prep, config)
    checkpoint = torch.load(run_dir / "checkpoint" / "final.pt", map_location=arguments.device)
    model.load_state_dict(checkpoint["state_dict"])
    long_sequences = StitchSettings(True, LONG_SEQUENCE_S, LONG_SEQUENCE_S, BLOCK_S, 1, 0)
    options = PredictionOptions("fp32", 32, prep.stride)
    predictions, metadata = predict_stitched(
        model, prep.stores["val_score"], long_sequences, options
    )
    write_csv(
        out_dir / "long_run_state_norm.csv",
        state_norm_rows(metadata["sequence_time_s"], metadata["trunk_norm"]),
    )
    prior = dict(
        guesses=prep.guesses, gauss=prep.g, bern=prep.b, mean=prep.y_m, sd=prep.y_s, base=prep.base
    )
    write_csv(
        out_dir / "long_run_gain_blocks.csv",
        gain_block_rows(predictions, prior, metadata["sequence_time_s"]),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
