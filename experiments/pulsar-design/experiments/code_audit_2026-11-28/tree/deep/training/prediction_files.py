"""Read one run's prediction file and check it against contract (a)."""

from pathlib import Path
from typing import Any

import numpy as np

# Contract (a): the keys every {split}_pred.npz holds.
PRED_KEYS = (
    "epi", "tick", "t", "guesses", "kinds", "Y", "mu", "sigma", "p", "events", "event_names",
)  # fmt: skip
INTEGER_KEYS = ("epi", "tick")
FLOAT_KEYS = ("t", "Y", "mu", "sigma", "p", "events")
PREDICTION_HEADS = ("mu", "sigma", "p")


def check_shapes(path: Path, predictions: dict[str, Any]) -> None:
    """Raise unless every array has its contract shape and integer / float kind."""
    row_count, guesses, kinds = (
        len(predictions["epi"]),
        predictions["guesses"],
        predictions["kinds"],
    )
    gauss_count, bern_count = kinds.count("gauss"), kinds.count("bern")
    event_count = len(predictions["event_names"])
    shapes = (
        ("epi", (row_count,)),
        ("tick", (row_count,)),
        ("t", (row_count,)),
        ("Y", (row_count, len(guesses))),
        ("mu", (row_count, gauss_count)),
        ("sigma", (row_count, gauss_count)),
        ("p", (row_count, bern_count)),
        ("events", (row_count, event_count)),
    )
    for name, shape in shapes:
        if predictions[name].shape != shape:
            raise ValueError(
                f"{path}: {name} has shape {predictions[name].shape}, expected {shape}"
            )
    for name in INTEGER_KEYS:  # whole numbers as stored: no float round trip (2^53)
        if predictions[name].dtype.kind not in "iu":
            raise ValueError(
                f"{path}: {name} must be an integer array, got {predictions[name].dtype}"
            )
    for name in FLOAT_KEYS:
        if predictions[name].dtype.kind != "f":
            raise ValueError(f"{path}: {name} must be a float array, got {predictions[name].dtype}")


def check_values(path: Path, predictions: dict[str, Any], *, has_sequences: bool = False) -> None:
    """Raise on infinite truths, negative ticks, duplicate (epi, tick) keys, bad predictions."""
    if np.isinf(predictions["Y"]).any():  # NaN = no label; an infinite truth is corrupt
        raise ValueError(f"{path}: {int(np.isinf(predictions['Y']).sum())} infinite truths in Y")
    if (predictions["tick"] < 0).any():
        raise ValueError(f"{path}: negative tick")
    key_fields = INTEGER_KEYS
    if has_sequences:
        sequence_ids = predictions.get("sequence_id")
        if (
            sequence_ids is None
            or sequence_ids.shape != predictions["epi"].shape
            or sequence_ids.dtype != np.int64
        ):
            raise ValueError(f"{path}: sequence_id must be an int64 vector of row identifiers")
        key_fields = ("sequence_id", *INTEGER_KEYS)
    keys = np.stack([predictions[name] for name in key_fields], 1)
    unique_keys, counts = np.unique(keys, axis=0, return_counts=True)
    if (counts > 1).any():
        key_label = ", ".join(key_fields)
        raise ValueError(
            f"{path}: {int((counts > 1).sum())} duplicate ({key_label}) keys, "
            f"e.g. {unique_keys[counts > 1][0].tolist()}"
        )
    for name in PREDICTION_HEADS:
        is_bad = ~np.isfinite(predictions[name])
        if is_bad.any():
            row, column = np.argwhere(is_bad)[0]
            raise ValueError(
                f"{path}: {int(is_bad.sum())} non-finite {name} values, "
                f"e.g. row {row} head column {column}"
            )
    is_bad_probability = (predictions["p"] < 0) | (predictions["p"] > 1)
    if (predictions["sigma"] <= 0).any() or is_bad_probability.any():
        raise ValueError(f"{path}: sigma <= 0 or p outside [0, 1]")


def load_pred(
    run_dir: str | Path, split: str = "val", *, has_sequences: bool = False
) -> dict[str, Any]:
    """Return one run's {split}_pred.npz, checked: keys, shapes, unique (epi, tick), finite values.

    guesses, kinds and event_names come back as lists of str, epi and tick as int64, and "path" is
    the file read. Stitched archives use (sequence_id, epi, tick) as the unique key.
    """
    path = Path(run_dir) / f"{split}_pred.npz"
    with np.load(path, allow_pickle=False) as archive:
        missing = [name for name in PRED_KEYS if name not in archive.files]
        if missing:
            raise ValueError(f"{path}: missing keys {missing}")
        predictions = {name: archive[name] for name in archive.files}
    predictions["guesses"] = [str(guess) for guess in predictions["guesses"]]
    predictions["kinds"] = [str(kind) for kind in predictions["kinds"]]
    guesses, kinds = predictions["guesses"], predictions["kinds"]
    if (
        len(set(guesses)) != len(guesses)
        or len(kinds) != len(guesses)
        or set(kinds) - {"gauss", "bern"}
    ):
        raise ValueError(f"{path}: guesses not unique, or kinds do not match guesses")
    predictions["event_names"] = [str(name) for name in predictions["event_names"]]
    check_shapes(path, predictions)
    for name in INTEGER_KEYS:
        predictions[name] = predictions[name].astype(np.int64)
    check_values(path, predictions, has_sequences=has_sequences)
    predictions["path"] = str(path)
    return predictions
