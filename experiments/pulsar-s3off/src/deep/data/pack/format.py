"""Define the persisted pack layout and atomic array and manifest writes."""

import json
import os
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from deep.data import labels
from deep.s2 import targets

PACK_VERSION = "dp-2026-11-25"


SEALED = "test_sealed"


DERIVED_NAMES = ["fall_h05", "fall_h10", "push_recent"]  # push_recent = the relabelled one


N_FRAME, N_ACT = 60, 16


ROWS = {
    "seen": ((N_FRAME,), np.float32),
    "clean": ((N_FRAME,), np.float32),
    "truth": ((len(targets.RECORDED_HEAD_NAMES),), np.float32),
    "act": ((N_ACT,), np.float32),
    "t": ((), np.float32),
    "tick": ((), np.int32),
    "events": ((len(labels.EVENT_NAMES),), np.float32),
    "derived": ((len(DERIVED_NAMES),), np.float32),
}


SETTINGS = (
    "delays_always",
    "actuator",
    "duration",
    "seed",
    "cmd_mode",
    "budget",
)  # collect args the checks need


EPIS = {
    "epi_offsets": np.int64,
    "epi_set": np.int8,
    "epi_driver": np.int16,
    "epi_seed": np.int64,
    "epi_period": np.float64,
}


def write_manifest(path: str | Path, contents: object) -> None:
    """Atomically write the canonical JSON used by packs and checks."""
    path = Path(path)
    temporary_path = path.with_name(path.name + ".tmp")
    with temporary_path.open("w") as manifest_file:
        json.dump(contents, manifest_file, indent=1, sort_keys=True)
    os.replace(temporary_path, path)


def save_array(path: str | Path, values: NDArray) -> None:
    """Atomically write an array with its supplied dtype and shape."""
    path = Path(path)
    temporary_path = path.with_name(path.stem + ".tmp.npy")
    np.save(temporary_path, values, allow_pickle=False)
    os.replace(temporary_path, path)
