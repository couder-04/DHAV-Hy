"""Load a trainer best snapshot and its calibrated prediction receipt."""

from pathlib import Path

import torch

from deep.standard_report.tables_io import read_json
from deep.training.hashing import sha_file


def best_state(path: Path, final: dict, done: dict) -> dict:
    """Overlay a verified best snapshot and its physical calibration on the run layout."""
    best = torch.load(path, map_location="cpu", weights_only=True)
    if best["cfg"] != final["cfg"] or not 0 <= best["update"] <= final["update"]:
        raise ValueError(f"{path}: best checkpoint differs from the run metadata")
    recorded_update = done.get("best_update", (done.get("best_val_fit") or {}).get("update"))
    folder = path.resolve().parent.parent / "best"
    receipt = read_json(folder / "DONE.json")
    if (
        sha_file(path) != receipt["checkpoint_sha256"]
        or receipt["updates"] != best["update"]
        or recorded_update not in (None, best["update"])
        or receipt["split"] != done["split"]
    ):
        raise ValueError(f"{path}: best checkpoint differs from its prediction receipt")
    calibration_path = folder / "calibration.json"
    if sha_file(calibration_path) != receipt["files"]["calibration.json"]:
        raise ValueError(f"{calibration_path}: SHA-256 differs from the best receipt")
    calibration = read_json(calibration_path)["c_k"]
    if calibration != receipt["c_k"]:
        raise ValueError(f"{calibration_path}: scales differ from the best receipt")
    state = dict(best["model"])
    scales = state["sc.calib"].clone()
    for head, scale in calibration.items():
        scales[final["guesses"].index(head)] = scale
    state["sc.calib"] = scales
    return {
        **final,
        "calib": calibration,
        "state_dict": state,
        "update": best["update"],
        "best_predictions": folder,
    }
