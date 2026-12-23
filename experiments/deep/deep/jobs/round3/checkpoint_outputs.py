"""Publish trainer-compatible final outputs and a best-only report input."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import torch

from deep.jobs.round3.gate import best_timing, metric_rows
from deep.s2.networks import GuesserConfig, build
from deep.s2.networks.base import Base
from deep.training.checkpoint_io import atomic_json, atomic_torch
from deep.training.hashing import sha_file
from deep.training.prediction import calibrate
from deep.training.preparation import Prepared
from deep.training.run_config import train_cfg
from deep.training.run_outputs import (
    done_record,
    model_record,
    spike_head_record,
    write_predictions,
)


def write_final(
    directory: Path, config: dict, prepared: Prepared, model: Base[Any], info: dict
) -> dict:
    """Write the standard trainer's final-weight artifacts and DONE record."""
    atomic_json(directory / "calibration.json", info["calibration"])
    record = model_record(model, info["cfg"], prepared, config, info)
    atomic_torch(record, directory / "checkpoint" / "final.pt")
    files = {
        name: sha_file(directory / name)
        for name in ("calibration.json", "checkpoint/final.pt", "metrics.jsonl")
    }
    sets = write_predictions(model, prepared, directory, train_cfg(config), files)
    extra = dict(key=info["resume_key"], n_params=record["n_params"], sets=sets, files=files)
    done = done_record(config, prepared, info, extra)
    for name in ("best_update", "best_fraction", "stopped_early_at", "spike_heads"):
        if name in info:
            done[name] = info[name]
    if model.config.spike_positions:
        done["spike_heads"] = spike_head_record(model, prepared.guesses)
    atomic_json(directory / "DONE.json", done)
    return done


def _best_metrics(directory: Path, done: dict, update: int) -> tuple[dict, dict]:
    final_record, best_record = {}, {}
    for row in metric_rows(directory):
        final_record = row
        if row.get("update") == update:
            best_record = row
    if not best_record or best_timing(done, final_record).best_update != update:
        raise ValueError(f"{directory}: checkpoint/best.pt disagrees with the validation history")
    return best_record, final_record


def _publish(
    location: tuple[Path, Path], model: Base[Any], prepared: Prepared, config: dict, done: dict
) -> None:
    directory, temporary = location
    settings = train_cfg(config)
    calibration = calibrate(model, prepared, settings["precision"], settings["pred_batch"])
    atomic_json(temporary / "calibration.json", calibration)
    checkpoint = directory / "checkpoint" / "best.pt"
    best_update = done.get("best_update", (done.get("best_val_fit") or {}).get("update"))
    best_record, final_record = _best_metrics(directory, done, best_update)
    metrics_text = json.dumps(best_record) + "\n"
    (temporary / "metrics.jsonl").write_text(metrics_text, encoding="utf-8")
    files = {
        "calibration.json": sha_file(temporary / "calibration.json"),
        "metrics.jsonl": hashlib.sha256(metrics_text.encode()).hexdigest(),
    }
    sets = write_predictions(model, prepared, temporary, settings, files)
    atomic_json(
        temporary / "DONE.json",
        {
            **done,
            "checkpoint_kind": "best",
            "checkpoint_sha256": sha_file(checkpoint),
            "best_update": best_update,
            "updates": best_update,
            "sets": sets,
            "files": files,
            "c_k": calibration["c_k"],
            "final_val_fit_score": final_record.get("val_fit_score"),
            "final_head_gain": final_record.get("head_gain"),
        },
    )
    temporary.rename(directory / "best")


def write_best(directory: Path, config: dict, prepared: Prepared, done: dict) -> None:
    """Calibrate the saved best model and retain ordinary and stitched validation predictions."""
    path = directory / "checkpoint" / "best.pt"
    if not path.is_file():
        return
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    checkpoint_config = GuesserConfig.from_dict(checkpoint["cfg"])
    model = build(checkpoint_config, 0).to(prepared.device)
    model.load_state_dict(checkpoint.get("model", checkpoint.get("state_dict")), strict=True)
    model.eval()
    with TemporaryDirectory(prefix=".best-", dir=directory) as staging:
        _publish((directory, Path(staging)), model, prepared, config, done)
