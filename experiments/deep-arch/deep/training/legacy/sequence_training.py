"""Train an episode arm through trainer.fit on the legacy folders and score its rows."""

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from deep.data import bundles, labels
from deep.s2 import targets
from deep.training import prediction, preparation, sources, trainer
from deep.training.legacy.run_inputs import LegacyRun
from deep.training.legacy.settings import DEFAULT_TRAIN

if TYPE_CHECKING:
    import torch

LOG = logging.getLogger("s2.train")
NO_EPISODE_OPTIONS = ("h2_filters", "h5_summary")
ACTION_WIDTH = 16
TRAINER_RECEIPT = ("updates", "ticks", "label_entries", "sampler", "resume_key")


def episode_config(run: LegacyRun, src: sources.LegacySource) -> tuple[dict[str, Any], int]:
    """Return (the trainer config of an episode arm, updates per pass over the train episodes).

    The logical batch has `seq_batch` episodes; warm-up and cosine decay cover epochs times the
    number of batches rounded up; training cuts episodes at `max_len`.
    """
    settings = {**DEFAULT_TRAIN, **run.cfg.get("train", {})}
    per_pass = int(np.ceil(len(src.sets["train"]) / settings["seq_batch"]))
    net_options = run.cfg.get("net", {})
    for name in NO_EPISODE_OPTIONS:
        if net_options.get(name):
            raise ValueError(f"net.{name}: the episode arms have no H2 / H5")
    net = {
        name: value
        for name, value in net_options.items()
        if name not in ("seq_arch",) + NO_EPISODE_OPTIONS
    }
    fc = run.fc
    config = {
        "name": run.cfg.get("name"),
        "arch": run.cfg["net"]["seq_arch"],
        "guesses": list(run.guesses),
        "modes": run.cfg.get("modes"),
        "net": {**net, "n_raw": fc.n_raw, "n_thin": fc.n_thin, "thin_every": fc.thin_every},
        "train": {
            "updates": settings["epochs"] * per_pass,
            "batch_episodes": settings["seq_batch"],
            "micro": settings["seq_batch"],
            "lr": settings["lr"],
            "wd": settings["wd"],
            "seed": settings["seed"],
            "log_every": per_pass,
            "max_len": settings["max_len"],
            "select_heads": settings["select_heads"],
            "fit_subset": len(src.sets["val"]),
        },
    }
    return config, per_pass


def epoch_history(out: Path, per_pass: int, heads: list[str]) -> list[dict[str, Any]]:
    """Return the trainer's metrics.jsonl as the feature path's epoch history; write train_log."""
    history = []
    with open(out / "metrics.jsonl") as file:
        for line in file:
            record = json.loads(line)
            history.append(
                {
                    "epoch": record["update"] / per_pass,
                    "train": record["loss"],
                    "val": record["val_fit_score"],
                    "score": record["val_fit_score"],
                    "lr": record["lr"],
                    "s": record["elapsed_s"],
                    "head_gain": [record["head_gain"].get(head) for head in heads],
                }
            )
    with open(out / "train_log.jsonl", "a") as file:
        for entry in history:
            file.write(json.dumps(entry) + "\n")
    return history


def row_bundle(predictions: dict[str, np.ndarray], guesses: list[str]) -> bundles.Bundle:
    """Return a Bundle holding the predicted rows' labels, keys and events (no features)."""
    row_count = len(predictions["epi"])
    return bundles.Bundle(
        X=np.zeros((row_count, 0), np.float32),
        Y=predictions["Y"],
        nxt=np.zeros((row_count, len(bundles.NEXT_COLS)), np.float32),
        act=np.zeros((row_count, ACTION_WIDTH), np.float32),
        has_nxt=np.zeros(row_count, bool),
        epi=predictions["epi"],
        t=predictions["t"].astype(np.float32),
        events=predictions["events"],
        guesses=list(guesses),
        kinds=[targets.HEAD_BY_NAME[guess].kind for guess in guesses],
        layer_cols={},
        event_names=list(labels.EVENT_NAMES),
        tick=predictions["tick"],
    )


def save_episode_checkpoint(
    model: Any, info: dict[str, Any], run: LegacyRun, history: list, out: Path  # noqa: ANN401
) -> None:
    """Write checkpoint.pt in the feature path's layout, with the trainer's receipt."""
    import torch  # noqa: PLC0415 - torch loads for a network run only

    from deep.s2 import losses  # noqa: PLC0415 - the networks load with torch

    scales = [info["calibration"]["c_k"][run.guesses[index]] for index in model.gauss_indices]
    checkpoint = {
        "state_dict": model.state_dict(),
        "cfg": info["cfg"].to_dict(),
        "features": run.fc.to_dict(),
        "guesses": list(run.guesses),
        "fill_stats": None,
        "modes": run.cfg.get("modes"),
        "n_params": losses.parameter_count(model),
        "history": history,
        "calib": scales,
        "head_order": info["heads"],
        "select": "per_guess",
        "select_heads": info["select_heads"],
        "trainer": {name: info[name] for name in TRAINER_RECEIPT},
    }
    torch.save(checkpoint, out / "checkpoint.pt")


def train_seq(run: LegacyRun, out: Path, device: str) -> tuple[dict, int, list]:
    """Train an episode arm from Phase 1 collect folders via the shared trainer.

    Validation supplies c_k. Scoring uses the feature path's stride so compare() can join H1 and
    episode predictions.
    """
    from deep.s2 import losses  # noqa: PLC0415 - the networks load with torch

    src = sources.LegacySource(run.data, run.sp, run.fc, run.is_final)
    config, per_pass = episode_config(run, src)
    names = [f"ch{index}" for index in range(run.fc.n_ch())]
    prep = preparation.prepare(src, config, device, inputs=(src.inputs, names))
    if prep.guesses != list(run.guesses):
        raise ValueError(f"guesses changed in the trainer: {prep.guesses} vs {list(run.guesses)}")
    open(out / "train_log.jsonl", "w").close()
    for file_name in ("metrics.jsonl", "DONE.json"):  # a fresh run: no resume across calls
        if (out / file_name).exists():
            (out / file_name).unlink()
    model, info = trainer.fit(prep, config, out)
    history = epoch_history(out, per_pass, info["heads"])
    save_episode_checkpoint(model, info, run, history, out)
    results = {}
    options = prediction.PredictionOptions("fp32", 32, run.fc.stride)
    for set_name in src.score_sets:
        predictions = prediction.predict(model, prep.stores[set_name], options)
        heads = {name: predictions[name] for name in ("mu", "sigma", "p")}
        results[set_name] = (heads, row_bundle(predictions, run.guesses), {})
    return results, losses.parameter_count(model), history


def predict_rows(
    model: "torch.nn.Module",
    features: np.ndarray,
    actions: np.ndarray,
    device: str,
    batch: int = 8192,
) -> dict[str, np.ndarray]:
    """Return the model's predictions on feature rows, batch by batch, as host arrays."""
    import torch  # noqa: PLC0415 - torch loads for a network run only

    outputs = []
    for start in range(0, len(features), batch):
        batch_outputs = model.predict(
            torch.tensor(features[start : start + batch]).to(device),
            torch.tensor(actions[start : start + batch]).to(device),
        )
        outputs.append(
            {
                name: value.cpu().numpy()
                for name, value in batch_outputs.items()
                if value is not None
            }
        )
    return {name: np.concatenate([output[name] for output in outputs]) for name in outputs[0]}
