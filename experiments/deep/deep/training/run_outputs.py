"""One run end to end: prepare -> fit -> calibration -> prediction files -> DONE.json (last).

The run folder: metrics.jsonl, checkpoint/ (slot0 / slot1, best.pt, final.pt), calibration.json,
{set}_pred.npz per scored set, and DONE.json, whose "files" list every file with its SHA-256.
"""

import contextlib
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from deep.training.checkpoint_io import atomic_json, atomic_torch
from deep.training.hashing import resume_key, sha_file
from deep.training.prediction import PRED_SETS, PredictionOptions, predict, write_pred
from deep.training.preparation import Prepared, prepare
from deep.training.run_config import stitch_settings, train_cfg
from deep.training.sources import PackedSource
from deep.training.stitched_prediction import predict_stitched

if TYPE_CHECKING:
    import torch

    from deep.s2.networks import GuesserConfig
    from deep.s2.networks.base import Base

LOG = logging.getLogger("s2.trainer")


def model_record(
    model: "torch.nn.Module",
    model_config: "GuesserConfig",
    prep: Prepared,
    cfg: dict[str, Any],
    info: dict[str, Any],
) -> dict[str, Any]:
    """Return the reusable model file: weights (scalers, c_k, logit_shift inside), cfg, inputs."""
    from deep.s2 import losses  # noqa: PLC0415 - the networks load with torch

    return dict(
        state_dict=model.state_dict(),
        cfg=model_config.to_dict(),
        arch=model_config.extra["arch"],
        inputs=prep.names,
        features=cfg.get("features"),
        frame=cfg.get("frame", True),
        guesses=prep.guesses,
        kinds=prep.kinds,
        modes=prep.modes,
        head_order=info["heads"],
        select_heads=info["select_heads"],
        calib=info["calibration"]["c_k"],
        n_params=losses.parameter_count(model),
        update=info["updates"],
        resume_key=info["resume_key"],
    )


def done_ok(out: str | Path, key: str | None = None) -> dict[str, Any] | None:
    """Return the DONE record when every file it lists is there with its SHA-256 (else None).

    Raises when the run finished with another resume key than the given one.
    """
    path = Path(out) / "DONE.json"
    if not path.exists():
        return None
    with open(path) as file:
        done = json.load(file)
    if key is not None and done.get("resume_key") != key:
        raise ValueError(
            f"{path}: finished with resume key {str(done.get('resume_key'))[:12]}, "
            f"this run is {key[:12]}: use a fresh --out"
        )
    for name, digest in done.get("files", {}).items():
        file_path = Path(out) / name
        if not file_path.exists() or sha_file(file_path) != digest:
            return None
    return done


def write_predictions(
    model: "Base[Any]", prep: Prepared, out: Path, settings: dict, files: dict
) -> dict[str, dict]:
    """Write {set}_pred.npz per scored set (checked by the comparator before DONE); return sets."""
    # deep.training.experiments imports deep.experiments, which reads the job graph (import cycle).
    from deep.training import experiments  # noqa: PLC0415

    sets = {}
    options = PredictionOptions(settings["precision"], settings["pred_batch"], prep.stride)
    stitching = stitch_settings(settings)
    for set_name in prep.score_sets:
        store = prep.stores.get(set_name)
        if store is None or not len(store):
            sets[set_name] = dict(episodes=0, rows=0, file=None)
            continue
        predictions = predict(model, store, options)
        name = f"{set_name}_pred.npz"
        write_pred(out / name, predictions, prep.guesses, prep.kinds)
        experiments.load_pred(out, set_name)  # the comparator's own checks, before DONE
        files[name] = sha_file(out / name)
        sets[set_name] = dict(episodes=len(store), rows=int(len(predictions["epi"])), file=name)
        if stitching is not None and set_name in PRED_SETS:
            sequence_predictions, metadata = predict_stitched(model, store, stitching, options)
            stitched_name = f"{set_name}_stitched_pred.npz"
            write_pred(
                out / stitched_name,
                sequence_predictions,
                prep.guesses,
                prep.kinds,
                extra_arrays=metadata,
            )
            experiments.load_pred(out, f"{set_name}_stitched")
            files[stitched_name] = sha_file(out / stitched_name)
    return sets


def spike_head_record(model: Any, guesses: list[str]) -> dict[str, dict[str, float]]:  # noqa: ANN401
    """Return {head: {value, share}} of the two-part spike heads (F1) found on train."""
    indices = [model.gauss_indices[position] for position in model.config.spike_positions]
    values = model.sc.spike_value[indices].tolist()
    shares = model.sc.spike_prior[indices].tolist()
    return {
        guesses[index]: {"value": value, "share": share}
        for index, value, share in zip(indices, values, shares, strict=True)
    }


def done_record(cfg: dict, prep: Prepared, info: dict, extra: dict) -> dict[str, Any]:
    """Return DONE.json; extra holds key, n_params, sets and files."""
    record = dict(
        status="DONE",
        name=cfg.get("name"),
        arch=info["cfg"].extra["arch"],
        resume_key=extra["key"],
        updates=info["updates"],
        batch_episodes=info["batch_episodes"],
        micro=info["micro"],
        ticks=info["ticks"],
        label_entries=info["label_entries"],
        sampler=info["sampler"],
        n_train=info["n_train"],
        n_params=extra["n_params"],
        seed=info["seed"],
        precision=info["precision"],
        best_val_fit=info["best_val_fit"],
        c_k=info["calibration"]["c_k"],
        resumed=info["resumed"],
        rejected_checkpoints=info["rejected_checkpoints"],
        sets=extra["sets"],
        files=extra["files"],
        inputs=len(prep.names),
        guesses=prep.guesses,
        select_heads=info["select_heads"],
        dropped_blowup_train=info["dropped_blowup_train"],
        elapsed_s=info["elapsed_s"],
        data=prep.src.data_id,
        split=prep.src.split_id,
    )
    label_fix_id = getattr(prep.src, "label_fix_id", None)
    if label_fix_id is not None:
        record["label_fix"] = label_fix_id
    return record


def run(
    src: Any,  # noqa: ANN401 - PackedSource, LegacySource, or None with prep
    cfg: dict[str, Any],
    out: str | Path,
    device: "torch.device | str" = "cpu",
    prep: Prepared | None = None,
) -> dict[str, Any]:
    """Prepare (unless given), fit, calibrate, write the prediction files, then DONE.json.

    A run already DONE with the same resume key and intact files is skipped (its DONE record is
    returned).
    """
    # fit lives in deep.training.trainer, which re-exports this module's names.
    from deep.training import trainer  # noqa: PLC0415

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    settings = train_cfg(cfg)
    prep = prep or prepare(src, cfg, device)
    key = resume_key(cfg, prep, settings)
    done = done_ok(out, key)
    if done is not None:
        LOG.info("%s already DONE (%s): skipped", out, key[:12])
        return done
    model, info = trainer.fit(prep, cfg, out)
    files = {}
    atomic_json(out / "calibration.json", info["calibration"])
    files["calibration.json"] = sha_file(out / "calibration.json")
    record = model_record(model, info["cfg"], prep, cfg, info)
    atomic_torch(record, out / "checkpoint" / "final.pt")
    files["checkpoint/final.pt"] = sha_file(out / "checkpoint" / "final.pt")
    sets = write_predictions(model, prep, out, settings, files)
    files["metrics.jsonl"] = sha_file(out / "metrics.jsonl")
    extra = dict(key=key, n_params=record["n_params"], sets=sets, files=files)
    done = done_record(cfg, prep, info, extra)
    if model.config.spike_positions:
        done["spike_heads"] = spike_head_record(model, prep.guesses)
    atomic_json(out / "DONE.json", done)
    return done


def train_run(
    config: dict[str, Any],
    data_view: Any,  # noqa: ANN401 - a PackedView, a trainer source or a Prepared dataset
    out_dir: str | Path,
    device: "torch.device | str" = "cpu",
    stream: "torch.cuda.Stream | None" = None,
) -> Path:
    """Run a scheduled job from a PackedView, trainer source or Prepared dataset (contract C).

    Return the run directory and write the job status as "done" in DONE.json.
    """
    import torch  # noqa: PLC0415 - torch loads with the trainer

    prep = data_view if isinstance(data_view, Prepared) else None
    src = None if prep is not None else data_view
    if src is not None and not hasattr(src, "fit_set") and hasattr(src, "directory"):
        src = PackedSource(src.directory)
    stream_context = torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()
    with stream_context:
        run(src, config, out_dir, device, prep=prep)
    done_path = Path(out_dir) / "DONE.json"
    if done_path.exists():
        with open(done_path) as file:
            done = json.load(file)
        done["status"] = "done"
        atomic_json(done_path, done)
    return Path(out_dir)
