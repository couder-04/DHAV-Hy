"""Head evaluation, predictions per scored set, calibration and the prediction files.

Predictions are host arrays with one row per supervised tick, in store order: "mu", "sigma"
(rows, Gaussian heads) and "p" (rows, Bernoulli heads) in real units, "Y" (rows, guesses) the
labels, "epi" / "tick" (rows,) int64, "t" (rows,) s, "events" (rows, event names), "key" the
episode key.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from deep.data import labels
from deep.training.tick_periods import batch_periods_s

if TYPE_CHECKING:
    import torch

    from deep.training.preparation import Prepared
    from deep.training.store import Store

PRED_SETS = ("val_score", "val_heldout")
OUTPUT_HEADS = ("mu", "sigma", "p")
PREDICTION_FIELDS = ("mu", "sigma", "p", "Y", "epi", "tick", "t", "events", "key")
SIGMA_FLOOR = 1e-12
CALIBRATION_FLOOR = 1e-6
Z_95 = 1.959964


@dataclass(frozen=True)
class PredictionOptions:
    """How predict runs: precision, episodes per forward (chunk), every stride-th tick kept.

    is_calibrated False gives sigma without c_k (to fit it).
    """

    precision: str = "fp32"
    chunk: int = 32
    stride: int = 1
    is_calibrated: bool = True


def autocast_context(device: object, precision: str) -> "torch.autocast":
    """Return the autocast context of a forward: bfloat16 when precision is "bf16", else off."""
    import torch  # noqa: PLC0415 - torch loads with the trainer

    return torch.autocast(
        device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=precision == "bf16"
    )


def head_eval(
    model: "torch.nn.Module", store: "Store", members: np.ndarray, precision: str, chunk: int = 8
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Return per-head loss sums and counts over the episodes members, kept on the device."""
    import torch  # noqa: PLC0415 - torch loads with the trainer

    from deep.s2 import losses  # noqa: PLC0415 - loads the networks with torch

    loss_sum = count = None
    model.eval()
    with torch.no_grad():
        for start in range(0, len(members), chunk):
            batch = np.asarray(members[start : start + chunk], np.int64)
            inputs, targets = store.gather(batch, int(store.lens[batch].max()))
            assert targets is not None
            with autocast_context(store.x.device, precision):
                outputs = episode_forward(model, inputs, store, batch)
            batch_sum, batch_count = losses.head_losses(model, outputs, targets)
            if loss_sum is None:
                loss_sum, count = batch_sum, batch_count
            else:
                loss_sum, count = loss_sum + batch_sum, count + batch_count
    model.train()
    return loss_sum, count


def episode_forward(
    model: "torch.nn.Module", inputs: "torch.Tensor", store: "Store", members: np.ndarray
) -> dict:
    """Forward a padded episode batch with recorded intervals when the trunk uses them."""
    if getattr(model, "needs_tick_periods", False):
        return model(None, inputs, periods_s=batch_periods_s(store, members, inputs.shape[1]))
    return model(None, inputs)


def prediction_mask(store: "Store", episode: int, stride: int) -> np.ndarray:
    """Return the (tick,) bool mask of supervised rows at the prediction stride."""
    return np.asarray(store.sup[episode], bool) & (
        np.asarray(store.meta[episode]["tick"]) % stride == 0
    )


def add_episode_rows(
    rows: dict[str, list], store: "Store", episode: int, outputs: dict, stride: int
) -> None:
    """Append the supervised rows of one episode (every stride-th tick) to the prediction rows.

    outputs holds this episode's row of each head output, (ticks, heads) host arrays.
    """
    meta = store.meta[episode]
    tick_count = int(store.lens[episode])
    keep = prediction_mask(store, episode, stride)
    for name in OUTPUT_HEADS:
        rows[name].append(outputs[name][:tick_count][keep])
    rows["Y"].append(store.Y_host[store.off[episode] : store.off[episode + 1]][keep])
    rows["epi"].append(np.full(int(keep.sum()), meta["epi"], np.int64))
    rows["tick"].append(np.asarray(meta["tick"], np.int64)[keep])
    rows["t"].append(np.asarray(meta["t"], np.float64)[keep])
    rows["events"].append(np.asarray(meta["events"], np.float32)[keep])
    rows["key"].append(np.full(int(keep.sum()), meta["key"], dtype=object))


def joined_rows(rows: dict[str, list], model: "torch.nn.Module", label_count: int) -> dict:
    """Return the prediction arrays: rows joined, or empty arrays of the right width and dtype."""
    widths = dict(
        mu=len(model.gauss_indices),
        sigma=len(model.gauss_indices),
        p=len(model.bern_indices),
        Y=label_count,
        events=len(labels.EVENT_NAMES),
    )
    joined = {}
    for name, parts in rows.items():
        if parts:
            joined[name] = np.concatenate(parts)
            continue
        dtype = np.int64 if name in ("epi", "tick") else (object if name == "key" else np.float32)
        joined[name] = np.zeros((0, widths[name]) if name in widths else (0,), dtype)
    return joined


def predict(
    model: "torch.nn.Module", store: "Store", options: PredictionOptions | None = None
) -> dict[str, np.ndarray]:
    """Return per-episode outputs in real units on the supervised rows, rows in store order."""
    import torch  # noqa: PLC0415 - torch loads with the trainer

    from deep.s2.networks import to_units  # noqa: PLC0415 - loads the networks with torch

    options = options or PredictionOptions()
    saved_calibration = None
    if not options.is_calibrated:
        saved_calibration = model.sc.calib.clone()
        model.sc.calib.fill_(1.0)
    rows = {name: [] for name in PREDICTION_FIELDS}
    model.eval()
    try:
        with torch.no_grad():
            for start in range(0, len(store), options.chunk):
                batch = np.arange(start, min(start + options.chunk, len(store)))
                inputs, _ = store.gather(batch, int(store.lens[batch].max()))
                with autocast_context(store.x.device, options.precision):
                    outputs = episode_forward(model, inputs, store, batch)
                outputs = to_units(
                    model,
                    {
                        name: (value.float() if torch.is_tensor(value) else value)
                        for name, value in outputs.items()
                    },
                )
                # One host read per chunk, not per episode.
                host = {name: outputs[name].cpu().numpy() for name in OUTPUT_HEADS}
                for index, episode in enumerate(batch):
                    episode_outputs = {name: host[name][index] for name in OUTPUT_HEADS}
                    add_episode_rows(rows, store, episode, episode_outputs, options.stride)
    finally:
        if saved_calibration is not None:
            model.sc.calib.copy_(saved_calibration)
    return joined_rows(rows, model, store.Y_host.shape[1])


def z_scores(predictions: dict, column: int, label_index: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (finite-label mask, z = (y - mu) / sigma on those rows) of one Gaussian head."""
    truth = predictions["Y"][:, label_index].astype(np.float64)
    is_finite = np.isfinite(truth)
    sigma = np.maximum(predictions["sigma"][is_finite, column], SIGMA_FLOOR)
    return is_finite, (truth[is_finite] - predictions["mu"][is_finite, column]) / sigma


def calib_stats(
    truth: np.ndarray, mean: np.ndarray, sigma: np.ndarray, gauss_indices: list[int]
) -> list[dict[str, Any]]:
    """Return per amount head: rows, mean z^2, share with |z| <= 1 and <= 1.96."""
    stats = []
    for column, label_index in enumerate(gauss_indices):
        values = truth[:, label_index].astype(np.float64)
        is_finite = np.isfinite(values)
        z = (values[is_finite] - mean[is_finite, column]) / np.maximum(
            sigma[is_finite, column], SIGMA_FLOOR
        )
        has_rows = is_finite.any()
        stats.append(
            dict(
                rows=int(is_finite.sum()),
                mean_z2=float(np.mean(z**2)) if has_rows else None,
                cover_1s=float(np.mean(np.abs(z) <= 1)) if has_rows else None,
                cover_95=float(np.mean(np.abs(z) <= Z_95)) if has_rows else None,
            )
        )
    return stats


def bernoulli_rates(
    predictions: dict, model: "torch.nn.Module", guesses: list[str]
) -> dict[str, dict]:
    """Return per yes/no head: rows, mean predicted probability and the base rate."""
    rates = {}
    for column, label_index in enumerate(model.bern_indices):
        truth = predictions["Y"][:, label_index]
        is_finite = np.isfinite(truth)
        has_rows = is_finite.any()
        rates[guesses[label_index]] = dict(
            rows=int(is_finite.sum()),
            mean_p=float(predictions["p"][is_finite, column].mean()) if has_rows else None,
            rate=float(truth[is_finite].mean()) if has_rows else None,
        )
    return rates


def calibrate(
    model: "torch.nn.Module", prep: "Prepared", precision: str = "fp32", chunk: int = 32
) -> dict[str, Any]:
    """Fit each amount head's scale c_k = sqrt(mean z^2) on val_fit and set it in the model.

    Floor at 1e-6 and use 1 for NaN. Score val_score and val_heldout before and after calibration;
    for yes/no heads, compare the mean probability with the base rate.
    """
    import torch  # noqa: PLC0415 - torch loads with the trainer

    raw = PredictionOptions(precision, chunk, 1, is_calibrated=False)
    calibrated = PredictionOptions(precision, chunk, 1, is_calibrated=True)
    fit_predictions = predict(model, prep.stores[prep.fit_set], raw)
    gauss_indices = model.gauss_indices
    scales = []
    for column, label_index in enumerate(gauss_indices):
        is_finite, z = z_scores(fit_predictions, column, label_index)
        scales.append(float(np.sqrt(np.mean(z**2))) if is_finite.any() else 1.0)
    scales = np.maximum(np.nan_to_num(np.asarray(scales, np.float64), nan=1.0), CALIBRATION_FLOOR)
    calibration = np.ones(len(prep.kinds))
    calibration[gauss_indices] = scales
    model.sc.calib.copy_(torch.as_tensor(calibration, dtype=torch.float32))
    gauss_heads = [prep.guesses[index] for index in gauss_indices]
    report: dict[str, Any] = dict(
        fit_set=prep.fit_set, c_k=dict(zip(gauss_heads, scales.tolist(), strict=True)), sets={}
    )
    for set_name in prep.score_sets:
        store = prep.stores.get(set_name)
        if store is None or not len(store):
            continue
        before = predict(model, store, raw)
        after = predict(model, store, calibrated)
        before_stats = calib_stats(before["Y"], before["mu"], before["sigma"], gauss_indices)
        after_stats = calib_stats(after["Y"], after["mu"], after["sigma"], gauss_indices)
        report["sets"][set_name] = dict(
            before=dict(zip(gauss_heads, before_stats, strict=True)),
            after=dict(zip(gauss_heads, after_stats, strict=True)),
            bern=bernoulli_rates(after, model, prep.guesses),
        )
    return report


def write_pred(
    path: str | Path,
    predictions: dict,
    guesses: list[str],
    kinds: list[str],
    *,
    extra_arrays: dict[str, np.ndarray] | None = None,
) -> None:
    """Write one prediction file in contract (a), plus epi_key (the episode keys of the rows).

    Keys: epi, tick, t, guesses, kinds, Y, mu, sigma, p, events, event_names, epi_key.
    """
    arrays: dict[str, Any] = dict(
        epi=predictions["epi"].astype(np.int64),
        tick=predictions["tick"].astype(np.int64),
        t=predictions["t"].astype(np.float64),
        guesses=np.array(guesses, dtype=str),
        kinds=np.array(kinds, dtype=str),
        Y=predictions["Y"].astype(np.float32),
        mu=predictions["mu"].astype(np.float32),
        sigma=predictions["sigma"].astype(np.float32),
        p=predictions["p"].astype(np.float32),
        events=predictions["events"].astype(np.float32),
        event_names=np.array(labels.EVENT_NAMES, dtype=str),
        epi_key=np.array([str(key) for key in predictions["key"]], dtype=str),
    )
    if extra_arrays:
        arrays.update(extra_arrays)
    np.savez_compressed(path, **arrays)
