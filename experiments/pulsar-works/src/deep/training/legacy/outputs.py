"""Prediction files and the label guard of the legacy path."""

import logging
from pathlib import Path
from typing import Any

import numpy as np

from deep.data import bundles, labels
from deep.s2 import targets
from deep.training.legacy.settings import SPLITS

LOG = logging.getLogger("s2.train")
LABEL_SD_FLOOR = 1e-6


def write_pred(path: str | Path, pred: dict[str, np.ndarray], bundle: bundles.Bundle) -> None:
    """Write one split's predictions in contract (a) form.

    Rows keyed by (epi, tick), heads named, kinds in config order. tests/test_mutations.py edits
    the lines below by text: keep the names pred and bundle and the savez_compressed opening.
    """
    np.savez_compressed(
        path,
        epi=np.asarray(bundle.epi, np.int64),
        tick=np.asarray(bundle.tick, np.int64),
        t=np.asarray(bundle.t, np.float64),
        guesses=np.array(bundle.guesses, dtype=str),
        kinds=np.array(bundle.kinds, dtype=str),
        Y=bundle.Y,
        mu=pred["mu"],
        sigma=pred["sigma"],
        p=pred["p"],
        events=np.asarray(bundle.events, np.float32),
        event_names=np.array(bundle.event_names or [], dtype=str),
    )


def log_use_rules(truth: np.ndarray) -> None:
    """Log, per joint, how many use_* labels the NaN and clip rules touched."""
    for joint in targets.JOINT_NAMES:
        use = truth[:, targets.RECORDED_COLUMN_BY_NAME[f"use_{joint}"]]
        is_finite = np.isfinite(use)
        if not is_finite.any():
            continue
        finite_use = use[is_finite]
        LOG.info(
            "use_%s: %d labels, > %g -> NaN %.3f %%, clipped to %g %.3f %%, raw max %.3g",
            joint,
            is_finite.sum(),
            labels.USE_UNDEFINED,
            100 * np.mean(finite_use > labels.USE_UNDEFINED),
            labels.USE_CLIP,
            100 * np.mean((finite_use > labels.USE_CLIP) & (finite_use <= labels.USE_UNDEFINED)),
            finite_use.max(),
        )


def guard(
    data: Any,  # noqa: ANN401 - the loaded episodes
    sp: dict[str, set],
    cfg: dict[str, Any],
    limit: float = 50.0,
    splits: tuple[str, ...] = SPLITS,
) -> tuple[np.ndarray, np.ndarray]:
    """Log what the use_* rules touched; warn on any amount label beyond limit train sd.

    Reads labels of `splits` only: the test split is not opened before --final. Returns (the
    labels it checked, the data rows they are on) for tests.
    """
    rows = np.isin(data.epi, list(set().union(*(sp[split] for split in splits))))
    truth, episode_ids = data.truth[rows], data.epi[rows]
    log_use_rules(truth)
    gauss_guesses = [
        guess for guess in targets.DEFAULT_GUESSES if targets.HEAD_BY_NAME[guess].kind == "gauss"
    ]
    is_train = np.isin(episode_ids, list(sp["train"]))
    # Labels per episode: M2 never crosses an episode.
    label_rows = labels.episode_labels(data, gauss_guesses, cfg.get("modes"), rows=rows)
    mean = np.nanmean(label_rows[is_train], 0)
    sd = np.maximum(np.nanstd(label_rows[is_train], 0), LABEL_SD_FLOOR)
    for split in splits:
        z = np.abs((label_rows[np.isin(episode_ids, list(sp[split]))] - mean) / sd)
        far = [
            (guess, int(np.sum(z[:, column] > limit)), float(np.nanmax(z[:, column])))
            for column, guess in enumerate(gauss_guesses)
            if np.isfinite(z[:, column]).any() and np.nanmax(z[:, column]) > limit
        ]
        if far:
            LOG.warning(
                "guard %s: labels beyond %g train sd: %s",
                split,
                limit,
                ", ".join(f"{guess} n={count} max={largest:.3g}" for guess, count, largest in far),
            )
        else:
            LOG.info("guard %s: no amount label beyond %g train sd", split, limit)
    return label_rows, rows
