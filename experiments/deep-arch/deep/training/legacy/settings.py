"""Legacy feature-path settings: training defaults, opened splits, retired options and resolve."""

import logging
from dataclasses import replace
from typing import Any

import numpy as np

from deep.data import bundles, labels
from deep.s1.frame_layout import FADE_BANK_S
from deep.s2 import targets
from deep.training.legacy.rows import train_rows

LOG = logging.getLogger("s2.train")


DEFAULT_TRAIN = dict(
    epochs=100,
    batch=1024,
    lr=1e-3,
    wd=1e-4,
    patience=10,
    seed=0,
    seq_batch=8,
    max_len=600,
    select="per_guess",  # per_guess (DECIDED 23 Nov): mean over heads of loss - prior loss;
    # pooled: old total
    # Heads in the per-guess score: "default" (select_set) or a list of names.
    select_heads="default",
    max_len_eval=None,
)  # sequence path: val/test episodes uncut, so rows match the feature path
SPLITS = ("train", "val")  # what a run opens; "test" only with --final


RETIRED = {
    "A": "fade method A (theory T*) was deleted on 25 Nov (test plan 20.1 #11)",
    "C": (
        "fade method C (learned fades, legacy SequenceGuesser) was deleted on 25 Nov "
        "(test plan 20.1 #11)"
    ),
}


def resolve(
    cfg: dict[str, Any], data: Any, sp: dict[str, set]  # noqa: ANN401 - the loaded episodes
) -> tuple[bundles.FeatureConfig, list[str], dict]:
    """Fill in what a config leaves to the data: guesses, and the fades for method B (the bank).

    A guess with no label in training (older data) is dropped. Labels are per episode (own clock
    and world), on the rows training sees (before the first bad step): a blow-up in one episode
    must not hide another's fall labels.
    """
    fc = bundles.FeatureConfig.from_dict(cfg.get("features", {}))
    is_default = cfg.get("guesses", "default") == "default"
    guesses = targets.DEFAULT_GUESSES if is_default else cfg["guesses"]
    method, info = cfg.get("fade_method", "fixed"), {}
    if method in RETIRED:
        raise ValueError(RETIRED[method])
    if cfg.get("net", {}).get("temporal"):
        raise ValueError(
            "net.temporal (legacy SequenceGuesser GRU / EMA path) was deleted on 25 Nov: "
            "use an episode arm (net.seq_arch) or a trainer config (--pack)"
        )
    if method == "B":
        fc = replace(fc, fades_s=FADE_BANK_S)
    rows = train_rows(data, sp["train"], fc.drop_after_fall)
    episode_labels = labels.episode_labels(data, list(guesses), cfg.get("modes"), rows=rows)
    is_labelled = np.isfinite(episode_labels).any(0)
    if not is_labelled.all():
        LOG.warning(
            "guesses without labels in the training episodes, dropped: %s",
            [guess for guess, is_ok in zip(guesses, is_labelled, strict=True) if not is_ok],
        )
        guesses = [guess for guess, is_ok in zip(guesses, is_labelled, strict=True) if is_ok]
    return fc, list(guesses), info
