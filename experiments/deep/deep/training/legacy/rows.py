"""Training rows, the train-mean prior and the selection heads of the legacy feature path."""

from collections.abc import Iterable
from typing import Any

import numpy as np

from deep.data import episodes, labels
from deep.s2 import targets
from deep.training import sources


def train_rows(data: Any, ids: Iterable[int], cut: bool = True) -> np.ndarray:  # noqa: ANN401
    """Return a bool mask over data rows: episodes in ids.

    With cut, only the steps before each episode's first bad step.
    """
    rows = np.isin(data.epi, list(ids))
    if cut:
        for first, end in episodes.episode_slices(data.epi):
            if rows[first]:
                bad_tick, _ = episodes.first_bad(data.truth[first:end])
                if bad_tick is not None:
                    rows[first + bad_tick : end] = False
    return rows


def train_prior(
    data: Any,  # noqa: ANN401 - the loaded episodes
    sp: dict[str, set],
    guesses: list[str],
    modes: dict | None = None,
    cut: bool = True,
) -> dict[str, tuple[float, float]]:
    """Return {gauss head: (mean, sd)} over the rows training saw (no blow-up step).

    Labels per episode (M2 never crosses an episode): the train-mean predictor the report's NLL
    gain is measured against.
    """
    gauss_guesses = [guess for guess in guesses if targets.HEAD_BY_NAME[guess].kind == "gauss"]
    if not gauss_guesses:
        return {}
    rows = train_rows(data, sp["train"], cut)
    label_rows = labels.episode_labels(data, gauss_guesses, modes, rows=rows)
    with np.errstate(all="ignore"):
        return {
            guess: (
                float(np.nanmean(label_rows[:, column])),
                float(np.nanstd(label_rows[:, column])),
            )
            for column, guess in enumerate(gauss_guesses)
        }


select_set = sources.select_set  # one rule for the feature path and the trainer
