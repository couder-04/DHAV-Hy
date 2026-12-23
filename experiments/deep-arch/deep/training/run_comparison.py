"""The win rule between two finished runs (contract g): rows by (epi, tick), heads by name."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from deep.training.prediction_files import load_pred

KEY_SPACE_LIMIT = 2**62
TRUTH_TOLERANCE = 1e-6
EXAMPLES_SHOWN = 3


def head_column(predictions: dict[str, Any], guess: str) -> int:
    """Return the column of a head in mu / sigma (gauss) or p (bern): its rank within its kind."""
    index = predictions["guesses"].index(guess)
    return predictions["kinds"][:index].count(predictions["kinds"][index])


def joined_rows(run_a: dict, run_b: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return (A's packed row keys, B's row index in A's row order); both must hold the same rows.

    Episode ids go to a dense index first, so the packed key (index * span + tick) cannot overflow
    int64 and alias two different rows.
    """
    episode_ids, dense = np.unique(np.r_[run_a["epi"], run_b["epi"]], return_inverse=True)
    span = int(max(run_a["tick"].max(initial=0), run_b["tick"].max(initial=0))) + 1
    if len(episode_ids) * span >= KEY_SPACE_LIMIT:
        raise ValueError(
            f"(epi, tick) key space too large: {len(episode_ids)} episodes x {span} ticks"
        )
    row_count_a = len(run_a["epi"])
    keys_a = dense[:row_count_a] * span + run_a["tick"]
    keys_b = dense[row_count_a:] * span + run_b["tick"]
    only_a, only_b = np.setdiff1d(keys_a, keys_b), np.setdiff1d(keys_b, keys_a)
    if len(only_a) or len(only_b):
        examples = [
            (int(episode_ids[key // span]), int(key % span))
            for key in np.r_[only_a[:EXAMPLES_SHOWN], only_b[:EXAMPLES_SHOWN]]
        ]
        raise ValueError(
            f"rows differ: {len(only_a)} only in A, {len(only_b)} only in B, "
            f"e.g. (epi, tick) {examples}"
        )
    order = np.argsort(keys_b)
    rows_b = order[np.searchsorted(keys_b, keys_a, sorter=order)]
    assert (keys_b[rows_b] == keys_a).all()
    return keys_a, rows_b


def check_truths(run_a: dict, run_b: dict, rows_b: np.ndarray, common: list[str]) -> None:
    """Raise when a shared head has two kinds, or its truths differ (> 1e-6) on a shared row."""
    for guess in common:
        index_a, index_b = run_a["guesses"].index(guess), run_b["guesses"].index(guess)
        if run_a["kinds"][index_a] != run_b["kinds"][index_b]:
            raise ValueError(
                f"{guess}: kind {run_a['kinds'][index_a]} in A, {run_b['kinds'][index_b]} in B"
            )
        truth_a = run_a["Y"][:, index_a].astype(float)
        truth_b = run_b["Y"][rows_b, index_b].astype(float)
        finite_a, finite_b = np.isfinite(truth_a), np.isfinite(truth_b)
        both = finite_a & finite_b
        is_close = np.abs(np.where(both, truth_a - truth_b, 0)) <= TRUTH_TOLERANCE
        is_bad = (finite_a != finite_b) | (both & ~is_close)
        if is_bad.any():
            row = int(np.flatnonzero(is_bad)[0])
            raise ValueError(
                f"{guess}: truth differs on {int(is_bad.sum())} rows, e.g. (epi, tick) "
                f"({int(run_a['epi'][row])}, {int(run_a['tick'][row])}): "
                f"A {truth_a[row]} vs B {truth_b[row]}"
            )


def head_predictions(run: dict, rows: np.ndarray, gauss: list[str], bern: list[str]) -> dict:
    """Return mu / sigma (gauss heads) and p (bern heads) of a run on the given rows, head order."""

    def columns(name: str, heads: list[str]) -> np.ndarray:
        return run[name][rows][:, [head_column(run, head) for head in heads]]

    return {"mu": columns("mu", gauss), "sigma": columns("sigma", gauss), "p": columns("p", bern)}


def parameter_count(run_dir: str | Path) -> int | None:
    """Return the run's parameter count from report.json (None without one)."""
    report_path = Path(run_dir) / "report.json"
    if not report_path.exists():
        return None
    with open(report_path) as file:
        return json.load(file).get("run", {}).get("n_params")


def compare(
    run_a: str | Path,
    run_b: str | Path,
    split: str = "val",
    bootstrap_count: int = 200,
    seed: int = 0,
) -> dict[str, Any]:
    """Return the win rule between two finished runs (contract g), positive = A better.

    Hard error: missing keys, duplicate keys, rows in one file only, truths that differ (> 1e-6)
    for a shared row and head, a head with two kinds, non-finite predictions. Heads in one run only
    are listed, not scored.
    """
    from deep.s2 import evaluation  # noqa: PLC0415 - the evaluation code loads with a comparison

    predictions_a, predictions_b = load_pred(run_a, split), load_pred(run_b, split)
    keys_a, rows_b = joined_rows(predictions_a, predictions_b)
    common = [guess for guess in predictions_a["guesses"] if guess in predictions_b["guesses"]]
    if not common:
        raise ValueError("no head in common")
    check_truths(predictions_a, predictions_b, rows_b, common)
    kinds = [predictions_a["kinds"][predictions_a["guesses"].index(guess)] for guess in common]
    gauss = [guess for guess, kind in zip(common, kinds, strict=True) if kind == "gauss"]
    bern = [guess for guess, kind in zip(common, kinds, strict=True) if kind == "bern"]
    rows_a = np.arange(len(keys_a))
    bundle = SimpleNamespace(
        Y=predictions_a["Y"][:, [predictions_a["guesses"].index(guess) for guess in common]],
        guesses=common,
        kinds=kinds,
        epi=predictions_a["epi"],
    )
    result = evaluation.compare_predictions(
        head_predictions(predictions_a, rows_a, gauss, bern),
        head_predictions(predictions_b, rows_b, gauss, bern),
        bundle,
        draw_count=bootstrap_count,
        seed=seed,
    )
    result.update(
        split=split,
        samples=int(len(keys_a)),
        episodes=int(len(np.unique(predictions_a["epi"]))),
        params=[parameter_count(run_a), parameter_count(run_b)],
        runs=[str(run_a), str(run_b)],
        heads_only_a=[guess for guess in predictions_a["guesses"] if guess not in common],
        heads_only_b=[guess for guess in predictions_b["guesses"] if guess not in common],
        note="positive = A better; verdict at 2 SE (episode-block paired bootstrap); "
        "ties go to the smaller model (win rule, proposal)",
    )
    print(json.dumps(result["tallies"]), result["params"])
    return result
