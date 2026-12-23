"""Score tables of the final report: scores per arm and round, finite means, theory readings."""

import math
from collections.abc import Iterable

import numpy as np

from deep.jobs.graph.context import GraphContext
from deep.jobs.graph.scoring import complete_rounds
from deep.jobs.graph.task_model import key, score_key

READING = {
    ("can", "does"): "strong",
    ("can", "does not"): "check training",
    ("cannot", "does not"): "confirmed no",
    ("cannot", "does"): "suspect leak",
}


def mean_of_finite(values: Iterable[float | None]) -> float | None:
    """Return the mean of the finite values (None when there is none)."""
    finite = [value for value in values if value is not None and math.isfinite(value)]
    return float(np.mean(finite)) if finite else None


def scores_by_round(ctx: GraphContext, arms: list[str]) -> tuple[dict, list[int]]:
    """Return ({arm: {round: score}} from E1 rounds and EX extra rounds, the complete rounds)."""
    main_rounds = int(ctx.rules["rounds"])
    extra_rounds = int(ctx.rules["ex"].get("rounds", 0))
    scores = {}
    for arm in arms:
        for seed in range(main_rounds + extra_rounds):
            run_key = key("E1" if seed < main_rounds else "EX", arm, f"s{seed}")
            score = ctx.result(score_key(run_key)).get("score")
            if score:
                scores.setdefault(arm, {})[seed] = score
    return scores, complete_rounds(ctx, arms)


def reading(theory: str | None, outcome: str) -> str:
    """Return what theory x outcome means (test plan 19.2)."""
    if theory is None or outcome == "no data":
        return "no claim" if theory is None else "no data"
    if theory == "partly":
        return "partly"
    return READING.get((theory, outcome), "?")
