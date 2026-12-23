"""SC scoring stand-in: NLL gain over the C2 prior per guess and cell, block SE, win rule.

Scoring is a stand-in until the frozen score spec (FRZ) is wired. Predictions follow contract (a)
(val_pred.npz): rows are ticks; "Y" (rows, guesses) the truth, "mu" / "sigma" (rows, gaussian
guesses) and "p" (rows, bernoulli guesses) the model, "epi" (rows,) the episode id, "t" (rows,) the
time in s, "events" (rows, event names) the event flags. Gains are in nats per tick.
"""

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from deep.jobs.graph.context import GraphContext
from deep.jobs.graph.task_model import Task, key
from deep.jobs.graph.training_runs import c2_prior, load_prediction
from deep.jobs.scheduling.call import Call

LN2PI = 0.5 * math.log(2 * math.pi)
P_CLIP = 1e-6
SD_FLOOR = 1e-9
Z_95 = 1.959964
CALIBRATION_NEWTON_STEPS = 25
LOGIT_CLIP = 30
DEFAULT_TIME_BINS_S = [0, 1, 3, 6, 12, 1e9]


def gaussian_nll(truth: np.ndarray, predictions: dict, prior: dict, column: int) -> tuple:
    """Return the per-row NLL of the model and of the prior for one Gaussian guess."""
    mean = predictions["mu"][:, column].astype(np.float64)
    sigma = predictions["sigma"][:, column].astype(np.float64)
    prior_mean, prior_sd = float(prior["mu"]), max(float(prior["sd"]), SD_FLOOR)
    model_nll = LN2PI + np.log(sigma) + 0.5 * ((truth - mean) / sigma) ** 2
    prior_nll = LN2PI + math.log(prior_sd) + 0.5 * ((truth - prior_mean) / prior_sd) ** 2
    return model_nll, prior_nll


def bernoulli_nll(truth: np.ndarray, predictions: dict, prior: dict, column: int) -> tuple:
    """Return the per-row NLL of the model and of the prior for one Bernoulli guess."""
    probability = np.clip(predictions["p"][:, column].astype(np.float64), P_CLIP, 1 - P_CLIP)
    prior_probability = float(np.clip(prior["p"], P_CLIP, 1 - P_CLIP))
    outcome = np.nan_to_num(truth)
    model_nll = -(outcome * np.log(probability) + (1 - outcome) * np.log(1 - probability))
    prior_nll = -(
        outcome * math.log(prior_probability) + (1 - outcome) * math.log(1 - prior_probability)
    )
    return model_nll, prior_nll


def nll_per_guess(predictions: dict[str, Any], prior: dict[str, dict]) -> dict[str, tuple]:
    """Return {guess: (model NLL (rows,), prior NLL (rows,), finite-truth mask (rows,))}.

    Rows whose truth is not finite are NaN in both NLL arrays. Guesses without a prior are left out.
    """
    nll_by_guess, kinds = {}, predictions["kinds"]
    for index, guess in enumerate(predictions["guesses"]):
        if guess not in prior:
            continue
        truth = predictions["Y"][:, index].astype(np.float64)
        is_finite = np.isfinite(truth)
        column = kinds[:index].count(kinds[index])  # column among the guesses of the same kind
        nll_of_kind = gaussian_nll if kinds[index] == "gauss" else bernoulli_nll
        model_nll, prior_nll = nll_of_kind(truth, predictions, prior[guess], column)
        nll_by_guess[guess] = (
            np.where(is_finite, model_nll, np.nan),
            np.where(is_finite, prior_nll, np.nan),
            is_finite,
        )
    return nll_by_guess


def block_se(
    values: np.ndarray, episodes: np.ndarray, bootstrap_count: int = 200, seed: int = 0
) -> tuple[float, float | None, int]:
    """Return (row mean, episode-block bootstrap SE, episode count) of values.

    The SE is None with fewer than 2 episodes; NaN values are left out.
    """
    is_finite = np.isfinite(values)
    values, episodes = values[is_finite], episodes[is_finite]
    if not len(values):
        return float("nan"), None, 0
    unique_episodes, episode_index = np.unique(episodes, return_inverse=True)
    sum_per_episode = np.bincount(episode_index, values)
    rows_per_episode = np.bincount(episode_index).astype(np.float64)
    estimate = float(sum_per_episode.sum() / rows_per_episode.sum())
    if len(unique_episodes) < 2:
        return estimate, None, len(unique_episodes)
    generator = np.random.default_rng(seed)
    draws = generator.integers(0, len(unique_episodes), (bootstrap_count, len(unique_episodes)))
    bootstrap_means = sum_per_episode[draws].sum(1) / rows_per_episode[draws].sum(1)
    return estimate, float(bootstrap_means.std(ddof=1)), len(unique_episodes)


def calibration(predictions: dict[str, Any], index: int, rows: np.ndarray) -> dict[str, float]:
    """Return the calibration of one guess on the given rows.

    Gaussian: share of |z| < 1 and < 1.96. Bernoulli: intercept and slope of y ~ sigmoid(a + b
    logit p) by Newton steps (ideal a = 0, b = 1).
    """
    kinds = predictions["kinds"]
    column = kinds[:index].count(kinds[index])
    truth = predictions["Y"][rows, index].astype(np.float64)
    if kinds[index] == "gauss":
        z_score = (truth - predictions["mu"][rows, column]) / predictions["sigma"][rows, column]
        return {
            "cover1": float(np.mean(np.abs(z_score) < 1.0)),
            "cover95": float(np.mean(np.abs(z_score) < Z_95)),
        }
    probability = np.clip(predictions["p"][rows, column].astype(np.float64), P_CLIP, 1 - P_CLIP)
    logit = np.log(probability / (1 - probability))
    weights = np.zeros(2)
    design = np.stack([np.ones_like(logit), logit], 1)
    for _ in range(CALIBRATION_NEWTON_STEPS):
        fitted = 1 / (1 + np.exp(-np.clip(design @ weights, -LOGIT_CLIP, LOGIT_CLIP)))
        hessian = design.T @ (design * (fitted * (1 - fitted))[:, None]) + 1e-6 * np.eye(2)
        weights = weights - np.linalg.solve(hessian, design.T @ (fitted - truth))
    return {"intercept": float(weights[0]), "slope": float(weights[1])}


def score_cells(predictions: dict[str, Any]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Return the row masks of the cells all / before / after the first event, and time since start.

    The first event is a slip or a saturation seen (event flags slip_seen, sat_seen > 0.5).
    """
    event_names = predictions["event_names"]
    events = predictions["events"]
    if "t_since_start" in event_names:
        time_since_start_s = events[:, event_names.index("t_since_start")]
    else:
        time_since_start_s = predictions["t"] - predictions["t"].min()
    is_after_event = np.zeros(len(predictions["epi"]), bool)
    for name in ("slip_seen", "sat_seen"):
        if name in event_names:
            is_after_event |= events[:, event_names.index(name)] > 0.5
    cells = {"all": np.ones(len(is_after_event), bool), "before": ~is_after_event}
    cells["after"] = is_after_event
    return cells, time_since_start_s


def score_pred(
    predictions: dict[str, Any],
    prior: dict[str, dict],
    rules: dict[str, Any],
    bootstrap_count: int = 200,
    seed: int = 0,
) -> dict[str, Any]:
    """Return one run's scores: {cells, time, before_after, calib}.

    Cells: all, before / after the first event. Time bins by seconds since the start
    (rules time_bins_s). A cell under cells_min_episodes episodes is marked insufficient.
    """
    cells, time_since_start_s = score_cells(predictions)
    bin_edges_s = list(rules.get("time_bins_s", DEFAULT_TIME_BINS_S))
    min_episodes = int(rules.get("cells_min_episodes", 100))
    nll_by_guess = nll_per_guess(predictions, prior)
    score = {"cells": {}, "time": {"edges_s": bin_edges_s}, "before_after": {}, "calib": {}}
    for cell, in_cell in cells.items():
        table = {}
        for guess, (model_nll, prior_nll, _) in nll_by_guess.items():
            gain = np.where(in_cell, prior_nll - model_nll, np.nan)
            estimate, se, episode_count = block_se(gain, predictions["epi"], bootstrap_count, seed)
            table[guess] = {
                "gain": estimate, "se": se, "n_epi": episode_count,
                "insufficient": episode_count < min_episodes,
            }  # fmt: skip
        score["cells"][cell] = table
    for guess, (model_nll, prior_nll, is_finite) in nll_by_guess.items():
        gains = []
        for low_s, high_s in zip(bin_edges_s[:-1], bin_edges_s[1:], strict=True):
            in_bin = is_finite & (time_since_start_s >= low_s) & (time_since_start_s < high_s)
            gains.append(
                float(np.nanmean((prior_nll - model_nll)[in_bin])) if in_bin.any() else None
            )
        score["time"][guess] = gains
        score["before_after"][guess] = {
            cell: score["cells"][cell][guess]["gain"] for cell in ("before", "after")
        }
        index = predictions["guesses"].index(guess)
        score["calib"][guess] = (
            calibration(predictions, index, is_finite) if is_finite.any() else {}
        )
    return score


def group_gain(
    score: dict[str, Any], heads: list[str], cell: str = "all"
) -> tuple[float | None, float | None]:
    """Return (mean gain, SE) over a guess group's heads in one cell.

    The SE is the root mean square of the head SEs divided by sqrt(head count).
    """
    table = score["cells"].get(cell, {})
    scored_heads = [head for head in heads if head in table and math.isfinite(table[head]["gain"])]
    if not scored_heads:
        return None, None
    gain = float(np.mean([table[head]["gain"] for head in scored_heads]))
    head_ses = [table[head]["se"] for head in scored_heads if table[head]["se"] is not None]
    se = float(math.sqrt(np.mean(np.square(head_ses)) / len(scored_heads))) if head_ses else None
    return gain, se


def complete_rounds(ctx: GraphContext, arms: list[str], task_id: str = "E1") -> list[int]:
    """Return the seed rounds where every live arm has its run AND its SC passed.

    Only these rounds may enter a comparison. Rounds past rules.rounds are the EX rounds.
    """
    main_rounds = int(ctx.rules["rounds"])
    round_count = main_rounds + int(ctx.rules["ex"].get("rounds", 0))
    live_arms = [arm for arm in arms if arm not in ctx.masks["arms"]]
    rounds = []
    for seed in range(round_count):
        is_complete = bool(live_arms)
        for arm in live_arms:
            run_key = key(task_id if seed < main_rounds else "EX", arm, f"s{seed}")
            score_task_key = key("SC", run_key.replace("[", ":").rstrip("]"))
            if ctx.state.get(run_key) != "PASS" or ctx.state.get(score_task_key) != "PASS":
                is_complete = False
                break
        if is_complete:
            rounds.append(seed)
    return rounds


def win_rule(
    per_arm: dict[str, tuple[float | None, float | None]], z: float = 2.0
) -> tuple[str, str | None, list[str]]:
    """Return (verdict, winner, tie set) of the stand-in win rule on {arm: (mean gain, SE)}.

    Winner if the best beats every other arm by z x the joint SE, else the tie set (arms within z
    joint SE of the best). Integration wires the frozen rule (experiments.compare /
    evaluation.compare_predictions, calibrated by WNULL).
    """
    arms = sorted(
        (arm for arm in per_arm if per_arm[arm][0] is not None), key=lambda arm: -per_arm[arm][0]
    )
    if not arms:
        return "INCOMPLETE", None, []
    best_arm = arms[0]
    best_gain, best_se = per_arm[best_arm]
    tie_set = [best_arm]
    for arm in arms[1:]:
        gain, se = per_arm[arm]
        joint_se = math.sqrt((best_se or 0.0) ** 2 + (se or 0.0) ** 2)
        if best_gain - gain <= z * joint_se:
            tie_set.append(arm)
    return ("winner", best_arm, [best_arm]) if len(tie_set) == 1 else ("tie", None, tie_set)


def sc(call: Call, task: Task) -> dict[str, Any]:
    """SC (and SC6): score one finished run against the C2 prior; write score.json."""
    ctx = call.ctx
    run_dir = ctx.result(task.params["run"]).get("run_dir")
    if not run_dir:
        raise RuntimeError(f"{task.params['run']} has no run_dir")
    score = score_pred(load_prediction(run_dir), c2_prior(ctx), ctx.rules)
    score.update(
        run=task.params["run"], arm=task.arm, seed=task.seed, variant=task.params.get("variant")
    )
    with open(Path(call.dir) / "score.json", "w") as file:
        json.dump(score, file, indent=1, default=float)
    return {"ok": True, "score": score}
