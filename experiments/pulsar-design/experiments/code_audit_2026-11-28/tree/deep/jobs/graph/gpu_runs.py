"""GPU run adapters: S1R, S1A, K1-K5 controls, E1 / EX / L6 / GAIT runs (PK is in packing).

Each control calls train_config(ctx, arm, seed, variant) with the seed and the variant written as
literals in its own body: deep.experiments.controls reads them from this source.
"""

import math
from typing import Any

import numpy as np

from deep.jobs.graph.context import GraphContext
from deep.jobs.graph.rules_loader import sha256_file
from deep.jobs.graph.scoring import block_se, nll_per_guess, score_pred
from deep.jobs.graph.task_model import Task
from deep.jobs.graph.training_runs import (
    c2_prior,
    finite_and_falls,
    load_prediction,
    train,
    train_config,
)
from deep.jobs.scheduling.call import Call

REPEAT_TOLERANCE = 1e-3  # S1R: same seed twice, final loss within this
N6_FIELDS = ("updates", "supervised_ticks", "batch_episodes", "h5")
PROBE_RMSE_MAX = 0.2
PROBE_MU_MAX = 0.1
PROBE_SIGMA_TOLERANCE = 0.2
PROBE_MISSING = 9  # a probe value the run did not report fails its check


def s1r(call: Call, task: Task) -> dict[str, Any]:
    """S1R: the reference arm's smoke run is finite, its loss falls, and a repeat matches."""
    config = train_config(call.ctx, task.params["arm"], 0, "smoke")
    _, first_done = train(call, config, "run_a")
    _, repeat_done = train(call, config, "run_b")
    is_finite, does_fall = finite_and_falls(first_done)
    repeat_diff = abs(float(first_done["loss_last"]) - float(repeat_done["loss_last"]))
    return {
        "ok": is_finite and does_fall and repeat_diff <= REPEAT_TOLERANCE,
        "finite": is_finite,
        "falls": does_fall,
        "repeat_diff": repeat_diff,
        "ups": first_done.get("ups"),
    }


def lr_grid_summary(done_by_lr: dict[float, dict]) -> dict[str, Any]:
    """Return what the S1A LR grid runs show: val_fit loss per LR, speeds, finite, falls, parity."""
    summary = {"lr_loss": {}, "ups": [], "finite": True, "falls": True, "parity_max": None}
    for learning_rate, done in done_by_lr.items():
        is_finite, does_fall = finite_and_falls(done)
        summary["finite"] &= is_finite
        summary["falls"] &= does_fall
        summary["lr_loss"][learning_rate] = float(done.get("val_fit_loss", float("nan")))
        summary["ups"].append(float(done.get("ups") or 0.0))
        if done.get("parity_max") is not None:
            summary["parity_max"] = max(summary["parity_max"] or 0.0, float(done["parity_max"]))
    return summary


def best_lr(lr_loss: dict[float, float]) -> float:
    """Return the LR with the lowest finite val_fit loss (a NaN loss never wins)."""
    return min(
        lr_loss, key=lambda rate: lr_loss[rate] if math.isfinite(lr_loss[rate]) else math.inf
    )


def bf16_matches(ctx: GraphContext, loss_fp32: float, loss_bf16: float) -> bool:
    """Return True when the bf16 branch's val_fit loss is within bf16_match_rel of fp32."""
    tolerance = float(ctx.rules.get("bf16_match_rel", 0.01))
    return math.isfinite(loss_bf16) and abs(loss_bf16 - loss_fp32) <= tolerance * max(
        abs(loss_fp32), 1e-9
    )


def s1a(call: Call, task: Task) -> dict[str, Any]:
    """S1A: 3 LR values on val_fit (the family rule picks later), then bf16 at the best LR."""
    ctx, arm = call.ctx, task.arm
    done_by_lr = {}
    for learning_rate in ctx.rules["lr"]["grid"]:
        config = train_config(ctx, arm, 0, "lr", lr=float(learning_rate))
        _, done_by_lr[float(learning_rate)] = train(call, config, f"lr_{learning_rate:g}")
    grid = lr_grid_summary(done_by_lr)
    best = best_lr(grid["lr_loss"])
    config_fp32 = train_config(ctx, arm, 0, "bf16", lr=best, precision="fp32")
    _, done_fp32 = train(call, config_fp32, "branch_fp32")
    config_bf16 = train_config(ctx, arm, 0, "bf16", lr=best, precision="bf16")
    _, done_bf16 = train(call, config_bf16, "branch_bf16")
    loss_fp32 = float(done_fp32.get("val_fit_loss", float("nan")))
    loss_bf16 = float(done_bf16.get("val_fit_loss", float("nan")))
    is_bf16_kept = bf16_matches(ctx, loss_fp32, loss_bf16)
    is_exempt = arm in ctx.rules.get("parity_exempt", [])
    parity = grid["parity_max"]
    is_parity_ok = is_exempt or (
        parity is not None and parity <= float(ctx.rules.get("parity_tol", 1e-4))
    )
    if grid["ups"] and max(grid["ups"]) > 0:
        ctx.measured_ups[arm] = float(np.median([ups for ups in grid["ups"] if ups > 0]))
    return {
        "ok": grid["finite"] and grid["falls"] and is_parity_ok,
        "lr_loss": grid["lr_loss"],
        "best_lr": best,
        "precision": "bf16" if is_bf16_kept else "fp32",
        "bf16_branch": {"fp32": loss_fp32, "bf16": loss_bf16, "match": is_bf16_kept},
        "parity_max": parity,
        "parity_exempt": is_exempt,
        "ups": ctx.measured_ups.get(arm),
        "finite": grid["finite"],
        "falls": grid["falls"],
        "n6": {name: done_fp32.get(name) for name in N6_FIELDS},
    }


def gaussian_r2(predictions: dict[str, Any]) -> dict[str, float]:
    """Return R2 = 1 - MSE / var(truth) per Gaussian guess (NaN when the truth has no variance)."""
    r2_by_guess = {}
    kinds = predictions["kinds"]
    for index, guess in enumerate(predictions["guesses"]):
        if kinds[index] != "gauss":
            continue
        column = kinds[:index].count("gauss")
        truth, mean = predictions["Y"][:, index], predictions["mu"][:, column]
        is_finite = np.isfinite(truth)
        variance = float(np.var(truth[is_finite])) if is_finite.sum() > 1 else 0.0
        mse = np.mean((truth[is_finite] - mean[is_finite]) ** 2)
        r2_by_guess[guess] = float(1 - mse / variance) if variance > 0 else float("nan")
    return r2_by_guess


def k1(call: Call, task: Task) -> dict[str, Any]:
    """K1: with oracle input, R2 > k1_r2 per Gaussian head; a failed head is masked (most: ALL)."""
    run_dir, _ = train(call, train_config(call.ctx, task.params["arm"], 0, "oracle"), "oracle")
    r2_by_guess = gaussian_r2(load_prediction(run_dir))
    r2_min = float(call.ctx.rules.get("k1_r2", 0.95))
    bad_heads = [guess for guess, r2 in r2_by_guess.items() if not r2 > r2_min]
    is_most = len(bad_heads) > 0.5 * max(1, len(r2_by_guess))
    return {
        "ok": not bad_heads,
        "scope": "ALL" if is_most else "HEAD",
        "heads": bad_heads,
        "r2": r2_by_guess,
    }


def k2(call: Call, task: Task) -> dict[str, Any]:
    """K2: with shuffled labels, the gain over the prior is within 2 SE of 0."""
    run_dir, _ = train(call, train_config(call.ctx, task.params["arm"], 0, "shuffle"), "shuffle")
    predictions = load_prediction(run_dir)
    nll_by_guess = nll_per_guess(predictions, c2_prior(call.ctx))
    if not nll_by_guess:
        raise RuntimeError("K2: no head shared by the prior and the predictions")
    gain_rows = np.stack([prior - model for model, prior, _ in nll_by_guess.values()], 1)
    gain = np.nanmean(gain_rows, 1)
    estimate, se, episode_count = block_se(gain, predictions["epi"])
    return {
        "ok": se is not None and abs(estimate) <= 2 * se,
        "gain": estimate,
        "se": se,
        "n_epi": episode_count,
    }


def k3(call: Call, task: Task) -> dict[str, Any]:
    """K3: overfitting 50 episodes brings the train loss near its floor (gap <= k3_gap)."""
    config = train_config(call.ctx, task.arm, 0, "overfit50", episodes=50)
    _, done = train(call, config, "overfit")
    gap = done.get("overfit_gap")
    if gap is None:
        raise RuntimeError("K3: DONE.json has no overfit_gap")
    return {
        "ok": float(gap) <= float(call.ctx.rules.get("k3_gap", 0.05)),
        "overfit_gap": float(gap),
    }


def k4(call: Call, task: Task) -> dict[str, Any]:
    """K4: memory probe RMSE at 4 s and 8 s, no-pulse mean and sd (report only; a crash is ARM)."""
    try:
        _, done = train(call, train_config(call.ctx, task.arm, 0, "probe"), "probe")
    except Exception as error:  # a crash or NaN masks the arm; every other probe is report only
        return {"ok": False, "scope": "ARM", "error": repr(error)}
    probe = done.get("probe") or {}
    meets_l45 = (
        probe.get("rmse_4s", PROBE_MISSING) <= PROBE_RMSE_MAX
        and probe.get("rmse_8s", PROBE_MISSING) <= PROBE_RMSE_MAX
        and abs(probe.get("nopulse_mu", PROBE_MISSING)) <= PROBE_MU_MAX
        and abs(probe.get("nopulse_sigma", PROBE_MISSING) - 1) <= PROBE_SIGMA_TOLERANCE
    )
    return {"ok": True, "probe": probe, "meets_l45": bool(meets_l45)}


def k5(call: Call, task: Task) -> dict[str, Any]:
    """K5: the offline_ref ceiling per head; heads at or under k5_min_gain are ceiling masks."""
    arm = task.params.get("arm")
    if arm is None:
        raise RuntimeError("K5: no offline_ref arm in rules.json")
    run_dir, _ = train(call, train_config(call.ctx, arm, 0, "ceiling"), "ceiling")
    score = score_pred(load_prediction(run_dir), c2_prior(call.ctx), call.ctx.rules)
    ceiling = {guess: cell["gain"] for guess, cell in score["cells"]["all"].items()}
    min_gain = float(call.ctx.rules.get("k5_min_gain", 0.01))
    flat_heads = sorted(guess for guess, gain in ceiling.items() if not gain > min_gain)
    is_any_learnable = len(flat_heads) < len(ceiling)
    return {
        "ok": is_any_learnable,
        "scope": "ALL" if not is_any_learnable else "HEAD",
        "ceiling": ceiling,
        "ceiling_masks": flat_heads,
        "heads": [] if is_any_learnable else flat_heads,
    }


def e1(call: Call, task: Task) -> dict[str, Any]:
    """E1 / EX / L6 / GAIT: one run, fixed updates, checkpoint verified, output contract, N6."""
    ctx = call.ctx
    variant = task.params.get("variant", "e1")
    extra = {name: task.params[name] for name in ("switch", "frac") if name in task.params}
    run_dir, done = train(call, train_config(ctx, task.arm, task.seed, variant, **extra), "run")
    load_prediction(run_dir)  # contract (a) checks, raises on a bad file
    checkpoint = done.get("checkpoint")
    is_checkpoint_ok = (
        bool(checkpoint)
        and (run_dir / checkpoint).exists()
        and sha256_file(run_dir / checkpoint) == done.get("checkpoint_sha256")
    )
    is_curve = variant == "curve"
    wanted_updates = int(
        ctx.rules["updates"] * (float(extra.get("frac", 1.0)) if is_curve else 1.0)
    )
    done_updates = int(done.get("updates", -1))
    is_updates_ok = done_updates > 0 if is_curve else done_updates == wanted_updates
    return {
        "ok": is_checkpoint_ok and is_updates_ok,
        "run_dir": str(run_dir),
        "checkpoint_ok": is_checkpoint_ok,
        "updates": done.get("updates"),
        "n6": {name: done.get(name) for name in N6_FIELDS},
        "ups": done.get("ups"),
    }
