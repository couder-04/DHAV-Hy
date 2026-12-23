"""Plot paired scores and summary measures across arms."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.patches import Rectangle

from deep.s2.plots.jobs import write_figure_table
from deep.s2.plots.style import (
    OKABE_ITO,
    HeatmapOptions,
    draw_heatmap,
    number_or_nan,
    pyplot,
    save_figure,
)

THEORY_COLORS = {
    "strong": OKABE_ITO[2],
    "check training": OKABE_ITO[1],
    "confirmed no": "#BBBBBB",
    "suspect leak": OKABE_ITO[3],
    "partly": OKABE_ITO[4],
    "no claim": "#FFFFFF",
}


def plot_compare(
    result: dict[str, Any], candidate_name: str, reference_name: str, path: str | Path
) -> str:
    """Plot paired R² and two standard errors for each guess."""
    by_guess = result["per_guess"]
    names = list(by_guess)
    estimates = np.array(
        [
            by_guess[guess_name]["est"] if by_guess[guess_name]["est"] is not None else np.nan
            for guess_name in names
        ]
    )
    standard_errors = np.array(
        [
            by_guess[guess_name]["se"] if by_guess[guess_name]["se"] is not None else np.nan
            for guess_name in names
        ]
    )
    colors = [
        (
            OKABE_ITO[0]
            if by_guess[guess_name]["verdict"] == "A"
            else OKABE_ITO[3] if by_guess[guess_name]["verdict"] == "B" else "#999999"
        )
        for guess_name in names
    ]
    figure, axis = pyplot.subplots(figsize=(4.5, 0.22 * len(names) + 1.2))
    positions = np.arange(len(names))
    axis.barh(positions, estimates, color=colors)
    axis.errorbar(
        estimates, positions, xerr=2 * standard_errors, fmt="none", color=OKABE_ITO[7], lw=1
    )
    axis.axvline(0, color=OKABE_ITO[7], lw=1)
    axis.set_yticks(positions, names, fontsize=7)
    tally = result["tally"]
    axis.set_title(
        f"R2({candidate_name}) - R2({reference_name}), bars = 2 SE\n"
        f"{candidate_name} wins {tally['A']} · tie {tally['tie']} · "
        f"{reference_name} wins {tally['B']}"
    )
    return save_figure(figure, path)


def plot_guess_arm_heat(
    table: dict[str, dict[str, float | None]],
    path: str | Path,
    title: str,
    standard_errors: dict[str, dict[str, float | None]] | None = None,
) -> str:
    """Plot per-guess gains in nats per tick and write their table."""
    arms = list(table)
    guesses = sorted({guess for arm in arms for guess in table[arm]})
    gains = (
        np.array([[number_or_nan(table[arm].get(guess)) for arm in arms] for guess in guesses])
        if guesses
        else np.zeros((0, len(arms)))
    )
    color_limit = (
        float(np.nanmax(np.abs(gains))) if gains.size and np.isfinite(gains).any() else 1.0
    )
    rows = [
        {
            "guess": guess,
            "arm": arm,
            "gain": number_or_nan(table[arm].get(guess)),
            "se": number_or_nan((standard_errors or {}).get(arm, {}).get(guess)),
        }
        for guess in guesses
        for arm in arms
    ]
    write_figure_table(rows, path)
    return draw_heatmap(
        gains, guesses, arms, title, HeatmapOptions(path, -color_limit, color_limit, "RdBu")
    )


def plot_gain_vs_time(
    series: dict[str, dict[str, Sequence[float | None]]], edges_s: Sequence[float], path: str | Path
) -> str:
    """Plot gain in nats per tick against seconds since episode start."""
    groups = list(series)
    figure, axes = pyplot.subplots(
        1, max(1, len(groups)), figsize=(3.2 * max(1, len(groups)), 2.6), squeeze=False
    )
    midpoints_s = [
        0.5 * (start_s + min(end_s, 2 * max(start_s, 1)))
        for start_s, end_s in zip(edges_s[:-1], edges_s[1:], strict=False)
    ]
    rows = []
    for axis, group_name in zip(axes[0], groups, strict=False):
        for arm_index, (arm, gains) in enumerate(series[group_name].items()):
            axis.plot(
                midpoints_s[: len(gains)],
                [number_or_nan(gain) for gain in gains],
                marker="o",
                ms=2.5,
                lw=0.9,
                color=OKABE_ITO[arm_index % 8],
                label=arm,
            )
            rows += [
                {
                    "group": group_name,
                    "arm": arm,
                    "t_lo_s": edges_s[bin_index],
                    "t_hi_s": edges_s[bin_index + 1],
                    "gain": number_or_nan(gain),
                }
                for bin_index, gain in enumerate(gains)
            ]
        axis.axhline(0, color=OKABE_ITO[7], lw=0.6)
        axis.set_xscale("symlog", linthresh=1)
        axis.set_xlabel("s since the episode start")
        axis.set_title(group_name)
    axes[0, 0].set_ylabel("gain over prior (nats/tick)")
    axes[0, -1].legend(fontsize=5)
    write_figure_table(rows, path)
    return save_figure(figure, path)


def plot_before_after(
    table: dict[str, dict[str, tuple[float | None, float | None]]], path: str | Path
) -> str:
    """Plot gains in nats per tick before and after the first event."""
    groups = list(table)
    figure, axes = pyplot.subplots(
        1, max(1, len(groups)), figsize=(3.2 * max(1, len(groups)), 2.8), squeeze=False
    )
    rows = []
    for axis, group_name in zip(axes[0], groups, strict=False):
        arms = list(table[group_name])
        positions = np.arange(len(arms))
        before = [number_or_nan(table[group_name][arm][0]) for arm in arms]
        after = [number_or_nan(table[group_name][arm][1]) for arm in arms]
        axis.barh(positions - 0.2, before, height=0.4, color=OKABE_ITO[4], label="before")
        axis.barh(positions + 0.2, after, height=0.4, color=OKABE_ITO[0], label="after")
        axis.set_yticks(positions, arms, fontsize=6)
        axis.axvline(0, color=OKABE_ITO[7], lw=0.6)
        axis.set_title(group_name)
        rows += [
            {
                "group": group_name,
                "arm": arm,
                "before": before[arm_index],
                "after": after[arm_index],
            }
            for arm_index, arm in enumerate(arms)
        ]
    axes[0, -1].legend(fontsize=6)
    figure.suptitle("Gain before vs after the first event (nats/tick)", fontsize=9)
    write_figure_table(rows, path)
    return save_figure(figure, path)


def plot_calibration(table: dict[str, dict[str, float | None]], path: str | Path) -> str:
    """Plot continuous coverage and binary calibration across arms."""
    arms = list(table)
    figure, axes = pyplot.subplots(1, 2, figsize=(8, 0.25 * len(arms) + 1.6))
    positions = np.arange(len(arms))
    coverage_one_sigma = [number_or_nan(table[arm].get("cover1")) for arm in arms]
    coverage_95 = [number_or_nan(table[arm].get("cover95")) for arm in arms]
    axes[0].scatter(coverage_one_sigma, positions, color=OKABE_ITO[0], label="1 sigma")
    axes[0].scatter(coverage_95, positions, color=OKABE_ITO[1], label="95 %")
    for nominal, lower, upper in ((0.683, 0.63, 0.73), (0.95, 0.90, 0.98)):
        axes[0].axvline(nominal, color=OKABE_ITO[7], lw=0.6)
        axes[0].axvspan(lower, upper, color=OKABE_ITO[2], alpha=0.08)
    axes[0].set_yticks(positions, arms, fontsize=6)
    axes[0].set_title("Gaussian coverage (bands = pass ranges)")
    axes[0].legend(fontsize=6)
    slopes = [number_or_nan(table[arm].get("slope")) for arm in arms]
    intercepts = [number_or_nan(table[arm].get("intercept")) for arm in arms]
    axes[1].scatter(slopes, positions, color=OKABE_ITO[3], label="p slope")
    axes[1].scatter(intercepts, positions, color=OKABE_ITO[5], label="logit intercept")
    axes[1].axvspan(0.8, 1.2, color=OKABE_ITO[2], alpha=0.08)
    axes[1].axvspan(-0.2, 0.2, color=OKABE_ITO[2], alpha=0.08)
    axes[1].set_yticks(positions, arms, fontsize=6)
    axes[1].set_title("p calibration (ideal slope 1, intercept 0)")
    axes[1].legend(fontsize=6)
    write_figure_table(
        [
            {
                "arm": arm,
                "cover1": coverage_one_sigma[arm_index],
                "cover95": coverage_95[arm_index],
                "slope": slopes[arm_index],
                "intercept": intercepts[arm_index],
            }
            for arm_index, arm in enumerate(arms)
        ],
        path,
    )
    return save_figure(figure, path)


def plot_probe_retention(table: dict[str, dict[str, float | None]], path: str | Path) -> str:
    """Plot how accurately the models recall a pulse after four and eight seconds."""
    arms = list(table)
    positions = np.arange(len(arms))
    figure, axis = pyplot.subplots(figsize=(5, 0.25 * len(arms) + 1.4))
    rmse_4s = [number_or_nan(table[arm].get("rmse_4s")) for arm in arms]
    rmse_8s = [number_or_nan(table[arm].get("rmse_8s")) for arm in arms]
    axis.barh(positions - 0.2, rmse_4s, height=0.4, color=OKABE_ITO[0], label="4 s after the pulse")
    axis.barh(positions + 0.2, rmse_8s, height=0.4, color=OKABE_ITO[1], label="8 s after")
    axis.axvline(0.2, color=OKABE_ITO[3], lw=1, ls="--", label="0.2 (L4.5)")
    axis.set_yticks(positions, arms, fontsize=6)
    axis.legend(fontsize=6)
    axis.set_title("Memory probe: RMSE of the recalled pulse (report only)")
    write_figure_table(
        [
            {
                "arm": arm,
                **{
                    metric: number_or_nan(table[arm].get(metric))
                    for metric in ("rmse_4s", "rmse_8s", "nopulse_mu", "nopulse_sigma")
                },
            }
            for arm in arms
        ],
        path,
    )
    return save_figure(figure, path)


def plot_ceilings(
    ceilings: dict[str, float | None], best: dict[str, dict[str, Any]], path: str | Path
) -> str:
    """Plot gains in nats per tick against the offline ceilings."""
    heads = sorted(ceilings)
    positions = np.arange(len(heads))
    figure, axis = pyplot.subplots(figsize=(5, 0.2 * len(heads) + 1.4))
    axis.barh(
        positions,
        [number_or_nan(ceilings[head]) for head in heads],
        color="#CCCCCC",
        label="offline ceiling (K5)",
    )
    axis.scatter(
        [number_or_nan(best.get(head, {}).get("gain")) for head in heads],
        positions,
        color=OKABE_ITO[0],
        s=12,
        label="best screen arm",
    )
    axis.set_yticks(positions, heads, fontsize=6)
    axis.axvline(0, color=OKABE_ITO[7], lw=0.6)
    axis.legend(fontsize=6)
    axis.set_title("Ceilings: how much of the reachable gain the screen arms take")
    write_figure_table(
        [
            {
                "head": head,
                "ceiling": number_or_nan(ceilings[head]),
                "best_arm": best.get(head, {}).get("arm"),
                "best_gain": number_or_nan(best.get(head, {}).get("gain")),
            }
            for head in heads
        ],
        path,
    )
    return save_figure(figure, path)


def plot_theory_vs_outcome(rows: Sequence[dict[str, Any]], path: str | Path) -> str:
    """Plot the predicted and observed outcomes for each arm and guess group."""
    arms = sorted({record["arm"] for record in rows})
    groups = sorted({record["group"] for record in rows})
    figure, axis = pyplot.subplots(figsize=(1.9 * len(groups) + 1.5, 0.32 * len(arms) + 1.0))
    for record in rows:
        column, row = groups.index(record["group"]), arms.index(record["arm"])
        axis.add_patch(
            Rectangle(
                (column, row),
                1,
                1,
                fc=THEORY_COLORS.get(record["reading"], "#FFFFFF"),
                ec="#666666",
                lw=0.4,
            )
        )
        axis.text(
            column + 0.5,
            row + 0.5,
            f"{record['theory'] or '-'} / {record['outcome']}\n{record['reading']}",
            ha="center",
            va="center",
            fontsize=5.5,
        )
    axis.set_xlim(0, len(groups))
    axis.set_ylim(len(arms), 0)
    axis.set_xticks(np.arange(len(groups)) + 0.5, groups, fontsize=7)
    axis.set_yticks(np.arange(len(arms)) + 0.5, arms, fontsize=7)
    axis.grid(False)
    axis.set_title("Theory says / outcome says (test plan 19.2)")
    write_figure_table(rows, path)
    return save_figure(figure, path)
