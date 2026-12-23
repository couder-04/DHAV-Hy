"""Plot the scores and diagnostics of one finished run (its report.json)."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from deep.s2.plots.style import (
    OKABE_ITO,
    HeatmapOptions,
    draw_heatmap,
    pyplot,
    save_figure,
)


def plot_run(
    report: dict[str, Any], history: Sequence[dict[str, Any]], output_dir: str | Path
) -> list[str]:
    """Plot training history, guess scores and layer diagnostics; return the PNG paths."""
    output_dir = Path(output_dir)
    paths = []
    if history:
        paths += _plot_training_curve(report, history, output_dir)
    guesses = report["guesses"]
    continuous_names = [
        guess_name for guess_name in guesses if guesses[guess_name]["kind"] == "gauss"
    ]
    binary_names = [guess_name for guess_name in guesses if guesses[guess_name]["kind"] == "bern"]
    if continuous_names:
        paths += _plot_amounts(report, continuous_names, output_dir)
    if binary_names:
        paths += _plot_yes_no(report, binary_names, output_dir)
    paths += _plot_mixing(report, output_dir)
    paths += _plot_layer_tests(report, output_dir)
    return paths


def _plot_training_curve(
    report: dict[str, Any], history: Sequence[dict[str, Any]], output_dir: Path
) -> list[str]:
    paths = []
    figure, axis = pyplot.subplots(figsize=(4.5, 2.8))
    epochs = [record["epoch"] for record in history]
    axis.plot(
        epochs, [record["train"] for record in history], color=OKABE_ITO[0], lw=2, label="train"
    )
    axis.plot(
        epochs,
        [record["val"] for record in history],
        color=OKABE_ITO[1],
        lw=2,
        label="validation episodes",
    )
    axis.set_xlabel("epoch")
    axis.set_ylabel("loss")
    axis.legend()
    axis.set_title(f"Training: {report['run']['name']}")
    paths.append(save_figure(figure, output_dir / "train_curve.png"))
    return paths


def _plot_amounts(
    report: dict[str, Any], continuous_names: list[str], output_dir: Path
) -> list[str]:
    guesses = report["guesses"]
    paths = []
    r2 = [
        (
            guesses[guess_name]["r2_boot"]["est"]
            if guesses[guess_name]["r2_boot"]["est"] is not None
            else np.nan
        )
        for guess_name in continuous_names
    ]
    lower = [
        (
            guesses[guess_name]["r2_boot"]["lo"]
            if guesses[guess_name]["r2_boot"]["lo"] is not None
            else np.nan
        )
        for guess_name in continuous_names
    ]
    upper = [
        (
            guesses[guess_name]["r2_boot"]["hi"]
            if guesses[guess_name]["r2_boot"]["hi"] is not None
            else np.nan
        )
        for guess_name in continuous_names
    ]
    figure, axis = pyplot.subplots(figsize=(4.5, 0.22 * len(continuous_names) + 1))
    positions = np.arange(len(continuous_names))
    axis.barh(positions, np.clip(r2, -0.2, 1), color=OKABE_ITO[0])
    axis.errorbar(
        np.clip(r2, -0.2, 1),
        positions,
        xerr=[np.clip(np.array(r2) - lower, 0, None), np.clip(np.array(upper) - r2, 0, None)],
        fmt="none",
        color=OKABE_ITO[7],
        lw=1,
    )
    axis.set_yticks(positions, continuous_names, fontsize=7)
    axis.set_xlim(-0.2, 1)
    axis.set_xlabel(
        f"R2 on unseen episodes (95 % episode bootstrap, {report['episodes']} episodes)"
    )
    axis.set_title("Amounts: how much of each truth the guess explains")
    paths.append(save_figure(figure, output_dir / "r2_per_guess.png"))
    coverage_one_sigma = [
        guesses[guess_name]["slices"]["all"].get("cover_1sigma", np.nan)
        for guess_name in continuous_names
    ]
    coverage_two_sigma = [
        guesses[guess_name]["slices"]["all"].get("cover_2sigma", np.nan)
        for guess_name in continuous_names
    ]
    figure, axis = pyplot.subplots(figsize=(4.5, 0.22 * len(continuous_names) + 1))
    axis.scatter(
        coverage_one_sigma, positions, color=OKABE_ITO[0], label="inside 1 sigma", zorder=3
    )
    axis.scatter(
        coverage_two_sigma, positions, color=OKABE_ITO[1], label="inside 2 sigma", zorder=3
    )
    axis.axvline(0.683, color=OKABE_ITO[0], lw=1, ls="--")
    axis.axvline(0.954, color=OKABE_ITO[1], lw=1, ls="--")
    axis.set_yticks(positions, continuous_names, fontsize=7)
    axis.set_xlim(0, 1)
    axis.legend(loc="lower left", fontsize=7)
    axis.set_title("Is the spread honest?\n(dashed: 68 % and 95 %, what an honest spread gives)")
    paths.append(save_figure(figure, output_dir / "coverage.png"))
    figure, axis = pyplot.subplots(figsize=(4, 3.5))
    for guess_index, guess_name in enumerate(continuous_names[:8]):
        curve = guesses[guess_name]["slices"]["all"].get("calibration_curve", {})
        if curve:
            axis.plot(
                [float(level) for level in curve],
                list(curve.values()),
                color=OKABE_ITO[guess_index % len(OKABE_ITO)],
                lw=1.5,
                label=guess_name,
            )
    axis.plot([0, 1], [0, 1], color=OKABE_ITO[7], lw=1, ls="--")
    axis.set_xlabel("nominal interval")
    axis.set_ylabel("share of truths inside")
    axis.legend(fontsize=6)
    axis.set_title("Calibration curves (first 8 amounts)")
    paths.append(save_figure(figure, output_dir / "calibration.png"))
    slice_names = [slice_name for slice_name in guesses[continuous_names[0]]["slices"]]
    slice_scores = np.array(
        [
            [
                (
                    guesses[guess_name]["slices"].get(slice_name, {}).get("r2", np.nan)
                    if guesses[guess_name]["slices"].get(slice_name, {}).get("r2") is not None
                    else np.nan
                )
                for slice_name in slice_names
            ]
            for guess_name in continuous_names
        ],
        dtype=float,
    )
    paths.append(
        draw_heatmap(
            slice_scores,
            continuous_names,
            slice_names,
            "R2 by slice",
            HeatmapOptions(output_dir / "r2_by_slice.png", -0.2, 1, "Blues"),
        )
    )
    return paths


def _plot_yes_no(report: dict[str, Any], binary_names: list[str], output_dir: Path) -> list[str]:
    guesses = report["guesses"]
    paths = []
    auc = [
        (
            guesses[guess_name]["auc_boot"]["est"]
            if guesses[guess_name]["auc_boot"]["est"] is not None
            else np.nan
        )
        for guess_name in binary_names
    ]
    pr = [
        (
            guesses[guess_name]["prauc_boot"]["est"]
            if guesses[guess_name]["prauc_boot"]["est"] is not None
            else np.nan
        )
        for guess_name in binary_names
    ]
    base = [
        guesses[guess_name]["slices"]["all"].get("base_rate", np.nan) for guess_name in binary_names
    ]
    figure, axis = pyplot.subplots(figsize=(4.5, 0.3 * len(binary_names) + 1))
    positions = np.arange(len(binary_names))
    axis.barh(positions - 0.2, auc, height=0.4, color=OKABE_ITO[0], label="ROC-AUC")
    axis.barh(positions + 0.2, pr, height=0.4, color=OKABE_ITO[1], label="PR-AUC")
    axis.scatter(
        base,
        positions + 0.2,
        marker="|",
        s=120,
        color=OKABE_ITO[7],
        label="base rate (PR-AUC of a coin)",
    )
    axis.set_yticks(positions, binary_names, fontsize=7)
    axis.set_xlim(0, 1)
    axis.legend(fontsize=6, loc="lower right")
    axis.set_title("Yes/no guesses")
    paths.append(save_figure(figure, output_dir / "yes_no.png"))
    return paths


def _plot_mixing(report: dict[str, Any], output_dir: Path) -> list[str]:
    paths = []
    mixing = report.get("mixing")
    if mixing:
        partial_correlations = np.array(
            [
                [
                    (
                        mixing["partial_corr_error_vs_truth"][guess_name][truth_name]
                        if mixing["partial_corr_error_vs_truth"][guess_name][truth_name] is not None
                        else np.nan
                    )
                    for truth_name in mixing["truth_names"]
                ]
                for guess_name in mixing["names"]
            ],
            dtype=float,
        )
        paths.append(
            draw_heatmap(
                partial_correlations,
                mixing["names"],
                mixing["truth_names"],
                "Mixing: partial corr(error of guess, true world value)",
                HeatmapOptions(output_dir / "mixing.png", -0.5, 0.5, "RdBu_r"),
            )
        )
    return paths


def _plot_layer_tests(report: dict[str, Any], output_dir: Path) -> list[str]:
    paths = []
    layer_tests = report.get("layer_tests", {})
    if layer_tests.get("memory"):
        memory = layer_tests["memory"]
        names = list(memory["profile"])
        scores = np.array([memory["profile"][guess_name] for guess_name in names])
        scores = scores / np.maximum(scores.max(1, keepdims=True), 1e-12)
        paths.append(
            draw_heatmap(
                scores,
                names,
                memory["rows"],
                "Memory profile: |d mu / d input| by age (row max = 1)",
                HeatmapOptions(output_dir / "memory_profile.png", 0, 1, "Blues"),
            )
        )
    if layer_tests.get("permutation"):
        permutation = layer_tests["permutation"]
        layers = list(permutation)
        names = list(permutation[layers[0]])
        scores = np.array(
            [[permutation[layer][guess_name] for layer in layers] for guess_name in names]
        )
        paths.append(
            draw_heatmap(
                scores,
                names,
                layers,
                "Layer test 2: NLL rise when a layer is shuffled",
                HeatmapOptions(
                    output_dir / "permutation.png", 0, np.nanpercentile(scores, 95) or 1, "Blues"
                ),
            )
        )
    return paths
