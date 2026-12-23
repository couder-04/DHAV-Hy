"""Plot individual run scores, training curves and seed rounds."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from deep.s2.plots.jobs import write_figure_table
from deep.s2.plots.style import (
    OKABE_ITO,
    number_or_nan,
    pyplot,
    save_figure,
)


def plot_run_curves(rows: Sequence[dict[str, Any]], path: str | Path, title: str = "") -> str:
    """Plot logged updates, loss, gain, learning rate and gradient norm."""
    updates = [record.get("update", row_index) for row_index, record in enumerate(rows)]
    figure, axes = pyplot.subplots(1, 4, figsize=(12, 2.6))
    flat = []
    for row_index, record in enumerate(rows):
        gain = record.get("gain") or {}
        head_gains = [value for value in gain.values() if value is not None]
        flat.append(
            {
                "update": updates[row_index],
                "loss": record.get("loss"),
                "lr": record.get("lr"),
                "grad_norm": record.get("grad_norm"),
                "ups": record.get("ups"),
                "gain_mean": float(np.mean(head_gains)) if head_gains else None,
                **{
                    f"part_{part}": value
                    for part, value in (record.get("loss_parts") or {}).items()
                },
            }
        )
    axes[0].plot(
        updates,
        [number_or_nan(record.get("loss")) for record in rows],
        color=OKABE_ITO[0],
        label="loss",
    )
    parts = sorted({part for record in rows for part in (record.get("loss_parts") or {})})
    for part_index, part in enumerate(parts[:6]):
        axes[0].plot(
            updates,
            [number_or_nan((record.get("loss_parts") or {}).get(part)) for record in rows],
            lw=0.7,
            color=OKABE_ITO[(part_index + 1) % 8],
            label=part,
        )
    axes[0].legend(fontsize=5)
    axes[0].set_title("train loss")
    gains = [
        [value for value in (record.get("gain") or {}).values() if value is not None]
        for record in rows
    ]
    axes[1].plot(
        updates,
        [np.mean(value) if value else np.nan for value in gains],
        color=OKABE_ITO[2],
        label="mean",
    )
    axes[1].fill_between(
        updates,
        [min(value) if value else np.nan for value in gains],
        [max(value) if value else np.nan for value in gains],
        color=OKABE_ITO[2],
        alpha=0.2,
        label="min-max over heads",
    )
    axes[1].axhline(0, color=OKABE_ITO[7], lw=0.6)
    axes[1].legend(fontsize=5)
    axes[1].set_title("gain over prior on val_fit (nats/tick)")
    axes[2].plot(updates, [number_or_nan(record.get("lr")) for record in rows], color=OKABE_ITO[1])
    axes[2].set_title("learning rate")
    axes[3].plot(
        updates, [number_or_nan(record.get("grad_norm")) for record in rows], color=OKABE_ITO[3]
    )
    axes[3].set_title("grad norm")
    for axis in axes:
        axis.set_xlabel("update")
    figure.suptitle(title, fontsize=9)
    write_figure_table(flat, path)
    return save_figure(figure, path)


def plot_seed_bars(
    round_gains: dict[str, dict[str, Sequence[float | None]]], path: str | Path
) -> str:
    """Plot seed-round gains and mean plus or minus one standard error."""
    groups = list(round_gains)
    figure, axes = pyplot.subplots(
        1, max(1, len(groups)), figsize=(3.2 * max(1, len(groups)), 2.8), squeeze=False
    )
    rows = []
    for axis, group in zip(axes[0], groups, strict=False):
        arms = list(round_gains[group])
        for arm_index, arm in enumerate(arms):
            gains = np.array([number_or_nan(value) for value in round_gains[group][arm]])
            mean = float(np.nanmean(gains)) if np.isfinite(gains).any() else np.nan
            standard_error = (
                float(np.nanstd(gains, ddof=1) / np.sqrt(np.isfinite(gains).sum()))
                if np.isfinite(gains).sum() > 1
                else np.nan
            )
            axis.errorbar(
                [mean],
                [arm_index],
                xerr=[[standard_error], [standard_error]] if np.isfinite(standard_error) else None,
                fmt="o",
                color=OKABE_ITO[arm_index % 8],
                ms=4,
            )
            axis.scatter(
                gains, [arm_index] * len(gains), color=OKABE_ITO[arm_index % 8], s=6, alpha=0.6
            )
            rows.append(
                {
                    "group": group,
                    "arm": arm,
                    "mean": mean,
                    "se_rounds": standard_error,
                    "rounds": len(gains),
                    **{
                        f"round_{round_index}": float(value)
                        for round_index, value in enumerate(gains)
                    },
                }
            )
        axis.set_yticks(range(len(arms)), arms, fontsize=6)
        axis.axvline(0, color=OKABE_ITO[7], lw=0.6)
        axis.set_title(group)
    figure.suptitle(
        "Group gain per seed round (dots), mean +- 1 SE over complete rounds", fontsize=9
    )
    write_figure_table(rows, path)
    return save_figure(figure, path)
