"""Headless figure rendering, shared palette and numerical sidecars."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import SupportsFloat

import matplotlib
import numpy as np
from matplotlib.figure import Figure

matplotlib.use("Agg")
from matplotlib import pyplot

OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#56B4E9", "#CC79A7", "#F0E442", "#000000"]
pyplot.rcParams.update(
    {
        "figure.dpi": 120,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 9,
        "axes.titlesize": 10,
    }
)


@dataclass(frozen=True)
class HeatmapOptions:
    """Output path and color scale for a score heatmap."""

    path: str | Path
    minimum: float
    maximum: float
    color_map: str


def save_figure(figure: Figure, path: str | Path) -> str:
    """Write a PNG and close the figure."""
    figure.tight_layout()
    figure.savefig(path)
    pyplot.close(figure)
    return str(path)


def draw_heatmap(
    values: np.ndarray,
    row_names: Sequence[str],
    column_names: Sequence[str],
    title: str,
    options: HeatmapOptions,
) -> str:
    """Draw a labeled floating (row_count, column_count) score matrix."""
    figure, axis = pyplot.subplots(
        figsize=(0.35 * len(column_names) + 2.5, 0.22 * len(row_names) + 1.2)
    )
    image = axis.imshow(
        values, aspect="auto", vmin=options.minimum, vmax=options.maximum, cmap=options.color_map
    )
    axis.set_xticks(range(len(column_names)), column_names, rotation=60, ha="right", fontsize=6)
    axis.set_yticks(range(len(row_names)), row_names, fontsize=6)
    axis.grid(False)
    figure.colorbar(image, ax=axis, fraction=0.03)
    axis.set_title(title)
    return save_figure(figure, options.path)


def number_or_nan(value: SupportsFloat | None) -> float:
    """Convert a report value to float, with missing values represented by NaN."""
    return np.nan if value is None else float(value)
