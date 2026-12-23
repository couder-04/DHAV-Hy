"""Shared plotting style for the final-report figures.

Colour semantics used across every division:

    REAL   measured on the Pi, the robot has it too   -> C_REAL
    MODEL  assumed robot hardware, not measured here  -> C_MODEL
    RIG    bench-only, never on the robot             -> C_RIG

    measured value  -> solid fill
    assumed value   -> hatched fill ('//') or dashed line
"""

from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

OUT = pathlib.Path(__file__).resolve().parent.parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

C_REAL = "#1f6f8b"
C_MODEL = "#e08b2a"
C_RIG = "#b23a48"
C_OK = "#4a8c5c"
C_FAIL = "#b23a48"
C_WARN = "#d9a441"
C_NEUTRAL = "#7a7f87"
C_ACCENT = "#5b4b8a"
C_ALT = "#2f6f4f"

CYCLE = [C_REAL, C_MODEL, C_ACCENT, C_ALT, C_RIG, C_WARN, C_NEUTRAL, "#8c6d3f"]

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.size": 9,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.grid": True,
        "grid.color": "#d8dade",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "axes.edgecolor": "#5a5f66",
        "axes.linewidth": 0.8,
        "legend.frameon": False,
    }
)


def finish(ax, *, grid_axis: str = "y"):
    """Strip the top/right spines and keep grid lines on one axis only."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)
    ax.grid(True, axis=grid_axis)
    return ax


def save(fig, name: str) -> pathlib.Path:
    path = OUT / name
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path.relative_to(OUT.parent.parent)}")
    return path


def source_note(fig, text: str):
    """Print the provenance line under the figure, as it is in the markdown caption."""
    fig.text(0.0, -0.035, text, fontsize=7, color="#5a5f66", ha="left", va="top")


def barlabels(ax, bars, fmt="{:.0f}", pad=2, fontsize=7.5, color="#333"):
    for b in bars:
        w, h = b.get_width(), b.get_height()
        if abs(h) >= abs(w):
            ax.annotate(
                fmt.format(h),
                (b.get_x() + w / 2, h),
                textcoords="offset points",
                xytext=(0, pad),
                ha="center",
                va="bottom",
                fontsize=fontsize,
                color=color,
            )
        else:
            ax.annotate(
                fmt.format(w),
                (w, b.get_y() + h / 2),
                textcoords="offset points",
                xytext=(pad, 0),
                ha="left",
                va="center",
                fontsize=fontsize,
                color=color,
            )
