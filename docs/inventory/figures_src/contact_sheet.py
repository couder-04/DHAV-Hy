"""Tile the generated PNGs into review sheets: `python contact_sheet.py d01 d02 ...`."""

from __future__ import annotations

import math
import pathlib
import sys

import matplotlib.image as mpimg

from style import OUT, plt

SHEETS = pathlib.Path(__file__).resolve().parent / "_sheets"
SHEETS.mkdir(exist_ok=True)


def sheet(prefixes: list[str], name: str, cols: int = 3):
    files = sorted(p for p in OUT.glob("*.png") if any(p.name.startswith(x) for x in prefixes))
    if not files:
        print("no figures match", prefixes)
        return
    rows = math.ceil(len(files) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(6.4 * cols, 3.9 * rows))
    axes = [axes] if rows * cols == 1 else list(axes.ravel())
    for ax, path in zip(axes, files):
        ax.imshow(mpimg.imread(path))
        ax.set_title(path.name, fontsize=9)
        ax.axis("off")
    for ax in axes[len(files):]:
        ax.axis("off")
    out = SHEETS / f"{name}.png"
    fig.savefig(out, dpi=95, bbox_inches="tight")
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    args = sys.argv[1:] or ["d01", "d02", "d03", "d04", "d05"]
    sheet(args, "_".join(args))
