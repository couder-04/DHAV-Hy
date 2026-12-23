"""Graphs of a run from its metrics.jsonl, one PNG per group, with saturation points marked."""
from __future__ import annotations

import json
from pathlib import Path

GROUPS = {
    "rewards": lambda k: k.startswith("reward/"),
    "losses": lambda k: k.startswith("loss/"),
    "speed": lambda k: k in ("achieved/speed_mps", "curriculum/speed_levels", "achieved/tilt_deg", "achieved/cot"),
    "terminations": lambda k: k.startswith("termination/") or k == "done_rate",
    "ppo_health": lambda k: k in ("kl", "clip_fraction", "max_ratio", "explained_variance", "grad_norm", "action_std_min", "action_std_max"),
    "wheels": lambda k: k == "wheel_saturation",
    "throughput": lambda k: k == "steps_per_s",
}


def read_rows(path) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def make_plots(metrics_path, out_dir, flags=()) -> list[Path]:
    """Writes out_dir/<group>.png for each group with data. Returns the files written."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = read_rows(metrics_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k, v in r.items() if isinstance(v, (int, float))})
    x = [r.get("iteration", i) for i, r in enumerate(rows)]
    written = []
    for group, match in GROUPS.items():
        chosen = [k for k in keys if match(k)]
        if not chosen:
            continue
        fig, ax = plt.subplots(figsize=(10, 5))
        for k in chosen:
            pts = [(xi, r[k]) for xi, r in zip(x, rows) if isinstance(r.get(k), (int, float))]
            ax.plot(*zip(*pts), label=k, linewidth=1)
        for f in flags:
            if f["metric"] in chosen or (group == "rewards" and f["metric"] == "reward_total"):
                ax.axvline(f["iteration"], color="gray", linestyle="--", linewidth=0.8)
        ax.set_xlabel("iteration")
        ax.set_title(group.replace("_", " "))
        ax.grid(alpha=0.3)
        if len(chosen) <= 16:
            ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        path = out_dir / f"{group}.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        written.append(path)
    return written
