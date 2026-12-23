"""Plot validation summaries across completed study runs."""

import json
from pathlib import Path

import numpy as np

from deep.s2.plots.style import OKABE_ITO, pyplot, save_figure


def plot_study(plan_dir: str | Path, output_dir: str | Path | None = None) -> list[str]:
    """Plot the mean R² and ROC AUC of each run and write the study summary."""
    plan_dir = Path(plan_dir)
    output_dir = Path(output_dir or plan_dir / "figures")
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for report_path in sorted((plan_dir / "runs").glob("*/report.json")):
        with open(report_path) as report_file:
            record = json.load(report_file)
        guesses = record["guesses"]
        r2_values = [
            guesses[guess_name]["r2_boot"]["est"]
            for guess_name in guesses
            if guesses[guess_name]["kind"] == "gauss"
            and guesses[guess_name]["r2_boot"]["est"] is not None
        ]
        auc_values = [
            guesses[guess_name]["auc_boot"]["est"]
            for guess_name in guesses
            if guesses[guess_name]["kind"] == "bern"
            and guesses[guess_name]["auc_boot"]["est"] is not None
        ]
        rows.append(
            (
                report_path.parent.name,
                np.mean(r2_values) if r2_values else np.nan,
                np.mean(auc_values) if auc_values else np.nan,
                record["run"]["n_params"],
            )
        )
    paths = []
    for prefix in ("fades", "curve", "switch", "layers", "rival", "fill", "cmd", "labels"):
        selected_runs = [record for record in rows if record[0].split("_", 1)[1].startswith(prefix)]
        if not selected_runs:
            continue
        figure, axis = pyplot.subplots(figsize=(5, 0.3 * len(selected_runs) + 1.2))
        positions = np.arange(len(selected_runs))
        axis.barh(
            positions - 0.2,
            [record[1] for record in selected_runs],
            height=0.4,
            color=OKABE_ITO[0],
            label="mean R2 (amounts)",
        )
        axis.barh(
            positions + 0.2,
            [record[2] for record in selected_runs],
            height=0.4,
            color=OKABE_ITO[1],
            label="mean ROC-AUC (yes/no)",
        )
        axis.set_yticks(
            positions,
            [f"{record[0].split('_', 1)[1]}  ({record[3] or '-'} w)" for record in selected_runs],
            fontsize=7,
        )
        axis.set_xlim(0, 1)
        axis.legend(fontsize=6, loc="lower right")
        axis.set_title(f"Study '{prefix}': one bar per run (the win rule decides, not these means)")
        paths.append(save_figure(figure, output_dir / f"study_{prefix}.png"))
    summary = [
        {"run": record[0], "mean_r2": record[1], "mean_auc": record[2], "n_params": record[3]}
        for record in rows
    ]
    with open(output_dir / "study_summary.json", "w") as summary_file:
        json.dump(summary, summary_file, indent=1, default=float)
    return paths
