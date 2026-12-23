"""Build Stage 2 figures from datasets, run reports and job summaries.

The functions write PNGs and the supporting CSV and JSON where applicable.

    from deep.s2.plots import plot_run
    figure_paths = plot_run(report, history, output_dir)
    print(figure_paths)
"""

from deep.s2.plots.compare import (
    plot_before_after,
    plot_calibration,
    plot_ceilings,
    plot_compare,
    plot_gain_vs_time,
    plot_guess_arm_heat,
    plot_probe_retention,
    plot_theory_vs_outcome,
)
from deep.s2.plots.data import plot_data
from deep.s2.plots.jobs import plot_gpu_hours, plot_gpu_timeline, plot_job_graph
from deep.s2.plots.run_report import plot_run
from deep.s2.plots.runs import plot_run_curves, plot_seed_bars
from deep.s2.plots.study import plot_study
from deep.s2.plots.worlds import plot_worlds

__all__ = [
    "plot_before_after",
    "plot_calibration",
    "plot_ceilings",
    "plot_compare",
    "plot_data",
    "plot_gain_vs_time",
    "plot_gpu_hours",
    "plot_gpu_timeline",
    "plot_guess_arm_heat",
    "plot_job_graph",
    "plot_probe_retention",
    "plot_run",
    "plot_run_curves",
    "plot_seed_bars",
    "plot_study",
    "plot_theory_vs_outcome",
    "plot_worlds",
]
