"""Plot world parameter draws and command coverage."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.ticker import NullFormatter

from deep.s0.commands import TOP_SPEED_FRACTION, CommandSchedule
from deep.s0.parameters import WORLD_PARAMETERS_BY_NAME
from deep.s2.plots.style import OKABE_ITO, pyplot, save_figure


def plot_worlds(
    values: np.ndarray, names: Sequence[str], report: dict[str, Any], output_dir: str | Path
) -> list[str]:
    """Plot floating (world_count, parameter_count) draws in parameter units.

    Return the paths of the PNGs written to output_dir.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    parameter_names = [name for name in names if name not in ("seed",)]
    parameter_count = len(parameter_names)
    column_count = 6
    figure, axes = pyplot.subplots(
        int(np.ceil(parameter_count / column_count)),
        column_count,
        figsize=(2.2 * column_count, 1.6 * np.ceil(parameter_count / column_count)),
    )
    for axis, name in zip(axes.flat, parameter_names, strict=False):
        parameter_values = values[:, names.index(name)]
        parameter = WORLD_PARAMETERS_BY_NAME.get(name)
        bins = 30
        if parameter is not None and parameter.distribution == "loguniform":
            bins = np.geomspace(parameter.lower_bound, parameter.upper_bound, 30)
        axis.hist(parameter_values, bins=bins, color=OKABE_ITO[0], alpha=0.85)
        if parameter is not None:
            lower_bound, upper_bound = parameter.lower_bound, parameter.upper_bound
            axis.axvspan(lower_bound, upper_bound, color=OKABE_ITO[1], alpha=0.08)
            if parameter.distribution == "loguniform":
                axis.set_xscale("log")
                axis.xaxis.set_minor_formatter(NullFormatter())
                axis.set_xticks(
                    [lower_bound, upper_bound], [f"{lower_bound:g}", f"{upper_bound:g}"]
                )
            axis.set_title(f"{name} [{parameter.simulation_status}]", fontsize=7)
        else:
            axis.set_title(name, fontsize=7)
        axis.tick_params(labelsize=6)
    for axis in list(axes.flat)[parameter_count:]:
        axis.axis("off")
    paths = [save_figure(figure, output_dir / "worlds_draws.png")]
    figure, axis = pyplot.subplots(figsize=(5, 2.5))
    failures = report.get("failed_by_check", {})
    axis.barh(
        list(failures),
        [failure_count / report["drawn"] for failure_count in failures.values()],
        color=OKABE_ITO[3],
    )
    axis.set_xlabel(f"share of draws failing (kept {report['kept']} of {report['drawn']})")
    axis.set_title("Feasibility checks: why draws were rejected")
    paths.append(save_figure(figure, output_dir / "worlds_rejection.png"))
    if "v_max" in names:
        rng = np.random.default_rng(0)
        speed_limits_m_s = values[:, names.index("v_max")]
        coverage = []
        for mode in ("independent", "conditional"):
            command_schedule = CommandSchedule(mode=mode)
            hits = []
            for row in values[: min(len(values), 500)]:
                world_parameters = dict(zip(names, row, strict=False))
                segments = command_schedule.build(world_parameters, 60.0, rng)
                forward_speeds_m_s = np.array(
                    [driver_command[0] for _, _, driver_command in segments]
                )
                top_band_m_s = TOP_SPEED_FRACTION * world_parameters["v_max"]
                hits.append(np.mean(forward_speeds_m_s >= top_band_m_s))
            coverage.append(hits)
        figure, axis = pyplot.subplots(figsize=(5, 2.5))
        axis.hist(
            coverage,
            bins=20,
            color=OKABE_ITO[:2],
            label=["independent (23 Nov)", "conditional (22 Nov)"],
        )
        axis.set_xlabel("share of command segments near the limit, u >= 0.8 v_max(w), per world")
        axis.legend()
        axis.set_title(
            f"Command coverage near the limit (v_max median {np.median(speed_limits_m_s):.1f} m/s)"
        )
        paths.append(save_figure(figure, output_dir / "commands_coverage.png"))
    return paths
