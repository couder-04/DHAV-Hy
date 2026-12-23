"""Checkpoint anneal-trend and cap-compliance heatmap plots for wheel-cap evaluation."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from deep.s2.plots.style import (
    OKABE_ITO,
    HeatmapOptions,
    draw_heatmap,
    number_or_nan,
    pyplot,
    save_figure,
)
from deep.s4.battery.config import WHEEL_CAP_SET


@dataclass(frozen=True, kw_only=True)
class CheckpointPoint:
    """One fine-tune checkpoint battery result paired with its training update count."""

    update_count: int
    result: dict


@dataclass(frozen=True, kw_only=True)
class AnnealPlotOptions:
    """Display options for the 3-row checkpoint anneal trends figure."""

    stress_cap_rad_s: float = 33.0
    reference_cap_rad_s: float = 45.0
    anneal_end_update: int | None = 150
    title: str = "Wheel-cap fine-tune checkpoint trends"


@dataclass(frozen=True, kw_only=True)
class ComplianceHeatmapOptions:
    """Display options for the wheel-over-cap margin heatmap."""

    minimum_margin_rad_s: float = -5.0
    maximum_margin_rad_s: float = 5.0
    color_map: str = "RdBu_r"
    title: str = "Wheel-cap compliance margin (peak - cap, rad/s)"


def _cap_entry(result: dict, cap_rad_s: float) -> dict:
    return result.get("wheel_cap", {}).get("by_cap", {}).get(f"{cap_rad_s:g}", {})


def _total_gate_failure_count(result: dict) -> int:
    wheel_failures = len(result.get("wheel_cap", {}).get("gate_failures", []))
    d77_failures = len(result.get("d77", {}).get("gate_failures", []))
    org_falls = int(result.get("organiser_2026_11_30", {}).get("falls", 0) or 0)
    return wheel_failures + d77_failures + org_falls


def plot_checkpoint_anneal_trends(
    checkpoints: Sequence[CheckpointPoint],
    out_path: str | Path,
    options: AnnealPlotOptions | None = None,
) -> str:
    """Plot 3-row checkpoint speed, cap-33 peak wheel speed, and skate/gate trends.

    Parameters
    ----------
    checkpoints : Sequence[CheckpointPoint]
        Ordered or unordered ``(update_count, battery_result)`` entries.
    out_path : str | Path
        Destination PNG file path.
    options : AnnealPlotOptions | None
        Stress cap, reference cap, anneal milestone update, and title.

    Returns
    -------
    str
        Written PNG path.
    """
    opts = options or AnnealPlotOptions()
    ordered = sorted(checkpoints, key=lambda item: item.update_count)
    updates = np.asarray([item.update_count for item in ordered], dtype=np.float64)
    stress_mean = [
        number_or_nan(_cap_entry(item.result, opts.stress_cap_rad_s).get("mean_speed_high_m_s"))
        for item in ordered
    ]
    stress_top = [
        number_or_nan(_cap_entry(item.result, opts.stress_cap_rad_s).get("top_speed_m_s"))
        for item in ordered
    ]
    ref_mean = [
        number_or_nan(_cap_entry(item.result, opts.reference_cap_rad_s).get("mean_speed_high_m_s"))
        for item in ordered
    ]
    ref_top = [
        number_or_nan(_cap_entry(item.result, opts.reference_cap_rad_s).get("top_speed_m_s"))
        for item in ordered
    ]
    stress_peak_w = [
        number_or_nan(_cap_entry(item.result, opts.stress_cap_rad_s).get("peak_wheel_speed_rad_s"))
        for item in ordered
    ]
    stress_gate_pass = [
        bool(_cap_entry(item.result, opts.stress_cap_rad_s).get("gate_pass", True))
        for item in ordered
    ]
    skate_share = [
        number_or_nan(_cap_entry(item.result, opts.stress_cap_rad_s).get("mean_skate_share_high"))
        for item in ordered
    ]
    failure_counts = [_total_gate_failure_count(item.result) for item in ordered]

    figure, (axis_speed, axis_wheel, axis_skate) = pyplot.subplots(
        3, 1, figsize=(8.5, 7.8), sharex=True
    )
    if opts.anneal_end_update is not None:
        for axis in (axis_speed, axis_wheel, axis_skate):
            axis.axvline(opts.anneal_end_update, linestyle="--", color="#555555", linewidth=1.0)
    axis_speed.plot(
        updates,
        stress_mean,
        marker="o",
        color=OKABE_ITO[0],
        label=f"mean @{opts.stress_cap_rad_s:g}",
    )
    axis_speed.plot(
        updates,
        stress_top,
        marker="^",
        linestyle="--",
        color=OKABE_ITO[0],
        label=f"top @{opts.stress_cap_rad_s:g}",
    )
    axis_speed.plot(
        updates,
        ref_mean,
        marker="o",
        color=OKABE_ITO[1],
        label=f"mean @{opts.reference_cap_rad_s:g}",
    )
    axis_speed.plot(
        updates,
        ref_top,
        marker="^",
        linestyle="--",
        color=OKABE_ITO[1],
        label=f"top @{opts.reference_cap_rad_s:g}",
    )
    axis_speed.set_ylabel("Speed (m/s)")
    axis_speed.set_title(opts.title)
    axis_speed.legend(frameon=False, ncol=4, fontsize=8)

    axis_wheel.plot(
        updates,
        stress_peak_w,
        marker="o",
        color=OKABE_ITO[2],
        label=f"peak |w| @{opts.stress_cap_rad_s:g}",
    )
    failed_x = [updates[index] for index, is_ok in enumerate(stress_gate_pass) if not is_ok]
    failed_y = [stress_peak_w[index] for index, is_ok in enumerate(stress_gate_pass) if not is_ok]
    if failed_x:
        axis_wheel.scatter(
            failed_x, failed_y, marker="x", s=55, color="#CC0000", zorder=5, label="gate fail"
        )
    axis_wheel.axhline(
        opts.stress_cap_rad_s, linestyle="--", color="#CC0000", linewidth=1.2, label="cap"
    )
    axis_wheel.set_ylabel("Peak |omega| (rad/s)")
    axis_wheel.legend(frameon=False, ncol=3, fontsize=8)

    axis_skate.plot(updates, skate_share, marker="o", color=OKABE_ITO[4], label="leg_skate_share")
    axis_skate.set_ylim(-0.05, 1.05)
    axis_skate.set_ylabel("Leg-skate share (0-1)")
    axis_skate.set_xlabel("Training update (count)")
    axis_fails = axis_skate.twinx()
    axis_fails.spines["right"].set_visible(True)
    axis_fails.bar(
        updates,
        failure_counts,
        width=max(1.0, 0.04 * (float(updates.max()) if updates.size else 10.0)),
        color=OKABE_ITO[3],
        alpha=0.35,
        label="gate failures",
    )
    axis_fails.set_ylabel("Gate failures (count)")
    axis_skate.legend(loc="upper left", frameon=False, fontsize=8)
    axis_fails.legend(loc="upper right", frameon=False, fontsize=8)
    return save_figure(figure, out_path)


def plot_cap_compliance_heatmap(
    results: Sequence[dict],
    out_path: str | Path,
    options: ComplianceHeatmapOptions | None = None,
) -> str:
    """Plot a policy-by-scenario heatmap of worst-case ``wheel_over_cap_margin_rad_s``.

    Parameters
    ----------
    results : Sequence[dict]
        Per-checkpoint or per-arm battery result dicts containing ``runs``.
    out_path : str | Path
        Destination PNG file path.
    options : ComplianceHeatmapOptions | None
        Diverging color scale bounds (default -5.0 to +5.0 rad/s) and title.

    Returns
    -------
    str
        Written PNG path.
    """
    opts = options or ComplianceHeatmapOptions()
    row_names = [str(result.get("policy", result.get("arm", "unknown"))) for result in results]
    scenarios: list[str] = []
    for result in results:
        for record in result.get("runs", []):
            is_cap_row = (
                record.get("scenario_set") == WHEEL_CAP_SET
                or record.get("wheel_over_cap_margin_rad_s") is not None
            )
            scenario_name = record.get("scenario")
            if is_cap_row and scenario_name and scenario_name not in scenarios:
                scenarios.append(str(scenario_name))
    matrix = np.full((max(len(row_names), 1), max(len(scenarios), 1)), np.nan, dtype=np.float64)
    col_index = {name: index for index, name in enumerate(scenarios)}
    for row_index, result in enumerate(results):
        margins_by_scenario: dict[str, list[float]] = {}
        for record in result.get("runs", []):
            scenario_name = record.get("scenario")
            margin = record.get("wheel_over_cap_margin_rad_s")
            if scenario_name in col_index and margin is not None and np.isfinite(margin):
                margins_by_scenario.setdefault(str(scenario_name), []).append(float(margin))
        for scenario_name, values in margins_by_scenario.items():
            # Worst-case margin across seeds ensures any cap breach lights up red.
            matrix[row_index, col_index[scenario_name]] = max(values)
    heatmap_options = HeatmapOptions(
        path=out_path,
        minimum=opts.minimum_margin_rad_s,
        maximum=opts.maximum_margin_rad_s,
        color_map=opts.color_map,
    )
    return draw_heatmap(
        matrix,
        row_names or ["none"],
        scenarios or ["none"],
        opts.title,
        heatmap_options,
    )
