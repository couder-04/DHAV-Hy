"""Public wheel-cap plotting facade and batch report figure generators."""

from collections.abc import Sequence
from pathlib import Path

from deep.s4.battery.plots.wheel_cap_diagnostics import (
    SkateSharePlotOptions,
    TimeseriesPlotOptions,
    TorqueSlipPlotOptions,
    plot_skate_share_vs_speed,
    plot_torque_and_slip_vs_cap,
    plot_wheel_speed_timeseries,
)
from deep.s4.battery.plots.wheel_cap_speed import (
    SpeedLossPlotOptions,
    SpeedPlotOptions,
    plot_speed_loss_vs_ref45,
    plot_speed_vs_command_by_cap,
)
from deep.s4.battery.plots.wheel_cap_trends import (
    AnnealPlotOptions,
    CheckpointPoint,
    ComplianceHeatmapOptions,
    plot_cap_compliance_heatmap,
    plot_checkpoint_anneal_trends,
)

__all__ = [
    "AnnealPlotOptions",
    "CheckpointPoint",
    "ComplianceHeatmapOptions",
    "SkateSharePlotOptions",
    "SpeedLossPlotOptions",
    "SpeedPlotOptions",
    "TimeseriesPlotOptions",
    "TorqueSlipPlotOptions",
    "plot_cap_compliance_heatmap",
    "plot_checkpoint_anneal_trends",
    "plot_comparison_wheel_cap_figures",
    "plot_policy_wheel_cap_figures",
    "plot_skate_share_vs_speed",
    "plot_speed_loss_vs_ref45",
    "plot_speed_vs_command_by_cap",
    "plot_torque_and_slip_vs_cap",
    "plot_wheel_speed_timeseries",
]


def _scenario_cap_map(runs: Sequence[dict]) -> dict[str, float]:
    caps: dict[str, float] = {}
    for record in runs:
        scenario = record.get("scenario")
        cap = record.get("wheel_speed_cap_rad_s")
        if scenario and cap is not None:
            caps[str(scenario)] = float(cap)
    return caps


def plot_policy_wheel_cap_figures(
    result: dict,
    out_folder: str | Path,
    trace_folder: str | Path | None = None,
    reference_cap_rad_s: float = 45.0,
) -> list[str]:
    """Write per-policy wheel-cap figures (Figs 1, 3, 5, 7, and Fig 2 for available NPZ traces).

    Parameters
    ----------
    result : dict
        Single-policy battery result dict containing ``runs``.
    out_folder : str | Path
        Directory where PNG figures are written (created if needed).
    trace_folder : str | Path | None
        Optional folder containing ``<scenario>_seed0.npz`` trace dumps.
    reference_cap_rad_s : float
        Reference cap (rad/s) for paired speed-loss plots.

    Returns
    -------
    list[str]
        Paths of all written PNG files.
    """
    runs = result.get("runs", [])
    if not any(record.get("wheel_speed_cap_rad_s") is not None for record in runs):
        return []
    out_dir = Path(out_folder)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = [
        plot_speed_vs_command_by_cap(runs, out_dir / "speed_vs_command_by_cap.png"),
        plot_speed_loss_vs_ref45(
            runs,
            out_dir / "speed_loss_vs_ref45.png",
            SpeedLossPlotOptions(reference_cap_rad_s=reference_cap_rad_s),
        ),
        plot_skate_share_vs_speed(runs, out_dir / "skate_share_vs_speed.png"),
        plot_torque_and_slip_vs_cap(runs, out_dir / "torque_and_slip_vs_cap.png"),
    ]
    if trace_folder is not None and Path(trace_folder).is_dir():
        cap_by_scenario = _scenario_cap_map(runs)
        for trace_path in sorted(Path(trace_folder).glob("*_seed0.npz")):
            scenario_name = trace_path.stem.removesuffix("_seed0")
            opts = TimeseriesPlotOptions(
                cap_rad_s=cap_by_scenario.get(scenario_name),
                title=f"Wheel speed timeseries: {scenario_name}",
            )
            written.append(
                plot_wheel_speed_timeseries(
                    trace_path, out_dir / f"wheel_speed_timeseries_{scenario_name}.png", opts
                )
            )
    return written


def plot_comparison_wheel_cap_figures(
    results: Sequence[dict],
    out_folder: str | Path,
    checkpoints: Sequence[CheckpointPoint] | None = None,
) -> list[str]:
    """Write cross-checkpoint figures (Fig 6 heatmap and optional Fig 4 anneal trends).

    Parameters
    ----------
    results : Sequence[dict]
        Battery result dicts across arms or checkpoints.
    out_folder : str | Path
        Directory where PNG figures are written (created if needed).
    checkpoints : Sequence[CheckpointPoint] | None
        Optional training-update checkpoints for Fig 4.

    Returns
    -------
    list[str]
        Paths of all written PNG files.
    """
    out_dir = Path(out_folder)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = [plot_cap_compliance_heatmap(results, out_dir / "cap_compliance_heatmap.png")]
    if checkpoints:
        written.append(
            plot_checkpoint_anneal_trends(checkpoints, out_dir / "checkpoint_anneal_trends.png")
        )
    return written
