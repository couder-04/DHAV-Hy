"""Timeseries, leg-skate decomposition, and torque/slip diagnostic plots for wheel-cap runs."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes

from deep.s2.plots.style import OKABE_ITO, pyplot, save_figure
from deep.s4.battery.config import WHEEL_CAP_NEAR_MARGIN_RAD_S, WHEEL_RADIUS_M
from deep.s4.battery.plots.wheel_cap_speed import cap_color, sorted_caps
from deep.s4.battery.wheel_cap_metrics import WHEEL_NAMES
from deep.s4.battery.wheel_cap_score import WHEEL_CAP_SPEED_KINDS

PHASE_COLORS = ("#E5E7EB", "#DBEAFE", "#DCFCE7", "#FEF3C7", "#FCE7F3")


@dataclass(frozen=True, kw_only=True)
class TimeseriesPlotOptions:
    """Display options for a two-row wheel-speed and rolling-vs-skate timeseries figure."""

    cap_rad_s: float | None = None
    near_margin_rad_s: float = WHEEL_CAP_NEAR_MARGIN_RAD_S
    title: str = "Wheel speed and leg-skate timeseries"


@dataclass(frozen=True, kw_only=True)
class SkateSharePlotOptions:
    """Display options for the leg-skate decomposition figure."""

    title: str = "Wheel rolling speed vs leg-skate share by cap"


@dataclass(frozen=True, kw_only=True)
class TorqueSlipPlotOptions:
    """Display options for the torque-saturation and wheel-slip diagnostic figure."""

    title: str = "Torque saturation and wheel slip by cap"


def _load_trace(trace_source: str | Path | Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    if isinstance(trace_source, str | Path):
        with np.load(trace_source) as archive:
            return {key: np.asarray(archive[key]) for key in archive.files}
    return {key: np.asarray(value) for key, value in trace_source.items()}


def _shade_phases(axis: Axes, time_s: np.ndarray, phase: np.ndarray) -> None:
    if time_s.size < 2 or phase.size != time_s.size:
        return
    start_index = 0
    for tick_index in range(1, phase.size + 1):
        is_boundary = tick_index == phase.size or phase[tick_index] != phase[start_index]
        if is_boundary:
            phase_id = int(phase[start_index])
            shade = PHASE_COLORS[phase_id % len(PHASE_COLORS)]
            end_s = float(time_s[min(tick_index, time_s.size - 1)])
            axis.axvspan(float(time_s[start_index]), end_s, color=shade, alpha=0.35, zorder=0)
            start_index = tick_index


def plot_wheel_speed_timeseries(
    trace_source: str | Path | Mapping[str, np.ndarray],
    out_path: str | Path,
    options: TimeseriesPlotOptions | None = None,
) -> str:
    """Plot 4-wheel ``|omega(t)|`` (rad/s) above forward vs rolling speed (m/s).

    Parameters
    ----------
    trace_source : str | Path | Mapping[str, np.ndarray]
        NPZ archive path or dict holding ``time_s`` ``(T,)``, ``wheel_vel_rad_s`` ``(T, 4)``,
        ``vx_m_s`` ``(T,)``, and optionally ``command_vx_m_s`` ``(T,)`` and ``phase`` ``(T,)``.
    out_path : str | Path
        Destination PNG file path.
    options : TimeseriesPlotOptions | None
        Cap line, near-cap band width, and title options.

    Returns
    -------
    str
        Written PNG path.
    """
    opts = options or TimeseriesPlotOptions()
    trace = _load_trace(trace_source)
    time_s = np.asarray(trace["time_s"], dtype=np.float64)
    wheel_vel_rad_s = np.asarray(trace["wheel_vel_rad_s"], dtype=np.float64)
    vx_m_s = np.asarray(trace["vx_m_s"], dtype=np.float64)
    figure, (top_axis, bottom_axis) = pyplot.subplots(2, 1, figsize=(8.5, 5.8), sharex=True)
    if "phase" in trace:
        phase = np.asarray(trace["phase"])
        _shade_phases(top_axis, time_s, phase)
        _shade_phases(bottom_axis, time_s, phase)
    abs_wheel_rad_s = np.abs(wheel_vel_rad_s)
    for wheel_index, wheel_name in enumerate(WHEEL_NAMES):
        top_axis.plot(
            time_s,
            abs_wheel_rad_s[:, wheel_index],
            color=OKABE_ITO[wheel_index],
            linewidth=1.1,
            label=wheel_name.upper(),
        )
    if opts.cap_rad_s is not None:
        top_axis.axhline(
            opts.cap_rad_s, linestyle="--", color="#CC0000", linewidth=1.2, label="cap"
        )
        top_axis.axhspan(
            opts.cap_rad_s - opts.near_margin_rad_s,
            opts.cap_rad_s,
            color="#CC0000",
            alpha=0.12,
        )
    top_axis.set_ylabel("|wheel_vel_rad_s| (rad/s)")
    top_axis.set_title(opts.title)
    top_axis.legend(frameon=False, ncol=5, fontsize=8)
    rolling_m_s = wheel_vel_rad_s.mean(axis=1) * WHEEL_RADIUS_M
    bottom_axis.plot(time_s, vx_m_s, color=OKABE_ITO[0], linewidth=1.4, label="vx_m_s")
    bottom_axis.plot(
        time_s, rolling_m_s, color=OKABE_ITO[2], linestyle="--", linewidth=1.2, label="rolling"
    )
    bottom_axis.fill_between(
        time_s, rolling_m_s, vx_m_s, color=OKABE_ITO[1], alpha=0.22, label="leg skate"
    )
    if "command_vx_m_s" in trace:
        cmd_vx_m_s = np.asarray(trace["command_vx_m_s"], dtype=np.float64)
        bottom_axis.plot(
            time_s, cmd_vx_m_s, color="#555555", linestyle=":", linewidth=1.0, label="command"
        )
    bottom_axis.set_xlabel("Time (s)")
    bottom_axis.set_ylabel("Speed (m/s)")
    bottom_axis.legend(frameon=False, ncol=4, fontsize=8)
    return save_figure(figure, out_path)


def _mean_by_command(rows: Sequence[dict], column: str) -> tuple[list[float], list[float]]:
    grouped: dict[float, list[float]] = defaultdict(list)
    for record in rows:
        cmd_m_s = record.get("command_m_s")
        value = record.get(column)
        if cmd_m_s is not None and value is not None and np.isfinite(value):
            grouped[float(cmd_m_s)].append(float(value))
    commands = sorted(grouped)
    return commands, [float(np.mean(grouped[cmd])) for cmd in commands]


def plot_skate_share_vs_speed(
    runs: Sequence[dict], out_path: str | Path, options: SkateSharePlotOptions | None = None
) -> str:
    """Plot rolling + leg-skate decomposition and skate-share / at-cap fractions by cap.

    Parameters
    ----------
    runs : Sequence[dict]
        Battery run records with ``wheel_rolling_speed_mean_m_s``,
        ``leg_skate_speed_mean_m_s``, ``leg_skate_share``, and ``wheel_at_cap_fraction``.
    out_path : str | Path
        Destination PNG file path.
    options : SkateSharePlotOptions | None
        Optional figure title.

    Returns
    -------
    str
        Written PNG path.
    """
    opts = options or SkateSharePlotOptions()
    rows = [
        record
        for record in runs
        if record.get("kind") in WHEEL_CAP_SPEED_KINDS
        and record.get("wheel_speed_cap_rad_s") is not None
    ]
    figure, (left_axis, right_axis) = pyplot.subplots(1, 2, figsize=(10.5, 4.3))
    caps = sorted_caps(rows)
    for cap_index, cap_rad_s in enumerate(caps):
        color = cap_color(cap_index)
        cap_rows = [
            rec for rec in rows if abs(float(rec["wheel_speed_cap_rad_s"]) - cap_rad_s) < 1e-9
        ]
        cmds_roll, roll_m_s = _mean_by_command(cap_rows, "wheel_rolling_speed_mean_m_s")
        cmds_skate, skate_m_s = _mean_by_command(cap_rows, "leg_skate_speed_mean_m_s")
        skate_map = dict(zip(cmds_skate, skate_m_s, strict=True))
        shared_cmds = [cmd for cmd in cmds_roll if cmd in skate_map]
        if shared_cmds:
            roll_arr = np.asarray(
                [dict(zip(cmds_roll, roll_m_s, strict=True))[cmd] for cmd in shared_cmds]
            )
            total_arr = roll_arr + np.asarray([skate_map[cmd] for cmd in shared_cmds])
            left_axis.plot(
                shared_cmds, total_arr, marker="o", color=color, label=f"cap {cap_rad_s:g} total"
            )
            left_axis.plot(shared_cmds, roll_arr, linestyle="--", color=color, alpha=0.8)
            left_axis.fill_between(shared_cmds, roll_arr, total_arr, color=color, alpha=0.10)
        by_cmd: dict[float, list[dict]] = defaultdict(list)
        for rec in cap_rows:
            if rec.get("mean_vx_m_s") is not None:
                by_cmd[float(rec["command_m_s"])].append(rec)
        points = []
        for group in by_cmd.values():
            vx_mean = float(np.mean([float(rec["mean_vx_m_s"]) for rec in group]))
            shares = [
                float(rec["leg_skate_share"])
                for rec in group
                if rec.get("leg_skate_share") is not None
            ]
            at_caps = [
                float(rec["wheel_at_cap_fraction"])
                for rec in group
                if rec.get("wheel_at_cap_fraction") is not None
            ]
            points.append(
                (
                    vx_mean,
                    100.0 * float(np.mean(shares)) if shares else float("nan"),
                    100.0 * float(np.mean(at_caps)) if at_caps else float("nan"),
                )
            )
        points.sort(key=lambda item: item[0])
        if points:
            vx_vals = [item[0] for item in points]
            share_pct = [item[1] for item in points]
            at_cap_pct = [item[2] for item in points]
            right_axis.plot(
                vx_vals, share_pct, marker="o", color=color, label=f"cap {cap_rad_s:g} skate %"
            )
            right_axis.plot(
                vx_vals, at_cap_pct, marker="s", linestyle="--", color=color, alpha=0.75
            )
    left_axis.set_xlabel("Command vx (m/s)")
    left_axis.set_ylabel("Speed components (m/s)")
    left_axis.set_title("Solid: rolling + skate, dashed: rolling")
    right_axis.set_xlabel("Mean forward speed mean_vx_m_s (m/s)")
    right_axis.set_ylabel("Share / fraction (%)")
    right_axis.set_title("Solid: leg skate %, dashed: at-cap %")
    if caps:
        left_axis.legend(frameon=False, fontsize=7)
        right_axis.legend(frameon=False, fontsize=7)
    figure.suptitle(opts.title)
    return save_figure(figure, out_path)


def _series_groups(rows: Sequence[dict]) -> list[tuple[str, list[dict]]]:
    models = {str(rec.get("wheel_cap_model", "")) for rec in rows if rec.get("wheel_cap_model")}
    has_multi_model = len(models) > 1
    grouped: dict[tuple[float, str], list[dict]] = defaultdict(list)
    for record in rows:
        cap_rad_s = float(record["wheel_speed_cap_rad_s"])
        model_label = str(record.get("wheel_cap_model", "")) if has_multi_model else ""
        grouped[(cap_rad_s, model_label)].append(record)
    series = []
    for cap_rad_s, model_label in sorted(grouped):
        label = f"{cap_rad_s:g} ({model_label})" if model_label else f"cap {cap_rad_s:g}"
        series.append((label, grouped[(cap_rad_s, model_label)]))
    return series


def plot_torque_and_slip_vs_cap(
    runs: Sequence[dict], out_path: str | Path, options: TorqueSlipPlotOptions | None = None
) -> str:
    """Plot wheel/leg torque saturation fractions and wheel slip speeds vs command.

    Parameters
    ----------
    runs : Sequence[dict]
        Battery run records with torque saturation and wheel slip columns.
    out_path : str | Path
        Destination PNG file path.
    options : TorqueSlipPlotOptions | None
        Optional figure title.

    Returns
    -------
    str
        Written PNG path.
    """
    opts = options or TorqueSlipPlotOptions()
    rows = [
        record
        for record in runs
        if record.get("kind") in WHEEL_CAP_SPEED_KINDS
        and record.get("wheel_speed_cap_rad_s") is not None
    ]
    figure, (left_axis, right_axis) = pyplot.subplots(1, 2, figsize=(10.5, 4.3))
    series = _series_groups(rows)
    for series_index, (label, group_rows) in enumerate(series):
        color = cap_color(series_index)
        cmd_wt, wheel_sat = _mean_by_command(group_rows, "wheel_torque_sat_fraction")
        cmd_lt, leg_sat = _mean_by_command(group_rows, "leg_torque_sat_fraction")
        if cmd_wt:
            left_axis.plot(cmd_wt, wheel_sat, marker="o", color=color, label=label)
        if cmd_lt:
            left_axis.plot(cmd_lt, leg_sat, marker="^", linestyle="--", color=color, alpha=0.75)
        cmd_sp, spinout_m_s = _mean_by_command(group_rows, "wheel_spinout_mean_m_s")
        cmd_sl, slip_rms_m_s = _mean_by_command(group_rows, "wheel_slip_rms_m_s")
        if cmd_sp:
            right_axis.plot(cmd_sp, spinout_m_s, marker="o", color=color, label=label)
        if cmd_sl:
            right_axis.plot(
                cmd_sl, slip_rms_m_s, marker="s", linestyle="--", color=color, alpha=0.75
            )
    left_axis.set_xlabel("Command vx (m/s)")
    left_axis.set_ylabel("Torque saturation fraction (0-1)")
    left_axis.set_title("Solid: wheel sat, dashed: leg sat")
    right_axis.set_xlabel("Command vx (m/s)")
    right_axis.set_ylabel("Slip speed (m/s)")
    right_axis.set_title("Solid: spin-out mean, dashed: slip RMS")
    if series:
        left_axis.legend(frameon=False, fontsize=7)
        right_axis.legend(frameon=False, fontsize=7)
    figure.suptitle(opts.title)
    return save_figure(figure, out_path)
