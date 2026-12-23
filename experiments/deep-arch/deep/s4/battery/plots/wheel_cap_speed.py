"""Speed-versus-command and paired speed-loss plots for the wheel-cap battery."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes

from deep.s2.plots.style import OKABE_ITO, pyplot, save_figure
from deep.s4.battery.config import WHEEL_RADIUS_M
from deep.s4.battery.wheel_cap_score import WHEEL_CAP_SPEED_KINDS


@dataclass(frozen=True, kw_only=True)
class SpeedPlotOptions:
    """Display options for the speed-versus-command curve figure."""

    title: str = "Forward speed vs command by wheel speed cap"
    has_rolling_ceilings: bool = True
    has_peak_markers: bool = True


@dataclass(frozen=True, kw_only=True)
class SpeedLossPlotOptions:
    """Display options for the paired speed-loss versus reference-cap figure."""

    reference_cap_rad_s: float = 45.0
    title: str = "Paired speed loss and 100 m dash time vs 45 rad/s reference"


def cap_color(cap_index: int) -> str:
    """Return a deterministic Okabe-Ito hex color for a cap index."""
    return OKABE_ITO[cap_index % len(OKABE_ITO)]


def mean_and_se(values: Sequence[float]) -> tuple[float, float]:
    """Return ``(mean, standard_error)`` of finite values; SE is 0.0 for singletons."""
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return (float("nan"), 0.0)
    mean_val = float(np.mean(array))
    if array.size < 2:
        return (mean_val, 0.0)
    se_val = float(np.std(array, ddof=1) / np.sqrt(array.size))
    return (mean_val, se_val)


def sorted_caps(runs: Sequence[dict]) -> list[float]:
    """Return sorted unique non-null ``wheel_speed_cap_rad_s`` values (rad/s)."""
    caps = {
        float(record["wheel_speed_cap_rad_s"])
        for record in runs
        if record.get("wheel_speed_cap_rad_s") is not None
    }
    return sorted(caps)


def dash_time_s(record: dict) -> float | None:
    """Return measured 100 m dash time (s), falling back to projected 100 m time (s)."""
    measured_s = record.get("time_to_100m_s")
    if measured_s is not None and np.isfinite(measured_s):
        return float(measured_s)
    projected_s = record.get("projected_100m_time_s")
    if projected_s is not None and np.isfinite(projected_s):
        return float(projected_s)
    return None


def _speed_rows(runs: Sequence[dict]) -> list[dict]:
    return [
        record
        for record in runs
        if record.get("kind") in WHEEL_CAP_SPEED_KINDS
        and record.get("wheel_speed_cap_rad_s") is not None
        and record.get("command_m_s") is not None
    ]


def _draw_cap_speed_curve(
    axis: Axes, cap_rows: Sequence[dict], cap_rad_s: float, color: str, options: SpeedPlotOptions
) -> float:
    by_cmd: dict[float, list[dict]] = defaultdict(list)
    for record in cap_rows:
        if record.get("mean_vx_m_s") is not None:
            by_cmd[float(record["command_m_s"])].append(record)
    if not by_cmd:
        return 0.0
    commands_m_s = sorted(by_cmd)
    means_m_s, ses_m_s, peaks_m_s = [], [], []
    for cmd_m_s in commands_m_s:
        mean_val, se_val = mean_and_se([float(rec["mean_vx_m_s"]) for rec in by_cmd[cmd_m_s]])
        means_m_s.append(mean_val)
        ses_m_s.append(se_val)
        peak_vals = [
            float(rec["peak_vx_m_s"])
            for rec in by_cmd[cmd_m_s]
            if rec.get("peak_vx_m_s") is not None
        ]
        peaks_m_s.append(float(np.mean(peak_vals)) if peak_vals else float("nan"))
    cmd_arr = np.asarray(commands_m_s, dtype=np.float64)
    mean_arr = np.asarray(means_m_s, dtype=np.float64)
    se_arr = np.asarray(ses_m_s, dtype=np.float64)
    axis.plot(cmd_arr, mean_arr, marker="o", color=color, label=f"cap {cap_rad_s:g} rad/s")
    axis.fill_between(cmd_arr, mean_arr - se_arr, mean_arr + se_arr, color=color, alpha=0.18)
    if options.has_peak_markers and np.any(np.isfinite(peaks_m_s)):
        axis.scatter(cmd_arr, peaks_m_s, marker="^", s=24, facecolors="none", edgecolors=color)
    if options.has_rolling_ceilings:
        ceiling_m_s = cap_rad_s * WHEEL_RADIUS_M
        axis.axhline(ceiling_m_s, linestyle=":", linewidth=1.0, color=color, alpha=0.75)
    return float(cmd_arr.max())


def plot_speed_vs_command_by_cap(
    runs: Sequence[dict], out_path: str | Path, options: SpeedPlotOptions | None = None
) -> str:
    """Plot mean +/- SE and peak forward speed (m/s) vs command (m/s) grouped by cap.

    Parameters
    ----------
    runs : Sequence[dict]
        Battery run records containing ``kind``, ``wheel_speed_cap_rad_s``,
        ``command_m_s``, ``mean_vx_m_s``, and optionally ``peak_vx_m_s``.
    out_path : str | Path
        Destination PNG file path.
    options : SpeedPlotOptions | None
        Optional styling and annotation flags.

    Returns
    -------
    str
        Written PNG path.
    """
    opts = options or SpeedPlotOptions()
    rows = _speed_rows(runs)
    figure, axis = pyplot.subplots(figsize=(7.0, 4.5))
    max_cmd_m_s = 0.0
    for cap_index, cap_rad_s in enumerate(sorted_caps(rows)):
        cap_rows = [
            rec for rec in rows if abs(float(rec["wheel_speed_cap_rad_s"]) - cap_rad_s) < 1e-9
        ]
        cap_max = _draw_cap_speed_curve(axis, cap_rows, cap_rad_s, cap_color(cap_index), opts)
        max_cmd_m_s = max(max_cmd_m_s, cap_max)
    if max_cmd_m_s > 0.0:
        axis.plot(
            [0.0, max_cmd_m_s],
            [0.0, max_cmd_m_s],
            linestyle="--",
            color="#555555",
            linewidth=1.0,
            label="y = x identity",
        )
    axis.set_xlabel("Command vx (m/s)")
    axis.set_ylabel("Forward speed vx (m/s)")
    axis.set_title(opts.title)
    if rows:
        axis.legend(frameon=False, fontsize=8)
    return save_figure(figure, out_path)


def _paired_cap_map(rows: Sequence[dict]) -> dict[float, dict[tuple[str, float, int], dict]]:
    by_cap: dict[float, dict[tuple[str, float, int], dict]] = defaultdict(dict)
    for record in rows:
        seed_index = record.get("seed_index")
        if seed_index is None:
            continue
        cap_rad_s = float(record["wheel_speed_cap_rad_s"])
        key = (str(record["kind"]), float(record["command_m_s"]), int(seed_index))
        by_cap[cap_rad_s][key] = record
    return by_cap


def _draw_delta_speed_panel(
    axis: Axes,
    by_cap: dict[float, dict[tuple[str, float, int], dict]],
    reference_cap_rad_s: float,
) -> None:
    ref_map = by_cap.get(reference_cap_rad_s, {})
    axis.axhline(0.0, linestyle="--", color="#555555", linewidth=1.0)
    other_caps = [cap for cap in sorted(by_cap) if abs(cap - reference_cap_rad_s) >= 1e-9]
    for cap_index, cap_rad_s in enumerate(other_caps):
        cap_map = by_cap[cap_rad_s]
        shared = sorted(set(cap_map) & set(ref_map))
        deltas_by_cmd: dict[float, list[float]] = defaultdict(list)
        refs_by_cmd: dict[float, list[float]] = defaultdict(list)
        for key in shared:
            cap_vx = cap_map[key].get("mean_vx_m_s")
            ref_vx = ref_map[key].get("mean_vx_m_s")
            if cap_vx is not None and ref_vx is not None:
                deltas_by_cmd[key[1]].append(float(cap_vx) - float(ref_vx))
                refs_by_cmd[key[1]].append(float(ref_vx))
        if not deltas_by_cmd:
            continue
        cmds = sorted(deltas_by_cmd)
        means = [mean_and_se(deltas_by_cmd[cmd])[0] for cmd in cmds]
        ses = [mean_and_se(deltas_by_cmd[cmd])[1] for cmd in cmds]
        color = cap_color(cap_index)
        axis.errorbar(
            cmds,
            means,
            yerr=ses,
            marker="o",
            capsize=3,
            color=color,
            label=f"{cap_rad_s:g} - {reference_cap_rad_s:g}",
        )
        last_ref = float(np.mean(refs_by_cmd[cmds[-1]]))
        if last_ref > 0.0:
            pct = 100.0 * means[-1] / last_ref
            axis.annotate(
                f"{pct:+.1f}%",
                xy=(cmds[-1], means[-1]),
                xytext=(4, 0),
                textcoords="offset points",
                fontsize=7,
                color=color,
            )
    axis.set_xlabel("Command vx (m/s)")
    axis.set_ylabel("Delta mean_vx_m_s (m/s)")
    axis.set_title("Paired speed delta vs reference cap")
    if other_caps:
        axis.legend(frameon=False, fontsize=8)


def _draw_dash_bar_panel(
    axis: Axes,
    by_cap: dict[float, dict[tuple[str, float, int], dict]],
    reference_cap_rad_s: float,
) -> None:
    caps = sorted(by_cap)
    ref_times = {
        key[2]: dash_time_s(rec)
        for key, rec in by_cap.get(reference_cap_rad_s, {}).items()
        if key[0] == "cap_dash" and dash_time_s(rec) is not None
    }
    labels, heights_s, errors_s, annotations = [], [], [], []
    for cap_rad_s in caps:
        cap_times = {
            key[2]: dash_time_s(rec)
            for key, rec in by_cap[cap_rad_s].items()
            if key[0] == "cap_dash" and dash_time_s(rec) is not None
        }
        if not cap_times:
            continue
        values_s = [float(val) for val in cap_times.values() if val is not None]
        mean_s, se_s = mean_and_se(values_s)
        delta_label = "ref"
        if abs(cap_rad_s - reference_cap_rad_s) >= 1e-9:
            shared_seeds = sorted(set(cap_times) & set(ref_times))
            if shared_seeds:
                paired_deltas = [
                    float(cap_times[seed]) - float(ref_times[seed]) for seed in shared_seeds
                ]
                delta_mean_s, se_s = mean_and_se(paired_deltas)
                delta_label = f"{delta_mean_s:+.2f}s"
            else:
                delta_label = ""
        labels.append(f"{cap_rad_s:g}")
        heights_s.append(mean_s)
        errors_s.append(se_s)
        annotations.append(delta_label)
    positions = np.arange(len(labels), dtype=np.float64)
    colors = [cap_color(index) for index in range(len(labels))]
    bars = axis.bar(positions, heights_s, yerr=errors_s, capsize=3, color=colors, alpha=0.85)
    for bar_rect, note in zip(bars, annotations, strict=True):
        if note:
            axis.text(
                bar_rect.get_x() + bar_rect.get_width() / 2.0,
                bar_rect.get_height(),
                note,
                ha="center",
                va="bottom",
                fontsize=7,
            )
    axis.set_xticks(positions, labels)
    axis.set_xlabel("Wheel speed cap (rad/s)")
    axis.set_ylabel("100 m dash time (s)")
    axis.set_title("100 m time and paired delta")


def plot_speed_loss_vs_ref45(
    runs: Sequence[dict], out_path: str | Path, options: SpeedLossPlotOptions | None = None
) -> str:
    """Plot paired speed loss (m/s, %) and 100 m dash time (s) relative to reference cap.

    Parameters
    ----------
    runs : Sequence[dict]
        Battery run records paired on ``(kind, command_m_s, seed_index)``.
    out_path : str | Path
        Destination PNG file path.
    options : SpeedLossPlotOptions | None
        Reference cap (default 45.0 rad/s) and title options.

    Returns
    -------
    str
        Written PNG path.
    """
    opts = options or SpeedLossPlotOptions()
    by_cap = _paired_cap_map(_speed_rows(runs))
    figure, (left_axis, right_axis) = pyplot.subplots(1, 2, figsize=(10.5, 4.2))
    _draw_delta_speed_panel(left_axis, by_cap, opts.reference_cap_rad_s)
    _draw_dash_bar_panel(right_axis, by_cap, opts.reference_cap_rad_s)
    figure.suptitle(opts.title)
    return save_figure(figure, out_path)
