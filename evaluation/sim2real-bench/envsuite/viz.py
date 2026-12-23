#!/usr/bin/env python3
"""Graphs for the DHAV-Hy sim-to-real benchmark: ideal simulator vs "real-world" simulator.

``envsuite real`` calls :func:`generate` after every run, so each report.html carries
  1. a pass/fail grid of every factor x level (from the run's own results, no extra simulation),
  2. a ranking of how much each factor hurts the policy on its own,
  3. an "everything together" comparison: ideal vs all tested factors on vs the worst mix the search found,
  4. one card per factor: ideal vs that factor alone, at the signal where the factor acts
     (e.g. cmd_delay_leg -> command-vs-joint-angle gap) plus its effect on speed, tilt and sideways drift.

"Ideal" = the benchmark's own nominal simulator with every factor off (not a physics-free world). Each curve is ONE
seeded run: an illustration of behaviour, not a statistic (pass/fail rates are in bench.json). Needs matplotlib
(``pip install dhav-envsuite[plots]``); without it the benchmark still runs and just skips the graphs.

Add graphs to an older report:
  python -m envsuite.viz --policy P.pt --report-dir report_dir [--assets-dir DIR]
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
import re
import time
from dataclasses import replace
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from . import factors as F
from . import real_bench as rb
from .sim import Robot, apply_hw_limits, run_trial
from .steplog import StepRecorder

# ---------------------------------------------------------------- style (validated palette, light surface)
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
C_IDEAL, C_REAL, C_WORST = "#2a78d6", "#eb6834", "#6250d6"      # categorical slots 1, 2, 7
GOOD_TXT, BAD_TXT, GOOD_FILL, BAD_FILL = "#006300", "#a82a2a", "#0ca30c", "#d03b3b"
STYLE = {
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9.5,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlecolor": INK, "lines.linewidth": 1.8, "legend.frameon": False,
}

LEG = [i for i in range(16) if i % 4 != 3]
WHL = [3, 7, 11, 15]
THIGHS = [1, 5, 9, 13]
ZOOM = (3.0, 4.5)                     # seconds, steady cruise after the 1 s stand and the speed ramp

# ---------------------------------------------------------------- what each factor does to the robot
CAPTIONS = {
    "compute_time": ("Network on the Pi 4", "The network takes time to run, so every command goes out later than planned (added to the command delay)."),
    "cmd_jitter_sticky": ("Command timing", "The command delay is redrawn only now and then and otherwise held, so lateness comes in bursts."),
    "gyro_noise": ("Gyro", "More random jitter on the angular-velocity reading."),
    "gyro_drift": ("Gyro", "The gyro offset slowly wanders during the run, so the robot slowly believes it is turning."),
    "gravity_lag": ("IMU filter", "The tilt estimate lags behind the true tilt, most visibly in braking and impacts."),
    "joint_vel_noise": ("Joint speed signal", "More random noise on the joint-speed reading."),
    "joint_vel_from_angles": ("Joint speed signal", "Speed is worked out from the noisy, coarse joint angles, so it is noisy and delayed."),
    "leg_kp_stiff": ("Leg joint controllers", "Stiffer leg position gains than the simulator assumed."),
    "leg_kd": ("Leg joint controllers", "Leg damping gain differs from the simulator's."),
    "wheel_kd": ("Wheel motor drivers", "Wheel velocity-loop gain differs from the simulator's."),
    "joint_damping": ("Gearboxes", "More viscous drag inside the joints, so they resist motion in proportion to speed."),
    "wheel_friction": ("Wheel gearboxes", "Sticky wheel joints swallow part of the wheel torque."),
    "wheel_clip": ("Wheel speed limit", "The wheels cannot reach the top speed the simulator allows."),
    "torsional_friction": ("Tyre contact", "The contact patch resists turning (spinning) on the spot more or less than assumed."),
    "supply_voltage": ("Battery -> every motor", "Battery below nominal voltage: all motors lose top speed and peak torque, so the torque budget (solid) shrinks."),
    "torque_constant": ("Motors", "Motors turn current into less torque than the simulator assumes, so the available torque limit drops."),
    "leg_kp": ("Leg joint controllers", "Softer leg position gains: the joints follow the commanded angle sloppily and sag under load."),
    "strength_mismatch": ("Individual leg motors", "Each joint is a little stronger or weaker than the others, so the legs push unevenly and the body twists."),
    "joint_friction": ("Leg joints / gearboxes", "Sticky joints swallow part of the torque, so small commands do not move the leg."),
    "battery_sag": ("Battery", "Voltage falls further as the robot draws more power, so it weakens exactly when it works hardest."),
    "backlash": ("Leg gearboxes (encoder)", "Gear play: the encoder lags the true angle, so the policy reads a slightly wrong joint position."),
    "joint_compliance": ("Leg transmissions (encoder)", "Transmission flex: the encoder reads the angle plus an error proportional to the torque."),
    "thermal_derating": ("Motors", "Hot motors lose torque (down to 50 %), so the available torque shrinks as the run goes on."),
    "cmd_delay_leg": ("Leg motor commands", "Leg commands take effect late. The joint angle (solid) trails the command (dashed) by the delay plus normal motor lag, and the policy over-corrects."),
    "cmd_delay_wheel": ("Wheel motor commands", "Wheel commands take effect late, so wheel speed trails the speed the policy asked for."),
    "obs_delay": ("Sensors -> policy", "Sensor data arrives late: the policy acts on a stale joint reading, which is largest when joints move fast."),
    "cmd_jitter": ("Leg motor commands", "The command delay changes every step, so the lag between command and motion is irregular."),
    "frame_drop": ("Sensors -> policy", "On some steps the policy gets the previous observation again, so the sensor error spikes on those steps."),
    "action_filter": ("Policy -> motors", "Extra smoothing between policy and motors: sudden commands are blunted, so the step-to-step action change shrinks."),
    "control_rate_jitter": ("Control loop timing", "The policy period wobbles around 20 ms, so the controller runs unevenly."),
    "gyro_bias": ("Gyroscope", "The gyro has a constant offset, so the policy believes the body is rotating when it is not."),
    "gravity_bias": ("Tilt (gravity) sensor", "The tilt sensor has an offset, so the policy thinks the body is tilted when it is level and leans to compensate."),
    "encoder_offset": ("Leg joint encoders", "Joint zero is set wrongly: every reading is off by a constant, so the policy holds the wrong leg posture."),
    "encoder_quant": ("Leg joint encoders", "Joint angles are reported in coarse steps, so the reading is staircase-like and noisy."),
    "air_drag": ("Trunk (outside force)", "Quadratic air drag pushes back on the body, so the wheels must supply more torque to hold speed."),
    "trunk_mass_error": ("Body mass", "The real trunk is heavier or lighter than modelled, so legs carry a different load and the body pitches."),
    "trunk_com_error": ("Centre of mass", "The centre of mass is off-centre, so the body leans and the legs share the load unevenly."),
    "cable_drag": ("Tether / cable", "A cable drags the robot back with a constant force, so the wheels need extra torque to hold speed."),
    "cable_tug": ("Tether / cable", "A random, time-correlated sideways pull makes the wheels and legs fight a changing force."),
    "wheel_slip": ("Wheel-ground contact", "Less grip: the wheels spin faster than the robot moves (slip ratio rises)."),
    "rolling_resistance": ("Wheels", "Wheels are harder to roll, so the wheel torque needed to move rises."),
    "tyre_softness": ("Tyre-ground contact", "Squashier contact lets the body bounce and sink more, so the base height wobbles."),
    "sim_timestep": ("Simulator (overfit check)", "The physics step is coarser, so contact is resolved less precisely; the base height shows it."),
    "solver_iterations": ("Simulator (overfit check)", "Fewer contact-solver iterations give a looser contact solve; the base height shows it."),
}


# ---------------------------------------------------------------- running trials
class Run:
    def __init__(self, steps, term, scenario="", half_width=None):
        self.s, self.term, self.scenario, self.half_width = steps, term, scenario, half_width
        self.t = np.asarray(steps["t"], float)
        self.fell = term in rb.FELL

    def arr(self, k):
        return np.asarray(self.s[k], float)

    @property
    def failed(self):
        return self.fell or self.term not in ("timeout", "completed")


class Lab:
    def __init__(self, spec, deploy, assets_dir, suite, limits, seed):
        self.ctx = rb._Ctx(spec, deploy, assets_dir, suite, limits)
        self.chw = apply_hw_limits(self.ctx.contract, self.ctx.profile)
        self.seed = seed
        self._ideal = {}

    def run(self, key, stress=None, realism=None) -> Run:
        env, trial = self.ctx.scenario(key)
        model = self.ctx.model(key)
        if stress is not None:
            trial = replace(trial, stress=rb.compose_stress(trial.stress, stress))
        rec = StepRecorder(model, Robot(model, self.chw), self.chw)
        log = run_trial(model, env, trial, self.ctx.policy, self.ctx.contract, rng_seed=self.seed,
                        profile=self.ctx.profile, recorder=rec, realism=realism)
        return Run(log.steps, log.termination, key, env.half_width)

    def ideal(self, key) -> Run:
        if key not in self._ideal:
            self._ideal[key] = self.run(key)
        return self._ideal[key]


def build_case(factors_by_name, values: dict):
    base = (None, None)
    for name, v in values.items():
        base = F.apply(base, factors_by_name[name], v)
    return base


# ---------------------------------------------------------------- signals
def tilt_deg(r):
    return np.degrees(np.abs(r.arr("true_rpy")[:, :2]).max(axis=1))


def red(a, idx=None, absval=False):
    a = np.asarray(a, float)
    if a.ndim > 1:
        if idx is not None and a.shape[1] == 16:
            a = a[:, idx]
        a = np.abs(a) if absval else a
        a = a.mean(axis=1)
    return np.abs(a) if absval and a.ndim == 1 else a


def activity_window(r, length=1.5, tmax=None):
    """Start/end (s) of the stretch, after the initial stand, where the leg commands move the most."""
    t = r.t if tmax is None else r.t[r.t <= tmax]
    if len(t) < 20:
        return (0.0, max(length, float(t[-1]) if len(t) else length))
    dt = float(np.median(np.diff(t)))
    n = max(int(length / dt), 8)
    x = r.arr("action_target")[:, THIGHS]
    best, b0 = -1.0, 0
    for i in range(min(int(1.5 / dt), max(len(t) - n - 1, 0)), max(len(t) - n, 1)):
        v = float(x[i:i + n].std(axis=0).sum())
        if v > best:
            best, b0 = v, i
    return (float(t[b0]), float(t[min(b0 + n, len(t) - 1)]))


def window_for(ideal, *others, length=1.5):
    """Window where every curve exists: the last 1.5 s before a failure, else the most active stretch."""
    ref = min(others, key=lambda r: r.t[-1]) if others else ideal
    if ref.failed and len(ref.t) > 40:
        t1 = float(ref.t[-1])
        return (max(t1 - length, 0.0), t1)
    return activity_window(ideal, length, tmax=float(ref.t[-1]))


def metrics(r):
    meas = r.arr("measure").astype(bool)
    cx, vx = r.arr("cmd")[:, 0], r.arr("true_lin_vel_b")[:, 0]
    prog = float(vx[meas].mean() / cx[meas].mean()) if meas.any() and cx[meas].mean() > 0.1 else float("nan")
    return dict(term=r.term, fell=r.fell, failed=r.failed, t_end=float(r.t[-1]) if len(r.t) else 0.0, tilt=float(tilt_deg(r).max()),
                progress=prog, tau=float(red(r.arr("tau"), LEG, True).mean()))


# ---------------------------------------------------------------- per-factor "where it acts" panels
def _sensor_err(r):
    return np.sqrt(np.mean((r.arr("obs_q")[:, LEG] - r.arr("true_q")[:, LEG]) ** 2, axis=1))


def _vec_err(a, b):
    return lambda r: np.linalg.norm(r.arr(a) - r.arr(b), axis=1)


SPECS = {
    # kind "pair": dashed = command/budget/truth, solid = response/used.   kind "one": a single curve.
    "cmd_resp": dict(kind="pair", title="Command vs actual angle (FL thigh)", ylabel="angle (rad)", zoom=True,
                     a=lambda r: r.arr("action_target")[:, 1], b=lambda r: r.arr("true_q")[:, 1],
                     names=("command", "actual joint angle")),
    "wheel_resp": dict(kind="pair", title="Wheel speed: command vs actual", ylabel="speed (rad/s)", zoom=True,
                       a=lambda r: r.arr("action_target")[:, 3], b=lambda r: r.arr("true_dq")[:, 3],
                       names=("command", "actual wheel speed")),
    "budget": dict(kind="pair", title="Leg torque: limit vs used", ylabel="torque (N·m)", zoom=False,
                   a=lambda r: red(r.arr("tau_avail"), LEG), b=lambda r: red(r.arr("tau"), LEG, True),
                   names=("available limit", "torque used")),
    "sensor": dict(kind="one", title="Joint-sensor error (reading − truth)", ylabel="error (rad)", zoom=False,
                   f=_sensor_err),
    "gyro": dict(kind="one", title="Gyro error (reading - truth)", ylabel="rad/s", zoom=False, f=_vec_err("obs_ang_vel_b", "true_ang_vel_b")),
    "grav": dict(kind="one", title="Tilt-sensor error (reading - truth)", ylabel="unit vector", zoom=False, f=_vec_err("obs_proj_grav", "true_proj_grav")),
    "wheel_tau": dict(kind="one", title="Wheel torque needed (mean |τ|)", ylabel="N·m", zoom=False, f=lambda r: red(r.arr("tau"), WHL, True)),
    "pitch": dict(kind="one", title="Body pitch", ylabel="degrees", zoom=False, f=lambda r: np.degrees(r.arr("true_rpy")[:, 1])),
    "slip": dict(kind="one", title="Wheel slip ratio (mean of 4 wheels)", ylabel="slip", zoom=False, f=lambda r: red(r.arr("wheel_slip"))),
    "height": dict(kind="one", title="Base height above ground", ylabel="m", zoom=False, f=lambda r: r.arr("height_above_ground")),
    "period": dict(kind="one", title="Policy period each step", ylabel="ms", zoom=False, f=lambda r: np.r_[np.nan, np.diff(r.t) * 1000.0]),
    "act_rate": dict(kind="one", title="Action change per step", ylabel="|Δaction|", zoom=False, f=lambda r: r.arr("action_rate")),
}
FACTOR_SPEC = {
    "supply_voltage": "budget", "torque_constant": "budget", "thermal_derating": "budget", "battery_sag": "budget",
    "strength_mismatch": "budget", "joint_friction": "budget", "leg_kp": "cmd_resp", "cmd_delay_leg": "cmd_resp",
    "cmd_jitter": "cmd_resp", "cmd_delay_wheel": "wheel_resp", "obs_delay": "sensor", "frame_drop": "sensor",
    "backlash": "sensor", "joint_compliance": "sensor", "encoder_offset": "sensor", "encoder_quant": "sensor",
    "action_filter": "act_rate", "control_rate_jitter": "period", "gyro_bias": "gyro", "gravity_bias": "grav",
    "air_drag": "wheel_tau", "cable_drag": "wheel_tau", "cable_tug": "wheel_tau", "rolling_resistance": "wheel_tau",
    "trunk_mass_error": "pitch", "trunk_com_error": "pitch", "wheel_slip": "slip", "tyre_softness": "height",
    "sim_timestep": "height", "solver_iterations": "height",
    # cases-checklist factors
    "compute_time": "cmd_resp", "cmd_jitter_sticky": "cmd_resp", "gyro_noise": "gyro", "gyro_drift": "gyro",
    "gravity_lag": "grav", "joint_vel_noise": "sensor", "joint_vel_from_angles": "sensor",
    "leg_kp_stiff": "cmd_resp", "leg_kd": "cmd_resp", "wheel_kd": "wheel_resp", "joint_damping": "budget",
    "wheel_friction": "wheel_tau", "wheel_clip": "wheel_resp", "torsional_friction": "wheel_tau",
}


def draw_spec(ax, spec, runs, colors, win, note=None):
    """runs: list of Run (ideal first). Draw the factor's own signal; zoomed specs show the activity window."""
    zoom = bool(spec.get("zoom"))
    for r, c in zip(runs, colors):
        m = (r.t >= win[0]) & (r.t <= win[1])

        def yy(f, r=r, m=m):
            v = f(r)
            return v - np.nanmean(v[m]) if zoom and m.any() else v     # remove the steady offset so timing is visible

        if spec["kind"] == "pair":
            ax.plot(r.t, yy(spec["a"]), color=c, lw=1.3, ls=(0, (4, 2)), alpha=0.95)
            ax.plot(r.t, yy(spec["b"]), color=c, lw=1.9, **(dict(marker="o", ms=2.8) if zoom else {}))
        else:
            ax.plot(r.t, spec["f"](r), color=c, lw=1.8)
    if zoom:
        ax.set_xlim(*win)
    ax.set_title(spec["title"], loc="left")
    ax.set_ylabel(spec["ylabel"] + (" − offset" if zoom else ""))
    ax.set_xlabel("time (s)" + ("  · zoomed" if zoom else ""))
    if spec["kind"] == "pair":
        h = [Line2D([], [], color=INK2, ls=(0, (4, 2)), lw=1.3, label=spec["names"][0]),
             Line2D([], [], color=INK2, lw=1.9, label=spec["names"][1])]
        ax.legend(handles=h, loc="upper right", fontsize=8, handlelength=2.4)
    if note:
        ax.text(0.02, 0.03, note, transform=ax.transAxes, fontsize=8.5, color=INK2,
                bbox=dict(boxstyle="round,pad=0.25", fc=SURFACE, ec=GRID))


def fall_mark(ax, r, y, color):
    if r.failed and len(r.t):
        ax.plot(r.t[-1], y[-1], marker="X", ms=9, color=color, mec=SURFACE, mew=1.2, zorder=5, ls="none")
        ax.annotate(f"{r.term} {r.t[-1]:.1f}s", (r.t[-1], y[-1]), xytext=(-8, -16), textcoords="offset points",
                    fontsize=8, color=INK2, ha="right")


def consequence_panels(ax_v, ax_t, ax_y, runs, colors):
    r0 = runs[0]
    ax_v.plot(r0.t, r0.arr("cmd")[:, 0], color=INK2, lw=1.1, ls=":", label="commanded")
    for r, c in zip(runs, colors):
        v = r.arr("true_lin_vel_b")[:, 0]
        ax_v.plot(r.t, v, color=c)
        fall_mark(ax_v, r, v, c)
        tl = tilt_deg(r)
        ax_t.plot(r.t, tl, color=c)
        fall_mark(ax_t, r, tl, c)
        yl = r.arr("base_pos")[:, 1]
        ax_y.plot(r.t, yl, color=c)
        fall_mark(ax_y, r, yl, c)
    ax_v.set_title("Forward speed", loc="left")
    ax_v.set_ylabel("m/s")
    ax_v.set_xlabel("time (s)")
    ax_v.legend(loc="lower right", fontsize=8)
    ax_t.axhline(70, color=BAD_FILL, lw=1, ls="--")
    ax_t.annotate("fall threshold 70°", (0.99, 70), xycoords=("axes fraction", "data"), xytext=(0, -11),
                  textcoords="offset points", fontsize=8, color=BAD_TXT, ha="right")
    ax_t.set_title("Body tilt (max of roll, pitch)", loc="left")
    ax_t.set_ylabel("degrees")
    ax_t.set_xlabel("time (s)")
    ax_t.set_ylim(bottom=0)
    hw = r0.half_width
    if hw:
        for sgn in (-1, 1):
            ax_y.axhline(sgn * hw, color=BAD_FILL, lw=1, ls="--")
        ax_y.annotate(f"lane edge ±{hw:g} m", (0.99, hw), xycoords=("axes fraction", "data"), xytext=(0, -11),
                      textcoords="offset points", fontsize=8, color=BAD_TXT, ha="right")
        ax_y.set_ylim(-hw * 1.15, hw * 1.15)
    ax_y.set_title("Sideways drift (lateral position)", loc="left")
    ax_y.set_ylabel("m")
    ax_y.set_xlabel("time (s)")


def fig_to_png(fig, path: Path) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=105, bbox_inches="tight")
    plt.close(fig)
    data = buf.getvalue()
    path.write_bytes(data)
    return base64.b64encode(data).decode()


def legend_fig(fig, items, ncol=3):
    h = [Line2D([], [], color=c, lw=2.4, label=n) for n, c in items]
    fig.legend(handles=h, loc="upper right", ncol=ncol, fontsize=9, bbox_to_anchor=(0.995, 1.04))


# ---------------------------------------------------------------- figures
def delay_note(f, value):
    """The configured timing error, stated exactly (a lag measured from closed-loop data would be unreliable)."""
    if f.unit != "s":
        return None
    if f.name == "cmd_jitter":
        return f"configured: extra delay random 0–{value * 1000:.0f} ms each step"
    return f"configured delay: {value * 1000:.0f} ms = {value / 0.02:.1f} policy steps (20 ms each)"


def factor_figure(f, value, spec_key, ideal, real, outdir, win):
    fig, axs = plt.subplots(2, 2, figsize=(11, 6.6), gridspec_kw=dict(wspace=0.26, hspace=0.5))
    draw_spec(axs[0, 0], SPECS[spec_key], [ideal, real], [C_IDEAL, C_REAL], win, delay_note(f, value))
    consequence_panels(axs[0, 1], axs[1, 0], axs[1, 1], [ideal, real], [C_IDEAL, C_REAL])
    legend_fig(fig, [("ideal simulator", C_IDEAL), (f"{f.name} = {value:g} {f.unit}", C_REAL)], ncol=2)
    return fig_to_png(fig, outdir / f"factor_{f.name}.png")


def heatmap(bench, outdir):
    fac = bench["sweep"]["factors"]
    groups = {}
    for n, v in fac.items():
        groups.setdefault(v["group"], []).append(n)
    rows = []
    for g in ("actuation", "timing", "sensing", "dynamics", "contact", "simulator"):
        if g in groups:
            rows.append(("hdr", g))
            rows += [("row", n) for n in groups[g]]
    fig, ax = plt.subplots(figsize=(9.2, 0.30 * len(rows) + 1.7))
    ax.set_xlim(-3.6, 4.7)
    ax.set_ylim(len(rows), -1.6)
    ax.axis("off")
    for j in range(4):
        tag = "mild" if j == 0 else "severe" if j == 3 else ""
        ax.text(j + 0.5, -1.15, f"level {j + 1}", ha="center", va="center", fontsize=9, color=INK, fontweight="bold")
        ax.text(j + 0.5, -0.65, tag, ha="center", va="center", fontsize=8, color=INK2)
    ax.text(4.55, -1.0, "levels\npassed", ha="center", va="center", fontsize=8.5, color=INK, fontweight="bold")
    for i, (kind, n) in enumerate(rows):
        if kind == "hdr":
            ax.text(-3.55, i + 0.5, n.upper(), fontsize=8.5, fontweight="bold", color=INK2, va="center")
            ax.plot([-3.55, 4.9], [i + 0.95, i + 0.95], color=GRID, lw=0.8)
            continue
        v = fac[n]
        ax.text(-0.1, i + 0.5, n, ha="right", va="center", fontsize=9, color=INK)
        for j, lv in enumerate(v["levels"]):
            ok = lv["success_rate"] >= 0.9
            ax.add_patch(plt.Rectangle((j + 0.04, i + 0.07), 0.92, 0.86, color=GOOD_FILL if ok else BAD_FILL, alpha=0.16, lw=0))
            ax.text(j + 0.5, i + 0.5, f"{'✓' if ok else '✗'} {lv['value']:g}", ha="center", va="center", fontsize=8.4,
                    color=GOOD_TXT if ok else BAD_TXT)
        ax.text(4.55, i + 0.5, f"{v['margin']['passed_levels']}/4", ha="center", va="center", fontsize=9, color=INK, fontweight="bold")
    return fig_to_png(fig, outdir / "heatmap.png")


def impact_figure(items, outdir):
    """items: dicts(name, m, scen, level). One bar per factor, failures first."""
    order = sorted(items, key=lambda x: (not x["m"]["failed"] and not (x["m"]["progress"] < 0.5), x["m"]["progress"]))
    n = len(order)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 0.28 * n + 1.5), sharey=True, gridspec_kw=dict(wspace=0.04))
    ys = np.arange(n)
    for y, it in zip(ys, order):
        m = it["m"]
        p = 100 * m["progress"] if m["progress"] == m["progress"] else 0.0
        bad = m["failed"] or p < 50
        a1.barh(y, m["tilt"], color=C_IDEAL, height=0.62)
        a1.text(m["tilt"] + 1.2, y, f"{m['tilt']:.0f}°", va="center", fontsize=8, color=INK2)
        a2.barh(y, max(p, 0), color=C_IDEAL, height=0.62)
        a2.text(max(p, 0) + 1.5, y, f"{p:.0f} %" + (f"   ✗ {m['term']} at {m['t_end']:.1f}s" if bad else ""), va="center", fontsize=8,
                color=BAD_TXT if bad else INK2)
    a2.axvline(50, color=BAD_FILL, lw=1, ls="--")
    a2.annotate("success needs ≥ 50 %", (50, n - 0.2), xytext=(3, -2), textcoords="offset points", fontsize=8, color=BAD_TXT)
    a1.set_yticks(ys)
    a1.set_yticklabels([f"{it['name']}  ·  {it['scen']}, L{it['level']}" for it in order], fontsize=8.5)
    a1.invert_yaxis()
    a1.set_title("Worst body tilt (degrees)", loc="left")
    a2.set_title("Progress (speed achieved ÷ commanded)", loc="left")
    a1.set_xlim(0, 100)
    a2.set_xlim(0, 175)
    for a in (a1, a2):
        a.grid(axis="y", visible=False)
        a.tick_params(left=False)
    return fig_to_png(fig, outdir / "impact.png")


def together_figure(runs, labels, outdir, win):
    cols = [C_IDEAL, C_REAL, C_WORST][: len(runs)]
    fig, axs = plt.subplots(3, 3, figsize=(12, 10.2), gridspec_kw=dict(wspace=0.28, hspace=0.55))
    consequence_panels(axs[0, 0], axs[0, 1], axs[0, 2], runs, cols)
    draw_spec(axs[1, 0], SPECS["cmd_resp"], runs, cols, win)
    draw_spec(axs[1, 1], SPECS["budget"], runs, cols, win)
    draw_spec(axs[1, 2], SPECS["sensor"], runs, cols, win)
    for r, c in zip(runs, cols):
        axs[2, 0].plot(r.t, r.arr("power_total"), color=c)
        axs[2, 1].plot(r.t, r.arr("height_above_ground"), color=c)
    axs[2, 0].set_title("Electrical power drawn", loc="left")
    axs[2, 0].set_ylabel("W")
    axs[2, 1].set_title("Base height above ground", loc="left")
    axs[2, 1].set_ylabel("m")
    for a in (axs[2, 0], axs[2, 1]):
        a.set_xlabel("time (s)")
    axs[2, 2].axis("off")
    legend_fig(fig, list(zip(labels, cols)), ncol=3)
    return fig_to_png(fig, outdir / "all_together.png")


# ---------------------------------------------------------------- html
def fmt_row(label, m):
    end = f"{m['term']} at {m['t_end']:.1f}s" if m["failed"] else m["term"]
    prog = "-" if m["progress"] != m["progress"] else f"{100 * m['progress']:.0f} %"
    return (f"<tr><th>{html.escape(label)}</th><td>{html.escape(end)}</td><td>{prog}</td><td>{m['tilt']:.0f}°</td>"
            f"<td>{m['tau']:.1f}</td></tr>")


TABLE_HEAD = ("<table><tr><th></th><th>ended</th><th>progress</th><th>max tilt</th><th>mean leg |τ| (N·m)</th>"
              "</tr>")

CSS = """
.s2r{--s:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--line:#e6e5e1;--b:#2a78d6;--o:#eb6834;color:var(--ink);font:14px/1.5 system-ui,sans-serif;margin-top:36px}
.s2r *{box-sizing:border-box}.s2r h2{font-size:20px;margin:36px 0 4px}.s2r h3{font-size:16px;margin:0 0 2px;color:var(--ink)}
.s2r p.note{color:var(--ink2);margin:4px 0 10px;max-width:90ch}.s2r p.lead{color:var(--ink2);margin:4px 0 10px}
.s2r .card{background:var(--s);border:1px solid var(--line);border-radius:12px;padding:14px;margin:14px 0}
.s2r .card img{width:100%;height:auto;display:block}.s2r .part{font-size:12px;letter-spacing:.04em;text-transform:uppercase;color:var(--ink2);margin:0}
.s2r table{border-collapse:collapse;font-size:13px;margin-top:8px;width:100%}.s2r th,.s2r td{border-bottom:0;border-top:1px solid var(--line);padding:4px 8px;text-align:left;color:var(--ink2)}
.s2r th{font-weight:600;color:var(--ink)}.s2r .warn{border-left:4px solid var(--o);background:var(--s);padding:10px 14px;margin:14px 0;border-radius:6px}
.s2r .dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}.s2r nav a{margin-right:14px;color:var(--b)}
@media(max-width:600px){.s2r table{display:block;overflow-x:auto}}
"""
START, END, LSTART, LEND = "<!--s2r-graphs-start-->", "<!--s2r-graphs-end-->", "<!--s2r-link-start-->", "<!--s2r-link-end-->"


def block(meta, sections):
    """The graphs as a self-contained, style-scoped HTML fragment (usable inside report.html or on its own)."""
    return (f"{START}<style>{CSS}</style><section id=s2r-graphs class=s2r>"
            f"<h1 style='font-size:24px;margin:8px 0'>Graphs: ideal simulator vs real-world simulator</h1>"
            f"<p class=lead>Policy <code>{html.escape(meta['policy'])}</code>, scenario: {html.escape(meta['scenario'])}. "
            f"<span class=dot style='background:var(--b)'></span>ideal = every factor off &nbsp; "
            f"<span class=dot style='background:var(--o)'></span>real-world = factor(s) on.</p>"
            f"<div class=warn><b>Read this first.</b> Every factor range is an <b>assumed</b> value; no real robot was measured. "
            f"Each curve is a <b>single seeded run</b> that illustrates behaviour; the pass/fail statistics are in the tables above and in bench.json. "
            f"“Ideal” is the benchmark's nominal simulator, not a physics-free world.</div>"
            f"<nav>{meta['nav']}</nav>{''.join(sections)}</section>{END}")


def page(meta, sections):
    return ("<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
            "<title>Sim2Real Graphs</title><style>body{margin:0;background:#f4f3ef;color-scheme:light}"
            "main{max-width:1000px;margin:0 auto;padding:8px 16px 64px}</style></head><body><main>"
            + block(meta, sections) + "</main></body></html>")


def inject(report: Path, blk: str):
    """Put the graphs block (and a jump link at the top) into an existing report.html. Idempotent; keeps report.orig.html."""
    txt = report.read_text(encoding="utf-8")
    orig = report.with_name(report.stem + ".orig.html")
    if not orig.exists():
        orig.write_text(txt, encoding="utf-8")
    txt = re.sub(re.escape(START) + ".*?" + re.escape(END), "", txt, flags=re.S)
    txt = re.sub(re.escape(LSTART) + ".*?" + re.escape(LEND), "", txt, flags=re.S)
    i = txt.rfind("</body>")
    txt = txt[:i] + blk + txt[i:] if i >= 0 else txt + blk
    link = f"{LSTART}<p><a href='#s2r-graphs'>↓ Jump to graphs (ideal vs real-world simulator)</a></p>{LEND}"
    j = txt.find("<body>")
    txt = txt[:j + 6] + link + txt[j + 6:] if j >= 0 else link + txt
    report.write_text(txt, encoding="utf-8")


# ---------------------------------------------------------------- main
def choose(f, bench, level_arg, default_scen):
    """(level index, level value, scenario, benchmark outcome there). Prefer a level/scenario where the benchmark saw a failure."""
    if bench and f.name in bench["sweep"]["factors"]:
        lv = bench["sweep"]["factors"][f.name]["levels"]
        if level_arg == "auto":
            ff = next((i for i, x in enumerate(lv) if x["success_rate"] < 0.9), None)
            li = ff if ff is not None else len(lv) - 1
        else:
            li = int(level_arg) - 1
        ps = lv[li].get("per_scenario", {})
        failing = [x for x in bench["sweep"].get("scored_scenarios", []) if "(fail)" in ps.get(x, "")]
        scen = next((x for x in ("push", "ripples", "slopes_15deg", "flat_cruise") if x in failing), None) or default_scen
        return li, lv[li]["value"], scen, ps.get(scen)
    li = len(f.levels) - 1 if level_arg == "auto" else int(level_arg) - 1
    return li, f.levels[li], default_scen, None


def generate(*args, **kw):
    """Draw every graph for a finished benchmark run and write them into ``<out_dir>/report.html``
    (PNG copies in ``<out_dir>/graphs/``). ``doc`` is the benchmark's result dict (same content as bench.json)."""
    matplotlib.use("Agg")
    with plt.rc_context(STYLE):
        return _generate(*args, **kw)


def _generate(doc, spec, out_dir, *, deploy=None, assets_dir=None, suite=None, limits=None, ranges=None, level="auto",
              default_scenario="ripples", together_scenario="ripples", seed=1, only=None, log=print):
    out_dir = Path(out_dir)
    out = out_dir / "graphs"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tested = set(doc.get("factors_tested") or [])
    facs = [f for f in F.load_factors(ranges) if f.owner != "todo" and (not tested or f.name in tested)]
    by = {f.name: f for f in facs}
    n = len(facs)
    lab = Lab(spec, deploy, assets_dir, suite, limits, seed)
    sections, nav = [], []

    if not only:
        nav.append("<a href='#grid'>pass/fail grid</a>")
        sections.append("<h2 id=grid>1 · Which levels does the policy pass?</h2>"
                        "<p class=note>From this benchmark run (all scored scenarios, not the single runs below). "
                        "✓ = success rate ≥ 90 %. The number in each cell is the factor's value at that level.</p>"
                        f"<div class=card><img alt='pass/fail grid' src='data:image/png;base64,{heatmap(doc, out)}'></div>")

    todo = [f for f in facs if not only or f.name in only]
    table, cards, mi_cache = [], {}, {}
    for k, f in enumerate(todo, 1):
        li, val, scen, bout = choose(f, doc, level, default_scenario)
        log(f"graphs [{k}/{len(todo)}] {f.name} = {val:g} on {scen} ...")
        try:
            ideal = lab.ideal(scen)
            st, rz = build_case(by, {f.name: val})
            r = lab.run(scen, st, rz)
            win = window_for(ideal, r)
            mi_cache[f.name] = metrics(ideal)
            m = metrics(r)
            img = factor_figure(f, val, FACTOR_SPEC[f.name], ideal, r, out, win)
        except Exception as e:  # keep going; show the error on the card
            cards[f.name] = (f, f"<div class=card><h3>{html.escape(f.name)}</h3><p class=note>Could not run: {html.escape(repr(e))}</p></div>")
            continue
        table.append(dict(name=f.name, m=m, scen=scen, level=li + 1))
        part, txt = CAPTIONS[f.name]
        where = (f"Benchmark outcome on this scenario at this level: <b>{html.escape(bout)}</b>." if bout
                 else "The benchmark saw no failure for this factor, so the strongest level is shown.")
        cards[f.name] = (f, f"<div class=card><h3>{html.escape(f.name)} <span class=note>· {f.group} · level {li + 1} = {val:g} {html.escape(f.unit)} "
                            f"· range source: {html.escape(f.source)}</span></h3><p class=part>Part of the robot: {html.escape(part)}</p>"
                            f"<p class=note>{html.escape(txt)}<br>Shown on scenario <code>{scen}</code>. {where} "
                            f"This page's curve is one seeded run, so its outcome can differ.</p>"
                            f"<img alt='{html.escape(f.name)}' src='data:image/png;base64,{img}'>"
                            f"{TABLE_HEAD}{fmt_row('ideal', mi_cache[f.name])}{fmt_row(f.name, m)}</table></div>")

    if not only and todo:
        log("graphs: all factors together ...")
        ts = together_scenario
        ideal = lab.ideal(ts)
        r2 = lab.run(ts, *build_case(by, {f.name: f.levels[1] for f in facs}))
        twin = window_for(ideal, r2)
        runs, labels = [ideal, r2], ["ideal simulator", f"all {n} factors on (level 2)"]
        rows = [fmt_row("ideal", metrics(ideal)), fmt_row(f"all {n}, level 2", metrics(r2))]
        wv = {k: v for k, v in ((doc.get("adversarial") or {}).get("worst_case_values") or {}).items() if k in by}
        if wv:
            rw = lab.run(ts, *build_case(by, wv))
            runs.append(rw)
            labels.append("worst mix found by the search")
            rows.append(fmt_row("worst mix found", metrics(rw)))
        tog = together_figure(runs, labels, out, twin)
        nav.append("<a href='#together'>everything together</a>")
        sections.append(f"<h2 id=together>2 · The real-world robot: everything at once</h2>"
                        f"<p class=note>Scenario <code>{ts}</code>. The same policy with every tested imperfection switched on together: battery, hot motors, "
                        "delays, sensor errors, drag, grip and simulator settings. "
                        f"Orange: all {n} at their level-2 value."
                        + (" Purple: the factor mix the benchmark's worst-case search found (its level-3 range)." if wv else "")
                        + f"</p><div class=card><img alt='ideal vs all factors together' src='data:image/png;base64,{tog}'>"
                          f"{TABLE_HEAD}{''.join(rows)}</table></div>")
        nav.append("<a href='#impact'>factor ranking</a>")
        sections.append("<h2 id=impact>3 · Which single factor hurts most?</h2><p class=note>Each factor alone, at its first failing level "
                        "(or the strongest if none failed) on a scenario where the benchmark saw it fail. Bars are not directly comparable across "
                        "scenarios; the label shows which one. Failures are listed first.</p>"
                        f"<div class=card><img alt='factor ranking' src='data:image/png;base64,{impact_figure(table, out)}'></div>")

    nav.append("<a href='#factors'>per-factor graphs</a>")
    parts = ["<h2 id=factors>%s · One factor at a time: where it hurts the robot</h2>" % ("1" if only else "4"),
             "<p class=note>Left: the signal where the factor acts (zoomed to a stretch where the legs move, or the last 1.5 s before a failure; "
             "steady offsets removed; one dot per 20 ms policy step). Other panels: what it does to speed, balance and drift. "
             "Dashed = commanded (or true) value, solid = what actually happened (or what the policy saw).</p>"]
    for g in ("actuation", "timing", "sensing", "dynamics", "contact", "simulator"):
        names = [nm for nm, (f, _) in cards.items() if f.group == g]
        if names:
            parts.append(f"<h3 style='margin-top:26px;text-transform:capitalize'>{g}</h3>")
            parts += [cards[nm][1] for nm in names]
    sections.append("".join(parts))

    meta = dict(policy=str(spec), scenario="chosen per factor" if level == "auto" else default_scenario, nav="".join(nav))
    (out / "graphs.html").write_text(page(meta, sections), encoding="utf-8")
    report = out_dir / "report.html"
    if report.exists():
        inject(report, block(meta, sections))
    log(f"graphs: done in {time.time() - t0:.0f}s -> {report}")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m envsuite.viz", description="Add the ideal-vs-real graphs to an existing benchmark report.")
    ap.add_argument("--policy", required=True, help="the same policy the report was made with")
    ap.add_argument("--report-dir", required=True, help="folder holding bench.json and report.html")
    ap.add_argument("--assets-dir")
    ap.add_argument("--deploy")
    ap.add_argument("--suite")
    ap.add_argument("--ranges")
    ap.add_argument("--level", default="auto", help="auto (first failing level, else the strongest) or 1-4")
    ap.add_argument("--default-scenario", default="ripples", help="scenario for factors the benchmark never saw fail")
    ap.add_argument("--together-scenario", default="ripples")
    ap.add_argument("--only", help="comma list of factors (quick test; skips the summary sections)")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    rd = Path(a.report_dir)
    doc = json.loads((rd / "bench.json").read_text(encoding="utf-8"))
    generate(doc, a.policy, rd, deploy=a.deploy, assets_dir=a.assets_dir, suite=a.suite,
             limits=doc.get("command_limits_override") or {}, ranges=a.ranges, level=a.level,
             default_scenario=a.default_scenario, together_scenario=a.together_scenario, seed=a.seed,
             only=[x.strip() for x in a.only.split(",")] if a.only else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
