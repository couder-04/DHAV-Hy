"""Figures for D06-D10.

Machine-readable sources read at run time:

    ops_kit/runs/dhav_hy_rarl/MODEL_{A,B}/stage*/report.json   D06 ladder + latency
    ops_kit/runs/hil_finish_hw/timing90_latency.csv            D06/D07 per-tick trace
    ops_kit/runs/pi_os_budget/pi_os_budget.json                D07 soak and anchors

Latency is always split REAL / MODEL / RIG, and the figures say whether any RIG
part reached the simulated robot.
"""

from __future__ import annotations

import csv
import glob
import json
import pathlib

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from style import (
    C_ACCENT,
    C_ALT,
    C_FAIL,
    C_MODEL,
    C_NEUTRAL,
    C_OK,
    C_REAL,
    C_RIG,
    C_WARN,
    barlabels,
    finish,
    plt,
    save,
    source_note,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]
STAGE_ORDER = [
    "stage1_smoke",
    "stage2_core",
    "stage3_command",
    "stage4_plant",
    "stage5_tracks",
    "stage6_gate6",
    "stage7_organiser",
]
STAGE_LABEL = ["1 smoke", "2 core", "3 command", "4 plant", "5 tracks", "6 gate6", "7 organiser"]


def _ladder(model: str):
    out = {}
    for f in glob.glob(str(ROOT / f"ops_kit/runs/dhav_hy_rarl/{model}/stage*/report.json")):
        stage = pathlib.Path(f).parent.name
        d = json.loads(pathlib.Path(f).read_text())
        lat = [r["latency"] for r in d["runs"].values() if r.get("latency")]
        mean = {k: float(np.mean([l["mean_ms"][k] for l in lat])) for k in ("pi_compute", "pi_io", "model", "rig")} if lat else {}
        out[stage] = {
            "verdict": d["verdict"],
            "pass": d["detail"]["fixed_pass"],
            "n": d["detail"]["fixed_n"],
            "lat": mean,
        }
    return out


# --------------------------------------------------------------------------- D06


def d06_stage_ladder():
    a, b = _ladder("MODEL_A"), _ladder("MODEL_B")
    x = np.arange(len(STAGE_ORDER))
    pa = [a[s]["pass"] for s in STAGE_ORDER]
    na = [a[s]["n"] for s in STAGE_ORDER]
    pb = [b[s]["pass"] for s in STAGE_ORDER]

    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.bar(x, na, 0.66, color=C_NEUTRAL, alpha=0.3, label="runs in the stage")
    b1 = ax.bar(x - 0.16, pa, 0.3, color=C_REAL, label=f"MODEL_A passed ({sum(pa)}/{sum(na)})")
    b2 = ax.bar(x + 0.16, pb, 0.3, color=C_ACCENT, label=f"MODEL_B passed ({sum(pb)}/{sum(na)})")
    barlabels(ax, b1)
    barlabels(ax, b2)

    for xi, s in enumerate(STAGE_ORDER):
        if a[s]["verdict"] == "PASS":
            ax.text(xi, na[xi] + 4.5, "STAGE PASS", ha="center", fontsize=7.5, color=C_OK, fontweight="bold")
    ax.annotate(
        "stage 5 is 0/15 for both brains:\n30 of 30 runs self-collided",
        (4, 1),
        textcoords="offset points",
        xytext=(-14, 40),
        fontsize=8,
        color=C_FAIL,
        arrowprops=dict(arrowstyle="->", color=C_FAIL, lw=0.8),
    )

    ax.set_xticks(x, STAGE_LABEL)
    ax.set_ylabel("runs")
    ax.set_ylim(0, 92)
    ax.legend(loc="upper left")
    ax.set_title("D06  The only real-Pi scored set (5 Dec): one stage of seven passes")
    finish(ax)
    source_note(
        fig,
        "Measured, read from `ops_kit/runs/dhav_hy_rarl/MODEL_{A,B}/stage*/report.json`. Settings: Pi 10.42.0.2, "
        "sim clock, 1 thread, seed 0, realism / load-sim / gate OFF. This used the older 250-case ladder and predates "
        "the 20 ms command-to-motor floor now in force, so it is not a verdict on the current stack.",
    )
    save(fig, "d06_stage_ladder.png")


def d06_latency_split():
    a, b = _ladder("MODEL_A"), _ladder("MODEL_B")
    x = np.arange(len(STAGE_ORDER))
    fig, ax = plt.subplots(figsize=(8.2, 4.2))

    for off, data, hatch, name in [(-0.18, a, None, "MODEL_A"), (0.18, b, "..", "MODEL_B")]:
        comp = np.array([data[s]["lat"]["pi_compute"] for s in STAGE_ORDER])
        io = np.array([data[s]["lat"]["pi_io"] for s in STAGE_ORDER])
        mod = np.array([data[s]["lat"]["model"] for s in STAGE_ORDER])
        rig = np.array([data[s]["lat"]["rig"] for s in STAGE_ORDER])
        ax.bar(x + off, comp, 0.32, color=C_REAL, hatch=hatch, edgecolor="white", lw=0.4,
               label="REAL  policy compute" if off < 0 else None)
        ax.bar(x + off, io, 0.32, bottom=comp, color=C_ALT, hatch=hatch, edgecolor="white", lw=0.4,
               label="REAL  Pi wake-up + I/O" if off < 0 else None)
        ax.bar(x + off, mod, 0.32, bottom=comp + io, color=C_MODEL, hatch=hatch, edgecolor="white", lw=0.4,
               label="MODEL  CAN write + motor frame (assumed)" if off < 0 else None)
        ax.bar(x + off, rig, 0.32, bottom=comp + io + mod, color=C_RIG,
               label="RIG  applied to the robot = 0.00" if off < 0 else None)
        for xi, tot in zip(x, comp + io + mod):
            ax.text(xi + off, tot + 0.25, f"{tot:.1f}", ha="center", fontsize=6.8, color="#333")

    ax.axhline(20, color=C_RIG, ls="--", lw=1.3)
    ax.text(6.45, 18.6, "20 ms policy step", ha="right", va="top", fontsize=8, color=C_RIG)
    ax.set_xticks(x, STAGE_LABEL)
    ax.set_ylabel("applied command latency (ms)")
    ax.set_ylim(0, 26)
    ax.legend(loc="upper left", ncol=2, fontsize=7.6)
    ax.set_title("D06  Applied latency per stage: left bar MODEL_A, right (hatched) MODEL_B")
    finish(ax)
    source_note(
        fig,
        "Measured per tick and averaged per stage from the same `report.json` files. RIG is 0.00 in every stage "
        "(bench RIG p99 1.1\u20136.7 ms was measured but not applied), so no RIG time reached the simulated robot \u2014 "
        "except the undetected second brain on the Pi from 07:05\u201307:14, which means A stages 4\u20135 must be rerun. "
        "The MODEL part stays an assumption until the robot's CAN bus is measured.",
    )
    save(fig, "d06_latency_split.png")


def _timing90():
    path = ROOT / "ops_kit/runs/hil_finish_hw/timing90_latency.csv"
    rows = list(csv.DictReader(path.open()))
    cols = ["t_sim", "applied_ms", "real_pi_compute_ms", "real_pi_io_ms", "model_can_ms",
            "model_frame_wait_ms", "rig_in_applied_ms", "rig_ethernet_mac_ms"]
    return {c: np.array([float(r[c]) for r in rows]) for c in cols}, rows


def d06_timing90_trace():
    d, rows = _timing90()
    n = len(d["t_sim"])
    real = d["real_pi_compute_ms"] + d["real_pi_io_ms"]
    model = d["model_can_ms"] + d["model_frame_wait_ms"]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.0), gridspec_kw={"width_ratios": [1.5, 1]})
    t = d["t_sim"]
    ax.fill_between(t, 0, d["real_pi_compute_ms"], color=C_REAL, label="REAL  policy compute")
    ax.fill_between(t, d["real_pi_compute_ms"], real, color=C_ALT, label="REAL  Pi wake-up + I/O")
    ax.fill_between(t, real, real + model, color=C_MODEL, alpha=0.9, label="MODEL  CAN + motor-frame wait (assumed)")
    ax.plot(t, d["rig_ethernet_mac_ms"], color=C_RIG, lw=0.5, alpha=0.6, label="RIG  Ethernet + Mac (measured, NOT applied)")
    ax.axhline(20, color="#111", ls="--", lw=1.1)
    ax.text(t[-1], 20.6, "20 ms policy step", ha="right", fontsize=8)
    ax.set_xlabel("simulated time (s)")
    ax.set_ylabel("latency (ms)")
    ax.set_xlim(0, t[-1])
    ax.set_ylim(0, 32)
    ax.set_title(f"90 s hold, every one of {n} ticks")
    ax.legend(loc="upper left", fontsize=7.2, ncol=2)
    finish(ax, grid_axis="y")

    parts = ["REAL\ncompute", "REAL\nPi I/O", "MODEL\nCAN + frame", "RIG\napplied"]
    means = [d["real_pi_compute_ms"].mean(), d["real_pi_io_ms"].mean(), model.mean(), d["rig_in_applied_ms"].mean()]
    cols = [C_REAL, C_ALT, C_MODEL, C_RIG]
    bars = ax2.bar(parts, means, color=cols, width=0.6)
    barlabels(ax2, bars, fmt="{:.2f}", pad=4)
    ax2.set_ylabel("mean contribution (ms)")
    ax2.set_title(f"applied mean {sum(means):.2f} ms")
    ax2.set_ylim(0, max(means) * 1.25)
    finish(ax2)

    fig.suptitle(
        "D06  3 Dec 90 s hold \u2014 the trace the latency split is actually computed from",
        fontsize=10.5,
        fontweight="bold",
        y=1.04,
    )
    source_note(
        fig,
        f"Measured, read from `ops_kit/runs/hil_finish_hw/timing90_latency.csv` ({n} ticks). "
        f"applied mean {sum(means):.2f} ms = REAL {means[0]+means[1]:.2f} (compute {means[0]:.2f} + Pi I/O {means[1]:.2f}) "
        f"+ MODEL {means[2]:.2f} (CAN 2.0 + motor frame) + RIG {means[3]:.2f}. "
        f"RIG Ethernet + Mac p99 {np.percentile(d['rig_ethernet_mac_ms'], 99):.2f} ms: measured, not applied. "
        "The MODEL part is an assumption until calibrated on the robot.",
    )
    save(fig, "d06_timing90_trace.png")


def d06_over20():
    brains = ["MODEL_A", "MODEL_B"]
    compute = [7290, 5320]
    io = [822, 2129]
    model = [2950, 3115]
    rig = [0, 0]

    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    y = np.arange(2)[::-1]
    left = np.zeros(2)
    for vals, col, name in [
        (compute, C_REAL, "REAL  Pi policy compute"),
        (io, C_ALT, "REAL  Pi wake-up + I/O"),
        (model, C_MODEL, "MODEL  CAN + motor frame (assumed)"),
        (rig, C_RIG, "RIG  reached the robot = 0"),
    ]:
        ax.barh(y, vals, left=left, height=0.5, color=col, label=name)
        for yi, (v, l) in enumerate(zip(vals, left)):
            if v > 400:
                ax.text(l + v / 2, y[yi], f"{v:,}", ha="center", va="center", fontsize=8, color="white")
        left = left + np.array(vals)
    for yi, tot in zip(y, left):
        ax.text(tot + 180, yi, f"{int(tot):,} ticks", va="center", fontsize=8.5, fontweight="bold")

    ax.set_yticks(y, brains)
    ax.set_xlabel("ticks whose applied latency exceeded 20 ms")
    ax.set_xlim(0, 14500)
    ax.legend(loc="lower right", fontsize=7.6)
    ax.set_title("D06  What pushed a tick past the 20 ms step, 5 Dec real-Pi bench")
    finish(ax, grid_axis="x")
    source_note(
        fig,
        "From the 5 Dec run reports. Zero ticks were dropped, and every slow tick is Pi-side or MODEL: the rig "
        "contributed nothing. Two caveats make REAL optimistic rather than pessimistic: `--load-sim off` left the "
        "robot's daemons out, and the raw 1800 MHz timing was never scaled by the assumed x1.40 stock-board factor.",
    )
    save(fig, "d06_over20.png")


def d06_factors():
    cats = [("actuation", 30), ("sensing", 23), ("timing", 12), ("dynamics", 11), ("contact", 9), ("link", 5), ("simulator", 2), ("onboard", 1)]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"width_ratios": [1.3, 1]})
    ys = np.arange(len(cats))[::-1]
    bars = ax.barh(ys, [c[1] for c in cats], color=C_ACCENT, height=0.6)
    barlabels(ax, bars)
    ax.set_yticks(ys, [c[0] for c in cats])
    ax.set_xlabel("factors in the registry (93 total)")
    ax.set_xlim(0, 36)
    ax.set_title("By category")
    finish(ax, grid_axis="x")

    status = [("modelled, never measured", 62, C_MODEL), ("measured or fixed", 27, C_REAL), ("refused", 4, C_FAIL)]
    b2 = ax2.bar([s[0] for s in status], [s[1] for s in status], color=[s[2] for s in status], width=0.55)
    barlabels(ax2, b2)
    ax2.set_ylabel("factors")
    ax2.set_ylim(0, 75)
    ax2.set_xticks(range(3), ["modelled,\nnever measured", "measured\nor fixed", "refused"])
    ax2.set_title("By evidence")
    finish(ax2)

    fig.suptitle("D06  The sim-to-real factor registry: two thirds of it is assumption", fontsize=10.5, fontweight="bold", y=1.04)
    source_note(
        fig,
        "`ops_kit/hil/factors.yaml` and `HIL_SIM2REAL_ASSUMPTIONS.md`. The six numbered assumptions are A1 CAN 2 ms, "
        "A2 5 ms motor frame, A3 +20 ms controller lag, A4 +4 ms sensor age, A5 `mirror` braking, A6 soft ground. "
        "Unnumbered: thermal 60 % / tau 5 s, kp floor 0.2, BMS 0.85, wheel balance 0.2 N\u00b7m.",
    )
    save(fig, "d06_factors.png")


# --------------------------------------------------------------------------- D07


def d07_compute_by_policy():
    rows = [
        ("V3 / V4 composite  (5 Dec)", 33.38, 36.01, None),
        ("V4_B1 `66278dd0`  (5 Dec)", 32.31, 34.15, 35.74),
        ("gear composite +cpu  (2 Dec)", 17.11, 26.55, 32.66),
        ("bench2 A gear composite  (3 Dec)", 16.97, 26.36, 32.44),
        ("EXACT_FAST ROLL, shipped  (6 Dec)", 15.1, 16.8, 17.7),
        ("gear composite +cu132  (2 Dec)", 14.61, 26.65, 39.03),
        ("RARL MODEL_A, random obs  (5 Dec)", 11.22, 15.17, None),
        ("bench2 B fast path  (3 Dec)", 7.92, 19.07, 24.01),
        ("WTX ROLL  (6 Dec)", 7.7, 8.7, None),
        ("swarming_bots R  (3 Dec)", 6.62, 19.18, 38.64),
        ("finalist A MLP, daemons on  (4 Dec)", 6.18, 6.51, None),
        ("finalist B MLP, daemons on  (4 Dec)", 6.01, 6.32, None),
        ("MODEL_A anchor, standing obs  (5 Dec)", 5.853, 7.173, 7.986),
        ("FUSED_FF0_WTX ROLL  (6 Dec)", 5.8, 7.4, None),
        ("v23_s0 TorchScript  (3 Dec)", 3.407, 3.524, 3.769),
    ]
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    ys = np.arange(len(rows))[::-1]
    for y, (name, p50, p99, mx) in zip(ys, rows):
        if mx:
            ax.plot([p50, mx], [y, y], color=C_NEUTRAL, lw=1.0, zorder=1)
            ax.plot([mx], [y], "|", color=C_NEUTRAL, ms=9, zorder=2)
        ax.barh(y, p99, height=0.55, color=C_REAL, alpha=0.32, zorder=2)
        ax.barh(y, p50, height=0.55, color=C_REAL, zorder=3)
        ax.text(max(p99, mx or 0) + 0.6, y, f"p50 {p50:g} / p99 {p99:g}", va="center", fontsize=7.2, color="#333")

    ax.axvline(20, color=C_RIG, ls="--", lw=1.3)
    ax.text(20.3, len(rows) - 0.4, "20 ms policy step", fontsize=8, color=C_RIG)
    ax.axvline(12, color=C_WARN, ls=":", lw=1.3)
    ax.text(11.7, len(rows) - 0.4, "team gate\np99 x 1.40 <= 12 ms", fontsize=7.5, color="#8a6a10", ha="right")

    ax.set_yticks(ys, [r[0] for r in rows])
    ax.set_xlabel("Pi 4B policy compute (ms)   solid = p50, pale = p99, tick = max")
    ax.set_xlim(0, 52)
    ax.set_title("D07  Everything measured on the Pi is REAL compute \u2014 MODEL and RIG are 0 here")
    finish(ax, grid_axis="x")
    source_note(
        fig,
        "REAL: measured on the team's 1800 MHz boards `xterra` / `xterra3`; the organiser's board was never described, "
        "and the repo's stock-board assumption is x1.40. These are policy-forward numbers only: Pi wake-up and I/O "
        "(0.2\u20130.4 ms), the non-policy step (p50 0.94 ms) and the MODEL CAN write + motor frame (~4.5 ms) are extra.",
    )
    save(fig, "d07_compute_by_policy.png")


def d07_budget():
    runs = [
        ("3 Dec hold\n`30d4af60`", 15.78 - 0.39, 0.39, 4.48, 0.0, 1.62),
        ("4 Dec finalist A", 7.4, 0.4, 4.4, 0.0, 1.6),
        ("5 Dec RARL MODEL_A", 7.9, 0.3, 4.4, 0.0, 1.1),
    ]
    x = np.arange(len(runs))
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    comp = np.array([r[1] for r in runs])
    io = np.array([r[2] for r in runs])
    mod = np.array([r[3] for r in runs])
    rig = np.array([r[4] for r in runs])
    measured_rig = np.array([r[5] for r in runs])

    ax.bar(x, comp, 0.5, color=C_REAL, label="REAL  policy compute")
    ax.bar(x, io, 0.5, bottom=comp, color=C_ALT, label="REAL  Pi wake-up + I/O")
    ax.bar(x, mod, 0.5, bottom=comp + io, color=C_MODEL, label="MODEL  CAN 2.0 + motor frame (assumed)")
    ax.bar(x, rig, 0.5, bottom=comp + io + mod, color=C_RIG, label="RIG  applied to the robot = 0.0")
    ax.bar(x + 0.34, measured_rig, 0.16, color=C_RIG, alpha=0.4, hatch="//", edgecolor=C_RIG,
           label="RIG  measured but NOT applied (p99)")

    for xi, tot in zip(x, comp + io + mod):
        ax.text(xi, tot + 0.35, f"applied {tot:.1f} ms", ha="center", fontsize=8, fontweight="bold")
    ax.axhline(20, color="#111", ls="--", lw=1.2)
    ax.text(2.55, 20.4, "20 ms policy step", ha="right", fontsize=8)
    ax.set_xticks(x, [r[0] for r in runs])
    ax.set_ylabel("latency (ms)")
    ax.set_ylim(0, 23)
    ax.legend(loc="upper center", ncol=2, fontsize=7.4)
    ax.set_title("D07  What actually consumed the 20 ms in the three in-loop HIL runs")
    finish(ax)
    source_note(
        fig,
        "No RIG part reached the simulated robot in any of these three runs (finalist A: 0 of 41). The MODEL column is "
        "assumption: 2.0 ms CAN write and a ~2.5 ms wait for the next 5 ms motor frame, neither measured on the robot.",
    )
    save(fig, "d07_budget.png")


def d07_claims_vs_measured():
    rows = [
        ("`dark/submission/MODEL_CARD.md`\n\u201c~3\u20135 ms on Pi 4\u201d", 5.0, 6.51, "same-shape MLP, finalist A p99"),
        ("RARL `MODEL_A/MODEL_CARD.md`\n\u201c0.413 ms \u2192 Pi4B_6x p99 4.35 ms\u201d", 4.35, 11.22, "p50 with daemons on"),
        ("`swarming_bots/MODEL_CARD.md`\n\u201c~4 ms p99 Pi estimate (6x)\u201d", 4.0, 19.18, "measured p99"),
    ]
    y = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(8.0, 3.4))
    b1 = ax.barh(y + 0.17, [r[1] for r in rows], height=0.3, color=C_NEUTRAL, alpha=0.6, hatch="//",
                 edgecolor=C_NEUTRAL, label="claimed in the model card (an estimate)")
    b2 = ax.barh(y - 0.17, [r[2] for r in rows], height=0.3, color=C_REAL, label="REAL, measured on the Pi")
    barlabels(ax, b1, fmt="{:.2f} ms")
    barlabels(ax, b2, fmt="{:.2f} ms")
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlabel("policy compute (ms)")
    ax.set_xlim(0, 24)
    ax.legend(loc="lower right")
    ax.set_title("D07  Every shipped latency claim is an estimate, and every one is optimistic")
    finish(ax, grid_axis="x")
    source_note(
        fig,
        "The claims are x86 or scaled-laptop estimates; none is a Pi measurement, and none carries a MODEL or RIG part. "
        "`xfarm/README.md` assumes a Pi is about 4x a laptop core; the measured ratio is roughly 15\u201348x.",
    )
    save(fig, "d07_claims_vs_measured.png")


def d07_stale_runs():
    """The six ops_kit/runs/hil scenario reports, where RIG delay did reach the robot."""
    names = [
        "lan-flat_cruise",
        "lan-stress_push",
        "lan-terrain_sweep_flat",
        "pi-perf-flat_cruise",
        "pi-perf-terrain_sweep_flat",
        "pi-terrain_sweep_flat",
    ]
    runs = []
    for n in names:
        d = json.loads((ROOT / "ops_kit/runs/hil" / n / "report.json").read_text())
        pi, world = d["pi"], d["world"]
        runs.append(
            dict(
                name=n,
                comp=pi["compute_ms"]["median"],
                comp99=pi["compute_ms"]["p99"],
                rt=pi["round_trip_ms"]["median"],
                rt99=pi["round_trip_ms"]["p99"],
                stale=pi["stale_fraction"],
                lost=pi["expected"] - pi["targets_received"],
                fell=world["fell"],
                tilt=world["max_tilt_deg"],
            )
        )

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.0), gridspec_kw={"width_ratios": [1.5, 1]})
    ys = np.arange(len(runs))[::-1]
    for y, r in zip(ys, runs):
        rig = max(r["rt"] - r["comp"], 0.0)
        ax.barh(y, r["comp"], height=0.52, color=C_REAL, zorder=3)
        ax.barh(y, rig, left=r["comp"], height=0.52, color=C_RIG, alpha=0.55, hatch="//",
                edgecolor=C_RIG, lw=0.6, zorder=3)
        ax.plot([r["rt99"]], [y], "|", color=C_RIG, ms=13, mew=1.6, zorder=4)
        ax.text(r["rt"] + 3, y - 0.3, f"{r['rt']:.0f} ms round trip", va="center", fontsize=7.0, color=C_RIG)
    ax.axvline(20, color="#111", ls="--", lw=1.2)
    ax.text(22, -0.75, "20 ms policy step", fontsize=8)
    ax.set_yticks(ys, [r["name"] for r in runs], fontsize=7.8)
    ax.set_xlabel("median per tick (ms)")
    ax.set_xlim(0, 185)
    ax.set_ylim(-1.1, len(runs) - 0.2)
    ax.legend(
        handles=[
            Patch(color=C_REAL, label="REAL  Pi policy compute (median)"),
            Patch(facecolor=C_RIG, alpha=0.55, hatch="//", edgecolor=C_RIG, label="RIG  wire + Mac, on top of compute"),
            Line2D([], [], color=C_RIG, marker="|", ls="none", ms=11, mew=1.6, label="round trip p99"),
        ],
        loc="upper right",
        fontsize=7.4,
    )
    ax.set_title("Round trip against the step the robot is pacing to", fontsize=9.5)
    finish(ax, grid_axis="x")

    pct = [100 * r["stale"] for r in runs]
    cols = [C_FAIL if p > 5 else C_WARN for p in pct]
    bars = ax2.barh(ys, pct, color=cols, height=0.52)
    barlabels(ax2, bars, fmt="{:.1f} %", pad=1.2)
    for y, r in zip(ys, runs):
        bits = []
        if r["lost"] > 0:
            bits.append(f"{r['lost']} replies never answered")
        if r["fell"]:
            bits.append(f"FELL at {r['tilt']:.0f}\u00b0")
        if bits:
            ax2.text(1.2, y - 0.34, "  \u00b7  ".join(bits), va="center", fontsize=6.8,
                     color=C_FAIL if r["fell"] else "#666")
    ax2.set_yticks([])
    ax2.set_xlabel("share of steps run on a stale target (%)")
    ax2.set_xlim(0, 62)
    ax2.set_title("RIG delay reaching the simulated robot", fontsize=9.5)
    finish(ax2, grid_axis="x")
    ax2.spines["left"].set_visible(False)

    fig.suptitle(
        "D07  Six HIL runs where RIG latency DID reach the robot \u2014 none of them judges the policy",
        fontsize=10.5,
        fontweight="bold",
        y=1.04,
    )
    source_note(
        fig,
        "Measured, read from `ops_kit/runs/hil/*/report.json`. A stale step is one the world advanced without a fresh "
        "target, so the rig's delay was applied to the simulated robot. Every run here understates the policy and "
        "must be rerun before it is judged: in particular `pi-terrain_sweep_flat` fell at 73.1\u00b0 with 45.2 % stale "
        "steps and 22 lost replies, and that fall must not be counted against the policy. The REAL compute column is "
        "the policy's own cost and stays valid.",
    )
    save(fig, "d07_stale_runs.png")


def d07_soak():
    d = json.loads((ROOT / "ops_kit/runs/pi_os_budget/pi_os_budget.json").read_text())
    s = d["soak"]["samples"]
    t = [x["t_s"] for x in s]
    temp = [x["temp_c"] for x in s]
    freq = [x["freq_mhz"] for x in s]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.8), gridspec_kw={"width_ratios": [1.15, 1]})
    ax.plot(t, temp, "o-", color=C_RIG, lw=1.8, ms=4, label="core temperature")
    ax.set_xlabel("soak time (s)")
    ax.set_ylabel("temperature (\u00b0C)", color=C_RIG)
    ax.tick_params(axis="y", colors=C_RIG)
    ax.set_ylim(50, 70)
    axf = ax.twinx()
    axf.plot(t, freq, "-", color=C_REAL, lw=2.0, label="clock")
    axf.set_ylabel("clock (MHz)", color=C_REAL)
    axf.set_ylim(1000, 2000)
    axf.tick_params(axis="y", colors=C_REAL)
    axf.grid(False)
    ax.set_title(f"150 s matmul soak: {min(temp):.1f} \u2192 {max(temp):.1f} \u00b0C, 1800 MHz held")
    finish(ax)

    before, after = d["policy_before_soak"], d["policy_after_soak"]
    labels = ["p50", "p95", "p99", "max"]
    bvals = [before["p50_ms"], before["p95_ms"], before["p99_ms"], before["max_ms"]]
    avals = [after["p50_ms"], after["p95_ms"], after["p99_ms"], after["max_ms"]]
    x = np.arange(4)
    bb = ax2.bar(x - 0.19, bvals, 0.36, color=C_REAL, label="before soak")
    ba = ax2.bar(x + 0.19, avals, 0.36, color=C_ACCENT, label="after soak")
    barlabels(ax2, bb, fmt="{:.2f}")
    barlabels(ax2, ba, fmt="{:.2f}")
    ax2.set_xticks(x, labels)
    ax2.set_ylabel("policy compute (ms)")
    ax2.set_ylim(0, 11)
    ax2.legend(loc="upper left")
    ax2.set_title("MODEL_A anchor, 2000 calls each")
    finish(ax2)

    fig.suptitle("D07  OS budget, 5 Dec: 0 overruns in 7,499 ticks and no thermal throttling", fontsize=10.5, fontweight="bold", y=1.04)
    source_note(
        fig,
        "Measured, read from `ops_kit/runs/pi_os_budget/pi_os_budget.json`. REAL compute only; MODEL and RIG are 0. "
        "Caveats the report states: the `xterra-live` viewer stayed on (no sudo), the observation was standing-only, "
        "and the robot's daemons were not running \u2014 so the real board will be slower than this.",
    )
    save(fig, "d07_soak.png")


# --------------------------------------------------------------------------- D08


def d08_field_distributions():
    panels = [
        ("`kd` per leg", [("[1, 1, 1, 0.5]", 649), ("[1.15, 0.2, 0.05, 0.9]", 96), ("[1, 0.5, 0.3, 0.5]", 12), ("[2, 7.2, 3.6, 0.6]", 6), ("[1, 1, 1, 0.6]", 3)]),
        ("wheel clip (rad/s)", [("\u00b145", 635), ("\u00b160", 52), ("\u00b136", 38), ("\u00b140", 28), ("other", 13)]),
        ("(H, length)", [("(6, 5)", 579), ("(10, 9)", 113), ("(25, 24)", 38), ("(10, 10)", 28), ("(1, 0)", 6), ("other", 3)]),
        ("$n_1$", [("60", 572), ("70  (barred `gait` term)", 194)]),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(12.6, 3.4))
    for ax, (title, items) in zip(axes, panels):
        ys = np.arange(len(items))[::-1]
        cols = [C_REAL] + [C_NEUTRAL] * (len(items) - 1)
        if title == "$n_1$":
            cols = [C_REAL, C_FAIL]
        if title == "(H, length)":
            cols[3] = C_FAIL
        bars = ax.barh(ys, [i[1] for i in items], color=cols, height=0.6)
        barlabels(ax, bars)
        ax.set_yticks(ys, [i[0] for i in items], fontsize=7.5)
        ax.set_xlim(0, max(i[1] for i in items) * 1.35)
        ax.set_title(title, fontsize=9.5)
        finish(ax, grid_axis="x")
    axes[0].set_xlabel("`deploy.yaml` files (767 total)")

    fig.suptitle(
        "D08  What 767 `deploy.yaml` files actually contain \u2014 red bars are the ones not to copy",
        fontsize=10.5,
        fontweight="bold",
        y=1.05,
    )
    source_note(
        fig,
        "The 28 files at (10, 10) break the schema-v2 alias H\u22121; the 194 files at $n_1$ = 70 carry a `gait` term barred "
        "by the 21 Nov rule, and none of them shipped. 89 of the 767 files are distinct.",
    )
    save(fig, "d08_field_distributions.png")


def d08_obs_layout():
    terms = [("command", 3), ("ang. velocity", 3), ("gravity", 3), ("joint position", 16), ("joint velocity", 16), ("last action", 16), ("pose_commands", 3)]
    cols = [C_REAL, C_ACCENT, C_ALT, C_MODEL, C_WARN, C_OK, C_FAIL]
    fig, ax = plt.subplots(figsize=(9.2, 3.0))
    for frame in range(10):
        left = frame * 60
        for (name, n), col in zip(terms, cols):
            ax.barh(0, n, left=left, height=0.55, color=col, edgecolor="white", lw=0.35)
            left += n
    ax.annotate(
        "`pose_commands` [570:600]:\nthe first layer's weights on these 30 inputs are all zero",
        (585, 0.3),
        textcoords="offset points",
        xytext=(-130, 34),
        fontsize=8,
        color=C_FAIL,
        arrowprops=dict(arrowstyle="->", color=C_FAIL, lw=0.9),
    )
    ax.set_xlim(0, 600)
    ax.set_ylim(-0.6, 1.2)
    ax.set_yticks([])
    ax.set_xlabel("observation index \u2014 `(B, 600)` = 7 terms x 10 frames, term-major, oldest first")
    ax.legend(handles=[Patch(color=c, label=f"{n}  {t}") for (t, n), c in zip(terms, cols)], ncol=7, loc="lower center",
              bbox_to_anchor=(0.5, -0.62), fontsize=7.4)
    ax.set_title("D08  The shipped policy's input contract")
    finish(ax, grid_axis="x")
    source_note(
        fig,
        "Shipped package is `dark` `origin/main` `f4859af` (5 Dec), not the local `dark/submission/`. Legs get "
        "$q = q_{default} + [0.125, 0.25, 0.25]\\cdot a$; wheels get $w = \\mathrm{clip}(5.0a, \\pm60)$ rad/s. "
        "Note envsuite's `contract.py` uses 6 frames (360), so the two do not interchange.",
    )
    save(fig, "d08_obs_layout.png")


def d08_param_counts():
    pkgs = [
        ("`271feb8d`  shipped (origin/main)", 990_736, True, False),
        ("`43eb9758`  local `dark/submission/`", 990_736, False, None),
        ("`c6f12bae`  hybrid_gait", 381_840, True, True),
        ("`30d4af60`  swarming_bots", 1_618_689, True, False),
    ]
    fig, ax = plt.subplots(figsize=(8.0, 3.4))
    ys = np.arange(len(pkgs))[::-1]
    cols = []
    for _, _, stateful, declared in pkgs:
        cols.append(C_NEUTRAL if not stateful else (C_OK if declared else C_FAIL))
    bars = ax.barh(ys, [p[1] for p in pkgs], color=cols, height=0.58)
    barlabels(ax, bars, fmt="{:,.0f}")
    for y, (_, _, stateful, declared) in zip(ys, pkgs):
        if not stateful:
            msg = "stateless"
        elif declared:
            msg = "keeps state across calls, DECLARED"
        else:
            msg = "keeps state across calls, NOT declared in `deploy.yaml`"
        ax.text(20_000, y, msg, va="center", fontsize=7.8, color="white" if stateful else "#333")
    ax.set_yticks(ys, [p[0] for p in pkgs])
    ax.set_xlabel("parameters in `final.pt`")
    ax.set_xlim(0, 2_050_000)
    ax.set_title("D08  Hidden state is allowed inside the TorchScript \u2014 but two packages never declare it")
    finish(ax, grid_axis="x")
    source_note(
        fig,
        "The contract is input `(B, obs_dim)` \u2192 output `(B, 16)` with no hidden state unless `deploy.yaml` says so. "
        "The shipped file carries one state value, `wob_ema`, worth up to 0.063 of output change; it clears only when "
        "`last_action` is 0 or $v_x$ < 2.5, and there is no `reset()`. The MLP tensors in `271feb8d`, `43eb9758` and "
        "candidate A are identical (max difference 0.0).",
    )
    save(fig, "d08_param_counts.png")


# --------------------------------------------------------------------------- D09


def d09_jobs_by_target():
    targets = [
        ("a100  (5 x A100 40 GB)", 189, C_REAL),
        ("rudra  (PARAM, 2 x A100 80 GB)", 105, C_ACCENT),
        ("Kaggle pool  (T4 / P100)", 39, C_ALT),
        ("h100  (MIG 10/20/40 GB)", 21, C_WARN),
        ("Colab", 0, C_NEUTRAL),
        ("PARAM via xfarm", 0, C_NEUTRAL),
        ("local", 0, C_NEUTRAL),
        ("vast.ai  (`ops_kit/isaac`)", 0, C_NEUTRAL),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    ys = np.arange(len(targets))[::-1]
    bars = ax.barh(ys, [t[1] for t in targets], color=[t[2] for t in targets], height=0.6)
    barlabels(ax, bars)
    for y, t in zip(ys, targets):
        if t[1] == 0:
            ax.text(4, y, "configured, never used on record", va="center", fontsize=7.5, color=C_NEUTRAL, style="italic")
    ax.set_yticks(ys, [t[0] for t in targets])
    ax.set_xlabel("jobs on record")
    ax.set_xlim(0, 215)
    ax.set_title("D09  Where the compute actually happened")
    finish(ax, grid_axis="x")
    source_note(
        fig,
        "`a100` and `h100` are separate servers, not PARAM Rudra partitions. Everything on them and on Rudra is "
        "recorded in `GPU_Runner`; xfarm's queue holds only the Kaggle jobs. xfarm's PARAM target was never "
        "configured (no `config/param.yaml`).",
    )
    save(fig, "d09_jobs_by_target.png")


def d09_job_outcomes():
    outcomes = [("done", 198, C_OK), ("cancelled", 69, C_NEUTRAL), ("failed", 52, C_FAIL), ("refused", 4, C_WARN), ("oom", 3, C_RIG), ("queued", 3, C_ACCENT)]
    cards = [("a100", 178, C_REAL), ("rudra", 105, C_ACCENT), ("h100", 11, C_WARN), ("auto", 8, C_NEUTRAL)]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.6))
    left = 0
    total = sum(o[1] for o in outcomes)
    for name, v, col in outcomes:
        ax.barh(0, v, left=left, height=0.5, color=col)
        if v > 10:
            ax.text(left + v / 2, 0, f"{name}\n{v}", ha="center", va="center", fontsize=8, color="white")
        left += v
    ax.set_xlim(0, total)
    ax.set_ylim(-0.6, 0.6)
    ax.set_yticks([])
    ax.set_xlabel(f"GPU_Runner jobs 1001\u20131329 ({total} total, 7\u201330 Nov)")
    ax.set_title("Outcomes: 1 job in 4 was cancelled")
    finish(ax, grid_axis="x")

    b = ax2.bar([c[0] for c in cards], [c[1] for c in cards], color=[c[2] for c in cards], width=0.55)
    barlabels(ax2, b)
    ax2.set_ylabel("job cards (302 total)")
    ax2.set_ylim(0, 215)
    ax2.set_title("Cards by target server")
    finish(ax2)

    fig.suptitle("D09  GPU_Runner throughput", fontsize=10.5, fontweight="bold", y=1.04)
    source_note(
        fig,
        "Jobs 5015\u20135040 are not in `gpus.json` and are excluded. On 6 Dec 08:49 IST every one of the 14 Rudra hosts "
        "read Unreachable, with a100 idle for 1,599 minutes.",
    )
    save(fig, "d09_job_outcomes.png")


def d09_code_size():
    mods = [("`xfarm/xfarm`", 60, 13897), ("`paramfarm` (another project)", 23, 5988), ("`gpu_runner`", 16, 2628), ("`xfarm_cli`", 16, 1775)]
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    ys = np.arange(len(mods))[::-1]
    cols = [C_REAL, C_NEUTRAL, C_ACCENT, C_ALT]
    bars = ax.barh(ys, [m[2] for m in mods], color=cols, height=0.58)
    barlabels(ax, bars, fmt="{:,.0f} lines")
    for y, m in zip(ys, mods):
        ax.text(260, y, f"{m[1]} files", va="center", fontsize=7.8, color="white")
    ax.set_yticks(ys, [m[0] for m in mods])
    ax.set_xlabel("lines of Python")
    ax.set_xlim(0, 17500)
    ax.set_title("D09  Farm code by package")
    finish(ax, grid_axis="x")
    source_note(
        fig,
        "`paramfarm` lives inside `GPU_Runner/` but belongs to a different project (photo geolocation, R@K) and is out "
        "of scope. Of the 64 modules in the `xfarm` package only 29 are infrastructure; the rest split to D04, D08, "
        "D13 and D19 by what they import.",
    )
    save(fig, "d09_code_size.png")


def d09_rudra():
    parts = [("CPU nodes", 122, C_REAL), ("high-memory nodes", 32, C_ACCENT), ("GPU nodes", 8, C_FAIL), ("management", 6, C_NEUTRAL), ("login", 4, C_ALT)]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.5), gridspec_kw={"width_ratios": [1.2, 1]})
    left = 0
    for name, v, col in parts:
        ax.barh(0, v, left=left, height=0.5, color=col)
        ax.text(left + v / 2, 0, f"{v}", ha="center", va="center", fontsize=8.5, color="white")
        left += v
    ax.set_xlim(0, 172)
    ax.set_ylim(-0.75, 0.95)
    ax.set_yticks([])
    ax.set_xlabel("PARAM Rudra: 172 nodes")
    ax.legend(handles=[Patch(color=c, label=f"{n} ({v})") for n, v, c in parts], ncol=3, loc="upper center", fontsize=7.4)
    ax.set_title("Cluster as the manual describes it")
    finish(ax, grid_axis="x")

    ax2.bar(["manual\n(`gpu007`)", "team's\n`rpgpu` hosts"], [8, 14], color=[C_NEUTRAL, C_FAIL], width=0.5)
    ax2.set_ylabel("GPU hosts")
    ax2.set_ylim(0, 18)
    ax2.text(0.5, 16, "unresolved conflict", ha="center", fontsize=8.5, color=C_FAIL, fontweight="bold")
    ax2.set_title("GPU host count does not reconcile")
    finish(ax2)

    fig.suptitle("D09  PARAM Rudra as documented versus as used", fontsize=10.5, fontweight="bold", y=1.04)
    source_note(
        fig,
        "104-page C-DAC manual (30 Apr 2025), pages 7\u201326. The manual never mentions H100, MIG or compute-node "
        "internet, all three of which the team's workflow relies on. QoS caps a user at 10 jobs and 4 days.",
    )
    save(fig, "d09_rudra.png")


# --------------------------------------------------------------------------- D10


def d10_patch_diffstat():
    patches = [
        ("v11 environments/0001  Suite v1.1", 1469, 151),
        ("v11 xfarm/0001  0.2.0", 2025, 61),
        ("v11 xfarm-prereq/0001", 6, 6),
        ("v0.2.1/0001  code as wheels", 1046, 140),
        ("v0.2.1/0002  release", 3, 3),
        ("v12 environments/0001  Suite v1.2", 2566, 73),
        ("v12 xfarm/0001  0.3.0", 1261, 93),
        ("v12 xfarm/0002  starter dataset", 310, 12),
        ("pool-check-fix", 12, 7),
        ("v121 environments/0001  1.2.1", 511, 90),
        ("v121 environments/0002  stress", 362, 27),
        ("v121 xfarm/0001  0.3.1", 386, 65),
        ("v121 xfarm/0002  subprocess eval", 807, 39),
        ("v121 xfarm/0003  orgcheck, `train()`", 1131, 12),
        ("v121 xfarm/0004  TEAM.md", 84, 0),
        ("benchmarks-0001  site", 654, 0),
        ("xfarm-0001  publish sync", 243, 19),
        ("benchmarks-0002  network lock", 78, 8),
        ("benchmarks-0003  logs panel", 80, 1),
    ]
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ys = np.arange(len(patches))[::-1]
    ax.barh(ys, [p[1] for p in patches], height=0.6, color=C_OK, label="lines added")
    ax.barh(ys, [-p[2] for p in patches], height=0.6, color=C_FAIL, label="lines removed")
    for y, p in zip(ys, patches):
        ax.text(p[1] + 40, y, f"+{p[1]}/\u2212{p[2]}", va="center", fontsize=7, color="#333")
    ax.axvline(0, color="#555", lw=0.9)
    ax.set_yticks(ys, [p[0] for p in patches], fontsize=7.5)
    ax.set_xlabel("lines changed")
    ax.set_xlim(-600, 3300)
    ax.legend(loc="lower right")
    ax.set_title("D10  19 patch files, 20 commits \u2014 every one already in the repos. Do not re-apply.")
    finish(ax, grid_axis="x")
    source_note(
        fig,
        "Verified by `git patch-id` against the local `environments`, `xfarm` and `benchmarks` repos. Only two rows "
        "differ from the box diffstat: the v1.1 environments patch counts 6 binary PNGs, and v12 `xfarm/0001` dropped "
        "`uv.lock` and was relocked as `9e6e91d`.",
    )
    save(fig, "d10_patch_diffstat.png")


def d10_archives():
    arcs = [
        ("`xterra_v11.tgz`", 759_521, 1_095_722, 9),
        ("`xterra_v12.tgz`", 111_324, 361_173, 12),
        ("`xterra_v121.tgz`", 86_806, 288_829, 10),
        ("`xfarm-v0.2.1-patches.tgz`", 27_167, 92_779, 3),
        ("`lb_patches.tgz`", 18_675, 55_712, 2),
        ("`bench.tgz`", 61_593, 523_933, 9),
    ]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.4), gridspec_kw={"width_ratios": [1.35, 1]})
    ys = np.arange(len(arcs))[::-1]
    ax.barh(ys + 0.16, [a[2] / 1024 for a in arcs], height=0.3, color=C_NEUTRAL, alpha=0.6, label="unpacked (KiB)")
    ax.barh(ys - 0.16, [a[1] / 1024 for a in arcs], height=0.3, color=C_REAL, label="archive (KiB)")
    ax.set_yticks(ys, [a[0] for a in arcs], fontsize=8)
    ax.set_xlabel("size (KiB)")
    ax.legend(loc="lower right")
    ax.set_title("Every pack matches its directory under `diff -rq`")
    finish(ax, grid_axis="x")

    b = ax2.barh(ys, [a[3] for a in arcs], height=0.55, color=C_ACCENT)
    barlabels(ax2, b)
    ax2.set_yticks(ys, [])
    ax2.set_xlabel("entries in the archive")
    ax2.set_xlim(0, 15)
    ax2.set_title("Entries")
    finish(ax2, grid_axis="x")

    fig.suptitle("D10  The six archives, all verified by hash and size", fontsize=10.5, fontweight="bold", y=1.04)
    source_note(
        fig,
        "`xterra_v11/SHA256SUMS` lists 3 patches OK and 2 bundles that were never shipped; `xterra_v12` is 3/3 OK; "
        "`xterra_v121` has no checksum file. `git apply --stat` reports \u201c0 files\u201d inside ROOT because ROOT sits in a "
        "parent repo \u2014 run it from `/tmp`.",
    )
    save(fig, "d10_archives.png")


def d10_timeline():
    events = [
        (10.30, "environments `v1.0.0`, xfarm `v0.1.0`", C_NEUTRAL),
        (22.40, "v1.1 pack handed over", C_REAL),
        (23.40, "v0.2.1 pack (code as wheels)", C_REAL),
        (23.82, "v1.2 pack", C_REAL),
        (24.17, "pool-check fix", C_WARN),
        (25.37, "v1.2.1 handed over, 1st of 3", C_WARN),
        (27.08, "v1.2.1 tag force-moved", C_FAIL),
        (27.75, "leaderboard site + publish sync", C_ACCENT),
        (27.87, "network lock (`ALLOWED_IPS`)", C_ACCENT),
        (28.03, "logs panel", C_ACCENT),
        (30.03, "`xterra_fixes.tgz` (6 patches)", C_ALT),
        (32.25, "xfarm 2.0.0, envsuite v1.2.2", C_OK),
        (34.47, "OS-agnostic patches", C_ALT),
        (35.15, "tags `v1.2.1-1`, `v1.2.2`", C_OK),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ys = np.arange(len(events))[::-1]
    for y, (h, label, col) in zip(ys, events):
        ax.plot([8, h], [y, y], color="#e3e5e8", lw=0.8, zorder=1)
        ax.plot([h], [y], "o", color=col, ms=7, zorder=3)
        ax.text(h + 0.35, y, label, va="center", fontsize=7.8, color=col)
    ax.set_xlim(8, 46)
    ax.set_ylim(-1, len(events))
    ax.set_yticks([])
    ax.set_xticks([10, 14, 18, 22, 26, 30, 34], ["3 Nov\n10:00", "14:00", "18:00", "22:00", "4 Nov\n02:00", "06:00", "10:00"])
    ax.set_xlabel("IST")
    ax.set_title("D10  Everything in D10 was handed over inside 25 hours")
    finish(ax, grid_axis="x")
    ax.spines["left"].set_visible(False)
    source_note(
        fig,
        "Conversation-log pages 58\u2013166. Tag `v1.2.1` was force-moved from `dcc234d` to `bd8a903`, so the name refers "
        "to two different commits; xfarm `v0.3.1` and `2.0.0` were never tagged at all.",
    )
    save(fig, "d10_timeline.png")


if __name__ == "__main__":
    d06_stage_ladder()
    d06_latency_split()
    d06_timing90_trace()
    d06_over20()
    d06_factors()
    d07_compute_by_policy()
    d07_budget()
    d07_claims_vs_measured()
    d07_stale_runs()
    d07_soak()
    d08_field_distributions()
    d08_obs_layout()
    d08_param_counts()
    d09_jobs_by_target()
    d09_job_outcomes()
    d09_code_size()
    d09_rudra()
    d10_patch_diffstat()
    d10_archives()
    d10_timeline()
