"""Figures for D01-D05.

Numbers come from the division writeups (which carry their own provenance) and,
where a machine-readable result file exists, straight from that file:

    benchmarks/LEADERBOARD.csv                     D05 leaderboard
    thou-shall-not-fall/metrics/payload.csv        D05 payload sweep
    thou-shall-not-fall/metrics/peak.csv           D05 peak speed sweep
"""

from __future__ import annotations

import csv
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


# --------------------------------------------------------------------------- D01

PLATEAU = 38.71
A, B, C = 53.34, 0.9759, 0.04997
CORNER = 9.9361
ZERO = 24.3349


def tau_hip(w):
    """Organiser P50 fit, 21 Nov. Joint side, hip/thigh."""
    w = np.asarray(w, dtype=float)
    return np.where(w <= ZERO, np.minimum(PLATEAU, A - B * w - C * w * w), 0.0).clip(min=0.0)


def tau_knee(w):
    """Derived, not re-fitted: tau_knee(|w|) = 2 * tau_hip(2|w|)."""
    return 2.0 * tau_hip(2.0 * np.asarray(w, dtype=float))


def d01_leg_envelope():
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    w = np.linspace(0, 25, 600)
    wk = np.linspace(0, 12.6, 600)

    ax.plot(w, tau_hip(w), color=C_REAL, lw=2.2, label="hip / thigh, measured P50 fit")
    ax.plot(wk, tau_knee(wk), color=C_ACCENT, lw=2.2, label="knee / calf, derived (x2 torque, /2 speed)")

    ax.axhline(40, xmax=0.78, color=C_REAL, ls=":", lw=1.3)
    ax.axhline(80, xmax=0.78, color=C_ACCENT, ls=":", lw=1.3)
    ax.text(21.9, 41.4, "hip effort limit 40 N\u00b7m", fontsize=7.5, color=C_REAL, ha="right")
    ax.text(21.9, 81.4, "calf effort limit 80 N\u00b7m", fontsize=7.5, color=C_ACCENT, ha="right")

    for x, y, txt, col, off in [
        (20.0, 13.834, "40 N\u00b7m commanded at 20 rad/s\ndelivers 13.834", C_REAL, (-14, 16)),
        (10.0, 27.668, "knee fixture\n27.668 N\u00b7m at 10 rad/s", C_ACCENT, (10, 10)),
    ]:
        ax.plot([x], [y], "o", color=col, ms=5.5, zorder=5)
        ax.annotate(txt, (x, y), textcoords="offset points", xytext=off, fontsize=7.5, color=col)

    ax.axvline(CORNER, ymax=0.84, color=C_NEUTRAL, ls="--", lw=0.9)
    ax.axvline(ZERO, ymax=0.84, color=C_NEUTRAL, ls="--", lw=0.9)
    ax.text(CORNER, 86, f"corner\n{CORNER:.2f} rad/s", ha="center", fontsize=7, color=C_NEUTRAL)
    ax.text(ZERO, 86, f"zero torque\n{ZERO:.2f} rad/s", ha="center", fontsize=7, color=C_NEUTRAL)

    ax.set_xlim(0, 27)
    ax.set_ylim(0, 100)
    ax.set_xlabel("joint speed $\\omega$  (rad/s)")
    ax.set_ylabel("deliverable torque $|\\tau|$  (N\u00b7m)")
    ax.set_title("D01  Leg drive envelope: the curve binds before the effort limit at every speed")
    ax.legend(loc="center right")
    finish(ax, grid_axis="both")
    source_note(
        fig,
        "Measured: organiser P50 dyno fit (21 Nov), $\\tau(\\omega)=\\min(38.71,\\;53.34-0.9759\\omega-0.04997\\omega^2)$ "
        "for $0\\leq\\omega\\leq24.3$ rad/s. Knee is derived from it, not re-fitted.",
    )
    save(fig, "d01_leg_envelope.png")


def d01_brake_models():
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    w = np.linspace(0, 25, 600)
    ramp = np.clip(w / 0.5, 0, 1)

    ax.plot(w, tau_hip(w), color=C_NEUTRAL, lw=1.6, ls="-", label="drive side (measured P50)")
    ax.plot(w, tau_hip(w), color=C_RIG, lw=2.4, ls="--", label="brake `mirror` (default, assumed)")
    ax.plot(w, PLATEAU * ramp, color=C_MODEL, lw=2.0, ls="--", label="brake `plateau` (opt-in, assumed)")
    ax.plot(w, 0.6 * PLATEAU * ramp, color=C_ALT, lw=2.0, ls="--", label="brake `brk60` (opt-in, assumed)")

    ax.axvline(19, color="#444", lw=0.9, ls=":")
    for y, txt, col in [(16.76, "16.8", C_RIG), (38.71, "38.7", C_MODEL), (23.23, "23.2", C_ALT)]:
        ax.plot([19], [y], "o", color=col, ms=6, zorder=5)
        ax.annotate(f"{txt} N\u00b7m", (19, y), textcoords="offset points", xytext=(7, -2), fontsize=8, color=col)
    ax.annotate(
        "at 19 rad/s the three models\ndisagree by about 2.3x",
        (19, 8),
        textcoords="offset points",
        xytext=(-96, -4),
        fontsize=8,
        color="#333",
    )

    ax.set_xlim(0, 25)
    ax.set_ylim(0, 45)
    ax.set_xlabel("hip joint speed $|\\omega|$  (rad/s)")
    ax.set_ylabel("braking torque limit $|\\tau|$  (N\u00b7m)")
    ax.set_title("D01  Three brake models for one joint \u2014 none of them measured")
    ax.legend(loc="upper right")
    finish(ax, grid_axis="both")
    source_note(
        fig,
        "Assumed: no dyno data exists for the braking side. 29 Nov ruling was to flip the motoring curve (`mirror`); "
        "on 2 Dec the organiser declined to share the curve his evaluator uses. `ops_kit/hil/envelope.py`.",
    )
    save(fig, "d01_brake_models.png")


def d01_wheel_law():
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    sat, v_nl, eff = 14.0, 45.0, 14.0
    w = np.linspace(0, 50, 600)
    t_max = np.minimum(sat * (1 - w / v_nl), eff)
    t_min = np.maximum(sat * (-1 - w / v_nl), -eff)

    ax.plot(w, t_max, color=C_REAL, lw=2.2, label="stock DC drive limit  $\\tau^+=14(1-\\omega/45)$")
    ax.plot(w, t_min, color=C_RIG, lw=2.2, label="stock DC brake limit (clipped at $-14$)")
    ax.plot(w, -np.maximum(t_max, 0), color=C_MODEL, lw=2.0, ls="--", label="HIL `mirror` brake limit (assumed)")
    ax.fill_between(w, t_min, t_max, color=C_REAL, alpha=0.06)

    ax.axhline(0, color="#888", lw=0.8)
    ax.axvspan(33, 35, color=C_OK, alpha=0.18)
    ax.text(34, -16.6, "real max\n33\u201335 rad/s", ha="center", va="bottom", fontsize=7.5, color=C_ALT)
    ax.axvline(45, color=C_NEUTRAL, ls=":", lw=1.1)
    ax.text(45.6, -3.0, "$v_{nl}$ 45 rad/s\n(a command clip,\nnot a measurement)", fontsize=7.2, color=C_NEUTRAL)

    ax.annotate(
        "at no-load the stock law still brakes at the full\n14 N\u00b7m stall torque. `mirror` removes that asymmetry.",
        (45, -14),
        textcoords="offset points",
        xytext=(-6, 26),
        ha="right",
        fontsize=7.8,
        color=C_RIG,
        arrowprops=dict(arrowstyle="->", color=C_RIG, lw=0.8),
    )

    ax.set_xlim(0, 52)
    ax.set_ylim(-17, 17)
    ax.set_xlabel("wheel speed $\\omega$  (rad/s)")
    ax.set_ylabel("torque $\\tau$  (N\u00b7m)")
    ax.set_title("D01  Wheel law is the stock DC parallelogram \u2014 no wheel curve was ever published")
    ax.legend(loc="upper right")
    finish(ax, grid_axis="both")
    source_note(
        fig,
        "Measured: 14 N\u00b7m stall torque, and the organiser's 3 Dec real maximum 33\u201335 rad/s. "
        "Assumed: $v_{nl}=45$ rad/s (pinned to the wheel command clip) and the whole `mirror` brake side.",
    )
    save(fig, "d01_wheel_law.png")


def d01_derate():
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    w = np.linspace(0, 25, 600)
    peak = tau_hip(w)
    cont = 0.6 * tau_hip(w / 0.85)

    ax.plot(w, peak, color=C_REAL, lw=2.2, label="peak: measured P50 plateau")
    ax.plot(w, cont, color=C_MODEL, lw=2.2, ls="--", label="continuous: 60 % torque / 85 % speed (assumed)")
    ax.fill_between(w, cont, peak, color=C_MODEL, alpha=0.12, hatch="//", edgecolor=C_MODEL, lw=0)

    ax.annotate(
        "this gap is the repo's thermal guess.\nThe organiser said peak cannot be held\nbut never published a rating or a time constant\n($\\tau_{thermal}$ = 5 s, assumed).",
        (12, 24),
        fontsize=8,
        color="#444",
    )
    ax.set_xlim(0, 25)
    ax.set_ylim(0, 45)
    ax.set_xlabel("hip joint speed $\\omega$  (rad/s)")
    ax.set_ylabel("torque limit $|\\tau|$  (N\u00b7m)")
    ax.set_title("D01  Peak is not the continuous rating \u2014 and the derate is unmeasured")
    ax.legend(loc="upper right")
    finish(ax, grid_axis="both")
    source_note(
        fig,
        "`ops_kit/hil/hardware_limits.py`. Off under `--realism off`, on under `--realism eval`. "
        "The 60 % / 85 % derate and the 5 s time constant are this repo's assumptions, not a spec.",
    )
    save(fig, "d01_derate.png")


# --------------------------------------------------------------------------- D02


def d02_mass_breakdown():
    groups = ["base", "hip x4", "thigh x4", "calf x4", "wheel x4"]
    current = [8.07906075, 4 * 0.954, 4 * 1.456, 4 * 0.73669, 4 * 0.562]
    older = [7.87906075, 4 * 0.81144848, 4 * 1.38185132, 4 * 0.65370687, 4 * 0.36977]

    x = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    b1 = ax.bar(x - 0.2, current, 0.38, color=C_REAL, label=f"current MJCF = URDF ({sum(current):.5f} kg)")
    b2 = ax.bar(x + 0.2, older, 0.38, color=C_WARN, label=f"older URDF, pre-scale ({sum(older):.5f} kg)")
    barlabels(ax, b1, fmt="{:.2f}")
    barlabels(ax, b2, fmt="{:.2f}")

    ax.set_xticks(x, groups)
    ax.set_ylabel("mass (kg)")
    ax.set_title("D02  Two robot generations disagree by 2.168 kg \u2014 check which tree you loaded")
    ax.legend(loc="upper right")
    finish(ax)
    source_note(
        fig,
        "Current: `dark/xterra_loco/.../dhav1w/`, MJCF and URDF agree at 22.91382 kg. "
        "Older (`RMA`, `sim2real-policy`, `thou_shall_move_laterally`) carries a 20.74621 kg URDF. "
        "`draco-multi-teacher` mixes current constants with older geometry.",
    )
    save(fig, "d02_mass_breakdown.png")


def d02_joint_ranges():
    joints = [
        ("wheel  (velocity)", -3.2, 3.2, 14, "unlimited, drawn clipped"),
        ("calf / knee", -2.80, -0.86, 80, ""),
        ("thigh / hip pitch", -1.7169, 2.5758, 40, ""),
        ("hip abduction", -0.8378, 0.8378, 40, ""),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    for i, (name, lo, hi, eff, note) in enumerate(joints):
        col = C_NEUTRAL if "wheel" in name else C_REAL
        ax.barh(i, hi - lo, left=lo, height=0.5, color=col, alpha=0.85)
        ax.text(hi + 0.08, i, f"{eff} N\u00b7m", va="center", fontsize=8, color=col)
        label = f"[{lo:g}, {hi:g}]" if not note else note
        ax.text((lo + hi) / 2, i, label, va="center", ha="center", fontsize=7.5, color="white")

    ax.axvline(0, color="#888", lw=0.8)
    ax.set_yticks(range(len(joints)), [j[0] for j in joints])
    ax.set_xlabel("joint position range (rad)")
    ax.set_xlim(-3.9, 4.0)
    ax.set_title("D02  Joint ranges and effort limits, current `dhav1w` description")
    finish(ax, grid_axis="x")
    source_note(
        fig,
        "`dark/xterra_loco/mjlab/assets/dhav1w/`: 17 links, 16 actuated joints (12 position legs + 4 velocity wheels), "
        "wheel radius 0.086 m. Effort limits are locked by the evaluator.",
    )
    save(fig, "d02_joint_ranges.png")


def d02_stances():
    poses = ["INIT_STATE\n(trained and shipped)", "MJCF keyframe\n`stand`", "MJCF keyframe\n`sleep`"]
    heights = [0.44049, 0.4341, 0.1075]
    cols = [C_OK, C_WARN, C_NEUTRAL]
    notes = [
        "4 wheels level,\n8 contacts within 1.7 \u00b5m",
        "nose-down,\nrear wheels 12 mm high",
        "calves on the \u22122.8 stop",
    ]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.8), gridspec_kw={"width_ratios": [1, 1.15]})
    bars = ax.bar(poses, heights, color=cols, width=0.55)
    barlabels(ax, bars, fmt="{:.4f} m")
    for i, n in enumerate(notes):
        ax.text(i, heights[i] / 2, n, ha="center", va="center", fontsize=7, color="white")
    ax.set_ylabel("base height (m)")
    ax.set_ylim(0, 0.55)
    ax.set_title("Base height per stance")
    finish(ax)

    counts = [759, 1]
    labels = [f"`INIT_STATE`\n{counts[0]} files", f"`stand`\n{counts[1]} file"]
    ax2.barh([1, 0], counts, color=[C_OK, C_WARN], height=0.5)
    ax2.set_yticks([1, 0], labels)
    ax2.set_xlabel("`deploy.yaml` files at the D02 count (760 total)")
    ax2.set_title("Which stance the shipped configs actually use")
    ax2.set_xlim(0, 860)
    for i, c in zip([1, 0], counts):
        ax2.text(c + 12, i, str(c), va="center", fontsize=8)
    finish(ax2, grid_axis="x")

    fig.suptitle(
        "D02  The design choice: train and ship on `INIT_STATE`, not the MJCF `stand` keyframe",
        fontsize=10.5,
        fontweight="bold",
        y=1.03,
    )
    source_note(
        fig,
        "`INIT_STATE` matches `get_dhav1w_robot_cfg()` and is written by `mjlab_writer.py`. The one `stand` deploy is "
        "`policies/pulsar_s3off_stage1f/deploy.yaml`; pulsar playback also still resets to `stand`.",
    )
    save(fig, "d02_stances.png")


def d02_tree_generations():
    cats = [
        ("current, complete\n(use `dark/xterra_loco`)", 1, C_OK),
        ("current, robot files only", 4, C_REAL),
        ("current, partial\n(no constants / URDF / LICENSE)", 2, C_WARN),
        ("current, constants only\n(cannot be simulated)", 6, C_NEUTRAL),
        ("older generation\n(20.74621 kg URDF)", 3, C_MODEL),
        ("mixed: current constants,\nolder geometry", 1, C_FAIL),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    ys = np.arange(len(cats))[::-1]
    bars = ax.barh(ys, [c[1] for c in cats], color=[c[2] for c in cats], height=0.6)
    barlabels(ax, bars)
    ax.set_yticks(ys, [c[0] for c in cats])
    ax.set_xlabel("number of `xterra_loco` trees")
    ax.set_xlim(0, 7.2)
    ax.set_title("D02  One robot, copied into many trees in two generations")
    finish(ax, grid_axis="x")
    source_note(
        fig,
        "Counted from the D02 copy table. The mixed tree is `draco-multi-teacher/train/xterra_loco`, which "
        "disagrees with itself. Every mesh-complete copy carries the same 17 STLs.",
    )
    save(fig, "d02_tree_generations.png")


# --------------------------------------------------------------------------- D03


def d03_suite_growth():
    suites = ["v1", "v1.1", "v1.2", "v1.2.1", "v1.2.2", "v1.2.3"]
    envs = [10, 16, 21, 23, 23, 23]
    scored = [10, 16, 21, 21, 21, 21]
    ceiling = [np.nan, np.nan, np.nan, 3.09, 3.44, 2.90]

    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    x = np.arange(len(suites))
    ax.bar(x, envs, 0.56, color=C_NEUTRAL, alpha=0.45, label="environments in the suite")
    b = ax.bar(x, scored, 0.56, color=C_REAL, label="scored environments")
    barlabels(ax, b)
    ax.set_xticks(x, suites)
    ax.set_ylabel("environments")
    ax.set_ylim(0, 30)

    ax2 = ax.twinx()
    ax2.plot(x, ceiling, "o--", color=C_RIG, lw=1.8, ms=6, label="wheel-speed ceiling (m/s)")
    for xi, c in zip(x, ceiling):
        if not np.isnan(c):
            ax2.annotate(f"{c:.2f}", (xi, c), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.5, color=C_RIG)
    ax2.set_ylabel("top speed the plant allows (m/s)", color=C_RIG)
    ax2.set_ylim(0, 5)
    ax2.grid(False)
    ax2.tick_params(axis="y", colors=C_RIG)

    ax.axvspan(4.5, 5.5, color=C_WARN, alpha=0.13)
    ax.text(5, 27.2, "P50 plant:\nnot comparable\nwith v1.2.2", ha="center", fontsize=7.5, color="#7a5c10")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left")
    ax.set_title("D03  Suite growth, and the plant change that breaks score comparability")
    finish(ax)
    source_note(
        fig,
        "v1\u2013v1.2.2 are in `environments/` (3\u20134 Nov); v1.2.3 is the `sim2real-bench/` fork (`0b50094`, 6 Dec) and "
        "moves the legs onto the measured P50 curve and the wheel to 14 N\u00b7m / 34 rad/s.",
    )
    save(fig, "d03_suite_growth.png")


def d03_dr_ranges():
    profiles = ["s2r nominal", "s2r realistic", "s2r hard", "Aux-PPO"]
    cols = [C_REAL, C_OK, C_RIG, C_ACCENT]
    params = [
        ("action delay (ms)  MODEL", [(0, 20), (2, 10), (0, 30), (0, 60)]),
        ("obs delay (ms)  MODEL", [(0, 10), (1, 6), (0, 20), None]),
        ("motor strength (x)", [(0.85, 1.05), (0.97, 1.03), (0.80, 1.05), (0.80, 1.05)]),
        ("friction (x nominal)", [(0.85, 1.10), (0.85, 1.10), (0.70, 1.10), (0.30, 1.00)]),
        ("mass / payload (kg)", [(-1.5, 1.5), (-1.0, 1.0), (-2.5, 2.5), (0, 10)]),
    ]

    fig, axes = plt.subplots(1, 5, figsize=(11.2, 3.4))
    for ax, (title, ranges) in zip(axes, params):
        for i, (rng, col) in enumerate(zip(ranges, cols)):
            y = len(profiles) - 1 - i
            if rng is None:
                ax.text(0.5, y, "not randomised", va="center", ha="center", transform=ax.get_yaxis_transform(),
                        fontsize=7, color=C_NEUTRAL, style="italic")
                continue
            lo, hi = rng
            ax.barh(y, hi - lo, left=lo, height=0.5, color=col, alpha=0.9)
        ax.set_title(title, fontsize=8.5)
        ax.set_yticks(range(len(profiles)), profiles[::-1])
        if ax is not axes[0]:
            ax.set_yticklabels([])
        finish(ax, grid_axis="x")

    fig.suptitle(
        "D03  Domain-randomisation ranges. Every delay row is MODEL: assumed, never calibrated on the robot.",
        fontsize=10.5,
        fontweight="bold",
        y=1.06,
    )
    source_note(
        fig,
        "Where the docs and the code disagree the code is shown (s2r nominal `gyro_walk` is 2e-5, not the README's 0.0005; "
        "Aux-PPO supply voltage is 0.90\u20131.02, not the comment's 0.70\u20131.02).",
    )
    save(fig, "d03_dr_ranges.png")


def d03_obs_frame():
    terms = [
        ("command", 3),
        ("angular velocity (x0.25)", 3),
        ("projected gravity", 3),
        ("joint position (wheels zeroed)", 16),
        ("joint velocity (x0.05)", 16),
        ("last action", 16),
        ("pose (zero)", 3),
    ]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.5), gridspec_kw={"width_ratios": [1.5, 1]})

    left = 0
    cols = [C_REAL, C_ACCENT, C_ALT, C_MODEL, C_WARN, C_OK, C_NEUTRAL]
    for (name, n), col in zip(terms, cols):
        ax.barh(0, n, left=left, height=0.5, color=col, edgecolor="white", lw=1)
        ax.text(left + n / 2, 0, str(n), ha="center", va="center", fontsize=8, color="white", fontweight="bold")
        left += n
    ax.set_xlim(0, 60)
    ax.set_ylim(-0.6, 0.9)
    ax.set_yticks([])
    ax.set_xlabel("one 60-value frame, term-major")
    ax.legend(
        handles=[Patch(color=c, label=f"{n}  {name}") for (name, n), c in zip(terms, cols)],
        loc="upper center",
        ncol=2,
        fontsize=7.2,
        bbox_to_anchor=(0.5, 1.02),
    )
    ax.set_title("Frame layout: $n_1 = 60$")
    finish(ax, grid_axis="x")

    for i in range(6):
        ax2.barh(0, 60, left=i * 60, height=0.5, color=C_REAL, alpha=0.35 + 0.1 * i, edgecolor="white", lw=1)
        ax2.text(i * 60 + 30, 0, f"t-{5-i}" if i < 5 else "t", ha="center", va="center", fontsize=7.5, color="white")
    ax2.set_xlim(0, 360)
    ax2.set_ylim(-0.6, 0.9)
    ax2.set_yticks([])
    ax2.set_xlabel("`OBS_DIM` = 6 frames x 60 = 360, oldest first")
    ax2.set_title("History stack")
    finish(ax2, grid_axis="x")

    fig.suptitle("D03  The observation contract every harness and every policy must agree on", fontsize=10.5, fontweight="bold", y=1.04)
    source_note(
        fig,
        "`envsuite/contract.py`: 50 Hz policy, 0.5 ms physics (40 steps per action), 16 actions scaled "
        "(0.125, 0.25, 0.25, 5.0) with the wheel clipped to \u00b145 rad/s. The shipped policy instead uses 10 frames (600).",
    )
    save(fig, "d03_obs_frame.png")


def d03_terrain_heights():
    scenes = [
        ("scene_stairs (dark, light-matter)", 8.0, 8.0, C_REAL),
        ("scene_stairs_h10 (RMA, s2r-policy)", 10.0, 10.0, C_MODEL),
        ("scene_uneven (dark, light-matter)", 2.1, 6.0, C_REAL),
        ("scene_uneven_h02", 0.0, 2.0, C_ALT),
        ("scene_uneven_h04", 0.0, 4.0, C_ALT),
        ("scene_uneven_h08", 2.8, 8.0, C_ALT),
        ("scene_uneven_h10", 0.0, 10.0, C_ALT),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    ys = np.arange(len(scenes))[::-1]
    for y, (name, lo, hi, col) in zip(ys, scenes):
        if hi == lo:
            ax.plot([lo], [y], "D", color=col, ms=7)
        else:
            ax.barh(y, hi - lo, left=lo, height=0.5, color=col, alpha=0.9)
        ax.text(hi + 0.25, y, f"{lo:g}\u2013{hi:g} cm" if hi != lo else f"{hi:g} cm riser", va="center", fontsize=7.5, color=col)
    ax.axvline(10, color=C_RIG, ls="--", lw=1.1)
    ax.text(10.15, len(scenes) - 0.4, "brief: uneven up to ~10 cm", fontsize=7.5, color=C_RIG)
    ax.set_yticks(ys, [s[0] for s in scenes])
    ax.set_xlabel("obstacle height (cm)")
    ax.set_xlim(0, 14)
    ax.set_title("D03  Terrain the scene wrappers actually build")
    finish(ax, grid_axis="x")
    source_note(
        fig,
        "`scene_uneven` is 833 buried spheres, 2.1\u20136.0 cm, mean 4.0 cm; the stairs scenes are 64 risers. "
        "The organiser's evaluation has no stairs: \"sprint + uneven terrain\", 15\u00b0 and 25\u00b0 slopes, 10 kg payload.",
    )
    save(fig, "d03_terrain_heights.png")


# --------------------------------------------------------------------------- D04


def d04_fall_rules():
    harnesses = [
        ("organiser evaluator", 64.2, 0.10),
        ("official_bench_package (ops_kit)", 64.2, 0.12),
        ("envsuite 1.2.3", 70.0, 0.15),
        ("s2r drive-world", 70.0, None),
        ("Isaac bench", 60.0, 0.15),
        ("organiser's stated rule", 70.0, None),
    ]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"width_ratios": [1.25, 1]})
    ys = np.arange(len(harnesses))[::-1]
    cols = [C_WARN if h[1] != 70 else C_REAL for h in harnesses]
    cols[-1] = C_OK
    bars = ax.barh(ys, [h[1] for h in harnesses], color=cols, height=0.6)
    barlabels(ax, bars, fmt="{:.1f}\u00b0")
    ax.set_yticks(ys, [h[0] for h in harnesses])
    ax.set_xlabel("tilt at which the run is called a fall (deg)")
    ax.set_xlim(0, 82)
    ax.set_title("Fall threshold")
    finish(ax, grid_axis="x")

    hs = [(n, z) for n, _, z in harnesses if z is not None]
    ys2 = np.arange(len(hs))[::-1]
    b2 = ax2.barh(ys2, [h[1] for h in hs], color=C_ACCENT, height=0.55)
    barlabels(ax2, b2, fmt="{:.2f} m")
    ax2.set_yticks(ys2, [h[0].split(" (")[0] for h in hs])
    ax2.set_xlabel("base-height floor (m)")
    ax2.set_xlim(0, 0.2)
    ax2.set_title("Height floor")
    finish(ax2, grid_axis="x")

    fig.suptitle(
        "D04  Five harnesses, three different definitions of \u201cfell over\u201d \u2014 quote the rule with the result",
        fontsize=10.5,
        fontweight="bold",
        y=1.04,
    )
    source_note(
        fig,
        "The organiser trips at 70\u00b0 pitch or roll and also fails on joint limits, which no harness checks. "
        "Isaac's 60\u00b0 is the strictest tilt but it runs wheels at 45 rad/s, so its speeds are optimistic.",
    )
    save(fig, "d04_fall_rules.png")


def d04_realism_delays():
    rows = [
        ("Isaac `rpi4`", (5.5, 8.5), None),
        ("Isaac `nominal`", (0, 20), (0, 10)),
        ("s2r `realistic`", (2, 10), (1, 6)),
        ("s2r `standard`", (4, 14), (2, 8)),
        ("s2r `nominal`", (0, 20), (0, 10)),
        ("s2r `hard`", (0, 30), (0, 20)),
        ("s2r `delay_x`", (20, 45), (10, 25)),
        ("official `MEDIUM`", (15, 30), (0, 20)),
        ("official `HARSH`", (30, 60), (20, 40)),
    ]
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    ys = np.arange(len(rows))[::-1]
    for y, (name, act, obs) in zip(ys, rows):
        ax.barh(y + 0.16, act[1] - act[0], left=act[0], height=0.3, color=C_MODEL, label="action delay" if y == ys[0] else None)
        if obs:
            ax.barh(y - 0.18, obs[1] - obs[0], left=obs[0], height=0.3, color=C_ACCENT, label="obs delay" if y == ys[0] else None)
    ax.axvline(20, color=C_RIG, ls="--", lw=1.1)
    ax.text(20.4, len(rows) - 0.3, "20 ms policy step", fontsize=7.5, color=C_RIG)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.set_xlabel("delay (ms)")
    ax.set_xlim(0, 64)
    ax.legend(loc="lower right")
    ax.set_title("D04  Realism profiles. Everything here is MODEL \u2014 assumed, uncalibrated.")
    finish(ax, grid_axis="x")
    source_note(
        fig,
        "No D04 harness puts the Pi in the loop, so the RIG part is 0 everywhere and no RIG time reached a simulated "
        "robot. Only Isaac `rpi4` is anchored to anything measured (Pi compute p50 5.72\u20135.85 ms, max 8.58 ms; D07), "
        "and even it omits Pi I/O 0.94 ms and the MODEL CAN write.",
    )
    save(fig, "d04_realism_delays.png")


def d04_actuator_test():
    joints = ["hip\n(20 rad/s)", "thigh\n(20 rad/s)", "knee\n(10 rad/s)", "wheel\n(30 rad/s)"]
    cases = [
        ("root copy, no scaling", [13.834, 13.834, 27.668, 4.667], C_REAL),
        ("root copy, `MEDIUM_HW`", [np.nan, np.nan, np.nan, 5.04], C_FAIL),
        ("ops_kit copy, `MEDIUM_HW`", [11.759, 11.759, 23.518, 1.482], C_OK),
        ("WhatsApp bundle, `auto` law", [-2.036, -2.036, -4.072, 4.667], C_WARN),
    ]
    x = np.arange(len(joints))
    w = 0.2
    fig, ax = plt.subplots(figsize=(7.8, 4.0))
    for i, (name, vals, col) in enumerate(cases):
        pos = x + (i - 1.5) * w
        v = np.array(vals, dtype=float)
        ax.bar(pos, np.nan_to_num(v), w, color=col, label=name)
        for p, raw in zip(pos, v):
            if np.isnan(raw):
                ax.text(p, 1.2, "NaN", ha="center", fontsize=8, color=C_FAIL, fontweight="bold", rotation=90)
    ax.axhline(0, color="#666", lw=0.9)
    ax.set_xticks(x, joints)
    ax.set_ylabel("torque returned for a 30 N\u00b7m command (N\u00b7m)")
    ax.set_title("D04  The same command, four copies of `official_bench_package`, four answers")
    ax.legend(loc="upper right", ncol=2)
    finish(ax)
    source_note(
        fig,
        "Since the 6 Dec p50 switch the root copy and its light-matter V1 twin return NaN leg torque in 82 of 86 "
        "realistic scenarios. Use `ops_kit/official_bench_package`. Never compare an `auto`-law result with a P50 result.",
    )
    save(fig, "d04_actuator_test.png")


def d04_scenario_counts():
    rows = [
        ("official_bench_package  `--realistic`", 86, C_OK),
        ("ops_kit cases", 78, C_REAL),
        ("official_bench_package  edges", 42, C_REAL),
        ("official_bench_package  quick", 28, C_NEUTRAL),
        ("envsuite 1.2.3  (21 scored + 2)", 23, C_ACCENT),
        ("Isaac bench  scenarios per profile", 15, C_MODEL),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    ys = np.arange(len(rows))[::-1]
    bars = ax.barh(ys, [r[1] for r in rows], color=[r[2] for r in rows], height=0.6)
    barlabels(ax, bars)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.set_xlabel("scenarios per run")
    ax.set_xlim(0, 100)
    ax.set_title("D04  How much each harness actually exercises")
    finish(ax, grid_axis="x")
    source_note(
        fig,
        "READMEs disagree with the code: quick is 28 where the README says ~18, and realistic is 86 where the ops_kit "
        "README says 84. Isaac runs 108 episodes across its 15 scenarios per profile and seed.",
    )
    save(fig, "d04_scenario_counts.png")


# --------------------------------------------------------------------------- D05


def _leaderboard():
    path = ROOT / "benchmarks" / "LEADERBOARD.csv"
    with path.open() as fh:
        return list(csv.DictReader(fh))


def _f(row, key):
    v = row.get(key, "")
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def d05_leaderboard_scores():
    rows = _leaderboard()
    score = np.array([_f(r, "score") for r in rows])
    gate = np.array([r["gate"] == "True" for r in rows])
    rank = np.array([_f(r, "rank") for r in rows])

    fig, ax = plt.subplots(figsize=(7.8, 4.0))
    ax.scatter(rank[gate], score[gate], s=34, color=C_OK, label=f"gate pass ({gate.sum()})", zorder=3)
    ax.scatter(rank[~gate], score[~gate], s=34, color=C_FAIL, alpha=0.75, label=f"gate FAIL ({(~gate).sum()})", zorder=3)

    best_fail = np.nanmax(score[~gate])
    ax.axhline(best_fail, color=C_FAIL, ls=":", lw=1.1)
    ax.annotate(
        f"the best score on the board, {best_fail:.3f}, belongs to a run that FAILS the gate\n"
        "\u2014 score is display only, the rank is lexicographic",
        (len(rows) * 0.33, best_fail),
        textcoords="offset points",
        xytext=(0, 10),
        fontsize=8,
        color=C_FAIL,
    )
    ax.set_xlabel("published rank")
    ax.set_ylabel("score (mean of 21 scenario scores, 0\u2013100)")
    ax.set_title("D05  70 published runs: score does not order the board, and most runs never pass the gate")
    ax.legend(loc="lower left")
    finish(ax, grid_axis="both")
    source_note(fig, "Measured, read directly from `benchmarks/LEADERBOARD.csv` (70 rows, published 4\u20138 Nov, envsuite v1.2.2).")
    save(fig, "d05_leaderboard_scores.png")


def d05_speed_vs_dash():
    rows = _leaderboard()
    top = np.array([_f(r, "nominal_top_speed_mps") for r in rows])
    dash = np.array([_f(r, "dash_100m_s") for r in rows])
    falls = np.array([_f(r, "raw_fall_count") for r in rows])
    gate = np.array([r["gate"] == "True" for r in rows])

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.0), gridspec_kw={"width_ratios": [1.25, 1]})

    ok = ~np.isnan(top)
    ax.scatter(top[ok & gate], falls[ok & gate], s=36, color=C_OK, label=f"gate pass ({(ok & gate).sum()})", zorder=3)
    ax.scatter(top[ok & ~gate], falls[ok & ~gate], s=36, color=C_FAIL, alpha=0.7, label=f"gate FAIL ({(ok & ~gate).sum()})", zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(4, 900)
    ax.axvspan(2.84, 3.01, color=C_ACCENT, alpha=0.18)
    ax.text(2.925, 430, "real wheel\nceiling\n2.84\u20133.01 m/s", ha="center", fontsize=7.2, color=C_ACCENT)
    ax.axvline(3.44, color=C_RIG, ls="--", lw=1.1)
    ax.text(3.50, 8.5, "v1.2.2 free-wheel\n3.44 m/s", fontsize=7.2, color=C_RIG)
    ax.set_xlabel("nominal top speed (m/s)")
    ax.set_ylabel("falls across the suite (log scale)")
    ax.set_title("Speed is bought with falls")
    ax.legend(loc="lower right")
    finish(ax, grid_axis="both")

    d_ok = ~np.isnan(dash)
    ax2.hist(
        [dash[d_ok & gate], dash[d_ok & ~gate]],
        bins=12,
        stacked=True,
        color=[C_OK, C_FAIL],
        label=["gate pass", "gate FAIL"],
    )
    ax2.set_xlabel("100 m dash time (s)")
    ax2.set_ylabel("runs")
    ax2.set_title(f"Only {int(d_ok.sum())} of 70 runs finished a dash")
    ax2.legend(loc="upper right")
    finish(ax2)

    fig.suptitle(
        "D05  The published board, read from the CSV: faster runs fall more, and 34 runs never finished 100 m",
        fontsize=10.5,
        fontweight="bold",
        y=1.04,
    )
    source_note(
        fig,
        "Measured: `benchmarks/LEADERBOARD.csv` (70 rows, envsuite v1.2.2). The shaded band is the organiser's 3 Dec "
        "real maximum wheel speed (33\u201335 rad/s at r = 0.086 m); every run here used the superseded 40/45 rad/s plant.",
    )
    save(fig, "d05_speed_vs_dash.png")


def d05_board_vs_bench():
    labels = ["10 Nov", "13 Nov", "\u201c17 Nov\u201d\n(date unconfirmed)", "30 Nov\nprivate eval", "1 Dec"]
    ours = [2.98, 6.05, 6.54, 9.18, 7.02]
    leader = [np.nan, np.nan, 8.43, np.nan, 8.48]
    clean = [False, False, True, False, True]

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    cols = [C_OK if c else C_FAIL for c in clean]
    bars = ax.bar(x - 0.19, ours, 0.36, color=cols, label="team 5709 on the organiser board")
    ax.bar(x + 0.19, leader, 0.36, color=C_NEUTRAL, alpha=0.6, label="board leader")
    barlabels(ax, bars, fmt="{:.2f}")

    ax.axhspan(2.84, 3.01, color=C_ACCENT, alpha=0.18)
    ax.text(4.35, 2.4, "wheel ceiling 2.84\u20133.01 m/s\n(33\u201335 rad/s, 3 Dec)", ha="right", fontsize=7.5, color=C_ACCENT)

    for xi, (v, c) in enumerate(zip(ours, clean)):
        if not c:
            ax.text(xi - 0.19, v / 2, "fell /\nself-\ncollided", ha="center", va="center", fontsize=7, color="white")
    ax.set_xticks(x, labels)
    ax.set_ylabel("reported speed (m/s)")
    ax.set_ylim(0, 10.5)
    ax.legend(loc="upper left")
    ax.set_title("D05  Board speeds are chat claims, and they sit far above what the real wheel can turn")
    finish(ax)
    source_note(
        fig,
        "Claimed, not re-run: these are organiser-board figures relayed in chat. envsuite mispredicted the board 3 of 3 "
        "times; only the orgsim clone matched (6.54 m/s, 0 falls). No number here is a real-robot measurement.",
    )
    save(fig, "d05_board_vs_bench.png")


def d05_v4b1_fixes():
    suites = ["Dash matrix\n(24)", "Envelope\n(60)", "Organiser B1\u2013B9\n(26)"]
    totals = [24, 60, 26]
    v4 = [16, 39, 18]
    r0 = [20, 50, 19]
    r1 = [20, 52, np.nan]
    falls = {"V4_B1": [1, 8, 4], "fix r0": [0, 6, 3], "fix r1": [0, 4, np.nan]}

    x = np.arange(len(suites))
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})
    for i, (vals, name, col) in enumerate([(v4, "V4_B1", C_FAIL), (r0, "fix r0", C_WARN), (r1, "fix r1", C_OK)]):
        b = ax.bar(x + (i - 1) * 0.26, np.nan_to_num(vals, nan=0.0), 0.24, color=col, label=name)
        barlabels(ax, b)
    ax.plot(x, totals, "_", color="#333", ms=38, mew=1.6)
    for xi, t in zip(x, totals):
        ax.text(xi, t + 1.4, f"{t} run", ha="center", fontsize=7.5, color="#333")
    ax.set_xticks(x, suites)
    ax.set_ylabel("runs passed")
    ax.set_ylim(0, 70)
    ax.legend(loc="upper left")
    ax.set_title("Passes (both candidates were NO-GO)")
    finish(ax)

    for i, (name, col) in enumerate([("V4_B1", C_FAIL), ("fix r0", C_WARN), ("fix r1", C_OK)]):
        b = ax2.bar(x + (i - 1) * 0.26, np.nan_to_num(falls[name], nan=0.0), 0.24, color=col, label=name)
        barlabels(ax2, b)
    ax2.set_xticks(x, suites)
    ax2.set_ylabel("falls")
    ax2.set_ylim(0, 11)
    ax2.set_title("Falls")
    finish(ax2)

    fig.suptitle("D05  V4_B1 and its two fix rounds on the current plant \u2014 sim only, 6 Dec", fontsize=10.5, fontweight="bold", y=1.04)
    source_note(
        fig,
        "Mac MuJoCo, P50 legs, wheel 33/35 rad/s. Diagnostic cells, not seeded suites. Both candidates were judged NO-GO. "
        "The MODEL delay cells in the same run were fixed 0/10/20/30 ms: REAL 0 + MODEL fixed + RIG 0.",
    )
    save(fig, "d05_v4b1_fixes.png")


def d05_payload():
    path = ROOT / "thou-shall-not-fall" / "metrics" / "payload.csv"
    rows = list(csv.DictReader(path.open()))
    by_kg: dict[float, list[float]] = {}
    for r in rows:
        try:
            by_kg.setdefault(float(r["kg"]), []).append(float(r["mean_v"]))
        except (TypeError, ValueError):
            continue
    kgs = sorted(by_kg)

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8), gridspec_kw={"width_ratios": [1, 1.1]})
    ax.boxplot([by_kg[k] for k in kgs], positions=kgs, widths=1.6, patch_artist=True,
               boxprops=dict(facecolor=C_REAL, alpha=0.5, lw=0.9),
               medianprops=dict(color="#222", lw=1.4), flierprops=dict(ms=3))
    ax.set_xlabel("payload (kg)")
    ax.set_ylabel("mean speed at command 7 m/s (m/s)")
    ax.set_xticks(kgs, [f"{int(k)}" for k in kgs])
    ax.set_title(f"Payload cost, {len(rows)} runs, 0 falls")
    finish(ax)

    peak = ROOT / "thou-shall-not-fall" / "metrics" / "peak.csv"
    prows = [r for r in csv.DictReader(peak.open()) if r.get("peak_mps")]
    speeds = [float(r["peak_mps"]) for r in prows]
    ax2.hist(speeds, bins=16, color=C_ACCENT, alpha=0.85)
    ax2.axvspan(2.84, 3.01, color=C_RIG, alpha=0.25)
    ax2.text(3.1, ax2.get_ylim()[1] * 0.82, "real wheel ceiling\n2.84\u20133.01 m/s", fontsize=7.5, color=C_RIG)
    ax2.set_xlabel("peak speed (m/s)")
    ax2.set_ylabel("runs")
    ax2.set_title(f"Peak speed over {len(prows)} sweep runs")
    finish(ax2)

    fig.suptitle(
        "D05  The `thou-shall-not-fall` sweeps: clean on the old plant, impossible on the real wheel",
        fontsize=10.5,
        fontweight="bold",
        y=1.04,
    )
    source_note(
        fig,
        "Measured, read from `thou-shall-not-fall/metrics/{payload,peak}.csv`. Simulation on the superseded 40/45 rad/s "
        "wheel; the shaded band is the organiser's 3 Dec real maximum. No real-robot measurement exists for any of it.",
    )
    save(fig, "d05_payload.png")


if __name__ == "__main__":
    d01_leg_envelope()
    d01_brake_models()
    d01_wheel_law()
    d01_derate()
    d02_mass_breakdown()
    d02_joint_ranges()
    d02_stances()
    d02_tree_generations()
    d03_suite_growth()
    d03_dr_ranges()
    d03_obs_frame()
    d03_terrain_heights()
    d04_fall_rules()
    d04_realism_delays()
    d04_actuator_test()
    d04_scenario_counts()
    d05_leaderboard_scores()
    d05_speed_vs_dash()
    d05_board_vs_bench()
    d05_v4b1_fixes()
    d05_payload()
