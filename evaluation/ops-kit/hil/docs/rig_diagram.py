"""Draw the HIL rig diagram.

    .mujoco-venv/bin/python ops_kit/hil/docs/rig_diagram.py
"""

from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = pathlib.Path(__file__).resolve().parent / "hil_rig.png"

INK = "#17202b"
MUTED = "#5a6673"
MAC = "#2f6ca8"
MAC_BG = "#eef4fa"
PI = "#ab3453"
PI_BG = "#fdf0f3"
LINK = "#5a4a86"
LINK_BG = "#f2f0fa"
GREY = "#6f7268"
GREY_BG = "#f6f6f3"

TITLE_DROP = 3.4  # box top -> title baseline
BODY_DROP = 6.4  # box top -> first body line
LH = 2.6  # body line height
PAD_BOT = 2.4  # last body line -> box bottom


def box_height(n_lines):
    return BODY_DROP + max(n_lines - 1, 0) * LH + PAD_BOT


def panel(ax, x0, y0, x1, y1, edge, face, title, subtitle=""):
    ax.add_patch(
        FancyBboxPatch(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            boxstyle="round,pad=0,rounding_size=1.6",
            lw=2.0,
            edgecolor=edge,
            facecolor=face,
            zorder=1,
        )
    )
    ax.text(x0 + 3.2, y1 - 3.6, title, color=edge, fontsize=15, fontweight="bold", va="center", zorder=3)
    if subtitle:
        ax.text(x1 - 3.2, y1 - 3.6, subtitle, color=MUTED, fontsize=9.5, va="center", ha="right", zorder=3)


def box(ax, x0, x1, y_top, edge, title, lines):
    """Draw a titled box whose height is derived from its body text."""
    h = box_height(len(lines))
    ax.add_patch(
        FancyBboxPatch(
            (x0, y_top - h),
            x1 - x0,
            h,
            boxstyle="round,pad=0,rounding_size=1.1",
            lw=1.3,
            edgecolor=edge,
            facecolor="white",
            zorder=2,
        )
    )
    ax.text(x0 + 2.4, y_top - TITLE_DROP, title, color=edge, fontsize=10.5, fontweight="bold", va="center", zorder=3)
    y = y_top - BODY_DROP
    for ln in lines:
        ax.text(x0 + 2.4, y, ln, color=INK, fontsize=9.0, family="monospace", va="center", zorder=3)
        y -= LH
    return y_top - h


def arrow(ax, x0, y0, x1, y1, color, lw=1.6, ls="-"):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle="-|>",
            mutation_scale=16,
            lw=lw,
            color=color,
            linestyle=ls,
            shrinkA=0,
            shrinkB=0,
            zorder=4,
        )
    )


def tag(ax, x, y, text, color, size=8.8):
    ax.text(
        x,
        y,
        text,
        color=color,
        fontsize=size,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=5,
        bbox=dict(boxstyle="round,pad=0.28", fc=MAC_BG, ec="none"),
    )


fig, ax = plt.subplots(figsize=(16.0, 17.2))
ax.set_xlim(0, 160)
ax.set_ylim(0, 172)
ax.set_aspect("equal")
ax.axis("off")
fig.patch.set_facecolor("white")

ax.text(3, 168, "xTerra hardware-in-the-loop rig", color=INK, fontsize=21, fontweight="bold", va="center")
ax.text(
    3,
    163.4,
    "the Pi 4 is the robot's computer   ·   the Mac is the robot's body and world   ·   neither waits for the other",
    color=MUTED,
    fontsize=11,
    va="center",
)

# ───────────────────────────────── MAC ─────────────────────────────────
panel(ax, 3, 93, 157, 161, MAC, MAC_BG, "MAC — the robot's body and world", ".mujoco-venv / mjpython")

ROW_A = 152.0
a_bot = box(
    ax,
    7,
    57,
    ROW_A,
    MAC,
    "world",
    [
        "s2r_hil.py -> drive_world_s2r.py",
        "   13 tracks - cases - s2r faults",
        "body.py    -> envworld.py",
        "   envsuite scenarios",
    ],
)
box(
    ax,
    62,
    104,
    ROW_A,
    MAC,
    "ground",
    [
        "surfaces.py",
        "grass - damp_grass",
        "marble - wet_marble",
        "patchy mu / rolling / tc",
    ],
)
box(
    ax,
    109,
    153,
    ROW_A,
    MAC,
    "physics",
    [
        "MuJoCo",
        "2000 Hz (0.5 ms steps)",
        "torque law, contacts,",
        "battery sag, mass / COM",
    ],
)
a_mid = (ROW_A + a_bot) / 2.0
arrow(ax, 57, a_mid, 62, a_mid, MAC)
arrow(ax, 104, a_mid, 109, a_mid, MAC)

# the bus hanging off physics
BUS = a_bot - 3.6
ax.plot([131, 131], [a_bot, BUS], color=MAC, lw=1.6, zorder=3)
ax.plot([20, 136], [BUS, BUS], color=MAC, lw=1.6, zorder=3)
for x, label in ((20, "every 0.5 ms"), (85, "every 5 ms"), (136, "every 20 ms")):
    arrow(ax, x, BUS, x, BUS - 2.4, MAC)
    tag(ax, x, BUS - 4.6, label, MAC)

ROW_B = BUS - 7.8
b_bot = box(
    ax,
    7,
    48,
    ROW_B,
    MAC,
    "motors  (targets in)",
    [
        "apply the targets the Pi",
        "last sent, latched on the",
        "200 Hz (5 ms) motor frame",
        "+2 ms bus write delay",
        "",
        "never on a 0.5 ms substep",
    ],
)
box(
    ax,
    52,
    116,
    ROW_B,
    MAC,
    "sensors  (what the robot can sense)",
    [
        "obs-delay ring   4 ms + s2r obs_delay / jitter",
        "s2r noise        gyro bias & walk - tilt - quant",
        "HardwareIO       homing offsets - CAN skew -",
        "                 frame drops - dq from counts",
        "accel + AHRS     Mahony fusion - impact vibration",
        "IMU low-pass     50 Hz",
    ],
)
box(
    ax,
    120,
    153,
    ROW_B,
    MAC,
    "pilot  (the radio)",
    [
        "rclink.py",
        "11-bit channels",
        "18 +-6 ms latency",
        "dropout bursts,",
        "rising with range",
        "out to 100 m",
    ],
)

ax.text(
    26,
    b_bot - 3.0,
    "pacing   SimClockDriver  ·  PaceClock  ·  LinkMonitor",
    color=MUTED,
    fontsize=8.8,
    family="monospace",
    va="center",
    zorder=3,
)
ax.text(
    26,
    b_bot - 5.8,
    "out      report.json · timing.csv · steps.csv · ping.csv · VALID / INVALID",
    color=MUTED,
    fontsize=8.8,
    family="monospace",
    va="center",
    zorder=3,
)

# ───────────────────────────────── link ─────────────────────────────────
panel(ax, 20, 76, 142, 90, LINK, LINK_BG, "UDP over the LAN", "wire.py v3 packets")
ax.text(
    26,
    82.6,
    ":47010   Sensors + Radio   ->  the Pi listens",
    color=INK,
    fontsize=10.5,
    family="monospace",
    va="center",
    zorder=3,
)
ax.text(
    26,
    79.2,
    ":47011   Targets           <-  the Mac listens",
    color=INK,
    fontsize=10.5,
    family="monospace",
    va="center",
    zorder=3,
)
ax.text(
    138,
    80.9,
    "newest packet wins\nnothing is queued\nnothing blocks",
    color=MUTED,
    fontsize=9.0,
    family="monospace",
    va="center",
    ha="right",
    linespacing=1.6,
    zorder=3,
)

arrow(ax, 105, b_bot, 105, 90, MAC, lw=2.0)
arrow(ax, 136, b_bot, 136, 90, MAC, lw=2.0)
arrow(ax, 20, 90, 20, b_bot, PI, lw=2.0)
arrow(ax, 28, 76, 28, 66, PI, lw=2.0)
arrow(ax, 137, 66, 137, 76, PI, lw=2.0)

# ───────────────────────────────── PI ─────────────────────────────────
panel(ax, 3, 34, 157, 73, PI, PI_BG, "PI 4 — the robot's onboard computer", "~/xterra-venv  ·  50 Hz  ·  20 ms budget")

ROW_C = 66.0
c_bot = box(
    ax,
    7,
    50,
    ROW_C,
    PI,
    "onboard.py",
    [
        "its own 50 Hz clock",
        "newest Sensors packet,",
        "older ones dropped",
    ],
)
box(
    ax,
    54,
    118,
    ROW_C,
    PI,
    "controller.py  —  one tick",
    [
        "obs = cmd - gyro - proj_grav - q_rel - dq - last_action",
        "history xN  ->  final.pt  (TorchScript, loaded once)",
        "        ->  scale - offset - clip  ->  16 motor targets",
    ],
)
box(
    ax,
    122,
    153,
    ROW_C,
    PI,
    "reply",
    [
        "16 targets",
        "compute_ms, t_echo,",
        "src, act_mode",
    ],
)
c_mid = (ROW_C + c_bot) / 2.0
arrow(ax, 50, c_mid, 54, c_mid, PI)
arrow(ax, 118, c_mid, 122, c_mid, PI)

ROW_D = c_bot - 3.0
box(
    ax,
    7,
    50,
    ROW_D,
    PI,
    "hwload.py  (the other daemons)",
    [
        "motor 200 Hz | imu 200 Hz | rc 50 Hz",
        "sharing 4 cores and one 1 MB L2, so",
        "compute_ms pays for the contention",
    ],
)
box(
    ax,
    54,
    110,
    ROW_D,
    PI,
    "safety",
    [
        "no sensors 0.1 s -> send nothing",
        "no command 0.5 s -> repo stance, ACT_DAMP",
        "run_id 0 -> handshake, never primes state",
    ],
)
box(
    ax,
    114,
    153,
    ROW_D,
    PI,
    "honesty",
    [
        "compute_ms scaled back to",
        "a stock 1500 MHz +cpu Pi 4B",
        "temp / freq / undervolt, 1 Hz",
    ],
)

# ───────────────────────────── timing lane ─────────────────────────────
panel(
    ax,
    3,
    1,
    157,
    31,
    GREY,
    GREY_BG,
    "one 20 ms control period, sim-clock lock-step",
    "the targets land on a motor frame or not at all",
)

T0, SC = 38.0, 5.6  # x origin, units per ms
LBL_X = 32.0


def tx(ms):
    return T0 + SC * ms


AX_Y, MOTOR_Y, SENS_Y, NOTE_Y, BAR_Y, EFF_Y = 21.8, 18.5, 15.5, 12.5, 9.7, 6.4


def row_label(y, text):
    ax.text(LBL_X, y, text, color=MUTED, fontsize=9, family="monospace", ha="right", va="center", zorder=3)


ax.plot([tx(0), tx(20)], [AX_Y, AX_Y], color=GREY, lw=1.2, zorder=3)
row_label(AX_Y, "sim time")
for ms in (0, 5, 10, 15, 20):
    ax.plot([tx(ms), tx(ms)], [AX_Y - 0.8, AX_Y + 0.8], color=GREY, lw=1.2, zorder=3)
    ax.text(tx(ms), AX_Y + 2.4, f"{ms} ms", color=MUTED, fontsize=8.5, ha="center", va="center", zorder=3)
    ax.plot([tx(ms), tx(ms)], [5.2, AX_Y], color="#d2d5cb", lw=0.8, ls=(0, (2, 3)), zorder=1)

row_label(MOTOR_Y, "motor 200 Hz")
ax.plot([tx(0), tx(20)], [MOTOR_Y, MOTOR_Y], color=GREY, lw=1.0, zorder=3)
for ms in (0, 5, 10, 15, 20):
    ax.plot([tx(ms)], [MOTOR_Y], marker="o", ms=9, mfc="white", mec=GREY, mew=1.7, zorder=4)

row_label(SENS_Y, "sensors 5 ms")
for ms in (0, 5, 10, 15, 20):
    ax.plot([tx(ms)], [SENS_Y], marker="^", ms=9, mfc=MAC, mec=MAC, zorder=4)

row_label(BAR_Y, "the Pi tick")
for a, b, col in ((0.0, 0.3, MAC), (0.3, 1.7, PI), (1.7, 2.0, MAC)):
    ax.add_patch(
        FancyBboxPatch(
            (tx(a), BAR_Y - 1.1),
            tx(b) - tx(a),
            2.2,
            boxstyle="round,pad=0,rounding_size=0.3",
            lw=0,
            facecolor=col,
            zorder=4,
        )
    )
ax.plot([tx(1.0), tx(1.0)], [BAR_Y + 1.1, NOTE_Y - 0.9], color=PI, lw=0.8, zorder=3)
ax.text(tx(1.0), NOTE_Y, "compute 1.4 ms", color=PI, fontsize=9, family="monospace", ha="center", va="center", zorder=5)
ax.text(tx(2.2), BAR_Y, "rtt 2.0 ms", color=MAC, fontsize=9, family="monospace", ha="left", va="center", zorder=5)

ax.annotate(
    "",
    xy=(tx(3.4), EFF_Y),
    xytext=(tx(0), EFF_Y),
    arrowprops=dict(arrowstyle="|-|,widthA=0.4,widthB=0.4", color=INK, lw=1.2),
    zorder=4,
)
arrow(ax, tx(3.4), EFF_Y, tx(4.9), EFF_Y, PI, lw=1.4, ls=(0, (2, 2)))
ax.plot([tx(5)], [EFF_Y], marker="o", ms=11, mfc=PI, mec=PI, zorder=5)
ax.plot([tx(5), tx(5)], [EFF_Y, MOTOR_Y], color=PI, lw=1.2, ls=(0, (2, 2)), zorder=3)
ax.text(
    tx(5) + 2.4,
    EFF_Y,
    "latched here — and a Pi overrun just skips the whole 20 ms slot",
    color=INK,
    fontsize=9,
    family="monospace",
    ha="left",
    va="center",
    zorder=5,
)
ax.text(
    tx(0),
    3.3,
    "eff = max(rtt 2.0 ms,  compute 1.4 + bus 2.0 = 3.4 ms),  then ceil up to the next 5 ms motor frame",
    color=INK,
    fontsize=9,
    family="monospace",
    ha="left",
    va="center",
    zorder=5,
)

fig.savefig(OUT, dpi=170, facecolor="white", bbox_inches="tight", pad_inches=0.18)
print(f"wrote {OUT}")
