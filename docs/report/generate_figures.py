#!/usr/bin/env python3
"""
Generate publication-grade vector PDF + 300-DPI PNG figures for the
Inter IIT Tech Meet 15.0 — xTerra High-Speed Locomotion Technical Report.

All numbers are sourced directly from workspace repositories, git logs,
evaluation summaries, and model cards in /Users/par_04/code_playground/interiit_26/xTerra.
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = Path(__file__).resolve().parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Global typography & style
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.labelweight": "bold",
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# Palette
NAVY = "#0F172A"
ROYAL = "#1D4ED8"
CYAN = "#0891B2"
EMERALD = "#059669"
AMBER = "#D97706"
ROSE = "#E11D48"
VIOLET = "#7C3AED"
SLATE = "#475569"
LIGHT_BG = "#F8FAFC"


def save_both(fig, stem: str):
    fig.savefig(OUT_DIR / f"{stem}.pdf")
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"Saved {stem}.pdf and {stem}.png")


# =============================================================================
# FIGURE 1: 33-Day Master Chronology & Speed Frontier Evolution
# =============================================================================
def make_fig1_timeline():
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(11.5, 6.8), gridspec_kw={"height_ratios": [1.25, 1.35]}, sharex=True
    )
    fig.patch.set_facecolor("white")

    # Day index: Oct 29 = -2, Oct 30 = -1, Oct 31 = 0, Nov 1 = 1 ... Nov 30 = 30
    milestones = [
        (-2, 0.8, "PS & Go1 Prep\n(Oct 29-30)", SLATE, (-8, 12)),
        (1, 1.0, "dark smoke\n(~1.0 m/s)", SLATE, (-10, 14)),
        (4, 3.20, "Aux-PPO #1 v1.2.2\n(3.2 m/s, 60.3 pts)", CYAN, (-22, 14)),
        (6, 5.80, "PARAM g4_clock\n(5.8 m/s)", ROYAL, (-24, 14)),
        (8, 6.99, "DAgger Student\n(6.99 m/s, 15.3s)", VIOLET, (-30, 12)),
        (12, 5.10, "1106 Sub\n(5.1 m/s)", AMBER, (-12, -26)),
        (16, 6.54, "s-f12 / F3v7\n(6.54 m/s)", ROYAL, (-20, -28)),
        (20, 7.51, "dark 62d9c6a\n(7.51 m/s, 3-net)", EMERALD, (-28, 13)),
        (22, 6.74, "Round-C Launch Fix\n(17.4s, -44.8%)", CYAN, (-15, -28)),
        (23, 9.09, "t27 IRRL Gallop v3d\n(9.09 m/s, 13.5s)", ROSE, (-48, 12)),
        (25, 5.57, "stable_mk7\n(10cm stairs)", AMBER, (-18, -26)),
        (27, 8.00, "s2r_beta6\n(Gate PASS 63.3)", VIOLET, (-24, -26)),
        (29, 9.80, "sf28_full (final.pt)\n(9.80 m/s, 5-net)", EMERALD, (-68, -6)),
    ]

    # Frontier envelope curve
    days_env = [-2, 1, 4, 6, 8, 16, 20, 23, 29, 30]
    spd_env = [0.8, 1.0, 3.20, 5.80, 6.99, 6.99, 7.51, 9.09, 9.80, 9.80]
    ax_top.fill_between(days_env, 0, spd_env, color=ROYAL, alpha=0.10, step="post")
    ax_top.step(days_env, spd_env, where="post", color=ROYAL, lw=2.4, label="Best Peak Forward Speed Envelope (m/s)")

    # Rolling mechanical limit line
    ax_top.axhline(3.44, color=ROSE, ls=":", lw=1.4, label="Pure Wheel-Rolling Ceiling (40 rad/s = 3.44 m/s)")

    for d, v, lbl, col, offset in milestones:
        ax_top.scatter([d], [v], s=65, color=col, zorder=5, edgecolors="white", linewidth=1.2)
        ax_top.annotate(
            lbl,
            xy=(d, v),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.4,
            fontweight="bold",
            color=NAVY,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=col, alpha=0.92, lw=0.9),
            arrowprops=dict(arrowstyle="-", color=col, lw=0.8, alpha=0.7),
        )

    ax_top.set_ylabel("Peak Speed $v_x$ (m/s)")
    ax_top.set_ylim(0, 11.2)
    ax_top.set_title("Inter IIT Tech Meet 15.0 xTerra — 33-Day Policy Speed Frontier & Parallel Engineering Tracks (Oct 29 – Nov 30, 2026)")
    ax_top.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9)

    # Bottom Gantt tracks
    tracks = [
        ("Pulsar S1-S4 & Sim2Real Gate", [(10, 15.5, "sim2real-bench & S2/S3 Design", CYAN), (25.8, 4.8, "S2/S3/S4", NAVY)]),
        ("Specialist Nets (RMA/Stair)", [(4, 9.5, "RMA4 & r10_crawl Stairs", VIOLET), (17, 5.5, "auto8 Lat", VIOLET), (24.5, 6.0, "MK7-9 & rma-x", AMBER)]),
        ("Sprint & Hybrid Composites", [(15, 6.2, "F3v7 -> F3v9 -> 62d9c6a", EMERALD), (21.5, 5.2, "IRRL t27", ROSE), (27.0, 3.6, "sf28", EMERALD)]),
        ("CPG-RL & Speed-Fixes", [(7, 9.5, "dhav-r5..r13 & s-f12 (16k)", ROYAL), (18.5, 4.3, "Round-C", CYAN), (23.0, 5.2, "ftmeas gr1-8", ROYAL)]),
        ("Early PPO, HIM & DAgger", [(-2, 4.8, "Go1 / dark", SLATE), (3.0, 7.5, "Aux-PPO, DRACO, HIM, DAgger", AMBER), (11.0, 5.5, "1106 & sai1", SLATE)]),
        ("Infra, Suites & Dyno Curves", [(1, 5.5, "envsuite v1.0->1.2.2", SLATE), (7, 11.0, "xfarm @1-@3 & GPU_Runner", NAVY), (22.5, 3.0, "G22", ROSE)]),
    ]

    for idx, (tname, segs) in enumerate(tracks):
        for start, width, text, col in segs:
            ax_bot.barh(idx, width, left=start, height=0.58, color=col, alpha=0.86, edgecolor="white", lw=1.0)
            ax_bot.text(
                start + width / 2,
                idx,
                text,
                ha="center",
                va="center",
                color="white",
                fontsize=7.3,
                fontweight="bold",
            )

    ax_bot.set_yticks(range(len(tracks)))
    ax_bot.set_yticklabels([t[0] for t in tracks], fontweight="bold")
    xticks = [-2, 1, 4, 8, 12, 16, 20, 23, 25, 27, 29, 30]
    xlabels = ["Oct 29", "Nov 1", "Nov 4", "Nov 8", "Nov 12", "Nov 16", "Nov 20", "Nov 23", "Nov 25", "Nov 27", "Nov 29", "Nov 30"]
    ax_bot.set_xticks(xticks)
    ax_bot.set_xticklabels(xlabels, fontweight="bold")
    ax_bot.set_xlim(-3, 31.2)
    ax_bot.set_xlabel("2026 Competition Timeline (Date)")

    fig.tight_layout()
    save_both(fig, "fig1_master_timeline")


# =============================================================================
# FIGURE 2: Actuator Torque-Speed Physics & BLDC Back-EMF Ceiling
# =============================================================================
def make_fig2_actuator_physics():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))
    fig.patch.set_facecolor("white")

    # Left: Wheel BLDC curve
    w = np.linspace(0, 52, 400)
    tau_motor = 14.0 * (1.0 - w / 45.0)
    tau_passive = 0.0339 * w + 0.20
    tau_net = tau_motor - tau_passive
    v_rim = w * 0.086

    ax1.plot(w, tau_motor, color=ROYAL, lw=2.3, label=r"BLDC Motor $\tau_{\max}(\omega)=14(1-\omega/45)$")
    ax1.plot(w, tau_net, color=EMERALD, lw=2.3, ls="--", label=r"Net Wheel Torque $\tau_{\max} - \tau_{\mathrm{passive}}$")
    ax1.plot(w, tau_passive, color=AMBER, lw=1.6, ls=":", label=r"Passive Drag $0.0339\omega + 0.20$ N$\cdot$m")
    ax1.axhline(0, color=NAVY, lw=1.0)
    ax1.axvline(40.0, color=EMERALD, lw=1.3, ls="-.")
    ax1.axvline(45.0, color=ROSE, lw=1.5, ls="--")
    ax1.axvspan(45.0, 52.0, color=ROSE, alpha=0.12, label="Back-EMF Braking Cliff (>45 rad/s)")

    ax1.annotate(
        "Zero Net Drag Ceiling\n40 rad/s = 3.44 m/s",
        xy=(40.0, 0.0),
        xytext=(15.5, 4.8),
        fontsize=8,
        fontweight="bold",
        color=EMERALD,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=EMERALD),
        arrowprops=dict(arrowstyle="->", color=EMERALD, lw=1.2),
    )
    ax1.annotate(
        "No-Load Cliff\n45 rad/s = 3.87 m/s",
        xy=(45.0, 0.0),
        xytext=(24.0, -5.2),
        fontsize=8,
        fontweight="bold",
        color=ROSE,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=ROSE),
        arrowprops=dict(arrowstyle="->", color=ROSE, lw=1.2),
    )
    ax1.set_title("(a) Driven Wheel BLDC Droop & Back-EMF Braking Cliff")
    ax1.set_xlabel("Wheel Angular Speed $\omega_w$ (rad/s)  [$R_w = 0.086$ m]")
    ax1.set_ylabel("Torque (N$\cdot$m)")
    ax1.set_xlim(0, 52)
    ax1.set_ylim(-6.8, 15.5)
    ax1.legend(loc="upper right", fontsize=7.6)

    # Right: Organiser P50 / G22 Measured Leg Dyno Curve
    w_leg = np.linspace(0, 25, 400)
    tau_hip_p50 = np.maximum(0.0, np.minimum(38.71, 53.34 - 0.9759 * w_leg - 0.04997 * (w_leg ** 2)))
    tau_hip_nom = np.maximum(0.0, 40.0 * (1.0 - w_leg / 19.0315))
    # Knee: 2x torque, 1/2 speed
    w_knee = w_leg / 2.0
    tau_knee_p50 = 2.0 * tau_hip_p50
    tau_knee_nom = np.maximum(0.0, 80.0 * (1.0 - w_knee / 9.51575))

    ax2.plot(w_leg, tau_hip_p50, color=ROYAL, lw=2.3, label="Hip/Thigh Measured G22/P50 (38.71 N$\cdot$m plateau)")
    ax2.plot(w_leg, tau_hip_nom, color=ROYAL, lw=1.4, ls=":", alpha=0.75, label="Hip/Thigh Nominal Linear (40 N$\cdot$m, 19.0 rad/s)")
    ax2.plot(w_knee, tau_knee_p50, color=VIOLET, lw=2.3, label="Calf (2:1 Gear) Measured G22/P50 (77.42 N$\cdot$m)")
    ax2.plot(w_knee, tau_knee_nom, color=VIOLET, lw=1.4, ls=":", alpha=0.75, label="Calf Nominal Linear (80 N$\cdot$m, 9.52 rad/s)")

    ax2.axvline(9.94, color=ROYAL, ls="-.", lw=1.0, alpha=0.6)
    ax2.axvline(4.97, color=VIOLET, ls="-.", lw=1.0, alpha=0.6)
    ax2.annotate(
        "Calf knee corner\n4.97 rad/s @ 77.4 N$\cdot$m",
        xy=(4.97, 77.42),
        xytext=(8.2, 69.0),
        fontsize=7.8,
        fontweight="bold",
        color=VIOLET,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=VIOLET),
        arrowprops=dict(arrowstyle="->", color=VIOLET, lw=1.1),
    )
    ax2.annotate(
        "Hip/Thigh corner\n9.94 rad/s @ 38.7 N$\cdot$m",
        xy=(9.94, 38.71),
        xytext=(12.8, 43.0),
        fontsize=7.8,
        fontweight="bold",
        color=ROYAL,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=ROYAL),
        arrowprops=dict(arrowstyle="->", color=ROYAL, lw=1.1),
    )
    ax2.set_title("(b) Organiser Measured Leg Torque–Speed Curves (Nov 23 Update)")
    ax2.set_xlabel("Joint Angular Speed $|\dot{q}|$ (rad/s)")
    ax2.set_ylabel("Available Magnitude $|\tau_{\mathrm{avail}}|$ (N$\cdot$m)")
    ax2.set_xlim(0, 25)
    ax2.set_ylim(0, 86)
    ax2.legend(loc="upper right", fontsize=7.4)

    fig.tight_layout()
    save_both(fig, "fig2_actuator_physics")


# =============================================================================
# FIGURE 3: Reward Gradient Pathology (1106) & Round-C Launch Choke Fix
# =============================================================================
def make_fig3_reward_and_round_c():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    fig.patch.set_facecolor("white")

    # Left: 1106 / MK6 Weighted Reward Magnitude Audit
    terms = [
        "wheel_target_diff (-2)",
        "yaw_rate_zero (-10)",
        "heading & lat drift (-24)",
        "posture / limits / sat",
        "speed + track_vx (+8.5)",
    ]
    shares = [51.0, 24.0, 14.5, 8.0, 2.5]
    colors = [ROSE, AMBER, VIOLET, SLATE, EMERALD]
    y_pos = np.arange(len(terms))

    bars = ax1.barh(y_pos, shares, color=colors, height=0.58, edgecolor="white")
    for bar, sh in zip(bars, shares):
        ax1.text(sh + 0.9, bar.get_y() + bar.get_height() / 2, f"{sh:.1f}%", va="center", fontweight="bold", fontsize=8.5, color=NAVY)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(terms, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0, 60)
    ax1.set_xlabel("Share of Total Weighted $|w_k r_k|$ Magnitude (%)")
    ax1.set_title("(a) 1106 / MK6 Reward Audit: Static Penalties Choke Speed")
    ax1.annotate(
        "75% of gradient spent\npunishing wheel diff & yaw!\n-> 0.08 rad/s turn @ 0.5 cmd",
        xy=(51.0, 0),
        xytext=(24.0, 2.3),
        fontsize=8,
        fontweight="bold",
        color=ROSE,
        bbox=dict(boxstyle="round,pad=0.28", fc="#FFF1F2", ec=ROSE),
        arrowprops=dict(arrowstyle="->", color=ROSE, lw=1.2),
    )

    # Right: Stage-3 vs Round-C 100 m Dash Time & Peak Speed
    arms = ["A0\n(Base)", "A3\n(MergedDrift)", "A123\n(No LaunchFix)", "C_field_s0\n(LaunchFix)", "C_full_s2\n(LaunchFix)"]
    dash_s = [31.83, 32.03, 31.21, 17.79, 17.43]
    peak_v = [4.75, 4.70, 4.55, 6.23, 6.74]
    bar_cols = [SLATE, ROYAL, AMBER, EMERALD, CYAN]

    x = np.arange(len(arms))
    w = 0.38
    b1 = ax2.bar(x - w / 2, dash_s, width=w, color=bar_cols, alpha=0.9, label="Standing 100 m Dash Time (s) [Lower = Faster]")
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)
    b2 = ax2_r.plot(x + w / 2, peak_v, color=ROSE, marker="o", lw=2.2, ms=7, label="Peak Sprint Speed (m/s)")

    for rect, val in zip(b1, dash_s):
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 0.7, f"{val:.2f}s", ha="center", fontsize=7.8, fontweight="bold", color=NAVY)
    for xi, pv in zip(x + w / 2, peak_v):
        ax2_r.text(xi, pv + 0.25, f"{pv:.2f}", ha="center", fontsize=7.8, fontweight="bold", color=ROSE)

    ax2.annotate(
        "-44.8% Dash Time!\n(DARK_LAUNCH_FIX +\nCPG Wheel-Lead 1.2)",
        xy=(3 - w / 2, 17.79),
        xytext=(1.55, 23.5),
        fontsize=7.8,
        fontweight="bold",
        color=EMERALD,
        bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec=EMERALD),
        arrowprops=dict(arrowstyle="->", color=EMERALD, lw=1.3),
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(arms, fontsize=8)
    ax2.set_ylabel("Standing-Start 100 m Dash Time (s)")
    ax2.set_ylim(0, 38)
    ax2_r.set_ylabel("Peak Velocity $v_x$ (m/s)", color=ROSE)
    ax2_r.set_ylim(0, 8.2)
    ax2.set_title("(b) Pre-Round-C Launch Choke vs. Round-C Resolution")

    fig.tight_layout()
    save_both(fig, "fig3_reward_audit_and_round_c")


# =============================================================================
# FIGURE 4: 5-Stage IRRL Gallop Progression (F3v11 -> t27_s1..s5 -> H15b)
# =============================================================================
def make_fig4_irrl_progression():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    fig.patch.set_facecolor("white")

    stages = ["F3v11\n(CPG)", "F3v13\n(Lunge)", "t26\nscratch5", "t27_s1\nIRRL", "t27_s2\n+FK SC", "t27_s3\n+z_floor", "t27_s4\n9m/s", "t27_s5\n9+m/s", "H15b\n25f-TCN"]
    peak_vx = [7.28, 7.46, 7.23, 7.94, 8.69, 8.81, 8.94, 9.06, 9.80]
    com_vx = [6.52, 6.56, 6.83, 7.49, 8.15, 8.30, 8.43, 8.57, 9.61]
    x = np.arange(len(stages))

    ax1.plot(x, peak_vx, marker="s", lw=2.3, color=ROYAL, label="Body Peak $v_x$ (m/s)")
    ax1.plot(x, com_vx, marker="o", lw=2.3, color=EMERALD, label="Sustained CoM Cruise $v_x$ (m/s)")
    ax1.fill_between(x, com_vx, peak_vx, color=ROYAL, alpha=0.10, label="Pitch/Oscillation Delta")
    ax1.axhline(7.48, color=SLATE, ls="--", lw=1.1, label="Prior CPG-MLP Plateau (7.48 m/s)")

    for xi, pv, cv in zip(x, peak_vx, com_vx):
        ax1.text(xi, pv + 0.16, f"{pv:.2f}", ha="center", fontsize=7.3, fontweight="bold", color=ROYAL)
        ax1.text(xi, cv - 0.34, f"{cv:.2f}", ha="center", fontsize=7.1, fontweight="bold", color=EMERALD)

    ax1.set_xticks(x)
    ax1.set_xticklabels(stages, fontsize=7.5)
    ax1.set_ylim(5.6, 10.5)
    ax1.set_ylabel("Forward Velocity (m/s)")
    ax1.set_title("(a) Breaking the 7.48 m/s Plateau via 5-Stage IRRL + TCN")
    ax1.legend(loc="upper left", fontsize=7.4)

    # Right: Posture Height z & Hip Range across IRRL stages
    st_sub = ["F3v13", "t27_s1\n(Belly)", "t27_s2\n(Splay)", "t27_s3\n(Upright)", "t27_s4\n(Tight)", "t27_s5\n(Final)"]
    base_z = [0.483, 0.322, 0.333, 0.366, 0.383, 0.402]
    hip_max = [0.28, 0.82, 0.92, 0.73, 0.56, 0.60]
    x2 = np.arange(len(st_sub))
    w = 0.36

    b_z = ax2.bar(x2 - w / 2, base_z, width=w, color=CYAN, label="Mean Base Height $z$ (m)")
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)
    b_h = ax2_r.bar(x2 + w / 2, hip_max, width=w, color=AMBER, alpha=0.88, label="Max Hip Abduction $|q_{\mathrm{hip}}|$ (rad)")
    ax2_r.axhline(0.838, color=ROSE, ls="--", lw=1.4, label="Hardware Hip Hard Stop (0.838 rad)")

    for rect, zv in zip(b_z, base_z):
        ax2.text(rect.get_x() + rect.get_width() / 2, zv + 0.012, f"{zv:.3f}m", ha="center", fontsize=7.2, fontweight="bold", color=NAVY)
    for rect, hv in zip(b_h, hip_max):
        ax2_r.text(rect.get_x() + rect.get_width() / 2, hv + 0.02, f"{hv:.2f}", ha="center", fontsize=7.2, fontweight="bold", color=AMBER)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(st_sub, fontsize=8)
    ax2.set_ylim(0, 0.58)
    ax2.set_ylabel("Base Height $z$ (m)", color=CYAN)
    ax2_r.set_ylim(0, 1.08)
    ax2_r.set_ylabel("Peak $|q_{\mathrm{hip}}|$ (rad)", color=AMBER)
    ax2.set_title("(b) Resolving Belly-Crawl & Spider-Splay in Stages 3–5")
    ax2_r.legend(loc="upper right", fontsize=7.3)

    fig.tight_layout()
    save_both(fig, "fig4_irrl_gallop_progression")


# =============================================================================
# FIGURE 5: Complete 9-Stage TorchScript Inference Graph (sf28_full / final.pt)
# =============================================================================
def make_fig5_sf28_architecture():
    fig, ax = plt.subplots(figsize=(11.6, 6.2))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc, ec, title_col="white", sub_col="white", fs_t=8.6, fs_s=7.3):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.35,rounding_size=0.9",
            facecolor=fc, edgecolor=ec, linewidth=1.5
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=fs_t, fontweight="bold", color=title_col)
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=fs_s, color=sub_col)

    def arrow(x1, y1, x2, y2, col=NAVY, lw=1.5, lbl="", lx=0, ly=0):
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, color=col, linewidth=lw)
        ax.add_patch(arr)
        if lbl:
            ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, lbl, fontsize=7.2, fontweight="bold", color=col, ha="center")

    ax.text(
        50, 60.0,
        "Self-Contained TorchScript Archive: dark/submission/final.pt (50 Hz, 255 State Tensors, Auto-Reset on Zero Last-Action)",
        ha="center", va="center", fontsize=10.5, fontweight="bold", color=NAVY
    )

    # Input box
    box(2, 49, 20, 8.2, "360-D Observation x_t", "6 frames x 60 dims (term-major)\ncmd, 0.25w, g, q_rel, 0.05dq, a, pose", NAVY, NAVY)

    # Outer Proprioceptive Chain (Left/Center Spine)
    box(26, 49, 27, 8.2, "[1] StairRouter (w_st crossfade)", "|d_fr|>7cm | v_est<0.25 | 0.15<=vx<=2.4\nfast_recent=3.5s brake guard", "#EFF6FF", ROYAL, ROYAL, NAVY)
    box(26, 38.2, 27, 7.6, "[2] PushStep2 + [3] PitchFF", "EMA dg_y x wx push sidestep (<=2.6m/s)\nPitch P-offset u=clip(8p, +-0.6) (<6m/s)", "#ECFEFF", CYAN, CYAN, NAVY)
    box(26, 27.6, 27, 7.6, "[4] PayloadCap + [5] YawKit2 v3", "Calf PD error >0.210 -> cap vx<=7.0 m/s\n2s gyro/tilt cal + world PI heading hold", "#F5F3FF", VIOLET, VIOLET, NAVY)
    box(26, 17.0, 27, 7.6, "[6] Guard2 Roughness Governor", "Peak-hold r(g_y, w_x, w_y, g_x) -> cap 11..4.5\nImmediate 8 m/s^2 brake slew & level-hold", "#FFFBEB", AMBER, AMBER, NAVY)
    box(26, 5.5, 27, 8.2, "[7..9] Gear Arbiters & Routers", "Lateral (<2.5m/s, 1.6x spin) | GearRough (>=8m/s)\nGearSwitchLoad (3.2 / 2.8 m/s, 1.2s hold)", "#ECFDF5", EMERALD, EMERALD, NAVY)

    # 5 Specialist Networks (Right Column)
    box(60, 49.2, 23, 7.8, "Net 5: Stair exp_s8_3698", "MLP 512-256-128 + StairCleanWrap\nAnalytical kd passive damping shim", VIOLET, VIOLET)
    box(60, 38.5, 23, 7.8, "Net 4: Lateral lowb8/auto8", "25-Frame RMA Conv1D + MLP + MirrorAvg\nStrafe +-0.5 m/s & in-place spin (0.99)", CYAN, CYAN)
    box(60, 27.8, 23, 7.8, "Net 3: Sprint H15b", "25-Frame TCN + MLP (Un-mirrored)\n9.80 m/s peak bounding gallop (r<0.70)", ROSE, ROSE)
    box(60, 17.1, 23, 7.8, "Net 2: Mid sf_L23", "MLP 512-256-128 + MirrorAvg\n3-8 m/s trot, rough/slip, 10 kg (5.15 m/s)", ROYAL, ROYAL)
    box(60, 6.4, 23, 7.8, "Net 1: Roll R7", "MLP 512-256-128 + MirrorAvg\nPure 4-wheel roll <=3.2 m/s, rev -1.5 m/s", EMERALD, EMERALD)

    # Output box
    box(86.5, 22, 12, 20, "16-D Joint\nTargets a_t", "12 Leg Pos PD:\nq0 + 0.25*a\nkp=40\nkd=[1.15,.2,.05]\n\n4 Wheel Vel:\n5.0*a (+-45)\nkd=0.9", NAVY, NAVY, fs_t=8.6, fs_s=7.0)

    # Arrows
    arrow(22, 53.1, 26, 53.1, NAVY, 1.8)
    arrow(39.5, 49.0, 39.5, 45.8, ROYAL, 1.6)
    arrow(39.5, 38.2, 39.5, 35.2, CYAN, 1.6)
    arrow(39.5, 27.6, 39.5, 24.6, VIOLET, 1.6)
    arrow(39.5, 17.0, 39.5, 13.7, AMBER, 1.6)

    # Router to specialists
    arrow(53, 53.1, 60, 53.1, VIOLET, 1.7, "stair on", 0, 1.5)
    arrow(53, 12.2, 60, 42.4, CYAN, 1.4)
    arrow(53, 10.5, 60, 31.7, ROSE, 1.5)
    arrow(53, 8.8, 60, 21.0, ROYAL, 1.5)
    arrow(53, 7.2, 60, 10.3, EMERALD, 1.5)

    # Specialists to output
    for yc, col in [(53.1, VIOLET), (42.4, CYAN), (31.7, ROSE), (21.0, ROYAL), (10.3, EMERALD)]:
        arrow(83, yc, 86.5, 32.0 + (yc - 31.7) * 0.35, col, 1.4)

    fig.tight_layout()
    save_both(fig, "fig5_sf28_architecture")


# =============================================================================
# FIGURE 6: Cross-Lineage Quantitative Benchmark Comparison
# =============================================================================
def make_fig6_policy_comparison():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 5.0))
    fig.patch.set_facecolor("white")

    policies = [
        "sf28_full (Final 5-Net)",
        "f3_afterburner v3d (IRRL)",
        "s2r_beta6 (Blend+Stop)",
        "dark 62d9c6a (F3v11 3-Net)",
        "PARAM submitted (DAgger)",
        "C_full_s2 (Round-C)",
        "C_field_s0 (Round-C Sub)",
        "train_fast s-f12-b",
        "saipipeline1 a100_1839",
        "stable_mk7 (Stage-2 1875)",
        "quadruped-1106 (MJX)",
        "draco-multi-teacher",
        "Aux-PPO (v1.2.2 #1)",
        "auto8_it1200 (Lateral RMA)",
    ]
    speeds = [9.80, 9.09, 8.00, 7.51, 6.99, 6.74, 6.23, 6.00, 6.07, 5.57, 5.10, 3.30, 3.20, 2.80]
    cols = [
        EMERALD, ROSE, VIOLET, EMERALD, SLATE, CYAN, CYAN,
        ROYAL, ROYAL, AMBER, AMBER, VIOLET, EMERALD, CYAN
    ]
    y = np.arange(len(policies))
    bars = ax1.barh(y, speeds, color=cols, height=0.64, edgecolor="white")
    for b, s in zip(bars, speeds):
        ax1.text(s + 0.14, b.get_y() + b.get_height() / 2, f"{s:.2f} m/s", va="center", fontsize=7.8, fontweight="bold", color=NAVY)

    ax1.axvline(3.44, color=ROSE, ls=":", lw=1.2, label="Wheel Roll Ceiling (3.44 m/s)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(policies, fontsize=8.0, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0, 11.2)
    ax1.set_xlabel("Measured Peak / Top Forward Velocity $v_x$ (m/s)")
    ax1.set_title("(a) Top Speed Across 14 Major xTerra Policy Lineages")
    ax1.legend(loc="lower right", fontsize=7.6)

    # Right: envsuite v1.2.2 Aggregate Score vs 100 m Dash Time
    pts = [
        ("Aux-PPO", 31.2, 60.34, EMERALD, True, (6, 4)),
        ("DRACO-Multi", 35.48, 64.18, VIOLET, True, (6, 4)),
        ("s2r_beta6", 17.20, 63.29, EMERALD, True, (-52, 4)),
        ("A3_s1", 32.21, 58.70, SLATE, False, (6, -10)),
        ("C_field_s0", 17.79, 57.09, CYAN, False, (-56, 5)),
        ("s-f12", 17.60, 55.97, ROYAL, False, (7, -9)),
        ("saipipeline1", 17.90, 65.10, AMBER, False, (7, 4)),
        ("limc_1700", 19.50, 73.24, ROYAL, False, (-52, -10)),
        ("router4_sprint", 16.50, 73.92, ROSE, False, (-70, -11)),
        ("afterburner_v3d", 13.87, 74.50, ROSE, True, (6, -10)),
        ("sf28_final (ideal)", 10.90, 76.00, EMERALD, True, (-88, 5)),
    ]
    for name, dash, score, col, gate_ok, off in pts:
        mk = "o" if gate_ok else "^"
        ax2.scatter([dash], [score], s=95, color=col, marker=mk, edgecolors=NAVY, lw=1.0, zorder=4)
        ax2.annotate(name, (dash, score), xytext=off, textcoords="offset points", fontsize=7.5, fontweight="bold", color=NAVY)

    ax2.scatter([], [], s=70, color=EMERALD, marker="o", edgecolors=NAVY, label="Target Deploy Envelope / Gate PASS")
    ax2.scatter([], [], s=70, color=ROYAL, marker="^", edgecolors=NAVY, label="Speed Specialist (80% Torque Gate Tradeoff)")
    ax2.set_xlabel("Standing-Start 100 m Dash Completion Time (s)  [Left = Faster]")
    ax2.set_ylabel("Benchmark / Multi-Scenario Aggregate Score")
    ax2.set_xlim(8.5, 39.5)
    ax2.set_ylim(50, 80)
    ax2.invert_xaxis()
    ax2.set_title("(b) Pareto Frontier: 100 m Dash Speed vs. Suite Score")
    ax2.legend(loc="lower left", fontsize=7.5)

    fig.tight_layout()
    save_both(fig, "fig6_policy_comparison")


# =============================================================================
# FIGURE 7: Sim-to-Real Gate & t18 9,774-Trial Failure Forensics
# =============================================================================
def make_fig7_s2r_and_forensics():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    fig.patch.set_facecolor("white")

    # Left: t18 survival across stress levels (9,774 trials)
    categories = [
        "Push 0.75 m/s\n(In-Rule)",
        "Push 1.1 m/s\n(250N*0.1s Rule!)",
        "Push 1.5 m/s\n(Beyond Rule)",
        "Slope 10 deg\n(In-Rule)",
        "Slope 20 deg\n(Hard)",
        "Stairs 5 cm\n(Blind Trap)",
        "Stairs 10 cm\n(Detected)",
        "Drop 0.2 m\n(In-Spec)",
        "Drop 2.0 m\n(Suite Cliff)",
    ]
    surv = [100.0, 98.0, 50.0, 94.0, 65.0, 56.0, 89.0, 100.0, 0.0]
    cols = [EMERALD, EMERALD, AMBER, EMERALD, AMBER, ROSE, CYAN, EMERALD, ROSE]
    x = np.arange(len(categories))
    bars = ax1.bar(x, surv, color=cols, width=0.62, edgecolor="white")
    for b, sv in zip(bars, surv):
        ax1.text(b.get_x() + b.get_width() / 2, sv + 2.0, f"{sv:.0f}%", ha="center", fontsize=7.5, fontweight="bold", color=NAVY)

    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, rotation=28, ha="right", fontsize=7.4)
    ax1.set_ylim(0, 113)
    ax1.set_ylabel("Episode Survival Rate (%)")
    ax1.set_title("(a) t18 Forensics (9,774 Trials): Rule vs. Beyond-Rule Stress")

    # Right: sf28_full Multi-Regime Verification Metrics
    regimes = [
        "100m Flat\n(Ideal)",
        "Nominal S2R\nPeak (s0-s2)",
        "10kg Payload\nCruise",
        "Temple 1\nStairs (m/10)",
        "Temple 2\nStairs (m/10)",
        "Braking Stop\n10kg (s)",
    ]
    vals = [9.80, 8.53, 5.15, 10.52, 8.92, 2.14]
    labels = ["9.80 m/s\n(0 falls)", "7.29-8.53 m/s\n(40/63 gate)", "5.15 m/s\n(9/9 TP det)", "105.2 m\n(0 falls)", "89.2 m\n(0 falls)", "2.14 s / 7.0 m\n(6.8 deg pitch)"]
    c2 = [EMERALD, ROYAL, VIOLET, CYAN, CYAN, AMBER]
    x2 = np.arange(len(regimes))
    b2 = ax2.bar(x2, vals, color=c2, width=0.56, edgecolor="white")
    for b, lb, v in zip(b2, labels, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.3, lb, ha="center", fontsize=7.1, fontweight="bold", color=NAVY)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(regimes, fontsize=7.8)
    ax2.set_ylim(0, 12.6)
    ax2.set_ylabel("Measured Magnitude (m/s, 10m, or s)")
    ax2.set_title("(b) Final sf28_full Performance Across Operating Regimes")

    fig.tight_layout()
    save_both(fig, "fig7_s2r_and_t18_forensics")


# =============================================================================
# FIGURE 8: Cluster Campaign Volume (302 Jobs) & Pulsar S2/S3 Benchmarks
# =============================================================================
def make_fig8_pulsar_and_compute():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    fig.patch.set_facecolor("white")

    dates = ["Nov 7", "Nov 8", "Nov 9-10", "Nov 12", "Nov 13", "Nov 15-16", "Nov 17-19", "Nov 20", "Nov 22-23", "Nov 24", "Nov 25", "Nov 26", "Nov 27", "Nov 28-29", "Nov 30"]
    counts = [9, 29, 9, 11, 24, 36, 11, 21, 15, 21, 20, 12, 22, 11, 16]
    xd = np.arange(len(dates))
    bars = ax1.bar(xd, counts, color=ROYAL, alpha=0.88, width=0.65)
    for b, c in zip(bars, counts):
        ax1.text(b.get_x() + b.get_width() / 2, c + 0.7, str(c), ha="center", fontsize=7.4, fontweight="bold", color=NAVY)

    ax1.set_xticks(xd)
    ax1.set_xticklabels(dates, rotation=32, ha="right", fontsize=7.4)
    ax1.set_ylim(0, 42)
    ax1.set_ylabel("Scheduled Cluster Jobs (YAML Specs)")
    ax1.set_title("(a) 302 GPU_Runner Jobs (+35 Infra/Eval) Across Nov 7–30")
    ax1.annotate(
        "dhav-r12/13 +\nspeedv7b/8/9",
        xy=(5, 36), xytext=(2.2, 36.5),
        fontsize=7.5, fontweight="bold", color=ROYAL,
        arrowprops=dict(arrowstyle="->", color=ROYAL, lw=1.1)
    )
    ax1.annotate(
        "ftmeas P50 Actuator\nSweeps (gr1-gr8)",
        xy=(9.5, 21), xytext=(7.2, 31.0),
        fontsize=7.5, fontweight="bold", color=VIOLET,
        arrowprops=dict(arrowstyle="->", color=VIOLET, lw=1.1)
    )

    # Right: Pulsar S2 Calibration & S3 p99 Latency
    wrappers = ["Unwrapped\n(279k params)", "S3 Fixed Prior\n(279k params)", "S3 Conformal CVaR\n(479k params)", "S3 Full Banking\n(479k params)", "s2r_beta6 Fast\n(1-core CPU)", "Apple M4 C_field\n(1-thread)"]
    lat_ms = [0.42, 0.71, 3.21, 3.36, 3.80, 0.80]
    wcols = [SLATE, CYAN, VIOLET, EMERALD, AMBER, ROYAL]
    xw = np.arange(len(wrappers))
    b_lat = ax2.barh(xw, lat_ms, color=wcols, height=0.56)
    for b, v in zip(b_lat, lat_ms):
        ax2.text(v + 0.35, b.get_y() + b.get_height() / 2, f"{v:.2f} ms", va="center", fontsize=8.0, fontweight="bold", color=NAVY)

    ax2.axvline(20.0, color=ROSE, ls="--", lw=1.6, label="50 Hz Real-Time Deadline (20.0 ms)")
    ax2.set_yticks(xw)
    ax2.set_yticklabels(wrappers, fontsize=7.8, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 23.0)
    ax2.set_xlabel("p99 Single-Tick Inference Latency (ms)")
    ax2.set_title("(b) Deployment Real-Time Budget (<20 ms @ 50 Hz)")
    ax2.legend(loc="lower right", fontsize=7.6)

    fig.tight_layout()
    save_both(fig, "fig8_pulsar_s1_s4_and_compute")


if __name__ == "__main__":
    make_fig1_timeline()
    make_fig2_actuator_physics()
    make_fig3_reward_and_round_c()
    make_fig4_irrl_progression()
    make_fig5_sf28_architecture()
    make_fig6_policy_comparison()
    make_fig7_s2r_and_forensics()
    make_fig8_pulsar_and_compute()
    print("All 8 figures generated successfully.")
