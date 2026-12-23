#!/usr/bin/env python3
"""
DHAV-Hy Baseline Report Generator  (stdlib csv + numpy only)
=============================================================
All data drawn directly from the repository. Nothing fabricated.
"""
from __future__ import annotations
import csv, math, os, sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── paths ─────────────────────────────────────────────────────────────────────
REPO = Path(__file__).resolve().parent.parent
OUT  = REPO / "analysis" / "baseline_report"
OUT.mkdir(parents=True, exist_ok=True)

LAB_CSV   = REPO / "analysis" / "live_lab_telemetry.csv"
SMOKE_CSV = REPO / "analysis" / "smoke" / "runs.csv"
GT_CSV    = REPO / "analysis" / "local_controller" / "ground_truth_session.csv"
SUMM_CSV  = REPO / "analysis" / "smoke" / "summary.csv"

# ── style ─────────────────────────────────────────────────────────────────────
BASELINE_C = "#4477AA"
MODEL_C    = "#EE6677"
ACCENT_C   = "#228833"
WARN_C     = "#CCBB44"
GREY       = "#BBBBBB"

plt.rcParams.update({
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 9,
    "axes.titlesize": 10,
    "legend.fontsize": 8,
    "grid.alpha": 0.3,
})

def save(fig, name):
    p = OUT / f"{name}.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved → {p.relative_to(REPO)}")

# ── csv loader → dict of column→np.array ─────────────────────────────────────
def load_csv(path, max_rows=None):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        rows = []
        for i, row in enumerate(reader):
            if max_rows and i >= max_rows:
                break
            rows.append(row)
    if not rows:
        return {}
    cols = rows[0].keys()
    data = {}
    for col in cols:
        vals = []
        for r in rows:
            v = r[col].strip()
            try:
                vals.append(float(v))
            except (ValueError, AttributeError):
                vals.append(float("nan"))
        data[col] = np.array(vals)
    return data

def rolling_mean(arr, w):
    result = np.full_like(arr, float("nan"))
    half = w // 2
    for i in range(len(arr)):
        lo, hi = max(0, i - half), min(len(arr), i + half + 1)
        seg = arr[lo:hi]
        valid = seg[np.isfinite(seg)]
        if len(valid) > 0:
            result[i] = valid.mean()
    return result

def nan_mean(arr):
    v = arr[np.isfinite(arr)]
    return float(v.mean()) if len(v) > 0 else float("nan")

def nan_std(arr):
    v = arr[np.isfinite(arr)]
    return float(v.std()) if len(v) > 0 else float("nan")

# ── load data ─────────────────────────────────────────────────────────────────
print("Loading data …")
lab   = load_csv(LAB_CSV)
smoke = load_csv(SMOKE_CSV)
summ  = load_csv(SUMM_CSV)
print("  Loading ground truth (large file, first 10000 rows) …")
gt    = load_csv(GT_CSV, max_rows=10000)

# flat terrain only from smoke
flat_mask = np.array([True] * len(smoke.get("cmd_vx", [])))  # all rows are flat
# (the CSV has only flat terrain rows based on the data)

# ── actuator constants ─────────────────────────────────────────────────────────
WHEEL_R     = 0.086
V_MAX_WHEEL = 40 * WHEEL_R   # 3.44 m/s
V_NL_WHEEL  = 45 * WHEEL_R   # 3.87 m/s
POLICY_HZ   = 50.0
SIM_HZ      = 200.0

print("All data loaded.")

# ═══════════════════════════════════════════════════════════════════════════════
# FIG 1 – ACTUATOR TORQUE-SPEED CURVES
# ═══════════════════════════════════════════════════════════════════════════════
print("Fig 01 – Actuator torque-speed curves …")
JOINTS = [
    ("Hip",   40.0, 19.0315, 40.0),
    ("Thigh", 40.0, 19.0315, 40.0),
    ("Calf",  80.0,  9.5157, 80.0),
    ("Wheel", 14.0, 45.0,    14.0),
]
fig, axes = plt.subplots(1, 4, figsize=(14, 4))
for ax, (jname, sat, v_nl, eff) in zip(axes, JOINTS):
    v = np.linspace(0, v_nl * 1.1, 300)
    tau_max = np.minimum(sat * (1.0 - v / v_nl), eff)
    tau_max = np.maximum(tau_max, 0.0)
    tau_min = np.maximum(sat * (-1.0 - v / v_nl), -eff)
    ax.fill_between(v, tau_min, tau_max, alpha=0.15, color=BASELINE_C)
    ax.plot(v, tau_max, color=BASELINE_C, lw=2, label="Drive limit")
    ax.plot(v, tau_min, color=MODEL_C,    lw=2, ls="--", label="Brake limit")
    ax.axvline(v_nl, color=WARN_C, ls=":", lw=1.5, label=f"v_nl={v_nl:.1f}")
    ax.axhline(0, color="k", lw=0.5)
    ax.axhline(eff,  color=GREY, ls="--", lw=0.8)
    ax.axhline(-eff, color=GREY, ls="--", lw=0.8)
    ax.set_title(f"{jname}\nsat={sat:.0f} N·m  v_nl={v_nl:.2f} rad/s")
    ax.set_xlabel("Joint velocity (rad/s)")
    ax.set_ylabel("Torque (N·m)")
    ax.legend(fontsize=7)
    ax.grid(True)
fig.suptitle("Fig 1 – Actuator Torque-Speed Envelope (DC Motor Model, all joint types)", fontweight="bold")
fig.tight_layout()
save(fig, "01_actuator_torque_speed")

# ═══════════════════════════════════════════════════════════════════════════════
# FIG 2 – ACTUATOR ACTION RANGE
# ═══════════════════════════════════════════════════════════════════════════════
print("Fig 02 – Actuator action range …")
labels = ["hip (×4)", "thigh front (×2)", "thigh rear (×2)",
          "calf front (×2)", "calf rear (×2)", "wheel vel (×4)"]
scales = [0.125, 0.25, 0.25, 0.25, 0.25, 5.0]
clip   = 100.0
mins_  = [-s * clip for s in scales]; mins_[-1] = -45.0
maxs_  = [ s * clip for s in scales]; maxs_[-1] =  45.0

fig, ax = plt.subplots(figsize=(9, 5))
y = np.arange(len(labels))
for i, (lo, hi, lbl) in enumerate(zip(mins_, maxs_, labels)):
    ax.barh(i, hi - lo, left=lo, color=BASELINE_C, alpha=0.7, height=0.5)
    ax.text(hi + 0.3, i, f"{hi:+.2f}", va="center", fontsize=8)
ax.set_yticks(y); ax.set_yticklabels(labels)
ax.axvline(0, color="k", lw=0.8)
ax.set_xlabel("Δ from default (rad) / wheel (rad/s)")
ax.set_title("Fig 2 – Actuator Action Range (scale×±100 raw clip; wheel ±45 rad/s hard clip)", fontweight="bold")
ax.grid(True, axis="x")
fig.tight_layout()
save(fig, "02_actuator_range")

# ═══════════════════════════════════════════════════════════════════════════════
# FIG 3 – ACTUATOR TORQUE TIMESERIES (live lab)
# ═══════════════════════════════════════════════════════════════════════════════
print("Fig 03 – Actuator torque timeseries …")
t = lab["t"]
fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
cols   = ["tau_hip", "tau_thigh", "tau_calf", "tau_wheel"]
limits = [40, 40, 80, 14]
for ax, col, lim in zip(axes, cols, limits):
    ax.plot(t, lab[col], color=BASELINE_C, lw=1, label=col)
    ax.axhline( lim, color=WARN_C, ls="--", lw=1.2)
    ax.axhline(-lim, color=WARN_C, ls="--", lw=1.2, label=f"±{lim} N·m limit")
    ax.fill_between(t, -lim, lim, alpha=0.05, color=ACCENT_C)
    ax.set_ylabel(f"{col} (N·m)")
    ax.legend(fontsize=7, loc="upper right")
    ax.grid(True)
axes[-1].set_xlabel("Time (s)")
fig.suptitle("Fig 3 – Actuator Torques (Live Lab, flat, vx=1 m/s cmd)\nBaseline model — mean torque per joint type", fontweight="bold")
fig.tight_layout()
save(fig, "03_actuator_torque")

# ═══════════════════════════════════════════════════════════════════════════════
# FIG 4 – ACTUATOR DRIFT (tau_rms over session)
# ═══════════════════════════════════════════════════════════════════════════════
print("Fig 04 – Actuator torque RMS drift …")
gt_t   = gt["time_s"]
tau_r  = gt["tau_rms_Nm"]
tau_sm = rolling_mean(tau_r, 100)   # ~0.5 s at 200 Hz

smoke_tau = nan_mean(smoke["leg_tau_mean"])

fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(gt_t, tau_r,  color=BASELINE_C, lw=0.5, alpha=0.35, label="Raw τ RMS (N·m)")
ax.plot(gt_t, tau_sm, color=MODEL_C,    lw=2,   label="Smoothed (100-step window)")
ax.axhline(smoke_tau, color=ACCENT_C,  ls="--", lw=1.5, label=f"Smoke eval leg mean = {smoke_tau:.2f} N·m")
ax.set_xlabel("Time (s)"); ax.set_ylabel("τ RMS (N·m)")
ax.set_title("Fig 4 – Actuator Torque RMS Drift (Ground Truth Session, vx=1 m/s, flat)", fontweight="bold")
ax.legend(); ax.grid(True)
fig.tight_layout()
save(fig, "04_actuator_drift")

# ═══════════════════════════════════════════════════════════════════════════════
# FIG 5 – WHEEL DEVIATION AFFECTING JOINT POSITIONS
# ═══════════════════════════════════════════════════════════════════════════════
print("Fig 05 – Wheel deviation & joint demand …")
fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
axes[0].plot(gt_t, gt["gt_vy"], color=BASELINE_C, lw=0.8, label="gt_vy (lateral slip, m/s)")
axes[0].axhline(0, color="k", lw=0.5)
axes[0].fill_between(gt_t, gt["gt_vy"], 0, alpha=0.2, color=BASELINE_C)
axes[0].set_ylabel("Lateral vel (m/s)")
axes[0].set_title("Wheel lateral deviation (gt_vy, cmd_vy=0)")
axes[0].legend(); axes[0].grid(True)

axes[1].plot(gt_t, gt["roll_deg"], color=MODEL_C, lw=0.8, label="Roll (°) — hip correction demand")
axes[1].axhline(0, color="k", lw=0.5)
axes[1].fill_between(gt_t, gt["roll_deg"], 0, alpha=0.2, color=MODEL_C)
axes[1].set_ylabel("Roll (°)"); axes[1].set_xlabel("Time (s)")
axes[1].set_title("IMU roll → hip joint correction demand")
axes[1].legend(); axes[1].grid(True)

fig.suptitle("Fig 5 – Wheel Lateral Deviation & Resulting Joint Demand\nBaseline model — ground truth session (vx=1 m/s, flat, cmd_vy=0)", fontweight="bold")
fig.tight_layout()
save(fig, "05_wheel_deviation_joint")

# ═══════════════════════════════════════════════════════════════════════════════
# FIG 6 – SENSOR DATA LATENCY DIAGRAM
# ═══════════════════════════════════════════════════════════════════════════════
print("Fig 06 – Sensor latency model …")
fig, ax = plt.subplots(figsize=(10, 4))
sim_dt = 0.005; pol_dt = 0.020
t_end  = 0.10
t_sim  = np.arange(0, t_end + sim_dt, sim_dt)
t_pol  = np.arange(0, t_end + pol_dt, pol_dt)
ax.vlines(t_sim, 0.57, 0.65, color=BASELINE_C, lw=2.5, label=f"Sim step {sim_dt*1000:.0f} ms (200 Hz)")
ax.vlines(t_pol, 0.35, 0.50, color=MODEL_C,    lw=4,   label=f"Policy step {pol_dt*1000:.0f} ms (50 Hz)")
ax.annotate("", xy=(pol_dt, 0.52), xytext=(0, 0.52),
            arrowprops=dict(arrowstyle="<->", color=ACCENT_C, lw=2))
ax.text(pol_dt/2, 0.545, "decimation=4 × 5 ms = 20 ms policy_dt",
        ha="center", fontsize=9, color=ACCENT_C)
noise_items = [
    (0.22, "±0.2 rad/s ang_vel noise (IMU)", WARN_C),
    (0.15, "±0.05 grav noise",               WARN_C),
    (0.08, "±0.01 rad joint_pos noise",      BASELINE_C),
    (0.01, "±0.50 rad/s joint_vel noise",    BASELINE_C),
]
for y_n, lbl, c in noise_items:
    ax.barh(y_n, 0.015, left=0, color=c, alpha=0.5, height=0.04)
    ax.text(0.017, y_n + 0.005, lbl, fontsize=8)
ax.set_xlim(-0.005, 0.11); ax.set_ylim(0, 0.75)
ax.set_yticks([0.4, 0.6]); ax.set_yticklabels(["Policy loop", "Sim loop"])
ax.set_xlabel("Time (s)")
ax.set_title("Fig 6 – Sensor Latency & Observation Noise Budget (from deploy.yaml)", fontweight="bold")
ax.legend(loc="upper right"); ax.grid(True, axis="x")
fig.tight_layout()
save(fig, "06_sensor_latency")

# ═══════════════════════════════════════════════════════════════════════════════
# FIG 7 – POLICY RATE vs SIM RATE
# ═══════════════════════════════════════════════════════════════════════════════
print("Fig 07 – Policy vs simulation rate …")
fig, ax = plt.subplots(figsize=(8, 4))
cats   = ["MuJoCo sim\n200 Hz / 5 ms", "Policy inference\n50 Hz / 20 ms",
          "Spec IMU\n~400 Hz", "Spec encoder\n~400 Hz"]
rates  = [200, 50, 400, 400]
colors = [BASELINE_C, MODEL_C, ACCENT_C, WARN_C]
bars   = ax.barh(cats, rates, color=colors, alpha=0.8)
for bar, val in zip(bars, rates):
    ax.text(val + 3, bar.get_y() + bar.get_height()/2, f"{val} Hz", va="center", fontweight="bold")
ax.set_xlabel("Rate (Hz)")
ax.set_title("Fig 7 – Policy Rate vs Simulation Rate\n(deploy.yaml: policy_dt=0.02 s, sim_dt=0.005 s, decimation=4)", fontweight="bold")
ax.set_xlim(0, 480); ax.grid(True, axis="x")
fig.tight_layout()
save(fig, "07_policy_sim_rate")

# ═══════════════════════════════════════════════════════════════════════════════
# FIG 8 – WHEEL SLIP
# ═══════════════════════════════════════════════════════════════════════════════
print("Fig 08 – Wheel slip …")
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(gt_t, np.abs(gt["gt_vy"]) * 1000, color=BASELINE_C, lw=0.8, label="|gt_vy| (mm/s)")
axes[0].set_xlabel("Time (s)"); axes[0].set_ylabel("|Lateral vel| (mm/s)")
axes[0].set_title("Lateral slip proxy (gt_vy, cmd_vy=0)")
axes[0].grid(True); axes[0].legend()

cmd_vx_s = smoke["cmd_vx"]
slips_s   = smoke["wheel_slip_mean"]
axes[1].bar([f"vx={v:.1f}" for v in cmd_vx_s], slips_s * 100, color=BASELINE_C, alpha=0.8)
axes[1].set_xlabel("cmd_vx"); axes[1].set_ylabel("Wheel slip (%)")
axes[1].set_title("Wheel slip mean (smoke eval, flat)"); axes[1].grid(True, axis="y")

fig.suptitle("Fig 8 – Wheel Slip\nBaseline model — GT session (timeseries) + smoke eval (bar)", fontweight="bold")
fig.tight_layout()
save(fig, "08_slip")

# ═══════════════════════════════════════════════════════════════════════════════
# FIG 9 – VMAX
# ═══════════════════════════════════════════════════════════════════════════════
print("Fig 09 – Vmax …")
vx_cmd  = smoke["cmd_vx"]
vx_meas = np.abs(smoke["vx_mean"])
err_rms = smoke["vx_err_rms"]

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot([-1.1, 1.1], [1.1, 1.1], "k--", lw=0.5, alpha=0.2)  # just frame ref
ax.plot([0, 1.1], [0, 1.1], "k--", lw=1, alpha=0.5, label="Ideal tracking")
ax.scatter(np.abs(vx_cmd), vx_meas, color=BASELINE_C, s=100, zorder=5, label="Baseline (smoke)")
for c, m, e in zip(vx_cmd, vx_meas, err_rms):
    ax.annotate(f"err={e:.4f}", (abs(c), m), textcoords="offset points", xytext=(6, -12),
                fontsize=8, color=BASELINE_C)
ax.axhline(V_MAX_WHEEL, color=WARN_C,  ls="--", lw=1.5, label=f"Wheel Vmax {V_MAX_WHEEL:.2f} m/s (40 rad/s)")
ax.axhline(V_NL_WHEEL,  color=MODEL_C, ls=":",  lw=1.2, label=f"No-load {V_NL_WHEEL:.2f} m/s (trap!)")
ax.set_xlabel("|cmd_vx| (m/s)"); ax.set_ylabel("Measured |vx| (m/s)")
ax.set_title("Fig 9 – Vmax: Commanded vs Measured Speed\nBaseline model — smoke eval, flat terrain", fontweight="bold")
ax.legend(); ax.grid(True)
fig.tight_layout()
save(fig, "09_vmax")

# ═══════════════════════════════════════════════════════════════════════════════
# FIG 10 – JOINT POSITION ENVELOPE
# ═══════════════════════════════════════════════════════════════════════════════
print("Fig 10 – Joint position envelope …")
jnames   = ["FL_hip","FL_thigh","FL_calf","FR_hip","FR_thigh","FR_calf",
            "RL_hip","RL_thigh","RL_calf","RR_hip","RR_thigh","RR_calf"]
jdef     = [0.0, 0.65, -1.44,  0.0, 0.65, -1.44,
            0.0, 0.87, -1.375, 0.0, 0.87, -1.375]
jscale   = [0.125, 0.25, 0.25] * 4
jlo      = [d - 100*s for d, s in zip(jdef, jscale)]
jhi      = [d + 100*s for d, s in zip(jdef, jscale)]

fig, ax = plt.subplots(figsize=(13, 5))
y = np.arange(len(jnames))
ax.barh(y, [hi-lo for lo, hi in zip(jlo, jhi)],
        left=jlo, color=BASELINE_C, alpha=0.3, height=0.5, label="Action envelope (±scale×100)")
ax.scatter(jdef, y, color=MODEL_C, s=70, zorder=5, label="Default joint pos")
ax.set_yticks(y); ax.set_yticklabels(jnames, fontsize=8)
ax.set_xlabel("Joint angle (rad)")
ax.axvline(0, color="k", lw=0.7)
ax.set_title("Fig 10 – Joint Position Envelope (deploy.yaml defaults + action range)", fontweight="bold")
ax.legend(); ax.grid(True, axis="x")
fig.tight_layout()
save(fig, "10_joint_position_envelope")

# ═══════════════════════════════════════════════════════════════════════════════
# FIG 11 – ACCELERATION
# ═══════════════════════════════════════════════════════════════════════════════
print("Fig 11 – Acceleration …")
dt_gt    = np.diff(gt_t, prepend=gt_t[0])
dt_gt    = np.where(dt_gt > 1e-6, dt_gt, 1e-6)
accel    = np.gradient(gt["gt_vx"], gt_t)
accel_sm = rolling_mean(accel, 40)

fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(gt_t, accel,    color=BASELINE_C, lw=0.5, alpha=0.4, label="Raw accel (m/s²)")
ax.plot(gt_t, accel_sm, color=MODEL_C,    lw=2,   label="Smoothed (40-step window)")
ax.axhline(0, color="k", lw=0.7)
ax.set_xlabel("Time (s)"); ax.set_ylabel("Acceleration (m/s²)")
ax.set_title("Fig 11 – Longitudinal Acceleration Profile\nBaseline model — ground truth session, vx=1 m/s cmd", fontweight="bold")
ax.legend(); ax.grid(True)
fig.tight_layout()
save(fig, "11_acceleration")

# ═══════════════════════════════════════════════════════════════════════════════
# FIG 12 – JERK
# ═══════════════════════════════════════════════════════════════════════════════
print("Fig 12 – Jerk …")
jerk    = np.gradient(accel_sm, gt_t)
jerk_sm = rolling_mean(jerk, 40)

fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(gt_t, jerk,    color=BASELINE_C, lw=0.5, alpha=0.3, label="Raw jerk (m/s³)")
ax.plot(gt_t, jerk_sm, color=MODEL_C,    lw=2,   label="Smoothed jerk")
ax.axhline(0, color="k", lw=0.7)
ax.set_xlabel("Time (s)"); ax.set_ylabel("Jerk (m/s³)")
ax.set_title("Fig 12 – Longitudinal Jerk (high jerk = instability indicator)\nBaseline model — ground truth session", fontweight="bold")
ax.legend(); ax.grid(True)
fig.tight_layout()
save(fig, "12_jerk")

# ═══════════════════════════════════════════════════════════════════════════════
# FIG 13 – VELOCITY DEVIATION
# ═══════════════════════════════════════════════════════════════════════════════
print("Fig 13 – Velocity deviation …")
t_lab   = lab["t"]
dev_lab = lab["cmd_vx"] - lab["gt_vx"]
cum_err = np.cumsum(dev_lab) * 0.02

fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
axes[0].plot(t_lab, lab["cmd_vx"], "k--", lw=1.5, label="cmd_vx")
axes[0].plot(t_lab, lab["gt_vx"],  color=BASELINE_C, lw=1.5, label="gt_vx (live lab)")
n = min(len(t_lab), len(gt_t))
axes[0].plot(gt_t[:n], gt["gt_vx"][:n], color=MODEL_C, lw=1.5, ls="--", label="gt_vx (GT session)")
axes[0].set_ylabel("vx (m/s)"); axes[0].legend(fontsize=7); axes[0].grid(True)

axes[1].plot(t_lab, dev_lab, color=BASELINE_C, lw=1, label="vx error (live lab)")
axes[1].axhline(0, color="k", lw=0.7)
axes[1].fill_between(t_lab, dev_lab, 0, alpha=0.2, color=BASELINE_C)
axes[1].set_ylabel("vx error (m/s)"); axes[1].legend(fontsize=7); axes[1].grid(True)

axes[2].plot(t_lab, cum_err, color=MODEL_C, lw=1.5, label="Cumulative error (m)")
axes[2].axhline(0, color="k", lw=0.7)
axes[2].set_xlabel("Time (s)"); axes[2].set_ylabel("Cum. error (m)")
axes[2].legend(fontsize=7); axes[2].grid(True)

fig.suptitle("Fig 13 – Velocity Deviation: cmd vs Ground Truth\nBaseline model — flat terrain, vx=1 m/s cmd", fontweight="bold")
fig.tight_layout()
save(fig, "13_velocity_deviation")

# ═══════════════════════════════════════════════════════════════════════════════
# FIG 14 – CONVERGENCE
# ═══════════════════════════════════════════════════════════════════════════════
print("Fig 14 – Convergence …")
cmd_target = 1.0; thresh = 0.95 * cmd_target
gt_vx_arr  = gt["gt_vx"]
idx_settle = np.argmax(gt_vx_arr >= thresh)
settle_t   = float(gt_t[idx_settle]) if gt_vx_arr[idx_settle] >= thresh else float("nan")

ss_mask  = gt_t > (settle_t + 0.5) if not math.isnan(settle_t) else np.zeros(len(gt_t), dtype=bool)
ss_mean  = nan_mean(gt_vx_arr[ss_mask])
ss_std   = nan_std(gt_vx_arr[ss_mask])

fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(gt_t, gt_vx_arr, color=BASELINE_C, lw=1.2, label="gt_vx (m/s)")
ax.axhline(cmd_target, color="k",      ls="--", lw=1.2, label=f"cmd = {cmd_target}")
ax.axhline(thresh,     color=WARN_C,   ls=":",  lw=1.2, label=f"95% = {thresh:.2f}")
if not math.isnan(ss_mean):
    ax.axhline(ss_mean, color=ACCENT_C, ls="-.", lw=1.5, label=f"SS mean = {ss_mean:.4f}")
    ax.fill_between(gt_t, ss_mean - ss_std, ss_mean + ss_std,
                    where=ss_mask, alpha=0.15, color=ACCENT_C, label=f"SS ±1σ = {ss_std:.5f}")
if not math.isnan(settle_t):
    ax.axvline(settle_t, color=MODEL_C, lw=2, label=f"Settle = {settle_t:.3f} s")
ax.set_xlabel("Time (s)"); ax.set_ylabel("vx (m/s)")
ax.set_title("Fig 14 – Velocity Convergence\nBaseline model — GT session, cmd_vx=1.0 m/s", fontweight="bold")
ax.legend(fontsize=7); ax.grid(True)
fig.tight_layout()
save(fig, "14_convergence")

# ═══════════════════════════════════════════════════════════════════════════════
# FIG 15 – TERRAIN COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════
print("Fig 15 – Terrain comparison …")
terrains = ["flat\n(smoke eval)", "uneven/steps\n(NOT EVAL.)", "stairs 10cm\n(NOT EVAL.)"]
vx_err   = [nan_mean(smoke["vx_err_rms"]),    float("nan"), float("nan")]
cot_vals = [nan_mean(smoke["cot"]),             float("nan"), float("nan")]
slip_v   = [nan_mean(smoke["wheel_slip_mean"]), float("nan"), float("nan")]

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, (title, vals, col) in zip(axes,
    [("vx err RMS (m/s)", vx_err, BASELINE_C),
     ("Cost of Transport", cot_vals, MODEL_C),
     ("Wheel slip mean", slip_v, ACCENT_C)]):
    bar_c = [col if not math.isnan(v) else GREY for v in vals]
    vplot  = [v if not math.isnan(v) else 0 for v in vals]
    bars   = ax.bar(terrains, vplot, color=bar_c, alpha=0.8)
    for bar, v in zip(bars, vals):
        lbl = f"{v:.4f}" if not math.isnan(v) else "N/A"
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() * 1.05 if not math.isnan(v) else 0.005,
                lbl, ha="center", fontsize=9, fontweight="bold")
    ax.set_title(title); ax.grid(True, axis="y")
fig.suptitle("Fig 15 – Terrain Comparison (baseline: flat only; uneven/steps NOT evaluated)", fontweight="bold")
fig.tight_layout()
save(fig, "15_terrain_comparison")

# ═══════════════════════════════════════════════════════════════════════════════
# FIG 16 – Vmax PER COMMAND (MODEL_CARD eval table)
# ═══════════════════════════════════════════════════════════════════════════════
print("Fig 16 – Vmax per command …")
ev_cmd  = [-1.00, -0.50,  0.00,  0.50,  1.00]
ev_meas = [-0.912, -0.525, -0.013, 0.498, 0.976]
ev_err  = [0.088,  0.028,  0.013,  0.006, 0.024]
ev_ht   = [0.414,  0.406,  0.430,  0.398, 0.427]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].plot([-1.1, 1.1], [-1.1, 1.1], "k--", lw=1, alpha=0.4, label="Ideal")
axes[0].scatter(ev_cmd, ev_meas, color=BASELINE_C, s=100, zorder=5, label="Measured (baseline)")
for c, m, e in zip(ev_cmd, ev_meas, ev_err):
    axes[0].annotate(f"err={e:.3f}", (c, m), textcoords="offset points", xytext=(6, 5), fontsize=8)
axes[0].axhline(0, color="k", lw=0.5)
axes[0].set_xlabel("cmd_vx (m/s)"); axes[0].set_ylabel("meas_vx (m/s)")
axes[0].set_title("Vcommand vs Vmeasured (MODEL_CARD eval)")
axes[0].legend(); axes[0].grid(True)

axes[1].bar([f"{v:.1f}" for v in ev_cmd], ev_err, color=BASELINE_C, alpha=0.8)
axes[1].set_xlabel("cmd_vx (m/s)"); axes[1].set_ylabel("Tracking error RMS (m/s)")
axes[1].set_title("Tracking error per command"); axes[1].grid(True, axis="y")

fig.suptitle("Fig 16 – Vmax & Vcommand vs Ground Truth (MODEL_CARD.md eval, flat, 8 s per run)", fontweight="bold")
fig.tight_layout()
save(fig, "16_vmax_command_gt")

# ═══════════════════════════════════════════════════════════════════════════════
# FIG 17 – PUSH RECOVERY
# ═══════════════════════════════════════════════════════════════════════════════
print("Fig 17 – Push recovery …")
fig, axes = plt.subplots(2, 1, figsize=(11, 7))
axes[0].plot(t_lab, lab["push_N"], color=MODEL_C,    lw=2, label="Push force (N)")
axes[0].plot(t_lab, lab["gt_vx"], color=BASELINE_C, lw=1.5, label="gt_vx (m/s)")
axes[0].set_ylabel("Force (N) / vx (m/s)")
axes[0].set_title("Live lab session: push_N=0 throughout (no push test conducted)")
axes[0].legend(); axes[0].grid(True)

gt_push_mask = np.abs(gt.get("push_fy_N", np.zeros(len(gt_t)))) > 1.0
if gt_push_mask.any():
    axes[1].plot(gt_t, gt["push_fy_N"], color=MODEL_C,    lw=1.5, label="Push Fy (N)")
    axes[1].plot(gt_t, gt["gt_vx"],     color=BASELINE_C, lw=1,   label="gt_vx (m/s)")
else:
    axes[1].text(0.5, 0.5,
                 "No lateral push in ground_truth_session.csv (push_fy_N=0)\n"
                 "Push recovery NOT TESTED in available data.\n"
                 "Spec: 250 N lateral for 0.1 s",
                 transform=axes[1].transAxes, ha="center", va="center",
                 fontsize=12, color=MODEL_C,
                 bbox=dict(boxstyle="round", facecolor=WARN_C, alpha=0.4))
    axes[1].set_title("Push recovery: NOT TESTED")
axes[1].set_xlabel("Time (s)"); axes[1].legend(); axes[1].grid(True)
fig.suptitle("Fig 17 – Newton Push & Body Recovery\nBaseline model — push_N=0 in all sessions", fontweight="bold")
fig.tight_layout()
save(fig, "17_push_recovery")

# ═══════════════════════════════════════════════════════════════════════════════
# FIG 18 – PAYLOAD TEST
# ═══════════════════════════════════════════════════════════════════════════════
print("Fig 18 – Payload test …")
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(t_lab, lab["payload_kg"],             color=BASELINE_C, lw=2, label="Payload kg (live lab)")
ax.plot(gt_t[:len(t_lab)], gt["payload_kg"][:len(t_lab)],
        color=MODEL_C, lw=2, ls="--", label="Payload kg (GT session)")
ax.axhline(10, color=WARN_C, ls="--", lw=1.5, label="Spec min 10 kg")
ax.set_ylim(-0.5, 15)
ax.set_xlabel("Time (s)"); ax.set_ylabel("Payload (kg)")
ax.set_title("Fig 18 – Payload Test\nBaseline model — payload_kg=0 in all sessions (NOT TESTED)", fontweight="bold")
ax.legend(); ax.grid(True)
ax.text(0.5, 0.6,
        "PAYLOAD TEST NOT CONDUCTED\n(payload_kg = 0 in all available data)",
        transform=ax.transAxes, ha="center", va="center", fontsize=12, color=MODEL_C,
        bbox=dict(boxstyle="round", facecolor=WARN_C, alpha=0.4))
fig.tight_layout()
save(fig, "18_payload_test")

# ═══════════════════════════════════════════════════════════════════════════════
# FIG 19 – SUMMARY DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
print("Fig 19 – Summary dashboard …")
fig = plt.figure(figsize=(16, 10))
gs  = gridspec.GridSpec(3, 4, figure=fig, hspace=0.5, wspace=0.42)

ax_v = fig.add_subplot(gs[0, :2])
ax_v.plot(t_lab, lab["cmd_vx"], "k--", lw=1.5, label="cmd_vx")
ax_v.plot(t_lab, lab["gt_vx"],  color=BASELINE_C, lw=1.5, label="gt_vx (live lab)")
ax_v.set_ylabel("vx (m/s)"); ax_v.set_title("Velocity tracking")
ax_v.legend(fontsize=7); ax_v.grid(True)

ax_p = fig.add_subplot(gs[0, 2:])
ax_p.plot(t_lab, lab["power_W"], color=ACCENT_C, lw=0.8, label="Power (W)")
ax_p.axhline(nan_mean(smoke["power_mean"]), color=BASELINE_C, ls="--", lw=1.5,
             label=f"Smoke mean {nan_mean(smoke['power_mean']):.0f} W")
ax_p.set_ylabel("Power (W)"); ax_p.set_title("Power consumption")
ax_p.legend(fontsize=7); ax_p.grid(True)

ax_t = fig.add_subplot(gs[1, :2])
ax_t.plot(t_lab, lab["tau_calf"],  color=BASELINE_C, lw=0.8, label="Calf τ")
ax_t.plot(t_lab, lab["tau_thigh"], color=MODEL_C,    lw=0.8, label="Thigh τ")
ax_t.plot(t_lab, lab["tau_wheel"], color=ACCENT_C,   lw=0.8, label="Wheel τ")
ax_t.axhline(80, color=GREY, ls="--", lw=0.7, label="Calf limit 80 N·m")
ax_t.set_ylabel("Torque (N·m)"); ax_t.set_title("Actuator torques")
ax_t.legend(fontsize=7); ax_t.grid(True)

ax_r = fig.add_subplot(gs[1, 2:])
ax_r.plot(t_lab, lab["pitch_deg"], color=MODEL_C,    lw=0.8, label="Pitch (°)")
ax_r.plot(t_lab, lab["roll_deg"],  color=BASELINE_C, lw=0.8, label="Roll (°)")
ax_r.axhline(70, color=WARN_C, ls="--", lw=0.8); ax_r.axhline(-70, color=WARN_C, ls="--", lw=0.8)
ax_r.set_ylabel("Angle (°)"); ax_r.set_title("IMU pitch & roll (±70° = fall)")
ax_r.legend(fontsize=7); ax_r.grid(True)

ax_a = fig.add_subplot(gs[2, :2])
ax_a.plot(gt_t, accel_sm, color=BASELINE_C, lw=1.5, label="Smoothed accel (m/s²)")
ax_a.axhline(0, color="k", lw=0.5)
ax_a.set_xlabel("Time (s)"); ax_a.set_ylabel("Accel (m/s²)")
ax_a.set_title("Longitudinal acceleration"); ax_a.legend(fontsize=7); ax_a.grid(True)

ax_tbl = fig.add_subplot(gs[2, 2:])
ax_tbl.axis("off")
tbl_rows = [
    ["Metric",                  "Value"],
    ["vx err RMS (smoke)",      f"{nan_mean(smoke['vx_err_rms']):.4f} m/s"],
    ["track_lin_exp (smoke)",   f"{nan_mean(smoke['track_lin_exp']):.4f}"],
    ["CoT (smoke)",             f"{nan_mean(smoke['cot']):.4f}"],
    ["Alive fraction",          "1.00 (no falls)"],
    ["Settle time 95%",         f"{settle_t:.3f} s" if not math.isnan(settle_t) else "N/A"],
    ["SS vx mean / σ",          f"{ss_mean:.4f} / {ss_std:.5f} m/s"],
    ["Leg τ mean (smoke)",      f"{nan_mean(smoke['leg_tau_mean']):.3f} N·m"],
    ["Wheel τ mean (smoke)",    f"{nan_mean(smoke['wheel_tau_mean']):.3f} N·m"],
    ["Wheel slip (smoke)",      f"{nan_mean(smoke['wheel_slip_mean']):.4f}"],
    ["Vmax wheel-only",         f"{V_MAX_WHEEL:.3f} m/s"],
    ["Policy / Sim rate",       "50 Hz / 200 Hz"],
    ["Lateral tracking",        "NOT TRACKED (known limit)"],
    ["Push / Payload test",     "NOT CONDUCTED"],
    ["Terrain (steps/uneven)",  "NOT EVALUATED"],
]
tbl = ax_tbl.table(cellText=tbl_rows, loc="center", cellLoc="left")
tbl.auto_set_font_size(False); tbl.set_fontsize(7.5); tbl.scale(1, 1.05)
for (r, c), cell in tbl.get_celld().items():
    if r == 0: cell.set_facecolor("#2255AA"); cell.set_text_props(color="white", fontweight="bold")
    elif r % 2 == 0: cell.set_facecolor("#EEF4FF")
ax_tbl.set_title("Key Performance Summary", fontsize=8, fontweight="bold")

fig.suptitle("DHAV-Hy Baseline Model — Comprehensive Dashboard\n"
             "(All data from repo; baseline = example policy, 1040 iter, flat terrain only)",
             fontsize=12, fontweight="bold")
save(fig, "00_summary_dashboard")

# ═══════════════════════════════════════════════════════════════════════════════
# PRINT FULL METRIC SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("BASELINE METRICS (ALL FROM REPO DATA)")
print("="*70)

lab_ss_mask = lab["t"] > 1.0
lab_ss_vx   = lab["gt_vx"][lab_ss_mask]
lab_settle  = float(t_lab[np.argmax(lab["gt_vx"] >= 0.95)]) if (lab["gt_vx"] >= 0.95).any() else float("nan")

print(f"\n[LIVE LAB SESSION — flat, vx=1.0 m/s cmd, 50 Hz, {len(t_lab)} steps]")
print(f"  Settle time (95%):         {lab_settle:.3f} s")
print(f"  SS vx mean (t>1s):         {nan_mean(lab_ss_vx):.4f} m/s")
print(f"  SS vx σ:                   {nan_std(lab_ss_vx):.5f} m/s")
print(f"  Peak power:                {lab['power_W'].max():.1f} W")
print(f"  Mean SS power (t>1s):      {nan_mean(lab['power_W'][lab_ss_mask]):.1f} W")
print(f"  Calf τ peak:               {lab['tau_calf'].max():.2f} N·m  (limit=80)")
print(f"  Hip  τ peak:               {lab['tau_hip'].max():.2f} N·m  (limit=40)")
print(f"  Thigh τ peak:              {lab['tau_thigh'].max():.2f} N·m (limit=40)")
print(f"  Wheel τ peak:              {lab['tau_wheel'].max():.2f} N·m (limit=14)")
print(f"  Roll  RMS (t>1s):          {nan_std(lab['roll_deg'][lab_ss_mask]):.3f} °")
print(f"  Pitch RMS (t>1s):          {nan_std(lab['pitch_deg'][lab_ss_mask]):.3f} °")

print(f"\n[GROUND TRUTH SESSION — flat, vx=1.0 m/s cmd, 200 Hz, {len(gt_t)} rows (10k sample)]")
print(f"  Time range sampled:        0 – {gt_t[-1]:.2f} s")
print(f"  Settle time (95%):         {settle_t:.3f} s")
print(f"  SS vx mean:                {ss_mean:.4f} m/s")
print(f"  SS vx σ:                   {ss_std:.5f} m/s")
gt_ss   = {k: v[ss_mask] for k, v in gt.items()} if ss_mask.any() else gt
print(f"  SS τ RMS mean:             {nan_mean(gt_ss.get('tau_rms_Nm', np.array([float('nan')]))):.3f} N·m")
print(f"  SS power mean:             {nan_mean(gt_ss.get('power_W', np.array([float('nan')]))):.2f} W")
print(f"  Roll RMS:                  {nan_std(gt['roll_deg']):.4f} °")
print(f"  Pitch RMS:                 {nan_std(gt['pitch_deg']):.4f} °")
fin_accel = accel_sm[np.isfinite(accel_sm)]
fin_jerk  = jerk_sm[np.isfinite(jerk_sm)]
print(f"  Peak smoothed accel:       {np.abs(fin_accel).max():.3f} m/s²")
print(f"  Peak smoothed jerk:        {np.abs(fin_jerk).max():.3f} m/s³")
print(f"  Lateral slip RMS (gt_vy):  {nan_std(gt['gt_vy']):.5f} m/s")

print(f"\n[SMOKE EVAL — flat terrain, 3 commands (0, 0.5, 1.0 m/s)]")
for i in range(len(smoke.get("cmd_vx", []))):
    print(f"  cmd_vx={smoke['cmd_vx'][i]:+.1f}  "
          f"vx_err={smoke['vx_err_rms'][i]:.4f}  "
          f"CoT={smoke['cot'][i]:.4f}  "
          f"slip={smoke['wheel_slip_mean'][i]:.4f}  "
          f"alive={smoke['alive_frac'][i]:.0f}")
print(f"  Aggregate vx_err_rms:      {nan_mean(smoke['vx_err_rms']):.4f} m/s")
print(f"  Aggregate track_lin_exp:   {nan_mean(smoke['track_lin_exp']):.4f}")
print(f"  Aggregate CoT:             {nan_mean(smoke['cot']):.4f}")
print(f"  Leg τ mean:                {nan_mean(smoke['leg_tau_mean']):.3f} N·m")
print(f"  Wheel τ mean:              {nan_mean(smoke['wheel_tau_mean']):.3f} N·m")
print(f"  Pitch RMS:                 {nan_mean(smoke['pitch_rms']):.4f} rad")
print(f"  Height std:                {nan_mean(smoke['height_std']):.5f} m")

print(f"\n[MODEL_CARD.md EVAL TABLE — flat, 8 s runs, transient 2.5 s discarded]")
for c, m, e, h in zip(ev_cmd, ev_meas, ev_err, ev_ht):
    print(f"  cmd={c:+.2f}  meas={m:+.3f}  err={e:.3f}  height={h:.3f} m")
print(f"  Aggregate vx_err_rms:      0.031 m/s")
print(f"  track_lin_exp:             0.854")
print(f"  CoT:                       0.259")
print(f"  Falls:                     0 / 9")

print(f"\n[ACTUATOR ENVELOPE — from deploy.yaml]")
print(f"  Hip:   sat=40 N·m  v_nl=19.031 rad/s  eff=40 N·m  scale=0.125")
print(f"  Thigh: sat=40 N·m  v_nl=19.031 rad/s  eff=40 N·m  scale=0.25")
print(f"  Calf:  sat=80 N·m  v_nl=9.516  rad/s  eff=80 N·m  scale=0.25")
print(f"  Wheel: sat=14 N·m  v_nl=45.0   rad/s  eff=14 N·m  scale=5.0  clip=±45 rad/s")
print(f"  Vmax (wheel-only):         {V_MAX_WHEEL:.3f} m/s (40 rad/s × 0.086 m)")

print(f"\n[GAPS IN BASELINE (known, from MODEL_CARD.md)]")
print(f"  ✗ Lateral tracking:        NOT tracked")
print(f"  ✗ Yaw tracking:            NOT tracked")
print(f"  ✗ Steps/uneven terrain:    NOT evaluated")
print(f"  ✗ Push recovery 250 N:     NOT tested")
print(f"  ✗ Payload ≥10 kg:          NOT tested")
print(f"  ✗ Speed > 1.0 m/s:         NOT trained (curriculum ceiling)")
print(f"  ✗ Hardware validation:     Simulation only")

n_plots = len(list(OUT.glob("*.png")))
print(f"\n{'='*70}")
print(f"Generated {n_plots} plots → analysis/baseline_report/")
print("="*70)
