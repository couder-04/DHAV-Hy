import os
import sys
import math
import threading
import tkinter as tk
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import mujoco

# Force native desktop OpenGL window (GLFW) instead of headless EGL
os.environ.pop("MUJOCO_GL", None)

REPO = str(Path(__file__).resolve().parents[1])
os.chdir(REPO)
if REPO not in sys.path:
    sys.path.insert(0, REPO)
if f"{REPO}/scripts" not in sys.path:
    sys.path.insert(0, f"{REPO}/scripts")

import eval_policy_dhav1w as ep

NOMINAL_MASS = 22.914
GRAVITY = 9.81
WHEEL_RADIUS = 0.086

STATE = {
    "cmd_vx": 1.5,
    "cmd_vy": 0.0,
    "cmd_wz": 0.0,
    "payload_kg": 0.0,
    "com_offset_z_m": 0.0,
    "push_force_N": 250.0,     # Benchmark standard: 250N for 0.10s = 1.1 m/s lateral kick on 22.9kg
    "push_dur_s": 0.10,
    "push_until_t": -1.0,
    "push_dir": 1.0,
    "reset_requested": False,
    "running": True,
    "sim_t": 0.0,
    "gt_vx": 0.0,
    "gt_vy": 0.0,
    "gt_wz": 0.0,
    "gt_2d": 0.0,
    "peak_2d": 0.0,
    "dist_x": 0.0,
    "gt_z": 0.44,
    "climb_dz": 0.0,
    "max_climb_dz": 0.0,
    "roll_deg": 0.0,
    "pitch_deg": 0.0,
    "leg_skate_rad_s": 0.0,
    "wheel_rad_s": 0.0,
    "tau_rms": 0.0,
    "power_W": 0.0,
    "cot": 0.0,
    "t_100m": None,
    "hook_hits": 0,
}


def start_gui():
    root = tk.Tk()
    root.title("DHAV-1W 10,000-Iter Controller (Skating + Stairs + 100m Dash)")
    root.geometry("540x740")
    root.configure(bg="#12161f")

    hud_var = tk.StringVar(value="Initializing 3D MuJoCo Viewer...")
    hud_lbl = tk.Label(
        root, textvariable=hud_var, justify="left",
        bg="#0a0d14", fg="#00ffcc", font=("Consolas", 10, "bold"),
        padx=10, pady=10, relief="sunken"
    )
    hud_lbl.pack(fill="x", padx=12, pady=8)

    def add_slider(title, key, low, high, step):
        frame = tk.Frame(root, bg="#12161f")
        frame.pack(fill="x", padx=14, pady=2)
        tk.Label(frame, text=title, bg="#12161f", fg="#ffffff", font=("Arial", 9, "bold")).pack(anchor="w")
        scale = tk.Scale(
            frame, from_=low, to=high, resolution=step, orient="horizontal",
            bg="#1e2533", fg="#00ffcc", troughcolor="#0a0d14", highlightthickness=0,
            command=lambda v: STATE.update({key: float(v)})
        )
        scale.set(STATE[key])
        scale.pack(fill="x")
        return scale

    s_vx = add_slider("1. Commanded Forward Speed v_x (m/s) [-1.5 to 4.5]:", "cmd_vx", -1.5, 4.5, 0.05)
    s_vy = add_slider("2. Commanded Lateral Speed v_y (m/s) [-1.0 to 1.0]:", "cmd_vy", -1.0, 1.0, 0.05)
    s_wz = add_slider("3. Commanded Yaw Turn Rate w_z (rad/s) [-1.5 to 1.5]:", "cmd_wz", -1.5, 1.5, 0.05)
    s_pl = add_slider("4. Dynamic Payload Mass on Trunk (kg) [0 to 20 kg]:", "payload_kg", 0.0, 20.0, 0.5)
    s_pf = add_slider("5. Lateral Push Force (Newtons) [50 to 350 N]:", "push_force_N", 50.0, 350.0, 10.0)
    s_pd = add_slider("6. Push Impulse Duration (seconds) [0.05 to 0.35 s]:", "push_dur_s", 0.05, 0.35, 0.05)

    def set_preset(vx_val, vy_val=0.0, wz_val=0.0, pl_val=None):
        s_vx.set(vx_val)
        s_vy.set(vy_val)
        s_wz.set(wz_val)
        STATE.update({"cmd_vx": float(vx_val), "cmd_vy": float(vy_val), "cmd_wz": float(wz_val)})
        if pl_val is not None:
            s_pl.set(pl_val)
            STATE["payload_kg"] = float(pl_val)

    preset_frame = tk.LabelFrame(root, text="1-Click Benchmark Presets", bg="#12161f", fg="#f1c40f", font=("Arial", 9, "bold"))
    preset_frame.pack(fill="x", padx=14, pady=6)

    tk.Button(
        preset_frame, text="100m DASH SPRINT (4.2 m/s)", bg="#27ae60", fg="white",
        font=("Arial", 9, "bold"), command=lambda: set_preset(4.2, 0.0, 0.0)
    ).grid(row=0, column=0, padx=5, pady=4, sticky="ew")

    tk.Button(
        preset_frame, text="STAIR CLIMB SPEED (1.4 m/s)", bg="#e67e22", fg="white",
        font=("Arial", 9, "bold"), command=lambda: set_preset(1.4, 0.0, 0.0)
    ).grid(row=0, column=1, padx=5, pady=4, sticky="ew")

    tk.Button(
        preset_frame, text="DROP +10kg PAYLOAD (+14cm CoM)", bg="#d35400", fg="white",
        font=("Arial", 9, "bold"), command=lambda: (s_pl.set(10.0), STATE.update({"payload_kg": 10.0, "com_offset_z_m": 0.14}))
    ).grid(row=1, column=0, padx=5, pady=4, sticky="ew")

    tk.Button(
        preset_frame, text="STAND STILL (0.0 m/s)", bg="#2980b9", fg="white",
        font=("Arial", 9, "bold"), command=lambda: set_preset(0.0, 0.0, 0.0, 0.0)
    ).grid(row=1, column=1, padx=5, pady=4, sticky="ew")

    push_frame = tk.Frame(root, bg="#12161f")
    push_frame.pack(pady=4)

    def fire_push(direction):
        STATE["push_dir"] = float(direction)
        STATE["push_until_t"] = STATE["sim_t"] + STATE["push_dur_s"]

    tk.Button(
        push_frame, text="SHOVE LEFT (+Push N)", bg="#c0392b", fg="white",
        font=("Arial", 10, "bold"), padx=8, pady=4, command=lambda: fire_push(1.0)
    ).grid(row=0, column=0, padx=4)

    tk.Button(
        push_frame, text="SHOVE RIGHT (-Push N)", bg="#e74c3c", fg="white",
        font=("Arial", 10, "bold"), padx=8, pady=4, command=lambda: fire_push(-1.0)
    ).grid(row=0, column=1, padx=4)

    tk.Button(
        push_frame, text="RESET POSE", bg="#8e44ad", fg="white",
        font=("Arial", 10, "bold"), padx=8, pady=4, command=lambda: STATE.update({"reset_requested": True})
    ).grid(row=0, column=2, padx=4)

    def finish_and_plot():
        STATE["running"] = False
        root.destroy()

    tk.Button(
        root, text="FINISH & GENERATE 4-PANEL BENCHMARK PLOTS", bg="#16a085", fg="white",
        font=("Arial", 11, "bold"), pady=7, command=finish_and_plot
    ).pack(fill="x", padx=14, pady=8)

    def refresh_hud():
        if not STATE["running"]:
            root.destroy()
            return
        evx = STATE["gt_vx"] - STATE["cmd_vx"]
        evy = STATE["gt_vy"] - STATE["cmd_vy"]
        ewz = STATE["gt_wz"] - STATE["cmd_wz"]
        shove_str = f"SHOVING ({STATE['push_dir']*STATE['push_force_N']:+.0f}N)!" if STATE["sim_t"] <= STATE["push_until_t"] else "Nominal"
        t100_str = f"{STATE['t_100m']:.2f}s!" if STATE["t_100m"] else f"In Progress ({STATE['dist_x']:.1f}m / 100m)"
        hud_var.set(
            f"TIME: {STATE['sim_t']:6.2f}s | 50Hz Overrides: {STATE['hook_hits']} | {shove_str}\n"
            f"----------------------------------------------------------\n"
            f"AXIS      COMMANDED      GROUND TRUTH     ERROR\n"
            f"v_x :   {STATE['cmd_vx']:+6.2f} m/s     {STATE['gt_vx']:+6.2f} m/s    {evx:+6.2f}\n"
            f"v_y :   {STATE['cmd_vy']:+6.2f} m/s     {STATE['gt_vy']:+6.2f} m/s    {evy:+6.2f}\n"
            f"w_z :   {STATE['cmd_wz']:+6.2f} rad/s   {STATE['gt_wz']:+6.2f} rad/s  {ewz:+6.2f}\n"
            f"----------------------------------------------------------\n"
            f"2D Ground Speed : {STATE['gt_2d']:5.2f} m/s ({STATE['gt_2d']*3.6:5.1f} km/h) | Peak: {STATE['peak_2d']:4.2f} m/s\n"
            f"100m Dash Split : {t100_str}\n"
            f"Stair Elevation : z={STATE['gt_z']:5.3f}m | Climb dZ={STATE['climb_dz']:+5.3f}m (Max {STATE['max_climb_dz']:+5.3f}m)\n"
            f"Leg Skate Swing : {STATE['leg_skate_rad_s']:5.2f} rad/s | Wheel Speed: {STATE['wheel_rad_s']:5.1f} rad/s\n"
            f"Roll / Pitch    : {STATE['roll_deg']:+5.1f} deg / {STATE['pitch_deg']:+5.1f} deg | Payload: +{STATE['payload_kg']:.1f}kg\n"
            f"Torque RMS      : {STATE['tau_rms']:5.2f} Nm  | Power: {STATE['power_W']:5.0f} W | CoT: {STATE['cot']:.3f}"
        )
        root.after(30, refresh_hud)

    root.after(30, refresh_hud)
    root.mainloop()


def quat_to_rpy(q):
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    roll = float(np.degrees(np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))))
    pitch = float(np.degrees(np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))))
    yaw = float(np.degrees(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))))
    return roll, pitch, yaw


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/model_10000.pt"
    if not os.path.exists(ckpt):
        print(f"WARNING: {ckpt} not found! Falling back to submission/final.pt")
        ckpt = "submission/final.pt"
    terrain = sys.argv[2] if len(sys.argv) > 2 else "uneven"
    print(f"=== Launching 10,000-Iteration Controller | Policy: {ckpt} | Terrain: {terrain} ===")

    init_vx, init_vy, init_wz = 1.134567, 0.012345, -0.012345
    gui_thread = threading.Thread(target=start_gui, daemon=True)
    gui_thread.start()

    # Calibrate and override the exact command slots inside the 360-dim Actor input at 50 Hz
    cmd_indices = {"vx": [], "vy": [], "wz": [], "svx": 1.0, "svy": 1.0, "swz": 1.0, "calibrated": False}
    orig_linear_forward = torch.nn.Linear.forward

    def hooked_linear_forward(self, x):
        if isinstance(x, torch.Tensor) and x.shape[-1] == 360 and self.in_features == 360:
            flat = x.detach().cpu().view(-1).numpy()
            if not cmd_indices["calibrated"]:
                for s_lin in (1.0, 2.0):
                    m = np.where(np.isclose(flat, init_vx * s_lin, atol=1e-4))[0]
                    if len(m) > 0:
                        cmd_indices["vx"], cmd_indices["svx"] = m.tolist(), s_lin
                        break
                for s_lin in (1.0, 2.0):
                    m = np.where(np.isclose(flat, init_vy * s_lin, atol=1e-4))[0]
                    if len(m) > 0:
                        cmd_indices["vy"], cmd_indices["svy"] = m.tolist(), s_lin
                        break
                for s_ang in (1.0, 0.25, 0.5):
                    m = np.where(np.isclose(flat, init_wz * s_ang, atol=1e-4))[0]
                    if len(m) > 0:
                        cmd_indices["wz"], cmd_indices["swz"] = m.tolist(), s_ang
                        break
                cmd_indices["calibrated"] = True
                print(f"[50Hz OVERRIDE CALIBRATED] vx_slots={cmd_indices['vx']}, vy_slots={cmd_indices['vy']}, wz_slots={cmd_indices['wz']}")

            if cmd_indices["vx"]:
                x = x.clone()
                xv = x.view(-1)
                for idx in cmd_indices["vx"]:
                    xv[idx] = float(STATE["cmd_vx"] * cmd_indices["svx"])
                for idx in cmd_indices["vy"]:
                    xv[idx] = float(STATE["cmd_vy"] * cmd_indices["svy"])
                for idx in cmd_indices["wz"]:
                    xv[idx] = float(STATE["cmd_wz"] * cmd_indices["swz"])
                STATE["hook_hits"] += 1
        return orig_linear_forward(self, x)

    torch.nn.Linear.forward = hooked_linear_forward

    telemetry = []
    sim_ctx = {"step": 0, "orig_mass": None, "orig_ipos": None, "init_qpos": None, "x0": None, "y0": None, "z0": None, "cum_energy_J": 0.0}
    orig_mj_step = mujoco.mj_step

    def hooked_mj_step(model, data):
        if not STATE["running"]:
            raise SystemExit(0)

        trunk_id = 1
        dt = float(model.opt.timestep)
        if sim_ctx["orig_mass"] is None:
            sim_ctx["orig_mass"] = float(model.body_mass[trunk_id])
            sim_ctx["orig_ipos"] = model.body_ipos[trunk_id].copy()
            sim_ctx["init_qpos"] = data.qpos.copy()
            sim_ctx["x0"], sim_ctx["y0"], sim_ctx["z0"] = float(data.qpos[0]), float(data.qpos[1]), float(data.qpos[2])

        if STATE["reset_requested"]:
            data.qpos[:] = sim_ctx["init_qpos"]
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)
            sim_ctx["x0"], sim_ctx["y0"], sim_ctx["z0"] = float(data.qpos[0]), float(data.qpos[1]), float(data.qpos[2])
            STATE["reset_requested"] = False

        sim_t = float(data.time)
        STATE["sim_t"] = sim_t

        # Apply Live Push & Payload Forces
        data.xfrc_applied[trunk_id, :] = 0.0
        R_trunk = data.xmat[trunk_id].reshape(3, 3).copy()
        push_fy = 0.0
        if sim_t <= STATE["push_until_t"]:
            push_fy = STATE["push_dir"] * STATE["push_force_N"]
            data.xfrc_applied[trunk_id, 0:3] += R_trunk @ np.array([0.0, push_fy, 0.0])

        pl_kg = STATE["payload_kg"]
        data.xfrc_applied[trunk_id, 2] += -pl_kg * GRAVITY
        model.body_mass[trunk_id] = sim_ctx["orig_mass"] + pl_kg
        if pl_kg > 0.0 and STATE["com_offset_z_m"] != 0.0:
            frac = pl_kg / (sim_ctx["orig_mass"] + pl_kg)
            model.body_ipos[trunk_id, 2] = sim_ctx["orig_ipos"][2] + frac * STATE["com_offset_z_m"]
        else:
            model.body_ipos[trunk_id] = sim_ctx["orig_ipos"]

        orig_mj_step(model, data)
        sim_ctx["step"] += 1

        # Ground truth velocity, elevation, leg-skating & power metrics
        R_now = data.xmat[trunk_id].reshape(3, 3)
        v_world = data.qvel[0:3].copy()
        v_body = R_now.T @ v_world
        gt_vx, gt_vy = float(v_body[0]), float(v_body[1])
        gt_wz = float(data.qvel[5])
        gt_2d = float(np.linalg.norm(v_world[0:2]))
        if gt_2d > STATE["peak_2d"]:
            STATE["peak_2d"] = gt_2d

        dist_2d = float(np.hypot(float(data.qpos[0]) - sim_ctx["x0"], float(data.qpos[1]) - sim_ctx["y0"]))
        if dist_2d >= 100.0 and STATE["t_100m"] is None:
            STATE["t_100m"] = sim_t

        gt_z = float(data.qpos[2])
        climb_dz = gt_z - sim_ctx["z0"]
        if climb_dz > STATE["max_climb_dz"]:
            STATE["max_climb_dz"] = climb_dz

        r_deg, p_deg, _ = quat_to_rpy(data.qpos[3:7])

        qvel_dof = data.qvel[6:]
        leg_skate_rms = float(np.sqrt(np.mean(np.square(qvel_dof[:12])))) if len(qvel_dof) >= 12 else 0.0
        wheel_rms = float(np.sqrt(np.mean(np.square(qvel_dof[12:16])))) if len(qvel_dof) >= 16 else 0.0

        tau = data.qfrc_actuator[6:22] if len(data.qfrc_actuator) >= 22 else data.ctrl[:16]
        qvel_16 = qvel_dof[:16] if len(qvel_dof) >= 16 else np.zeros_like(tau)
        tau_rms = float(np.sqrt(np.mean(np.square(tau)))) if len(tau) > 0 else 0.0
        abs_power_W = float(np.sum(np.abs(tau * qvel_16)))
        sim_ctx["cum_energy_J"] += abs_power_W * dt
        cot = sim_ctx["cum_energy_J"] / max(NOMINAL_MASS * GRAVITY * max(dist_2d, 0.05), 1e-3)

        STATE.update({
            "gt_vx": gt_vx, "gt_vy": gt_vy, "gt_wz": gt_wz, "gt_2d": gt_2d,
            "dist_x": dist_2d, "gt_z": gt_z, "climb_dz": climb_dz,
            "roll_deg": r_deg, "pitch_deg": p_deg,
            "leg_skate_rad_s": leg_skate_rms, "wheel_rad_s": wheel_rms,
            "tau_rms": tau_rms, "power_W": abs_power_W, "cot": cot
        })

        if sim_ctx["step"] % 5 == 0:
            telemetry.append({
                "time_s": sim_t,
                "cmd_vx": STATE["cmd_vx"], "gt_vx": gt_vx,
                "cmd_vy": STATE["cmd_vy"], "gt_vy": gt_vy,
                "cmd_wz": STATE["cmd_wz"], "gt_wz": gt_wz,
                "gt_2d": gt_2d, "dist_x": dist_2d,
                "gt_z": gt_z, "climb_dz": climb_dz,
                "roll_deg": r_deg, "pitch_deg": p_deg,
                "leg_skate_rad_s": leg_skate_rms, "wheel_rad_s": wheel_rms,
                "push_fy_N": push_fy, "payload_kg": pl_kg,
                "tau_rms_Nm": tau_rms, "power_W": abs_power_W, "cot": cot
            })

    mujoco.mj_step = hooked_mj_step

    sys.argv = [
        "eval_policy_dhav1w.py",
        "--policy", ckpt,
        "--deploy-cfg", "submission/deploy.yaml",
        "--terrain", terrain,
        "--axes", "forward",
        "--vx", str(init_vx),
        "--vy", str(init_vy),
        "--wz", str(init_wz),
        "--duration", "600.0",
        "--height-min", "0.05",
        "--viewer",
    ]
    try:
        ep.main()
    except (SystemExit, KeyboardInterrupt):
        pass
    finally:
        STATE["running"] = False
        mujoco.mj_step = orig_mj_step
        torch.nn.Linear.forward = orig_linear_forward

    if not telemetry:
        return

    df = pd.DataFrame(telemetry)
    os.makedirs("analysis/local_10k", exist_ok=True)
    csv_out = f"analysis/local_10k/telemetry_{terrain}.csv"
    plot_out = f"analysis/local_10k/plots_{terrain}.png"
    df.to_csv(csv_out, index=False)

    fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharex=True)
    fig.suptitle(f"DHAV-1W 10,000-Iteration Policy Local Verification ({terrain.upper()})", fontsize=15, fontweight="bold")

    axes[0, 0].plot(df["time_s"], df["cmd_vx"], "k--", lw=2.0, label="Commanded v_x (Slider)")
    axes[0, 0].plot(df["time_s"], df["gt_vx"], "#2ecc71", lw=1.8, label="Ground Truth Body v_x")
    axes[0, 0].plot(df["time_s"], df["gt_2d"], "#3498db", lw=1.2, alpha=0.75, label="2D World Speed")
    axes[0, 0].set_ylabel("Speed (m/s)", fontweight="bold")
    axes[0, 0].set_title(f"A. Speed Tracking (Peak = {df['gt_2d'].max():.2f} m/s | Dist = {df['dist_x'].max():.1f} m)", fontweight="bold")
    axes[0, 0].legend(loc="best")
    axes[0, 0].grid(True, alpha=0.3)

    ax_b = axes[0, 1]
    ax_b2 = ax_b.twinx()
    ax_b.plot(df["time_s"], df["leg_skate_rad_s"], "#8e44ad", lw=1.8, label="Sagittal Leg-Skating Swing (rad/s)")
    ax_b2.plot(df["time_s"], df["wheel_rad_s"], "#e67e22", lw=1.5, alpha=0.8, label="Wheel Angular Speed (rad/s)")
    ax_b.set_ylabel("Leg-Skate Speed (rad/s)", color="#8e44ad", fontweight="bold")
    ax_b2.set_ylabel("Wheel Speed (rad/s)", color="#e67e22", fontweight="bold")
    ax_b.set_title("B. Hybrid Leg-Skating Stride Activity vs. Wheel Speed", fontweight="bold")
    ax_b.grid(True, alpha=0.3)

    ax_c = axes[1, 0]
    ax_c2 = ax_c.twinx()
    ax_c.plot(df["time_s"], df["gt_z"], "#2980b9", lw=2.0, label="Trunk Height z (m)")
    ax_c2.plot(df["time_s"], df["roll_deg"], "#c0392b", lw=1.2, alpha=0.75, label="Roll (deg)")
    ax_c2.plot(df["time_s"], df["pitch_deg"], "#d35400", lw=1.2, alpha=0.75, label="Pitch (deg)")
    ax_c2.axhline(70.0, color="red", ls="--", alpha=0.5)
    ax_c2.axhline(-70.0, color="red", ls="--", alpha=0.5)
    ax_c.set_xlabel("Time (s)", fontweight="bold")
    ax_c.set_ylabel("Elevation z (m)", color="#2980b9", fontweight="bold")
    ax_c2.set_ylabel("Roll / Pitch (deg)", color="#c0392b", fontweight="bold")
    ax_c.set_title(f"C. Elevation Profile (Max Climb dZ = +{df['climb_dz'].max():.3f} m) & Tilt Stability", fontweight="bold")
    ax_c.grid(True, alpha=0.3)

    ax_d = axes[1, 1]
    ax_d2 = ax_d.twinx()
    ax_d.plot(df["time_s"], df["tau_rms_Nm"], "#16a085", lw=1.8, label="RMS Torque (Nm)")
    ax_d2.plot(df["time_s"], df["cot"], "#2c3e50", lw=1.8, ls="--", label="Cumulative CoT")
    ax_d.set_xlabel("Time (s)", fontweight="bold")
    ax_d.set_ylabel("RMS Torque (N*m)", color="#16a085", fontweight="bold")
    ax_d2.set_ylabel("Cost of Transport (CoT)", color="#2c3e50", fontweight="bold")
    ax_d.set_title("D. Actuator Torque Demand & Cost of Transport", fontweight="bold")
    ax_d.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0.01, 1, 0.95])
    plt.savefig(plot_out, dpi=160)
    print(f"Saved plots to: {plot_out}")
    plt.show()


if __name__ == "__main__":
    main()
