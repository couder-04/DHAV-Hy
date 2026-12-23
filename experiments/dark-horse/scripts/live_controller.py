import os
import sys
import threading
import tkinter as tk
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import mujoco

os.environ.pop("MUJOCO_GL", None)

REPO = str(Path(__file__).resolve().parents[1])
os.chdir(REPO)
if REPO not in sys.path:
    sys.path.insert(0, REPO)
if f"{REPO}/scripts" not in sys.path:
    sys.path.insert(0, f"{REPO}/scripts")

import eval_policy_dhav1w as ep

STATE = {
    "cmd_vx": 1.0,
    "cmd_vy": 0.0,
    "cmd_wz": 0.0,
    "payload_kg": 0.0,
    "push_force_N": 90.0,      # Default 90N over 0.15s (~0.6 m/s lateral kick, realistic push recovery!)
    "push_dur_s": 0.15,
    "push_until_t": -1.0,
    "push_dir": 1.0,
    "reset_requested": False,
    "running": True,
    "sim_t": 0.0,
    "gt_vx": 0.0,
    "gt_vy": 0.0,
    "gt_wz": 0.0,
    "gt_2d": 0.0,
    "gt_z": 0.44,
    "roll_deg": 0.0,
    "pitch_deg": 0.0,
    "tau_rms": 0.0,
    "power_W": 0.0,
    "obs_hook_hits": 0,
}


def start_gui():
    root = tk.Tk()
    root.title("DHAV-1W Live Controller (True 50Hz Command Override)")
    root.geometry("500x650")
    root.configure(bg="#141820")

    hud_var = tk.StringVar(value="Starting MuJoCo 3D Simulation...")
    hud_lbl = tk.Label(
        root, textvariable=hud_var, justify="left",
        bg="#0d1017", fg="#00ffcc", font=("Consolas", 10, "bold"),
        padx=10, pady=10, relief="sunken"
    )
    hud_lbl.pack(fill="x", padx=12, pady=10)

    def add_slider(title, key, low, high, step):
        frame = tk.Frame(root, bg="#141820")
        frame.pack(fill="x", padx=14, pady=3)
        tk.Label(frame, text=title, bg="#141820", fg="#ffffff", font=("Arial", 10, "bold")).pack(anchor="w")
        scale = tk.Scale(
            frame, from_=low, to=high, resolution=step, orient="horizontal",
            bg="#222936", fg="#00ffcc", troughcolor="#0d1017", highlightthickness=0,
            command=lambda v: STATE.update({key: float(v)})
        )
        scale.set(STATE[key])
        scale.pack(fill="x")
        return scale

    s_vx = add_slider("1. Target Forward Speed v_x (m/s) [-1.5 to 3.5]:", "cmd_vx", -1.5, 3.5, 0.05)
    s_vy = add_slider("2. Target Lateral Speed v_y (m/s) [-1.0 to 1.0]:", "cmd_vy", -1.0, 1.0, 0.05)
    s_wz = add_slider("3. Target Yaw Turn Rate w_z (rad/s) [-1.5 to 1.5]:", "cmd_wz", -1.5, 1.5, 0.05)
    s_pl = add_slider("4. Mid-Run Payload Mass on Trunk (kg) [0 to 15 kg]:", "payload_kg", 0.0, 15.0, 0.5)
    s_pf = add_slider("5. Push Recovery Force (Newtons) [40 to 300 N]:", "push_force_N", 40.0, 300.0, 10.0)

    btn_row1 = tk.Frame(root, bg="#141820")
    btn_row1.pack(pady=8)

    def fire_push(direction):
        STATE["push_dir"] = float(direction)
        STATE["push_until_t"] = STATE["sim_t"] + STATE["push_dur_s"]

    tk.Button(
        btn_row1, text="SHOVE LEFT (+N for 0.15s)", bg="#c0392b", fg="white",
        font=("Arial", 10, "bold"), padx=8, pady=5, command=lambda: fire_push(1.0)
    ).grid(row=0, column=0, padx=5)

    tk.Button(
        btn_row1, text="SHOVE RIGHT (-N for 0.15s)", bg="#d35400", fg="white",
        font=("Arial", 10, "bold"), padx=8, pady=5, command=lambda: fire_push(-1.0)
    ).grid(row=0, column=1, padx=5)

    btn_row2 = tk.Frame(root, bg="#141820")
    btn_row2.pack(pady=4)

    def zero_speeds():
        s_vx.set(0.0)
        s_vy.set(0.0)
        s_wz.set(0.0)
        STATE.update({"cmd_vx": 0.0, "cmd_vy": 0.0, "cmd_wz": 0.0})

    tk.Button(
        btn_row2, text="ZERO ALL SPEEDS (STAND STILL)", bg="#2980b9", fg="white",
        font=("Arial", 9, "bold"), padx=8, pady=4, command=zero_speeds
    ).grid(row=0, column=0, padx=5)

    tk.Button(
        btn_row2, text="RESET FALLEN ROBOT POSE", bg="#8e44ad", fg="white",
        font=("Arial", 9, "bold"), padx=8, pady=4,
        command=lambda: STATE.update({"reset_requested": True})
    ).grid(row=0, column=1, padx=5)

    def finish_and_plot():
        STATE["running"] = False
        root.destroy()

    tk.Button(
        root, text="FINISH & SHOW 4-PANEL GROUND TRUTH PLOTS", bg="#27ae60", fg="white",
        font=("Arial", 11, "bold"), pady=8, command=finish_and_plot
    ).pack(fill="x", padx=16, pady=10)

    def refresh_hud():
        if not STATE["running"]:
            root.destroy()
            return
        evx = STATE["gt_vx"] - STATE["cmd_vx"]
        evy = STATE["gt_vy"] - STATE["cmd_vy"]
        ewz = STATE["gt_wz"] - STATE["cmd_wz"]
        shove_str = f"SHOVING ({STATE['push_dir']*STATE['push_force_N']:+.0f}N)!" if STATE["sim_t"] <= STATE["push_until_t"] else "Nominal"
        hud_var.set(
            f"TIME: {STATE['sim_t']:6.2f} s | Policy Updates: {STATE['obs_hook_hits']} | {shove_str}\n"
            f"--------------------------------------------------------\n"
            f"AXIS      COMMANDED      GROUND TRUTH     ERROR\n"
            f"v_x :   {STATE['cmd_vx']:+6.2f} m/s     {STATE['gt_vx']:+6.2f} m/s    {evx:+6.2f}\n"
            f"v_y :   {STATE['cmd_vy']:+6.2f} m/s     {STATE['gt_vy']:+6.2f} m/s    {evy:+6.2f}\n"
            f"w_z :   {STATE['cmd_wz']:+6.2f} rad/s   {STATE['gt_wz']:+6.2f} rad/s  {ewz:+6.2f}\n"
            f"--------------------------------------------------------\n"
            f"2D World Speed : {STATE['gt_2d']:5.2f} m/s ({STATE['gt_2d']*3.6:5.2f} km/h)\n"
            f"Trunk Height z : {STATE['gt_z']:5.3f} m   | Payload : +{STATE['payload_kg']:.1f} kg\n"
            f"Roll / Pitch   : {STATE['roll_deg']:+5.1f} deg / {STATE['pitch_deg']:+5.1f} deg\n"
            f"Torque RMS     : {STATE['tau_rms']:5.2f} Nm  | Power   : {STATE['power_W']:6.1f} W"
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
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/trained_model.pt"
    if not os.path.exists(ckpt):
        ckpt = "submission/final.pt"
    terrain = sys.argv[2] if len(sys.argv) > 2 else "uneven"

    init_vx = 1.134567
    init_vy = 0.012345
    init_wz = -0.012345

    gui_thread = threading.Thread(target=start_gui, daemon=True)
    gui_thread.start()

    # Auto-detect the exact indices in the 360-dim Actor input where (init_vx, init_vy, init_wz) are stored!
    cmd_indices = {"vx_idx": [], "vy_idx": [], "wz_idx": [], "scale_vx": 1.0, "scale_vy": 1.0, "scale_wz": 1.0, "calibrated": False}
    orig_linear_forward = torch.nn.Linear.forward

    def hooked_linear_forward(self, x):
        if isinstance(x, torch.Tensor) and x.shape[-1] == 360 and self.in_features == 360:
            flat = x.detach().cpu().view(-1).numpy()
            if not cmd_indices["calibrated"]:
                # Check common command scales (1.0 or 2.0 for lin_vel, 1.0 or 0.25 for ang_vel)
                for s_lin in (1.0, 2.0):
                    matches_vx = np.where(np.isclose(flat, init_vx * s_lin, atol=1e-4))[0]
                    if len(matches_vx) > 0:
                        cmd_indices["vx_idx"] = matches_vx.tolist()
                        cmd_indices["scale_vx"] = s_lin
                        break
                for s_lin in (1.0, 2.0):
                    matches_vy = np.where(np.isclose(flat, init_vy * s_lin, atol=1e-4))[0]
                    if len(matches_vy) > 0:
                        cmd_indices["vy_idx"] = matches_vy.tolist()
                        cmd_indices["scale_vy"] = s_lin
                        break
                for s_ang in (1.0, 0.25, 0.5):
                    matches_wz = np.where(np.isclose(flat, init_wz * s_ang, atol=1e-4))[0]
                    if len(matches_wz) > 0:
                        cmd_indices["wz_idx"] = matches_wz.tolist()
                        cmd_indices["scale_wz"] = s_ang
                        break
                cmd_indices["calibrated"] = True
                print(f"[LIVE CONTROLLER CALIBRATED] Found Command Slots in 360-D Actor Input:")
                print(f"  vx indices: {cmd_indices['vx_idx']} (scale={cmd_indices['scale_vx']})")
                print(f"  vy indices: {cmd_indices['vy_idx']} (scale={cmd_indices['scale_vy']})")
                print(f"  wz indices: {cmd_indices['wz_idx']} (scale={cmd_indices['scale_wz']})")

            if cmd_indices["vx_idx"]:
                x = x.clone()
                x_view = x.view(-1)
                for idx in cmd_indices["vx_idx"]:
                    x_view[idx] = float(STATE["cmd_vx"] * cmd_indices["scale_vx"])
                for idx in cmd_indices["vy_idx"]:
                    x_view[idx] = float(STATE["cmd_vy"] * cmd_indices["scale_vy"])
                for idx in cmd_indices["wz_idx"]:
                    x_view[idx] = float(STATE["cmd_wz"] * cmd_indices["scale_wz"])
                STATE["obs_hook_hits"] += 1
        return orig_linear_forward(self, x)

    torch.nn.Linear.forward = hooked_linear_forward

    telemetry = []
    sim_ctx = {"step": 0, "orig_mass": None, "init_qpos": None}
    orig_mj_step = mujoco.mj_step

    def hooked_mj_step(model, data):
        if not STATE["running"]:
            raise SystemExit(0)

        trunk_id = 1
        if sim_ctx["orig_mass"] is None:
            sim_ctx["orig_mass"] = float(model.body_mass[trunk_id])
            sim_ctx["init_qpos"] = data.qpos.copy()

        # Auto-reset or manual reset if robot flips upside down
        r_deg, p_deg, _ = quat_to_rpy(data.qpos[3:7])
        if STATE["reset_requested"]:
            data.qpos[:] = sim_ctx["init_qpos"]
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)
            STATE["reset_requested"] = False

        sim_t = float(data.time)
        STATE["sim_t"] = sim_t

        data.xfrc_applied[trunk_id, :] = 0.0
        R_trunk = data.xmat[trunk_id].reshape(3, 3).copy()
        push_fy = 0.0
        if sim_t <= STATE["push_until_t"]:
            push_fy = STATE["push_dir"] * STATE["push_force_N"]
            data.xfrc_applied[trunk_id, 0:3] += R_trunk @ np.array([0.0, push_fy, 0.0])

        pl_kg = STATE["payload_kg"]
        data.xfrc_applied[trunk_id, 2] += -pl_kg * 9.81
        model.body_mass[trunk_id] = sim_ctx["orig_mass"] + pl_kg

        orig_mj_step(model, data)
        sim_ctx["step"] += 1

        R_now = data.xmat[trunk_id].reshape(3, 3)
        v_world = data.qvel[0:3].copy()
        v_body = R_now.T @ v_world
        gt_vx, gt_vy = float(v_body[0]), float(v_body[1])
        gt_wz = float(data.qvel[5])
        gt_2d = float(np.linalg.norm(v_world[0:2]))
        gt_z = float(data.qpos[2])
        r_deg, p_deg, _ = quat_to_rpy(data.qpos[3:7])

        tau = data.qfrc_actuator[6:] if len(data.qfrc_actuator) > 6 else data.ctrl
        qvel_j = data.qvel[6:] if len(data.qvel) > 6 else np.zeros_like(tau)
        tau_rms = float(np.sqrt(np.mean(np.square(tau)))) if len(tau) > 0 else 0.0
        power_W = float(np.sum(np.maximum(tau * qvel_j, 0.0))) if len(tau) == len(qvel_j) else 0.0

        STATE.update({
            "gt_vx": gt_vx, "gt_vy": gt_vy, "gt_wz": gt_wz, "gt_2d": gt_2d,
            "gt_z": gt_z, "roll_deg": r_deg, "pitch_deg": p_deg,
            "tau_rms": tau_rms, "power_W": power_W
        })

        if sim_ctx["step"] % 5 == 0:
            telemetry.append({
                "time_s": sim_t,
                "cmd_vx": STATE["cmd_vx"], "gt_vx": gt_vx,
                "cmd_vy": STATE["cmd_vy"], "gt_vy": gt_vy,
                "cmd_wz": STATE["cmd_wz"], "gt_wz": gt_wz,
                "gt_2d": gt_2d, "gt_z": gt_z,
                "roll_deg": r_deg, "pitch_deg": p_deg,
                "push_fy_N": push_fy, "payload_kg": pl_kg,
                "tau_rms_Nm": tau_rms, "power_W": power_W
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
        "--duration", "300.0",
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
    os.makedirs("analysis/local_controller", exist_ok=True)
    csv_out = "analysis/local_controller/ground_truth_session.csv"
    plot_out = "analysis/local_controller/ground_truth_plots.png"
    df.to_csv(csv_out, index=False)

    fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharex=True)
    fig.suptitle(f"DHAV-1W Live Controller Ground Truth Report ({terrain.upper()})", fontsize=15, fontweight="bold")

    axes[0, 0].plot(df["time_s"], df["cmd_vx"], "k--", lw=2.0, label="Commanded v_x (Slider)")
    axes[0, 0].plot(df["time_s"], df["gt_vx"], "#2ecc71", lw=1.8, label="Ground Truth Body v_x")
    axes[0, 0].plot(df["time_s"], df["gt_2d"], "#3498db", lw=1.2, alpha=0.7, label="2D World Speed")
    axes[0, 0].set_ylabel("Speed (m/s)", fontweight="bold")
    axes[0, 0].set_title("A. Forward Speed: Command vs. Ground Truth Reality", fontweight="bold")
    axes[0, 0].legend(loc="best")
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(df["time_s"], df["cmd_vy"], "k--", lw=2.0, label="Commanded v_y (Slider)")
    axes[0, 1].plot(df["time_s"], df["gt_vy"], "#e74c3c", lw=1.8, label="Ground Truth Lateral v_y")
    push_mask = df["push_fy_N"].abs() > 1.0
    if push_mask.any():
        axes[0, 1].fill_between(df["time_s"], -2.0, 2.0, where=push_mask, color="#e74c3c", alpha=0.25, label="Push Active")
    axes[0, 1].set_ylabel("Lateral Speed v_y (m/s)", fontweight="bold")
    axes[0, 1].set_title("B. Lateral Speed & Push Knock Recovery", fontweight="bold")
    axes[0, 1].legend(loc="best")
    axes[0, 1].grid(True, alpha=0.3)

    ax_c = axes[1, 0]
    ax_c2 = ax_c.twinx()
    ax_c.plot(df["time_s"], df["gt_z"], "#2980b9", lw=2.0, label="Ground Truth Height z (m)")
    ax_c.axhline(0.44, color="#2980b9", ls=":", label="Nominal 0.44m")
    ax_c2.plot(df["time_s"], df["roll_deg"], "#8e44ad", lw=1.3, alpha=0.8, label="Roll (deg)")
    ax_c2.plot(df["time_s"], df["pitch_deg"], "#d35400", lw=1.3, alpha=0.8, label="Pitch (deg)")
    ax_c.set_xlabel("Time (s)", fontweight="bold")
    ax_c.set_ylabel("Height z (m)", color="#2980b9", fontweight="bold")
    ax_c2.set_ylabel("Roll / Pitch (deg)", color="#8e44ad", fontweight="bold")
    ax_c.set_title("C. Ground Truth Height Compression & Roll/Pitch Stability", fontweight="bold")
    ax_c.grid(True, alpha=0.3)

    ax_d = axes[1, 1]
    ax_d2 = ax_d.twinx()
    ax_d.plot(df["time_s"], df["tau_rms_Nm"], "#16a085", lw=1.8, label="Joint Torque RMS (Nm)")
    ax_d2.plot(df["time_s"], df["payload_kg"], "#f39c12", lw=2.0, ls="--", label="Applied Payload (kg)")
    ax_d.set_xlabel("Time (s)", fontweight="bold")
    ax_d.set_ylabel("RMS Torque (N*m)", color="#16a085", fontweight="bold")
    ax_d2.set_ylabel("Payload Mass (kg)", color="#f39c12", fontweight="bold")
    ax_d.set_title("D. Ground Truth Actuator Torque vs. Dynamic Payload", fontweight="bold")
    ax_d.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0.01, 1, 0.95])
    plt.savefig(plot_out, dpi=160)
    print(f"Saved 4-panel plot to: {plot_out}")
    plt.show()


if __name__ == "__main__":
    main()
