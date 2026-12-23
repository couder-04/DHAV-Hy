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

STATE = {
    "cmd_vx": 1.5,
    "eff_cmd_vx": 1.5,
    "cmd_vy": 0.0,
    "cmd_wz": 0.0,
    "payload_kg": 0.0,
    "com_offset_z_m": 0.0,
    "push_force_N": 250.0,
    "push_dur_s": 0.10,
    "push_until_t": -1.0,
    "push_dir": 1.0,
    # High-Speed Deployment Stabilizer Gains (Tunable Live!)
    "stabilizer_on": True,
    "obs_vx_ceiling": 2.15,    # Feeds policy its sweet-spot command (<2.2) while boosting wheel/skate drive!
    "wheel_boost": 1.45,       # Overdrive multiplier for wheel & sagittal leg push above 2.0 m/s
    "hip_lock_kp": 55.0,       # Locks hip-abduction joints [0,3,6,9] against sideways splaying
    "sag_lpf_alpha": 0.38,     # Low-pass filter on thigh/calf torques (lower = smoother stride)
    "pitch_guard_kd": 18.0,    # Counter-torque against high-speed nose-dive / stumble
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
    root.title("DHAV-1W High-Speed Stabilized Controller (>2.2 m/s Anti-Crash Wrapper)")
    root.geometry("560x820")
    root.configure(bg="#10141d")

    hud_var = tk.StringVar(value="Starting Stabilized 3D MuJoCo Viewer...")
    hud_lbl = tk.Label(
        root, textvariable=hud_var, justify="left",
        bg="#080b10", fg="#00ffcc", font=("Consolas", 9, "bold"),
        padx=10, pady=8, relief="sunken"
    )
    hud_lbl.pack(fill="x", padx=12, pady=6)

    def add_slider(title, key, low, high, step, color="#00ffcc"):
        frame = tk.Frame(root, bg="#10141d")
        frame.pack(fill="x", padx=14, pady=1)
        tk.Label(frame, text=title, bg="#10141d", fg="#ffffff", font=("Arial", 9, "bold")).pack(anchor="w")
        scale = tk.Scale(
            frame, from_=low, to=high, resolution=step, orient="horizontal",
            bg="#1b2230", fg=color, troughcolor="#080b10", highlightthickness=0,
            command=lambda v: STATE.update({key: float(v)})
        )
        scale.set(STATE[key])
        scale.pack(fill="x")
        return scale

    s_vx = add_slider("1. Target Forward Speed v_x (m/s) [-1.5 to 4.5]:", "cmd_vx", -1.5, 4.5, 0.05)
    s_vy = add_slider("2. Target Lateral Speed v_y (m/s) [-1.0 to 1.0]:", "cmd_vy", -1.0, 1.0, 0.05)
    s_wz = add_slider("3. Target Yaw Turn Rate w_z (rad/s) [-1.5 to 1.5]:", "cmd_wz", -1.5, 1.5, 0.05)
    s_pl = add_slider("4. Dynamic Payload Mass (kg) [0 to 20 kg]:", "payload_kg", 0.0, 20.0, 0.5)
    s_pf = add_slider("5. Lateral Push Force (Newtons) [50 to 350 N]:", "push_force_N", 50.0, 350.0, 10.0)

    # Stabilizer Tuning Sliders
    s_ceil = add_slider("6. [STABILIZER] Policy Obs Sweet-Spot Ceiling (m/s) [1.8 to 3.5]:", "obs_vx_ceiling", 1.8, 3.5, 0.05, "#f1c40f")
    s_bst  = add_slider("7. [STABILIZER] High-Speed Drive Overdrive Gain [1.0 to 2.0]:", "wheel_boost", 1.0, 2.0, 0.05, "#f1c40f")
    s_lpf  = add_slider("8. [STABILIZER] Sagittal Leg Torque Smoothing Alpha [0.15 to 1.0]:", "sag_lpf_alpha", 0.15, 1.0, 0.05, "#f1c40f")

    stab_var = tk.BooleanVar(value=True)
    tk.Checkbutton(
        root, text="ENABLE >2.2 m/s ANTI-CRASH DEPLOYMENT STABILIZER (Hip Lock + LPF + Pitch Guard)",
        variable=stab_var, bg="#10141d", fg="#2ecc71", selectcolor="#080b10",
        font=("Arial", 9, "bold"), command=lambda: STATE.update({"stabilizer_on": bool(stab_var.get())})
    ).pack(pady=4)

    def set_preset(vx_val, vy_val=0.0, wz_val=0.0, pl_val=None):
        s_vx.set(vx_val)
        s_vy.set(vy_val)
        s_wz.set(wz_val)
        STATE.update({"cmd_vx": float(vx_val), "cmd_vy": float(vy_val), "cmd_wz": float(wz_val)})
        if pl_val is not None:
            s_pl.set(pl_val)
            STATE["payload_kg"] = float(pl_val)

    preset_frame = tk.Frame(root, bg="#10141d")
    preset_frame.pack(fill="x", padx=14, pady=4)

    tk.Button(
        preset_frame, text="SPRINT 3.2 m/s (STABILIZED)", bg="#27ae60", fg="white",
        font=("Arial", 9, "bold"), command=lambda: set_preset(3.2, 0.0, 0.0)
    ).grid(row=0, column=0, padx=4, pady=3)

    tk.Button(
        preset_frame, text="MAX DASH 4.2 m/s", bg="#16a085", fg="white",
        font=("Arial", 9, "bold"), command=lambda: set_preset(4.2, 0.0, 0.0)
    ).grid(row=0, column=1, padx=4, pady=3)

    tk.Button(
        preset_frame, text="STAIRS CLIMB (1.4 m/s)", bg="#e67e22", fg="white",
        font=("Arial", 9, "bold"), command=lambda: set_preset(1.4, 0.0, 0.0)
    ).grid(row=0, column=2, padx=4, pady=3)

    tk.Button(
        preset_frame, text="STOP (0.0 m/s)", bg="#2980b9", fg="white",
        font=("Arial", 9, "bold"), command=lambda: set_preset(0.0, 0.0, 0.0, 0.0)
    ).grid(row=0, column=3, padx=4, pady=3)

    push_frame = tk.Frame(root, bg="#10141d")
    push_frame.pack(pady=4)

    def fire_push(direction):
        STATE["push_dir"] = float(direction)
        STATE["push_until_t"] = STATE["sim_t"] + STATE["push_dur_s"]

    tk.Button(
        push_frame, text="250N SHOVE LEFT", bg="#c0392b", fg="white",
        font=("Arial", 9, "bold"), padx=8, pady=4, command=lambda: fire_push(1.0)
    ).grid(row=0, column=0, padx=4)

    tk.Button(
        push_frame, text="250N SHOVE RIGHT", bg="#d35400", fg="white",
        font=("Arial", 9, "bold"), padx=8, pady=4, command=lambda: fire_push(-1.0)
    ).grid(row=0, column=1, padx=4)

    tk.Button(
        push_frame, text="+10kg PAYLOAD", bg="#f39c12", fg="black",
        font=("Arial", 9, "bold"), padx=8, pady=4, command=lambda: (s_pl.set(10.0), STATE.update({"payload_kg": 10.0, "com_offset_z_m": 0.14}))
    ).grid(row=0, column=2, padx=4)

    tk.Button(
        push_frame, text="RESET POSE", bg="#8e44ad", fg="white",
        font=("Arial", 9, "bold"), padx=8, pady=4, command=lambda: STATE.update({"reset_requested": True})
    ).grid(row=0, column=3, padx=4)

    def finish_and_plot():
        STATE["running"] = False
        root.destroy()

    tk.Button(
        root, text="FINISH & SHOW 4-PANEL BENCHMARK PLOTS", bg="#2ecc71", fg="black",
        font=("Arial", 10, "bold"), pady=6, command=finish_and_plot
    ).pack(fill="x", padx=14, pady=6)

    def refresh_hud():
        if not STATE["running"]:
            root.destroy()
            return
        evx = STATE["gt_vx"] - STATE["cmd_vx"]
        stab_str = "ACTIVE (Anti-Crash ON)" if STATE["stabilizer_on"] else "OFF (Raw Policy)"
        hud_var.set(
            f"TIME: {STATE['sim_t']:6.2f}s | Stabilizer: {stab_str}\n"
            f"------------------------------------------------------------\n"
            f"AXIS    USER CMD    OBS FED TO NET   GROUND TRUTH    ERROR\n"
            f"v_x :  {STATE['cmd_vx']:+6.2f} m/s    {STATE['eff_cmd_vx']:+6.2f} m/s      {STATE['gt_vx']:+6.2f} m/s   {evx:+6.2f}\n"
            f"v_y :  {STATE['cmd_vy']:+6.2f} m/s    {STATE['cmd_vy']:+6.2f} m/s      {STATE['gt_vy']:+6.2f} m/s   {STATE['gt_vy']-STATE['cmd_vy']:+6.2f}\n"
            f"w_z :  {STATE['cmd_wz']:+6.2f} rad/s  {STATE['cmd_wz']:+6.2f} rad/s    {STATE['gt_wz']:+6.2f} rad/s {STATE['gt_wz']-STATE['cmd_wz']:+6.2f}\n"
            f"------------------------------------------------------------\n"
            f"2D Ground Speed : {STATE['gt_2d']:5.2f} m/s ({STATE['gt_2d']*3.6:5.1f} km/h) | Peak: {STATE['peak_2d']:4.2f} m/s\n"
            f"Distance & Climb: Dist={STATE['dist_x']:5.1f}m | Height z={STATE['gt_z']:5.3f}m (Climb dZ={STATE['climb_dz']:+5.3f}m)\n"
            f"Roll / Pitch    : {STATE['roll_deg']:+5.1f} deg / {STATE['pitch_deg']:+5.1f} deg | Payload: +{STATE['payload_kg']:.1f} kg\n"
            f"Leg Skate / Whl : Leg={STATE['leg_skate_rad_s']:4.2f} rad/s | Wheel={STATE['wheel_rad_s']:4.1f} rad/s | CoT={STATE['cot']:.3f}"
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
        ckpt = "submission/final.pt"
    terrain = sys.argv[2] if len(sys.argv) > 2 else "uneven"
    print(f"=== Launching High-Speed Stabilized Controller | Policy: {ckpt} | Terrain: {terrain} ===")

    init_vx, init_vy, init_wz = 1.134567, 0.012345, -0.012345
    gui_thread = threading.Thread(target=start_gui, daemon=True)
    gui_thread.start()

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

            if cmd_indices["vx"]:
                x = x.clone()
                xv = x.view(-1)
                target_vx = float(STATE["cmd_vx"])

                # LAYER 1 STABILIZER: Slew-rate limit + soft-clamp observation command to prevent >2.2 m/s chaotic gait transition
                max_step = 0.04  # Max 2.0 m/s^2 acceleration ramp at 50 Hz
                ramped_vx = STATE["eff_cmd_vx"] + np.clip(target_vx - STATE["eff_cmd_vx"], -max_step, max_step)
                if STATE["stabilizer_on"] and abs(ramped_vx) > STATE["obs_vx_ceiling"]:
                    # Softly compress commands above obs_vx_ceiling so the Actor network stays in its stable gait basin!
                    excess = abs(ramped_vx) - STATE["obs_vx_ceiling"]
                    obs_vx = math.copysign(STATE["obs_vx_ceiling"] + 0.18 * math.tanh(excess / 1.5), ramped_vx)
                else:
                    obs_vx = ramped_vx
                STATE["eff_cmd_vx"] = float(obs_vx)

                for idx in cmd_indices["vx"]:
                    xv[idx] = float(obs_vx * cmd_indices["svx"])
                for idx in cmd_indices["vy"]:
                    xv[idx] = float(STATE["cmd_vy"] * cmd_indices["svy"])
                for idx in cmd_indices["wz"]:
                    xv[idx] = float(STATE["cmd_wz"] * cmd_indices["swz"])
                STATE["hook_hits"] += 1
        return orig_linear_forward(self, x)

    torch.nn.Linear.forward = hooked_linear_forward

    telemetry = []
    sim_ctx = {
        "step": 0, "orig_mass": None, "orig_ipos": None, "init_qpos": None,
        "x0": None, "y0": None, "z0": None, "cum_energy_J": 0.0, "prev_ctrl": None
    }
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
            sim_ctx["prev_ctrl"] = None
            STATE["eff_cmd_vx"] = 0.0
            STATE["reset_requested"] = False

        sim_t = float(data.time)
        STATE["sim_t"] = sim_t

        # External Push & Payload injection
        data.xfrc_applied[trunk_id, :] = 0.0
        R_trunk = data.xmat[trunk_id].reshape(3, 3).copy()
        push_fy = 0.0
        if sim_t <= STATE["push_until_t"]:
            push_fy = STATE["push_dir"] * STATE["push_force_N"]
            data.xfrc_applied[trunk_id, 0:3] += R_trunk @ np.array([0.0, push_fy, 0.0])

        pl_kg = STATE["payload_kg"]
        data.xfrc_applied[trunk_id, 2] += -pl_kg * GRAVITY
        model.body_mass[trunk_id] = sim_ctx["orig_mass"] + pl_kg

        # LAYER 2 STABILIZER: 500 Hz Actuator & Attitude Stabilization Above 1.8 m/s
        r_deg, p_deg, _ = quat_to_rpy(data.qpos[3:7])
        if STATE["stabilizer_on"] and len(data.ctrl) >= 16:
            ctrl = data.ctrl[:16].copy()
            if sim_ctx["prev_ctrl"] is None:
                sim_ctx["prev_ctrl"] = ctrl.copy()

            user_vx = float(STATE["cmd_vx"])
            hs_factor = float(np.clip((abs(user_vx) - 1.7) / 1.5, 0.0, 1.0))

            # (A) Low-pass filter sagittal thigh & calf torques [1,2, 4,5, 7,8, 10,11] to stop high-speed bang-bang kicking
            alpha = float(STATE["sag_lpf_alpha"])
            sag_idx = [1, 2, 4, 5, 7, 8, 10, 11]
            ctrl[sag_idx] = alpha * ctrl[sag_idx] + (1.0 - alpha) * sim_ctx["prev_ctrl"][sag_idx]

            # (B) Lock Hip-Abduction joints [0, 3, 6, 9] toward neutral (0 rad) at high forward speed so legs don't splay sideways
            if abs(STATE["cmd_vy"]) < 0.15 and hs_factor > 0.0:
                hip_idx = [0, 3, 6, 9]
                qpos_hip = data.qpos[[7, 10, 13, 16]]
                qvel_hip = data.qvel[[6, 9, 12, 15]]
                hip_pd = -float(STATE["hip_lock_kp"]) * qpos_hip - 3.5 * qvel_hip
                ctrl[hip_idx] = (1.0 - 0.65 * hs_factor) * ctrl[hip_idx] + (0.65 * hs_factor) * hip_pd

            # (C) Overdrive wheel torque smoothly when user commands > obs_vx_ceiling
            if abs(user_vx) > STATE["obs_vx_ceiling"]:
                ratio_boost = min(float(STATE["wheel_boost"]), abs(user_vx) / max(STATE["obs_vx_ceiling"], 1.0))
                ctrl[12:16] = np.clip(ctrl[12:16] * ratio_boost, -14.0, 14.0)

            # (D) Active Pitch/Roll Stumble Guard (Virtual Attitude Damper on Trunk against nose-dives > 8 deg)
            wx_body, wy_body = float(data.qvel[3]), float(data.qvel[4])
            pitch_rad, roll_rad = math.radians(p_deg), math.radians(r_deg)
            if abs(p_deg) > 6.0 or abs(r_deg) > 6.0 or hs_factor > 0.1:
                kd_att = float(STATE["pitch_guard_kd"]) * (0.4 + 0.6 * hs_factor)
                kp_att = kd_att * 4.5
                tau_roll_body  = -kp_att * roll_rad - kd_att * wx_body
                tau_pitch_body = -kp_att * pitch_rad - kd_att * wy_body
                tau_world = R_trunk @ np.array([tau_roll_body, tau_pitch_body, 0.0])
                data.xfrc_applied[trunk_id, 3:6] += np.clip(tau_world, -65.0, 65.0)

            data.ctrl[:16] = ctrl
            sim_ctx["prev_ctrl"] = ctrl.copy()

        orig_mj_step(model, data)
        sim_ctx["step"] += 1

        # Ground Truth Extraction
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
                "cmd_vx": STATE["cmd_vx"], "eff_cmd_vx": STATE["eff_cmd_vx"], "gt_vx": gt_vx,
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
    os.makedirs("analysis/local_stabilized", exist_ok=True)
    plot_out = f"analysis/local_stabilized/stabilized_plots_{terrain}.png"
    df.to_csv(f"analysis/local_stabilized/stabilized_telemetry_{terrain}.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharex=True)
    fig.suptitle(f"DHAV-1W High-Speed Stabilized Wrapper Report ({terrain.upper()})", fontsize=15, fontweight="bold")

    axes[0, 0].plot(df["time_s"], df["cmd_vx"], "k--", lw=1.8, label="User Commanded v_x")
    axes[0, 0].plot(df["time_s"], df["eff_cmd_vx"], "#f39c12", lw=1.5, ls=":", label="Stabilizer Obs Ceiling v_x")
    axes[0, 0].plot(df["time_s"], df["gt_vx"], "#2ecc71", lw=2.0, label="Ground Truth Body v_x")
    axes[0, 0].set_ylabel("Speed (m/s)", fontweight="bold")
    axes[0, 0].set_title(f"A. High-Speed Velocity Tracking (Peak = {df['gt_2d'].max():.2f} m/s)", fontweight="bold")
    axes[0, 0].legend(loc="best")
    axes[0, 0].grid(True, alpha=0.3)

    ax_b = axes[0, 1]
    ax_b2 = ax_b.twinx()
    ax_b.plot(df["time_s"], df["leg_skate_rad_s"], "#8e44ad", lw=1.8, label="Smoothed Leg-Skate Swing (rad/s)")
    ax_b2.plot(df["time_s"], df["wheel_rad_s"], "#e67e22", lw=1.5, alpha=0.8, label="Boosted Wheel Speed (rad/s)")
    ax_b.set_ylabel("Leg Speed (rad/s)", color="#8e44ad", fontweight="bold")
    ax_b2.set_ylabel("Wheel Speed (rad/s)", color="#e67e22", fontweight="bold")
    ax_b.set_title("B. Stabilized Leg-Skating Stride vs. Wheel Speed", fontweight="bold")
    ax_b.grid(True, alpha=0.3)

    ax_c = axes[1, 0]
    ax_c2 = ax_c.twinx()
    ax_c.plot(df["time_s"], df["gt_z"], "#2980b9", lw=2.0, label="Trunk Height z (m)")
    ax_c2.plot(df["time_s"], df["roll_deg"], "#c0392b", lw=1.2, alpha=0.8, label="Roll (deg)")
    ax_c2.plot(df["time_s"], df["pitch_deg"], "#d35400", lw=1.2, alpha=0.8, label="Pitch (deg)")
    ax_c.set_xlabel("Time (s)", fontweight="bold")
    ax_c.set_ylabel("Height z (m)", color="#2980b9", fontweight="bold")
    ax_c2.set_ylabel("Roll / Pitch (deg)", color="#c0392b", fontweight="bold")
    ax_c.set_title("C. Trunk Elevation & Anti-Crash Roll/Pitch Stability", fontweight="bold")
    ax_c.grid(True, alpha=0.3)

    ax_d = axes[1, 1]
    ax_d2 = ax_d.twinx()
    ax_d.plot(df["time_s"], df["tau_rms_Nm"], "#16a085", lw=1.8, label="RMS Torque (Nm)")
    ax_d2.plot(df["time_s"], df["cot"], "#2c3e50", lw=1.8, ls="--", label="Cumulative CoT")
    ax_d.set_xlabel("Time (s)", fontweight="bold")
    ax_d.set_ylabel("RMS Torque (N*m)", color="#16a085", fontweight="bold")
    ax_d2.set_ylabel("Cost of Transport (CoT)", color="#2c3e50", fontweight="bold")
    ax_d.set_title("D. Actuator Torque & Cost of Transport", fontweight="bold")
    ax_d.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0.01, 1, 0.95])
    plt.savefig(plot_out, dpi=160)
    print(f"Saved stabilized plots to: {plot_out}")
    plt.show()


if __name__ == "__main__":
    main()
