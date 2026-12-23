#!/usr/bin/env python3
"""Per-step evaluation logger for the policy-benchmark specification."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import mujoco
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_policy_dhav1w as ev
import sim2sim_mujoco_dhav1w as drv
import _scene_builder as sb
from _scene_load import load_model
import analyze_best_model as ab

G = 9.81


def joint_limits(model):
    out = {}
    for name in drv.POLICY_JOINT_NAMES:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if model.jnt_limited[jid]:
            out[name] = (float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1]))
    return out


def derive(run, model, mass, dt):
    q = run["qpos"]
    qv = run["qvel"]
    tau = run["tau"]
    lo = run["tau_lo"]
    hi = run["tau_hi"]
    avail = np.maximum(np.abs(lo), np.abs(hi))
    lim = joint_limits(model)
    dist = np.full_like(q, np.nan)
    for i, name in enumerate(drv.POLICY_JOINT_NAMES):
        if name in lim:
            l, h = lim[name]
            dist[:, i] = np.minimum(q[:, i] - l, h - q[:, i])
    com_vel = np.gradient(run["com"], dt, axis=0)
    px, py = run["px"], run["py"]
    dist_xy = np.hypot(px - px[0], py - py[0])
    cot = np.zeros_like(run["t"])
    for i in range(1, len(cot)):
        cot[i] = (run["power"][: i + 1].sum() * dt) / max(mass * G * dist_xy[i], 1e-6)
    return {
        "joint_limit_distance": dist,
        "torque_available": avail,
        "torque_util": np.abs(tau) / np.maximum(avail, 1e-6),
        "com_vel": com_vel,
        "action_scaled": run["target"],
        "action_rate": np.gradient(run["action"], dt, axis=0),
        "energy": np.cumsum(run["power"]) * dt,
        "cot_cumulative": cot,
    }


def save_run(run, out, name, mass, dt):
    d = derive(run, run["_model"], mass, dt)
    arrays = {k: v for k, v in run.items() if isinstance(v, np.ndarray)}
    arrays.update(d)
    np.savez_compressed(out / f"{name}.npz", **arrays)
    meta = {
        "name": name, "terrain": run["terrain"], "cmd": run["cmd"].tolist(),
        "duration_s": run["duration"], "joint_names": drv.POLICY_JOINT_NAMES,
        "policy": "submission_rma4_2000/final.pt",
        "randomized_parameters": {"payload_kg": 0.0, "payload_com_z": 0.10,
                                  "friction": "model default", "voltage": 1.0,
                                  "torque_constant": 1.0},
        "termination": "fell" if run["_fell"] else "timeout",
        "fields": sorted(arrays),
    }
    (out / f"{name}.json").write_text(json.dumps(meta, indent=2))


def plot(run, d, out, name):
    t = run["t"]
    cmd = run["cmd"]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, run["vx"], label="true vx")
    ax.axhline(cmd[0], color="k", ls="--", label="commanded vx")
    ax.set_xlabel("time [s]"); ax.set_ylabel("vx [m/s]")
    ax.set_title(f"{name}: forward velocity (estimated unavailable: blind policy)")
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(out / f"{name}_velocity.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, np.degrees(run["roll"]), label="roll")
    ax.plot(t, np.degrees(run["pitch"]), label="pitch")
    ax.axhline(70, color="r", ls="--"); ax.axhline(-70, color="r", ls="--")
    ax.set_xlabel("time [s]"); ax.set_ylabel("angle [deg]")
    ax.set_title(f"{name}: roll/pitch with 70 deg failure line")
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(out / f"{name}_attitude.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, run["com_margin"], label="CoM support margin")
    ax.axhline(0, color="k", ls="--")
    ax.set_xlabel("time [s]"); ax.set_ylabel("margin [m]")
    ax.set_title(f"{name}: CoM support margin"); ax.grid(alpha=.25); ax.legend()
    fig.tight_layout(); fig.savefig(out / f"{name}_com.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 4))
    im = ax.imshow(d["torque_util"].T, aspect="auto", origin="lower", cmap="magma",
                   extent=[t[0], t[-1], 0, 16], vmin=0, vmax=1)
    ax.set_yticks(np.arange(16)); ax.set_yticklabels([n.replace("_joint", "") for n in drv.POLICY_JOINT_NAMES], fontsize=6)
    ax.set_xlabel("time [s]"); ax.set_title(f"{name}: |torque| / available torque")
    fig.colorbar(im, ax=ax); fig.tight_layout(); fig.savefig(out / f"{name}_torque_util.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    for j, leg in enumerate(("FL", "FR", "RL", "RR")):
        ax.plot(t, run["slip_speed"][:, j], label=leg)
    ax.set_xlabel("time [s]"); ax.set_ylabel("slip [m/s]")
    ax.set_title(f"{name}: wheel slip"); ax.grid(alpha=.25); ax.legend()
    fig.tight_layout(); fig.savefig(out / f"{name}_slip.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    for j, leg in enumerate(("FL", "FR", "RL", "RR")):
        ax.plot(t, run["normal_force"][:, j], label=leg)
    ax.set_xlabel("time [s]"); ax.set_ylabel("normal force [N]")
    ax.set_title(f"{name}: wheel normal force"); ax.grid(alpha=.25); ax.legend()
    fig.tight_layout(); fig.savefig(out / f"{name}_contact.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, run["power"], label="total power")
    ax2 = ax.twinx(); ax2.plot(t, d["cot_cumulative"], color="C1", label="cumulative CoT")
    ax.set_xlabel("time [s]"); ax.set_ylabel("power [W]"); ax2.set_ylabel("CoT")
    ax.set_title(f"{name}: power and cumulative cost of transport")
    ax.grid(alpha=.25); ax.legend(loc="upper left"); ax2.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(out / f"{name}_power.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 4))
    for i in ab.LEG_COLS:
        ax.plot(t, run["qpos"][:, i], lw=.7, label=drv.POLICY_JOINT_NAMES[i].replace("_joint", ""))
    ax.set_xlabel("time [s]"); ax.set_ylabel("joint position [rad]")
    ax.set_title(f"{name}: leg joint positions"); ax.grid(alpha=.25); ax.legend(fontsize=5, ncol=4)
    fig.tight_layout(); fig.savefig(out / f"{name}_joints.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="submission_rma4_2000/final.pt")
    ap.add_argument("--out", default="analysis/pdf_eval_rma4_2000")
    ap.add_argument("--duration", type=float, default=10.0)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rt = ev.build_runtime("rma4_2000", args.policy, None, False, None, height_min=None,
                          actuator_args=argparse.Namespace(actuator_model="p50", actuator_report=False))
    rt.spawn_yaw = 0.0
    cases = [
        ("flat_4p5", "flat", (4.5, 0.0, 0.0), 0.0),
        ("uneven10_3p0", "uneven", (3.0, 0.0, 0.0), 0.10),
        ("stairs10_1p0", "stairs", (1.0, 0.0, 0.0), 0.10),
    ]
    summary = {}
    for name, terrain, cmd, h in cases:
        token = "flat" if terrain == "flat" else (f"uneven:{h}" if terrain == "uneven" else f"stairs:{h}")
        model = load_model(str(sb.resolve_scene(token)))
        data = mujoco.MjData(model)
        idx = ev.index_model(model)
        run = ab.rollout(model, data, rt, idx, cmd, args.duration,
                         run_id=name, terrain=terrain, phase="pdf")
        run["_model"] = model
        ss = run["t"] >= 1.0
        fell = bool(np.mean(run["pz"][ss]) < 0.1 or run["gz"][ss].mean() > -np.sqrt(1 - .9**2))
        run["_fell"] = fell
        d = derive(run, model, idx.mass, rt.policy_dt)
        save_run(run, out, name, idx.mass, rt.policy_dt)
        plot(run, d, out, name)
        summary[name] = {
            "terrain": terrain, "cmd": list(cmd),
            "mean_vx": float(run["vx"][ss].mean()),
            "max_vx": float(run["vx"].max()),
            "mean_wheel_speed": float(np.abs(run["qvel"][ss][:, drv.WHEEL_COLUMN_IDX]).mean()),
            "mean_slip_speed": float(np.abs(run["slip_speed"][ss]).mean()),
            "mean_height": float(run["pz"][ss].mean()),
            "min_com_margin": float(np.nanmin(run["com_margin"][ss])),
            "mean_com_margin": float(np.nanmean(run["com_margin"][ss])),
            "max_tilt_deg": float(np.degrees(np.max(np.abs(np.concatenate([run["roll"], run["pitch"]]))))),
            "self_collision_steps": int(np.sum(run["self_collision"] > 0)),
            "trunk_contact_steps": int(np.sum(run["trunk_contact"] > 0)),
            "fell": fell,
        }
        print(name, summary[name])
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "PARAMETERS.md").write_text(
        "# PDF evaluation parameters\n\n"
        "Per-step fields are in each `.npz`: t, cmd, vx, vy, wz, roll, pitch, heading, "
        "body position, body poses, CoM and CoM velocity, support points/margin, qpos/qvel, "
        "joint-limit distance, tau, available torque, torque utilization, action raw/scaled/rate, "
        "per-joint power, total power, cumulative energy and CoT, wheel speed, wheel slip, "
        "normal/tangent contact force, contact flags, self-collision and trunk-contact flags, "
        "and latent vector.\n\n"
        "Estimated body velocity is not available because the deployed policy is blind; "
        "the corresponding field is omitted. Reward terms per step are logged during training "
        "(TensorBoard Episode_Reward/*), not recomputed by this deployment-side logger.\n"
    )
    print("wrote", out)


if __name__ == "__main__":
    main()
