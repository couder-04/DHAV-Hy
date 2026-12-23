#!/usr/bin/env python3
"""Continuous live DHAV-1W lab: true command override + interactive viewer.

Unlike a wrapper that only hooks ``mujoco.mj_step``, this script owns the
policy inference loop. Every 50 Hz policy tick it rebuilds the 60-d single-step
observation from the *current* slider values and feeds it through the trained
actor, so vx / vy / wz / height changes reach the network on the very next tick.

    .venv/bin/python scripts/auto_live_lab.py
    .venv/bin/python scripts/auto_live_lab.py --checkpoint ~/Downloads/trained_batch1_model.pt
    .venv/bin/python scripts/auto_live_lab.py --headless --duration 3   # smoke test

Controls (Tk window and, when stdin is a TTY, the terminal):
    sliders / w,s  forward vx      a,d  lateral vy      q,e  yaw wz
    +/-            payload kg     1-4  terrain (flat/uneven/stairs/drop)
    space          lateral shove  r    reset pose       p / close = plot + exit
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import select
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
os.chdir(REPO)
for p in (REPO, REPO / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np  # noqa: E402

import mujoco  # noqa: E402

import eval_policy_dhav1w as ep  # noqa: E402
import sim2sim_mujoco_dhav1w as drv  # noqa: E402
import _scene_builder as scenebuild  # noqa: E402
from _actuator import add_actuator_args  # noqa: E402
from _scene_load import load_model  # noqa: E402

G = 9.81
TERRAINS = ("flat", "uneven", "stairs", "drop")
NUM_JOINTS = drv.NUM_JOINTS
WHEEL_COLS = drv.WHEEL_COLUMN_IDX
LEG_COLS = [i for i in range(NUM_JOINTS) if i not in WHEEL_COLS]
HIP_COLS = [0, 4, 8, 12]
THIGH_COLS = [1, 5, 9, 13]
CALF_COLS = [2, 6, 10, 14]

OUT_DIR = REPO / "analysis"
PLOT_PATH = OUT_DIR / "live_lab_report.png"
CSV_PATH = OUT_DIR / "live_lab_telemetry.csv"


# --------------------------------------------------------------------------- #
# Phase 1: checkpoint discovery.
# --------------------------------------------------------------------------- #
def _load_checkpoint(path: Path):
    import torch

    return torch.load(path, map_location="cpu", weights_only=False)


def _checkpoint_dims(path: Path) -> tuple[int, int] | None:
    try:
        ck = _load_checkpoint(path)
    except Exception:
        return None
    sd = ck.get("actor_state_dict") if isinstance(ck, dict) else None
    if not sd:
        return None
    keys = sorted(
        {int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight")}
    )
    if not keys:
        return None
    return int(sd[f"mlp.{keys[0]}.weight"].shape[1]), int(sd[f"mlp.{keys[-1]}.weight"].shape[0])


def find_checkpoint(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit).expanduser()
        if not p.is_file():
            raise SystemExit(f"[auto-live] checkpoint not found: {p}")
        return p

    candidates = [
        Path.home() / "Downloads" / "trained_batch1_model.pt",
        REPO / "checkpoints" / "trained_model.pt",
        REPO / "submission" / "final.pt",
    ]
    # Any other .pt a user may have dropped into the obvious places.
    for folder in (Path.home() / "Downloads", REPO / "checkpoints"):
        if folder.is_dir():
            candidates.extend(sorted(folder.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True))

    valid = [p for p in candidates if p.is_file() and (_checkpoint_dims(p) or (0, 0))[1] == NUM_JOINTS]
    if not valid:
        raise SystemExit(
            "[auto-live] no usable .pt checkpoint found. Drop one into "
            f"{REPO / 'checkpoints'} or pass --checkpoint /path/to/model.pt"
        )
    # Newest wins; the user's freshly-downloaded checkpoint normally has the
    # latest mtime.
    return max(valid, key=lambda p: p.stat().st_mtime)


def _kaggle_note() -> str:
    has_cli = shutil.which("kaggle") is not None
    has_cfg = (Path.home() / ".kaggle" / "kaggle.json").is_file()
    if has_cli and has_cfg:
        return ""
    return (
        "[auto-live] Kaggle CLI/config not available — using a local checkpoint. "
        f"Drop a Kaggle .pt into {REPO / 'checkpoints'} (or pass --checkpoint)."
    )


def find_deploy(ckpt: Path, explicit: str | None) -> str | None:
    """Pick a deploy.yaml whose one-step width divides this actor's input width."""
    import yaml

    dims = _checkpoint_dims(ckpt) or (None, None)
    in_dim = dims[0]
    candidates = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    candidates += [
        ckpt.parent / "deploy.yaml",
        ckpt.parent / "params" / "deploy.yaml",
        ckpt.parent.parent / "params" / "deploy.yaml",
        REPO / "submission" / "deploy.yaml",
    ]
    for cand in candidates:
        if not cand.is_file():
            continue
        try:
            cfg = yaml.safe_load(cand.read_text())
        except Exception:
            continue
        n1 = (cfg or {}).get("num_one_step_obs")
        if not n1:
            obs = (cfg or {}).get("observations") or []
            n1 = sum(drv.ONE_STEP_TERM_DIMS.get(t.get("name"), 0) for t in obs) or None
        if in_dim is not None and n1 is not None and in_dim % int(n1) != 0:
            continue
        return str(cand)
    return None


# --------------------------------------------------------------------------- #
# Live state shared between the Tk thread, terminal thread and sim thread.
# --------------------------------------------------------------------------- #
class LiveState:
    def __init__(self, args):
        self.cmd_vx = float(args.vx)
        self.cmd_vy = float(args.vy)
        self.cmd_wz = float(args.wz)
        self.height_off = 0.0
        self.stair_h = float(getattr(args, 'stair_height', 0.08))
        self.assist_center = False
        self.pitch_cmd = 0.0
        self.roll_cmd = 0.0
        self.payload_kg = 0.0
        self.push_force = float(args.push_force)
        self.push_dir = 1.0
        self.push_request = None          # (force_N, direction) consumed by sim
        self.reset_requested = False
        self.terrain = args.terrain
        self.terrain_next = None
        self.running = True
        self.plot_requested = False
        self.sim_t = 0.0
        self.gt_vx = self.gt_vy = self.gt_wz = self.gt_2d = 0.0
        self.gt_z = 0.0
        self.roll_deg = self.pitch_deg = 0.0
        self.tau_rms = self.power_W = 0.0
        self.policy_ticks = 0
        self.status = "starting"
        self.telemetry: list[dict] = []
        self.events: list[dict] = []


# --------------------------------------------------------------------------- #
# Policy + observation helpers (mirrors eval_policy_dhav1w.rollout exactly).
# --------------------------------------------------------------------------- #
def _quat_to_rpy(q) -> tuple[float, float, float]:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    roll = math.degrees(math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x)))))
    yaw = math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
    return roll, pitch, yaw


def _group_rms(tau: np.ndarray) -> tuple[float, float, float, float]:
    def rms(idx):
        return float(np.sqrt(np.mean(np.square(tau[idx])))) if len(idx) else 0.0

    return rms(HIP_COLS), rms(THIGH_COLS), rms(CALF_COLS), rms(WHEEL_COLS)


def _reset_pose(data, idx, rt, spawn_dz: float) -> np.ndarray:
    mujoco.mj_resetData(data.model, data)
    qadr = idx.floating_base_qadr
    data.qpos[qadr + 2] = rt.spawn_z + spawn_dz
    data.qpos[qadr + 3:qadr + 7] = (1.0, 0.0, 0.0, 0.0)
    for i in range(NUM_JOINTS):
        data.qpos[idx.qpos_idx[i]] = rt.default_joint_pos[i]
    mujoco.mj_forward(data.model, data)
    return data.qpos.copy()


def run_session(model, data, rt, idx, viewer, state: LiveState, args) -> str:
    sim_dt = float(model.opt.timestep)
    decimation = max(1, int(round(rt.policy_dt / sim_dt)))
    base_id = idx.base_id
    orig_mass = float(model.body_mass[base_id])
    qadr = idx.floating_base_qadr
    spawn_dz = scenebuild.DROP_HEIGHT if state.terrain == "drop" else 0.0

    home_qpos = _reset_pose(data, idx, rt, spawn_dz)
    home_qvel = data.qvel.copy()
    state.status = f"running ({state.terrain})"

    pose_meta = rt.pose_meta or {}
    height_lo, height_hi = pose_meta.get("height_range", (-0.30, 0.05))

    pos_mask = np.array([k == "position" for k in rt.per_joint_kind], dtype=bool)
    qpos_idx_arr = np.asarray(idx.qpos_idx, dtype=int)
    dof_idx_arr = np.asarray(idx.dof_idx, dtype=int)

    obs_history = np.zeros(rt.num_obs_history, dtype=np.float32)
    history_primed = False
    last_action = np.zeros(NUM_JOINTS, dtype=np.float32)
    targets = rt.default_joint_pos.copy()
    for i in range(NUM_JOINTS):
        if rt.per_joint_kind[i] == "velocity":
            targets[i] = 0.0

    push_until = -1.0
    push_dir = 1.0
    push_force = 0.0
    last_payload = state.payload_kg
    wall_anchor = time.perf_counter()
    sim_anchor = float(data.time)
    step = 0

    while state.running:
        sim_t = float(data.time)
        state.sim_t = sim_t

        if state.terrain_next and state.terrain_next != state.terrain:
            state.terrain = state.terrain_next
            state.terrain_next = None
            return "terrain"

        if state.reset_requested:
            data.qpos[:] = home_qpos
            data.qvel[:] = home_qvel
            mujoco.mj_forward(model, data)
            state.reset_requested = False
            state.events.append({"type": "reset", "t0": sim_t, "t1": sim_t, "value": 0.0})

        if state.push_request is not None:
            f, d = state.push_request
            state.push_request = None
            push_until = sim_t + float(args.push_duration)
            push_dir, push_force = float(d), float(f)
            state.events.append(
                {"type": "push", "t0": sim_t, "t1": push_until, "value": push_dir * push_force}
            )

        if abs(state.payload_kg - last_payload) > 1e-9:
            state.events.append(
                {"type": "payload", "t0": sim_t, "t1": sim_t, "value": state.payload_kg}
            )
            last_payload = state.payload_kg

        if step % decimation == 0:
            jpos = np.array([data.qpos[idx.qpos_idx[i]] for i in range(NUM_JOINTS)], dtype=np.float32)
            jvel = np.array([data.qvel[idx.dof_idx[i]] for i in range(NUM_JOINTS)], dtype=np.float32)
            rot = drv._rot_from_quat(data.xquat[base_id])
            roll_d, pitch_d, yaw_d = _quat_to_rpy(data.xquat[base_id])
            if state.assist_center and state.terrain.startswith("stairs"):
                y_w = float(data.xpos[base_id][1])
                yaw_r = math.radians(yaw_d)
                state.cmd_vy = float(np.clip(-1.2 * y_w - 0.2 * state.gt_vy, -0.5, 0.5))
                state.cmd_wz = float(np.clip(-1.5 * yaw_r - 0.1 * state.gt_wz, -0.5, 0.5))
            proj_grav = (rot.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
            ang_vel = (rot.T @ data.cvel[base_id][:3]).astype(np.float32)

            joint_pos_rel = jpos - rt.default_joint_pos
            for j in WHEEL_COLS:
                joint_pos_rel[j] = 0.0
            jvel_obs = jvel[rt.legacy_jvel_perm] if rt.legacy_jvel_perm is not None else jvel

            def _term(name: str, raw: np.ndarray, scale: float = 1.0) -> np.ndarray:
                clip = rt.term_clips.get(name)
                if clip is not None:
                    raw = np.clip(raw, clip[0], clip[1])
                return raw * scale

            # THE OVERRIDE: the command block is rebuilt from live state on
            # every policy tick, not held fixed per rollout.
            cmd_vel = np.array(
                [state.cmd_vx, state.cmd_vy, state.cmd_wz], dtype=np.float32
            )
            parts = [
                _term("velocity_commands", cmd_vel),
                _term("base_ang_vel", ang_vel, rt.ang_vel_scale),
                _term("projected_gravity", proj_grav),
                _term("joint_pos_rel", joint_pos_rel),
                _term("joint_vel_rel", jvel_obs, rt.joint_vel_scale),
                _term("last_action", last_action),
            ]
            if rt.has_pose_cmd:
                h = float(np.clip(state.height_off, height_lo, height_hi))
                p_lo, p_hi = pose_meta.get("pitch_range", (-0.3, 0.3))
                r_lo, r_hi = pose_meta.get("roll_range", (-0.2, 0.2))
                p = float(np.clip(state.pitch_cmd, p_lo, p_hi))
                r = float(np.clip(state.roll_cmd, r_lo, r_hi))
                pose_cmd = np.array([h, p, r], dtype=np.float32)
                parts.append(_term("pose_commands", pose_cmd))
            current_obs = np.concatenate(parts).astype(np.float32)

            if not history_primed and rt.backfill_history:
                obs_history = np.tile(current_obs, rt.num_obs_history // rt.num_one_step_obs)
            else:
                obs_history = np.concatenate(
                    [current_obs, obs_history[: rt.num_obs_history - rt.num_one_step_obs]]
                )
            history_primed = True
            if not rt.is_v2:
                obs_history = np.clip(obs_history, -100.0, 100.0)
            obs_history = obs_history.astype(np.float32)

            net_in = drv._policy_input(
                obs_history, rt.history_layout, rt.num_one_step_obs, rt.has_pose_cmd
            )
            import torch

            with torch.no_grad():
                a = rt.policy.act_inference(torch.from_numpy(net_in).unsqueeze(0))
            actions = a.squeeze(0).cpu().numpy().astype(np.float32)
            if not np.all(np.isfinite(actions)):
                actions = np.zeros(NUM_JOINTS, dtype=np.float32)
            if rt.raw_action_clip is not None:
                actions = np.clip(actions, -rt.raw_action_clip, rt.raw_action_clip)
            last_action = actions.copy()

            for a_i in range(NUM_JOINTS):
                j = int(rt.action_to_joint[a_i])
                if rt.per_joint_kind[j] == "position":
                    raw_t = float(rt.default_joint_pos[j]) + float(actions[a_i]) * float(rt.per_joint_scale[j])
                else:
                    raw_t = float(actions[a_i]) * float(rt.per_joint_scale[j])
                targets[j] = float(np.clip(raw_t, rt.target_lo[j], rt.target_hi[j]))

            tau_des = np.where(
                pos_mask,
                rt.kp * (targets - jpos) + rt.kd * (-jvel),
                rt.kd * (targets - jvel),
            )
            tau = rt.actuator.clip(tau_des, jvel)[0].astype(np.float32)

            v_world = data.qvel[0:3].copy()
            v_body = rot.T @ v_world
            gt_wz = float(ang_vel[2])
            tau_rms = float(np.sqrt(np.mean(np.square(tau)))) if tau.size else 0.0
            power = float(np.sum(np.maximum(tau * jvel, 0.0)))
            hip, thigh, calf, wheel = _group_rms(tau)

            state.gt_vx, state.gt_vy, state.gt_wz = float(v_body[0]), float(v_body[1]), gt_wz
            state.gt_2d = float(np.linalg.norm(v_world[0:2]))
            state.gt_z = float(data.xpos[base_id][2])
            state.roll_deg, state.pitch_deg = roll_d, pitch_d
            state.tau_rms, state.power_W = tau_rms, power
            state.policy_ticks += 1

            state.telemetry.append({
                "t": sim_t,
                "cmd_vx": state.cmd_vx, "gt_vx": state.gt_vx,
                "cmd_vy": state.cmd_vy, "gt_vy": state.gt_vy,
                "cmd_wz": state.cmd_wz, "gt_wz": gt_wz,
                "gt_2d": state.gt_2d, "height_z": state.gt_z,
                "x": float(data.xpos[base_id][0]),
                "y": float(data.xpos[base_id][1]),
                "roll_deg": roll_d, "pitch_deg": pitch_d, "yaw_deg": yaw_d,
                "push_N": push_dir * push_force if sim_t <= push_until else 0.0,
                "payload_kg": state.payload_kg,
                "wheel_target": float(np.mean(targets[WHEEL_COLS])),
                "wheel_vel": float(np.mean(jvel[WHEEL_COLS])),
                "tau_hip": hip, "tau_thigh": thigh, "tau_calf": calf,
                "tau_wheel": wheel, "power_W": power,
                "terrain": state.terrain,
            })

        # --- physics-rate PD + external wrenches ---------------------------
        R = data.xmat[base_id].reshape(3, 3).copy()
        data.xfrc_applied[base_id, :] = 0.0
        if sim_t <= push_until:
            data.xfrc_applied[base_id, 0:3] += R @ np.array([0.0, push_dir * push_force, 0.0])
        # Requested semantics: mass on the trunk plus an explicit downward
        # wrench of -m*g.
        data.xfrc_applied[base_id, 2] += -state.payload_kg * G
        model.body_mass[base_id] = orig_mass + state.payload_kg

        q_step = data.qpos[qpos_idx_arr]
        dq_step = data.qvel[dof_idx_arr]
        tau_step_des = np.where(
            pos_mask,
            rt.kp * (targets - q_step) + rt.kd * (-dq_step),
            rt.kd * (targets - dq_step),
        )
        tau_step = rt.actuator.clip(tau_step_des, dq_step)[0]
        for i in range(NUM_JOINTS):
            if idx.act_idx[i] >= 0 and np.isfinite(tau_step[i]):
                data.ctrl[idx.act_idx[i]] = tau_step[i]

        mujoco.mj_step(model, data)

        if viewer is not None and step % decimation == 0:
            if not viewer.is_running():
                return "viewer"
            viewer.sync()
            target_wall = wall_anchor + (data.time - sim_anchor)
            now = time.perf_counter()
            if now < target_wall:
                time.sleep(target_wall - now)

        step += 1
        if args.duration > 0 and (data.time - sim_anchor) >= args.duration:
            return "duration"

    return "quit"


# --------------------------------------------------------------------------- #
# Phase 4: telemetry + 4-panel report.
# --------------------------------------------------------------------------- #
def write_csv(state: LiveState, path: Path) -> None:
    if not state.telemetry:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(state.telemetry[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(state.telemetry)


def _shade_events(ax, t, rows, ylim) -> None:
    push = np.array([abs(r["push_N"]) > 1.0 for r in rows])
    payload = np.array([r["payload_kg"] > 0.1 for r in rows])
    if push.any():
        ax.fill_between(t, ylim[0], ylim[1], where=push, color="#e74c3c",
                        alpha=0.14, step="post", label="push")
    if payload.any():
        ax.fill_between(t, ylim[0], ylim[1], where=payload, color="#f39c12",
                        alpha=0.12, step="post", label="payload")


def make_plots(state: LiveState, ckpt: Path, terrain: str) -> Path | None:
    import matplotlib.pyplot as plt

    rows = state.telemetry
    if len(rows) < 3:
        print("[auto-live] not enough telemetry for a plot (run longer).")
        return None

    t = np.array([r["t"] for r in rows])
    get = lambda k: np.array([r[k] for r in rows], dtype=float)  # noqa: E731

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(state, CSV_PATH)

    fig, axs = plt.subplots(2, 2, figsize=(16.0, 10.0))
    fig.suptitle(
        f"DHAV-1W live lab — {ckpt.name} — terrain: {terrain} — "
        f"{len(rows)} policy ticks, {t[-1] - t[0]:.1f} s",
        fontsize=14, fontweight="bold",
    )

    # Panel 1: forward & lateral tracking, event shading.
    ax = axs[0, 0]
    ax.plot(t, get("cmd_vx"), "k--", lw=2.0, label="cmd vx")
    ax.plot(t, get("gt_vx"), "#2ecc71", lw=1.8, label="gt vx")
    ax.plot(t, get("cmd_vy"), "k:", lw=1.8, label="cmd vy")
    ax.plot(t, get("gt_vy"), "#3498db", lw=1.6, label="gt vy")
    ax.set_ylabel("speed [m/s]", fontweight="bold")
    ax.set_title("A. Commanded vs Ground-Truth vx / vy", fontweight="bold")
    ax.grid(alpha=0.3)
    _shade_events(ax, t, rows, ax.get_ylim())
    handles, labels = ax.get_legend_handles_labels()
    seen = {}
    for h, l in zip(handles, labels):
        seen.setdefault(l, h)
    ax.legend(seen.values(), seen.keys(), loc="best", fontsize=8)

    # Panel 2: yaw tracking + 2D world speed envelope.
    ax = axs[0, 1]
    ax.plot(t, get("cmd_wz"), "k--", lw=2.0, label="cmd wz")
    ax.plot(t, get("gt_wz"), "#8e44ad", lw=1.8, label="gt wz")
    ax.set_ylabel("yaw rate [rad/s]", fontweight="bold")
    ax.set_title("B. Yaw Rate + 2D World Speed", fontweight="bold")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(t, get("gt_2d"), "#16a085", lw=1.5, alpha=0.8, label="2D world speed")
    ax2.set_ylabel("2D world speed [m/s]", color="#16a085", fontweight="bold")
    _shade_events(ax, t, rows, ax.get_ylim())
    lines, labs = ax.get_legend_handles_labels()
    l2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(lines + l2, labs + lab2, loc="best", fontsize=8)

    # Panel 3: height compression + roll/pitch recovery.
    ax = axs[1, 0]
    ax.plot(t, get("height_z"), "#2980b9", lw=2.0, label="trunk z")
    ax.axhline(0.44049, color="#2980b9", ls=":", lw=1.0, label="nominal 0.4405 m")
    ax.set_ylabel("height [m]", color="#2980b9", fontweight="bold")
    ax.set_xlabel("time [s]", fontweight="bold")
    ax.set_title("C. Height Compression + Attitude Recovery", fontweight="bold")
    ax.grid(alpha=0.3)
    ax3 = ax.twinx()
    ax3.plot(t, get("roll_deg"), "#8e44ad", lw=1.2, alpha=0.85, label="roll")
    ax3.plot(t, get("pitch_deg"), "#d35400", lw=1.2, alpha=0.85, label="pitch")
    ax3.set_ylabel("roll / pitch [deg]", color="#8e44ad", fontweight="bold")
    lines, labs = ax.get_legend_handles_labels()
    l3, lab3 = ax3.get_legend_handles_labels()
    ax.legend(lines + l3, labs + lab3, loc="best", fontsize=8)

    # Panel 4: torque by actuator group + mechanical power.
    ax = axs[1, 1]
    ax.plot(t, get("tau_hip"), lw=1.4, label="hip RMS")
    ax.plot(t, get("tau_thigh"), lw=1.4, label="thigh RMS")
    ax.plot(t, get("tau_calf"), lw=1.4, label="calf RMS")
    ax.plot(t, get("tau_wheel"), lw=1.4, label="wheel RMS")
    ax.set_ylabel("torque RMS [N*m]", fontweight="bold")
    ax.set_xlabel("time [s]", fontweight="bold")
    ax.set_title("D. Actuator Group Torque + Mechanical Power", fontweight="bold")
    ax.grid(alpha=0.3)
    ax4 = ax.twinx()
    ax4.plot(t, get("power_W"), "#16a085", lw=1.6, alpha=0.8, label="mech power")
    ax4.set_ylabel("mechanical power [W]", color="#16a085", fontweight="bold")
    lines, labs = ax.get_legend_handles_labels()
    l4, lab4 = ax4.get_legend_handles_labels()
    ax.legend(lines + l4, labs + lab4, loc="best", fontsize=8)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(PLOT_PATH, dpi=160)
    plt.close(fig)
    print(f"[auto-live] report:  {PLOT_PATH}")
    print(f"[auto-live] csv:     {CSV_PATH}")
    _open_path(PLOT_PATH)
    return PLOT_PATH


def _open_path(path: Path) -> None:
    for cmd in (["xdg-open", str(path)], ["open", str(path)]):
        if shutil.which(cmd[0]) is None:
            continue
        try:
            subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
        except Exception:
            continue


# --------------------------------------------------------------------------- #
# Phase 3: GUI + keyboard.
# --------------------------------------------------------------------------- #
SLIDER_SPEC = {
    "cmd_vx": ("1. Forward vx [m/s]", -1.5, 3.5, 0.05),
    "cmd_vy": ("2. Lateral vy [m/s]", -1.0, 1.0, 0.05),
    "cmd_wz": ("3. Yaw rate wz [rad/s]", -1.5, 1.5, 0.05),
    "height_off": ("4. Height offset [m]", -0.30, 0.05, 0.01),
    "pitch_cmd": ("5. Pitch command [rad]", -0.30, 0.30, 0.01),
    "roll_cmd": ("6. Roll command [rad]", -0.20, 0.20, 0.01),
    "stair_h": ("Stair rise [m]", 0.02, 0.10, 0.005),
    "payload_kg": ("7. Payload on trunk [kg]", 0.0, 15.0, 0.5),
    "push_force": ("8. Push force [N]", 250.0, 300.0, 5.0),
}


def handle_key(state: LiveState, key: str, sliders: dict | None = None) -> None:
    def bump(k: str, d: float) -> None:
        _, lo, hi, _ = SLIDER_SPEC[k]
        setattr(state, k, float(np.clip(getattr(state, k) + d, lo, hi)))
        if sliders and k in sliders:
            sliders[k].set(getattr(state, k))

    key = key.lower()
    if key == "w":
        bump("cmd_vx", 0.1)
    elif key == "s":
        bump("cmd_vx", -0.1)
    elif key == "a":
        bump("cmd_vy", 0.1)
    elif key == "d":
        bump("cmd_vy", -0.1)
    elif key == "q":
        bump("cmd_wz", 0.1)
    elif key == "e":
        bump("cmd_wz", -0.1)
    elif key == "t":
        bump("pitch_cmd", 0.02)
    elif key == "g":
        bump("pitch_cmd", -0.02)
    elif key == "y":
        bump("roll_cmd", 0.02)
    elif key == "h":
        bump("roll_cmd", -0.02)
    elif key in ("plus", "equal"):
        bump("payload_kg", 1.0)
    elif key == "minus":
        bump("payload_kg", -1.0)
    elif key == "space":
        state.push_request = (state.push_force, 1.0)
    elif key == "c":
        state.assist_center = not state.assist_center
    elif key == "r":
        state.reset_requested = True
    elif key == "p":
        state.plot_requested = True
        state.running = False
    elif key in "1234":
        state.terrain_next = TERRAINS[int(key) - 1]
    elif key in ("escape", "esc"):
        state.running = False


def _set_slider(state: LiveState, key: str, value: float) -> None:
    setattr(state, key, value)
    if key == "stair_h":
        state.terrain_next = "stairs"


def start_gui(state: LiveState) -> None:
    import tkinter as tk

    try:
        root = tk.Tk()
    except Exception as e:  # no display
        print(f"[auto-live] GUI unavailable ({e}); terminal shortcuts still work.")
        return

    root.title("DHAV-1W Live Lab — true 50 Hz command override")
    root.geometry("520x840")
    root.configure(bg="#141820")

    hud_var = tk.StringVar(value="Starting MuJoCo 3D simulation...")
    tk.Label(
        root, textvariable=hud_var, justify="left", bg="#0d1017", fg="#00ffcc",
        font=("Consolas", 10, "bold"), padx=10, pady=10, relief="sunken",
    ).pack(fill="x", padx=12, pady=10)

    sliders: dict = {}
    for key, (title, lo, hi, step) in SLIDER_SPEC.items():
        frame = tk.Frame(root, bg="#141820")
        frame.pack(fill="x", padx=14, pady=2)
        tk.Label(frame, text=title, bg="#141820", fg="#ffffff",
                 font=("Arial", 9, "bold")).pack(anchor="w")
        scale = tk.Scale(
            frame, from_=lo, to=hi, resolution=step, orient="horizontal",
            bg="#222936", fg="#00ffcc", troughcolor="#0d1017", highlightthickness=0,
            command=lambda v, k=key: (_set_slider(state, k, float(v))),
        )
        scale.set(getattr(state, key))
        scale.pack(fill="x")
        sliders[key] = scale

    # Terrain selector.
    tf = tk.Frame(root, bg="#141820")
    tf.pack(fill="x", padx=14, pady=4)
    tk.Label(tf, text="Terrain (hot reload)", bg="#141820", fg="#ffffff",
             font=("Arial", 9, "bold")).pack(anchor="w")
    terrain_var = tk.StringVar(value=state.terrain)
    row = tk.Frame(tf, bg="#141820")
    row.pack(anchor="w")
    for name in TERRAINS:
        tk.Radiobutton(
            row, text=name, value=name, variable=terrain_var,
            bg="#141820", fg="#00ffcc", selectcolor="#222936",
            activebackground="#141820", font=("Arial", 9),
            command=lambda n=name: setattr(state, "terrain_next", n),
        ).pack(side="left")

    assist_var = tk.BooleanVar(value=state.assist_center)
    tk.Checkbutton(
        tf, text="Keep centered on stairs (auto vy/wz)", variable=assist_var,
        bg="#141820", fg="#00ffcc", selectcolor="#222936", activebackground="#141820",
        font=("Arial", 9), command=lambda: setattr(state, "assist_center", assist_var.get()),
    ).pack(anchor="w", pady=(2, 0))

    actions = tk.Frame(root, bg="#141820")
    actions.pack(pady=6)
    tk.Button(actions, text="SHOVE LEFT", bg="#c0392b", fg="white",
              font=("Arial", 9, "bold"), padx=8, pady=4,
              command=lambda: setattr(state, "push_request", (state.push_force, 1.0))
              ).grid(row=0, column=0, padx=4)
    tk.Button(actions, text="SHOVE RIGHT", bg="#d35400", fg="white",
              font=("Arial", 9, "bold"), padx=8, pady=4,
              command=lambda: setattr(state, "push_request", (state.push_force, -1.0))
              ).grid(row=0, column=1, padx=4)
    tk.Button(actions, text="RESET POSE", bg="#8e44ad", fg="white",
              font=("Arial", 9, "bold"), padx=8, pady=4,
              command=lambda: setattr(state, "reset_requested", True)
              ).grid(row=0, column=2, padx=4)
    tk.Button(actions, text="PLOT + EXIT", bg="#27ae60", fg="white",
              font=("Arial", 9, "bold"), padx=8, pady=4,
              command=lambda: (setattr(state, "plot_requested", True),
                               setattr(state, "running", False))
              ).grid(row=0, column=3, padx=4)

    tk.Label(
        root,
        text="keys: w/s vx · a/d vy · q/e wz · t/g pitch · y/h roll · "
             "space shove · c center-assist · r reset · 1-4 terrain · +/- payload · p plot/exit",
        bg="#141820", fg="#7f8c8d", font=("Consolas", 8), wraplength=480,
    ).pack(pady=2)

    root.bind_all("<KeyPress>", lambda e: handle_key(state, e.keysym, sliders))
    root.protocol("WM_DELETE_WINDOW", lambda: setattr(state, "running", False))

    def refresh() -> None:
        if not state.running:
            # Do NOT destroy the Tk root here. Tcl aborts if its interpreter is
            # torn down while the sim/plot thread is still running. The process
            # hard-exits after the report is saved (see _finish), which reaps
            # the window without a cross-thread Tcl teardown.
            hud_var.set("Stopped — saving report…")
            root.after(200, refresh)
            return
        evx = state.gt_vx - state.cmd_vx
        evy = state.gt_vy - state.cmd_vy
        ewz = state.gt_wz - state.cmd_wz
        hud_var.set(
            f"TIME {state.sim_t:7.2f} s | ticks {state.policy_ticks:6d} | {state.status}\n"
            "------------------------------------------------------------\n"
            "AXIS      COMMANDED      GROUND TRUTH      ERROR\n"
            f"v_x   {state.cmd_vx:+8.2f} m/s   {state.gt_vx:+8.2f} m/s   {evx:+6.2f}\n"
            f"v_y   {state.cmd_vy:+8.2f} m/s   {state.gt_vy:+8.2f} m/s   {evy:+6.2f}\n"
            f"w_z   {state.cmd_wz:+8.2f} r/s   {state.gt_wz:+8.2f} r/s   {ewz:+6.2f}\n"
            "------------------------------------------------------------\n"
            f"2D world speed : {state.gt_2d:6.2f} m/s ({state.gt_2d * 3.6:6.2f} km/h)\n"
            f"trunk height   : {state.gt_z:6.3f} m | payload +{state.payload_kg:5.1f} kg\n"
            f"roll / pitch   : {state.roll_deg:+6.1f} / {state.pitch_deg:+6.1f} deg\n"
            f"tau RMS        : {state.tau_rms:6.2f} Nm | power {state.power_W:7.1f} W"
        )
        root.after(30, refresh)

    root.after(30, refresh)
    try:
        root.mainloop()
    except Exception as e:
        print(f"[auto-live] GUI stopped: {e}")


def start_terminal_keys(state: LiveState) -> None:
    try:
        import termios
        import tty

        fd = sys.stdin.fileno()
        if not os.isatty(fd):
            return
        old = termios.tcgetattr(fd)
    except Exception:
        return

    def loop() -> None:
        try:
            tty.setcbreak(fd)
            while state.running:
                r, _, _ = select.select([sys.stdin], [], [], 0.1)
                if not r:
                    continue
                ch = sys.stdin.read(1)
                if ch:
                    handle_key(state, ch)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)

    threading.Thread(target=loop, daemon=True).start()


# --------------------------------------------------------------------------- #
# Main.
# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--deploy-cfg", default=None)
    ap.add_argument("--terrain", choices=TERRAINS, default="flat")
    ap.add_argument("--stair-height", type=float, default=0.08,
                    help="Stair riser for the stairs terrain [m] (default 0.08).")
    ap.add_argument("--vx", type=float, default=1.0)
    ap.add_argument("--vy", type=float, default=0.0)
    ap.add_argument("--wz", type=float, default=0.0)
    ap.add_argument("--push-force", type=float, default=275.0)
    ap.add_argument("--push-duration", type=float, default=0.35)
    ap.add_argument("--duration", type=float, default=0.0,
                    help="Stop after this many simulated seconds (0 = forever).")
    ap.add_argument("--height-min", type=float, default=None,
                    help="Lowest height command deviation (default: trained range).")
    ap.add_argument("--no-viewer", action="store_true")
    ap.add_argument("--no-gui", action="store_true")
    ap.add_argument("--headless", action="store_true",
                    help="Alias for --no-viewer --no-gui (smoke test).")
    add_actuator_args(ap)
    args = ap.parse_args(argv)
    if args.headless:
        args.no_viewer = True
        args.no_gui = True
    return args


def main(argv=None) -> int:
    args = parse_args(argv)

    print("=" * 74)
    print(" DHAV-1W AUTO LIVE LAB")
    print("=" * 74)
    note = _kaggle_note()
    if note:
        print(note)

    ckpt = find_checkpoint(args.checkpoint)
    deploy = find_deploy(ckpt, args.deploy_cfg)
    print(f"[auto-live] checkpoint: {ckpt}")
    print(f"[auto-live] deploy.yaml: {deploy or '<none — DHAV1W defaults>'}")

    rt = ep.build_runtime(
        label=ckpt.stem, policy_path=str(ckpt), deploy_override=deploy, legacy=False,
        cmd_pose=None, height_min=args.height_min, actuator_args=args,
    )
    print(f"[auto-live] actor: {rt.num_obs_history}-d input, "
          f"history={rt.num_obs_history // rt.num_one_step_obs}, layout={rt.history_layout}")

    state = LiveState(args)
    if not args.no_gui:
        threading.Thread(target=start_gui, args=(state,), daemon=True).start()
    start_terminal_keys(state)

    terrain = args.terrain
    reason = "quit"
    while state.running:
        token = ep.terrain_to_token(
            terrain, state.stair_h, 0.06, drop_height=scenebuild.DROP_HEIGHT
        )
        scene = scenebuild.resolve_scene(token)
        print(f"[auto-live] terrain {terrain!r} -> {scene}")
        model = load_model(str(scene))
        data = mujoco.MjData(model)
        idx = ep.index_model(model)

        viewer = None
        if not args.no_viewer:
            from mujoco import viewer as mjviewer

            viewer = mjviewer.launch_passive(model, data)
            ep._setup_viewer_cam(viewer, model, idx.base_id)
            print("[auto-live] viewer launched (close it or press p to plot + exit)")

        try:
            reason = run_session(model, data, rt, idx, viewer, state, args)
        finally:
            if viewer is not None:
                viewer.close()

        if reason == "terrain":
            terrain = state.terrain
            continue
        break

    state.running = False
    print(f"[auto-live] stopped ({reason}), {len(state.telemetry)} telemetry rows")
    if state.telemetry:
        make_plots(state, ckpt, terrain)
    return 0


def _finish(code: int = 0) -> None:
    """Exit without Tcl's cross-thread teardown abort.

    The Tk control window lives in a worker thread (as the existing
    live_controller does). On interpreter shutdown CPython finalizes the Tcl
    interpreter from the main thread and Tcl aborts with
    ``Tcl_AsyncDelete: async handler deleted by the wrong thread``. The report
    is already saved and handed to the image viewer by this point, so skip the
    teardown entirely.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    _finish(main())
