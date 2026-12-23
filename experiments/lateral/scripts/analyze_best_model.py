#!/usr/bin/env python
"""Diagnostics for the latest DHAV-1W policy: ranges, torque, drift, terrain
sensitivity, latency, rates, slip, vmax, acceleration, jerk, and CoM margin.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import deque
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon
from scipy.spatial import ConvexHull, Delaunay

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

import mujoco  # noqa: E402

import eval_policy_dhav1w as ev  # noqa: E402
import sim2sim_mujoco_dhav1w as drv  # noqa: E402
import _scene_builder as scenebuild  # noqa: E402
from _scene_load import load_model  # noqa: E402
from _contacts import ContactProbe, SelfContactProbe  # noqa: E402

LEG_COLS = [i for i in range(drv.NUM_JOINTS) if i not in drv.WHEEL_COLUMN_IDX]
WHEEL_COLS = list(drv.WHEEL_COLUMN_IDX)
JOINT_NAMES = list(drv.POLICY_JOINT_NAMES)
LEG_NAMES = [JOINT_NAMES[i] for i in LEG_COLS]
WHEEL_NAMES = [JOINT_NAMES[i] for i in WHEEL_COLS]

TERRAIN_ORDER = ["flat", "uneven", "stairs"]
TERRAIN_LABEL = {"flat": "flat", "uneven": "uneven 10 cm", "stairs": "stairs 10 cm"}
TERRAIN_COLOR = {"flat": "#1f77b4", "uneven": "#d62728", "stairs": "#2ca02c"}
WHEEL_LABEL = ["FL", "FR", "RL", "RR"]


def _clean(obj):
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _finite(x, default=np.nan):
    x = np.asarray(x, dtype=float)
    return x[np.isfinite(x)]


def _mean(x, default=np.nan):
    x = _finite(x)
    return float(x.mean()) if x.size else default


def _min(x, default=np.nan):
    x = _finite(x)
    return float(x.min()) if x.size else default


def _max(x, default=np.nan):
    x = _finite(x)
    return float(x.max()) if x.size else default


def _pct(x, q, default=np.nan):
    x = _finite(x)
    return float(np.percentile(x, q)) if x.size else default


def _rms(x, default=np.nan):
    x = _finite(x)
    return float(np.sqrt(np.mean(np.square(x)))) if x.size else default


def _ss_mask(t, transient):
    t = np.asarray(t, dtype=float)
    if len(t) == 0:
        return np.zeros(0, dtype=bool)
    start = min(float(transient), 0.5 * float(t[-1]))
    m = t >= start
    return m if m.sum() >= 3 else np.ones_like(t, dtype=bool)


def _segment_distance(p, a, b):
    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-18:
        return float(np.linalg.norm(p - a))
    t = float(np.clip((p - a) @ ab / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def _support_margin(points, com_xy):
    points = np.asarray(points, dtype=float)
    if points.shape[0] < 3:
        return np.nan
    try:
        hull = ConvexHull(points)
    except Exception:
        return np.nan
    poly = points[hull.vertices]
    inside = Delaunay(poly).find_simplex(com_xy.reshape(1, 2))[0] >= 0
    d = min(_segment_distance(com_xy, poly[i], poly[(i + 1) % len(poly)])
            for i in range(len(poly)))
    return float(d if inside else -d)


def _support_metrics(model, data, base_id, wheel_gids, com_xy):
    contact_points = []
    for ci in range(data.ncon):
        con = data.contact[ci]
        if con.geom1 not in wheel_gids and con.geom2 not in wheel_gids:
            continue
        f6 = np.zeros(6, dtype=np.float64)
        mujoco.mj_contactForce(model, data, ci, f6)
        if abs(float(f6[0])) >= 1.0:
            contact_points.append(np.asarray(con.pos[:2], dtype=float))
    source = "contact"
    points = contact_points
    if len(points) < 3:
        points = [np.asarray(data.geom_xpos[g][:2], dtype=float) for g in wheel_gids]
        source = "wheel_centers"
    points = np.asarray(points, dtype=float)
    if points.shape[0] == 0:
        return np.nan, np.nan, 0, source, points
    centroid = points.mean(axis=0)
    offset = float(np.linalg.norm(com_xy - centroid))
    margin = _support_margin(points, com_xy)
    return margin, offset, int(points.shape[0]), source, points


def _joint_meta(model):
    meta = {}
    for i, name in enumerate(JOINT_NAMES):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        limited = bool(model.jnt_limited[jid])
        lo, hi = (float(model.jnt_range[jid][0]), float(model.jnt_range[jid][1])) if limited else (np.nan, np.nan)
        meta[name] = {
            "index": i,
            "joint_id": int(jid),
            "limited": limited,
            "range": [lo, hi],
            "axis": np.asarray(model.jnt_axis[jid], dtype=float).tolist(),
        }
    return meta


def _reset(model, data, rt, idx, spawn_dz=0.0):
    mujoco.mj_resetData(model, data)
    qadr = idx.floating_base_qadr
    data.qpos[qadr + 2] = rt.spawn_z + spawn_dz
    data.qpos[qadr + 3] = 1.0
    data.qpos[qadr + 4:qadr + 7] = 0.0
    for i in range(drv.NUM_JOINTS):
        data.qpos[idx.qpos_idx[i]] = rt.default_joint_pos[i]
    mujoco.mj_forward(model, data)


def rollout(model, data, rt, idx, cmd_vel, duration, spawn_dz=0.0,
            obs_delay_ticks=0, run_id="", terrain="", phase="main"):
    sim_dt = float(model.opt.timestep)
    decimation = max(1, int(round(rt.policy_dt / sim_dt)))
    max_steps = int(round(duration / sim_dt))
    cmd_vel = np.asarray(cmd_vel, dtype=np.float32)
    pos_mask = np.array([k == "position" for k in rt.per_joint_kind], dtype=bool)
    qpos_arr = np.asarray(idx.qpos_idx, dtype=int)
    dof_arr = np.asarray(idx.dof_idx, dtype=int)
    bjid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base")
    base_dof = int(model.jnt_dofadr[bjid])
    wheel_gids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g)
                  for g in drv.FOOT_GEOM_NAMES}

    _reset(model, data, rt, idx, spawn_dz)

    obs_history = np.zeros(rt.num_obs_history, dtype=np.float32)
    history_primed = False
    last_action = np.zeros(drv.NUM_JOINTS, dtype=np.float32)
    targets = rt.default_joint_pos.copy()
    for i in WHEEL_COLS:
        targets[i] = 0.0
    ctrl_targets = targets
    delayed_obs = deque(maxlen=max(1, int(obs_delay_ticks) + 1))

    keys = [
        "t", "vx", "vy", "wz", "vx_world", "vy_world", "px", "py", "pz",
        "gx", "gy", "gz", "qpos", "qvel", "target", "tau", "action", "tau_sat",
        "com", "com_margin", "com_offset", "n_support", "slip_speed", "slip_ratio",
        "wheel_surface", "power", "policy_ms", "tau_lo", "tau_hi", "power_joint",
        "grf_per_wheel", "contact_flag", "normal_force", "tangent_force",
        "self_collision", "trunk_contact", "latent", "roll", "pitch", "heading",
        "body_pos", "body_quat",
    ]
    log = {k: [] for k in keys}
    log["support_points"] = []

    probe = ContactProbe(model, drv.FOOT_GEOM_NAMES, None)
    self_probe = SelfContactProbe(model)
    pose_names = ["base"] + [f"{leg}_{part}" for leg in ("FL", "FR", "RL", "RR")
                             for part in ("hip_link", "thigh_link", "calf_link", "wheel")]
    pose_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in pose_names]
    pose_ids = [i for i in pose_ids if i >= 0]
    start_wall = time.perf_counter()
    policy_time = 0.0
    policy_calls = 0
    step = 0
    while step < max_steps:
        if step % decimation == 0:
            jpos = np.asarray([data.qpos[a] for a in qpos_arr], dtype=np.float32)
            jvel = np.asarray([data.qvel[a] for a in dof_arr], dtype=np.float32)
            rot = drv._rot_from_quat(data.xquat[idx.base_id])
            proj_grav = (rot.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
            ang_vel = (rot.T @ data.cvel[idx.base_id][:3]).astype(np.float32)
            lin_vel = drv.root_link_lin_vel_b(data, idx.base_id, rot)

            joint_pos_rel = jpos - rt.default_joint_pos
            for j in WHEEL_COLS:
                joint_pos_rel[j] = 0.0
            jvel_for_obs = jvel[rt.legacy_jvel_perm] if rt.legacy_jvel_perm is not None else jvel

            def _term(name, raw, scale=1.0):
                clip = rt.term_clips.get(name)
                if clip is not None:
                    raw = np.clip(raw, clip[0], clip[1])
                return raw * scale

            parts = [
                _term("velocity_commands", cmd_vel),
                _term("base_ang_vel", ang_vel, rt.ang_vel_scale),
                _term("projected_gravity", proj_grav),
                _term("joint_pos_rel", joint_pos_rel),
                _term("joint_vel_rel", jvel_for_obs, rt.joint_vel_scale),
                _term("last_action", last_action),
            ]
            if rt.has_pose_cmd:
                parts.append(_term("pose_commands", rt.cmd_pose))
            current_obs = np.concatenate(parts).astype(np.float32)

            if obs_delay_ticks > 0:
                delayed_obs.append(current_obs)
                obs_used = delayed_obs[0]
            else:
                obs_used = current_obs

            if not history_primed and rt.backfill_history:
                obs_history = np.tile(obs_used, rt.num_obs_history // rt.num_one_step_obs)
            else:
                obs_history = np.concatenate([
                    obs_used, obs_history[: rt.num_obs_history - rt.num_one_step_obs],
                ])
            history_primed = True
            if not rt.is_v2:
                obs_history = np.clip(obs_history, -100.0, 100.0)
            obs_history = obs_history.astype(np.float32)

            net_in = drv._policy_input(
                obs_history, rt.history_layout, rt.num_one_step_obs, rt.has_pose_cmd)
            import torch
            with torch.no_grad():
                obs_t = torch.from_numpy(net_in).unsqueeze(0)
                t0 = time.perf_counter()
                if rt.kind == "mlp":
                    a = rt.policy.act_inference(obs_t)
                else:
                    a = rt.policy(obs_t)
                actions = a.squeeze(0).cpu().numpy().astype(np.float32)
                policy_time += time.perf_counter() - t0
                policy_calls += 1
            if not np.all(np.isfinite(actions)):
                actions = np.zeros(drv.NUM_JOINTS, dtype=np.float32)
            if rt.raw_action_clip is not None:
                actions = np.clip(actions, -rt.raw_action_clip, rt.raw_action_clip)
            last_action = actions.copy()
            if rt.wheel_mode is not None:
                wm = rt.wheel_mode
                gate = float(np.clip(
                    (float(cmd_vel[0]) - float(wm.get("brake_start", 3.10)))
                    / max(float(wm.get("brake_width", 0.30)), 1e-6),
                    0.0, 1.0,
                ))
                brake_raw = float(wm.get("brake_target", 0.0))
                for a_idx in range(drv.NUM_JOINTS):
                    j = int(rt.action_to_joint[a_idx])
                    if rt.per_joint_kind[j] == "velocity":
                        raw = brake_raw / max(float(rt.per_joint_scale[j]), 1e-6)
                        actions[a_idx] = (1.0 - gate) * float(actions[a_idx]) + gate * raw

            for a_idx in range(drv.NUM_JOINTS):
                j = int(rt.action_to_joint[a_idx])
                if rt.per_joint_kind[j] == "position":
                    raw_t = float(rt.default_joint_pos[j]) + float(actions[a_idx]) * float(rt.per_joint_scale[j])
                else:
                    raw_t = float(actions[a_idx]) * float(rt.per_joint_scale[j])
                targets[j] = float(np.clip(raw_t, rt.target_lo[j], rt.target_hi[j]))
            if rt.cpg_prior:
                import math
                t_now = float(data.time)
                v_now = float(cmd_vel[0])
                for leg in rt.cpg_prior:
                    v_on = float(leg.get("v_on", 3.0)); v_off = float(leg.get("v_off", 3.6))
                    gate = float(np.clip((v_now-v_on)/max(v_off-v_on,1e-6),0.0,1.0))
                    f = float(np.clip(float(leg.get("f0",1.5)) + float(leg.get("kf",0.4))*(v_now-float(leg.get("v0",3.0))),
                                      float(leg.get("f_min",1.5)), float(leg.get("f_max",4.0))))
                    phase = (float(leg.get("phase_offset",0.0)) + 2.0*math.pi*f*t_now) % (2.0*math.pi)
                    vt = max(0.0, v_now-3.0)
                    a_t = float(np.clip(float(leg.get("amp_thigh",0.15))+float(leg.get("amp_thigh_k",0.10))*vt,0.0,float(leg.get("amp_thigh_max",0.50))))
                    a_c = float(np.clip(float(leg.get("amp_calf",0.10))+float(leg.get("amp_calf_k",0.08))*vt,0.0,float(leg.get("amp_calf_max",0.35))))
                    for jn in leg.get("joint_names", []):
                        if jn not in drv.POLICY_JOINT_NAMES: continue
                        j = drv.POLICY_JOINT_NAMES.index(jn)
                        if "thigh" in jn:
                            targets[j] += gate*a_t*math.sin(phase)
                        elif "calf" in jn:
                            targets[j] += gate*a_c*math.sin(phase+float(leg.get("calf_lag",0.20)))
            ctrl_targets = targets

            tau_des = np.where(
                pos_mask,
                rt.kp * (targets - jpos) + rt.kd * (-jvel),
                rt.kd * (targets - jvel),
            )
            tau, tau_lo, tau_hi = rt.actuator.clip(tau_des, jvel)
            tau = tau.astype(np.float32)
            tau_sat = ((tau >= tau_hi - 1e-6) | (tau <= tau_lo + 1e-6)).astype(np.int8)

            normal, tangent, world_force = probe.read(model, data)
            self_n, self_f, _ = self_probe.read(model, data)
            heading = float(np.arctan2(rot[1, 0], rot[0, 0]))
            roll = float(np.arctan2(-proj_grav[1], -proj_grav[2]))
            pitch = float(np.arcsin(np.clip(proj_grav[0], -1.0, 1.0)))
            bpos = np.asarray([data.xpos[i] for i in pose_ids], dtype=float)
            bquat = np.asarray([data.xquat[i] for i in pose_ids], dtype=float)
            trunk_contact = False
            for ci in range(data.ncon):
                con = data.contact[ci]
                nm1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, con.geom1) or ""
                nm2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, con.geom2) or ""
                if ("trunk" in nm1 and "wheel" not in nm2) or ("trunk" in nm2 and "wheel" not in nm1):
                    trunk_contact = True
                    break
            latent = np.full(16, np.nan)
            try:
                import torch
                with torch.no_grad():
                    z = rt.policy.phi(torch.from_numpy(net_in).unsqueeze(0))
                    latent = z.squeeze(0).cpu().numpy()
            except Exception:
                pass

            wheel_omega = jvel[WHEEL_COLS]
            wheel_surf = wheel_omega * idx.wheel_radius
            slip_speed = wheel_surf - lin_vel[0]
            slip_ratio = slip_speed / np.maximum(
                np.maximum(np.abs(wheel_surf), np.abs(lin_vel[0])), 0.20)

            com = np.asarray(data.subtree_com[idx.base_id], dtype=float)
            com_xy = com[:2]
            margin, offset, n_support, support_source, support_pts = _support_metrics(
                model, data, idx.base_id, wheel_gids, com_xy)

            log["t"].append(float(data.time))
            log["vx"].append(float(lin_vel[0]))
            log["vy"].append(float(lin_vel[1]))
            log["wz"].append(float(ang_vel[2]))
            log["vx_world"].append(float(data.qvel[base_dof]))
            log["vy_world"].append(float(data.qvel[base_dof + 1]))
            log["px"].append(float(data.xpos[idx.base_id][0]))
            log["py"].append(float(data.xpos[idx.base_id][1]))
            log["pz"].append(float(data.xpos[idx.base_id][2]))
            log["gx"].append(float(proj_grav[0]))
            log["gy"].append(float(proj_grav[1]))
            log["gz"].append(float(proj_grav[2]))
            log["qpos"].append(jpos.copy())
            log["qvel"].append(jvel.copy())
            log["target"].append(targets.copy())
            log["tau"].append(tau.copy())
            log["action"].append(actions.copy())
            log["tau_sat"].append(tau_sat.copy())
            log["com"].append(com.copy())
            log["com_margin"].append(float(margin))
            log["com_offset"].append(float(offset))
            log["n_support"].append(int(n_support))
            log["slip_speed"].append(slip_speed.copy())
            log["slip_ratio"].append(slip_ratio.copy())
            log["wheel_surface"].append(wheel_surf.copy())
            log["power"].append(float(np.sum(np.abs(tau * jvel))))
            log["policy_ms"].append(
                float(1000.0 * policy_time / policy_calls) if policy_calls else np.nan)
            log["tau_lo"].append(tau_lo.copy())
            log["tau_hi"].append(tau_hi.copy())
            log["power_joint"].append((tau * jvel).copy())
            log["grf_per_wheel"].append(world_force.copy())
            log["contact_flag"].append((normal > 1.0).astype(np.int8))
            log["normal_force"].append(normal.copy())
            log["tangent_force"].append(tangent.copy())
            log["roll"].append(roll)
            log["pitch"].append(pitch)
            log["heading"].append(heading)
            log["body_pos"].append(bpos.copy())
            log["body_quat"].append(bquat.copy())
            log["self_collision"].append(int(self_n))
            log["trunk_contact"].append(int(trunk_contact))
            log["latent"].append(latent.copy())
            log["support_points"].append(support_pts)

        q_step = data.qpos[qpos_arr]
        dq_step = data.qvel[dof_arr]
        tau_step_des = np.where(
            pos_mask,
            rt.kp * (ctrl_targets - q_step) + rt.kd * (-dq_step),
            rt.kd * (ctrl_targets - dq_step),
        )
        tau_step = rt.actuator.clip(tau_step_des, dq_step)[0]
        for i in range(drv.NUM_JOINTS):
            if idx.act_idx[i] >= 0 and np.isfinite(tau_step[i]):
                data.ctrl[idx.act_idx[i]] = tau_step[i]
        mujoco.mj_step(model, data)
        step += 1

    wall = time.perf_counter() - start_wall
    out = {k: np.asarray(v) for k, v in log.items() if k != "support_points"}
    out["support_points"] = log["support_points"]
    out["run_id"] = run_id
    out["terrain"] = terrain
    out["phase"] = phase
    out["cmd"] = np.asarray(cmd_vel, dtype=float)
    out["duration"] = float(duration)
    out["obs_delay_ticks"] = int(obs_delay_ticks)
    out["wall_s"] = float(wall)
    out["sim_s"] = float(duration)
    out["realtime_factor"] = float(duration / wall) if wall > 0 else np.nan
    out["policy_calls"] = int(policy_calls)
    out["policy_time_s"] = float(policy_time)
    out["policy_ms_mean"] = float(1000.0 * policy_time / policy_calls) if policy_calls else np.nan
    return out


def summarize_run(run, rt, transient):
    t = run["t"]
    if len(t) < 3:
        return {"fell": True, "alive_frac": 0.0}
    ss = _ss_mask(t, transient)

    vx = run["vx"]
    vy = run["vy"]
    speed = np.hypot(vx, vy)
    a = np.gradient(vx, rt.policy_dt)
    j = np.gradient(a, rt.policy_dt)
    action = run["action"]
    if len(action) > 2:
        action_jerk = np.sqrt(np.mean(np.square(np.diff(action, n=2, axis=0)), axis=1))
    else:
        action_jerk = np.array([np.nan])
    tau = run["tau"]
    slip = run["slip_speed"]
    slip_ratio = run["slip_ratio"]
    all_leg_slip = np.abs(slip).mean(axis=1)
    all_wheel_ratio = np.abs(slip_ratio).mean(axis=1)

    upright = run["gz"] < -np.sqrt(1.0 - 0.9 ** 2)
    alive_frac = float(np.mean(upright))
    fell = bool(alive_frac < 0.95 or np.mean(run["pz"][ss]) < 0.1)

    return {
        "run_id": run["run_id"],
        "terrain": run["terrain"],
        "phase": run["phase"],
        "cmd_vx": float(run["cmd"][0]),
        "cmd_vy": float(run["cmd"][1]),
        "cmd_wz": float(run["cmd"][2]),
        "obs_delay_ms": float(run["obs_delay_ticks"] * rt.policy_dt * 1000.0),
        "duration_s": float(run["duration"]),
        "fell": fell,
        "alive_frac": alive_frac,
        "vx_mean": _mean(vx[ss]),
        "vx_max": _max(vx),
        "speed_max": _max(speed),
        "vx_err_rms": _rms(vx[ss] - run["cmd"][0]),
        "vx_err_mean": _mean(vx[ss] - run["cmd"][0]),
        "vy_mean": _mean(vy[ss]),
        "wz_mean": _mean(run["wz"][ss]),
        "height_mean": _mean(run["pz"][ss]),
        "height_std": float(np.std(run["pz"][ss])),
        "pitch_rms": _rms(run["gx"][ss]),
        "roll_rms": _rms(run["gy"][ss]),
        "accel_max": _max(a),
        "accel_p95": _pct(a, 95),
        "accel_rms": _rms(a[ss]),
        "jerk_rms": _rms(j[ss]),
        "jerk_p95": _pct(np.abs(j[ss]), 95),
        "jerk_max": _max(np.abs(j)),
        "action_jerk_rms": _rms(action_jerk),
        "action_jerk_max": _max(action_jerk),
        "slip_speed_mean": _mean(all_leg_slip[ss]),
        "slip_speed_p95": _pct(all_leg_slip[ss], 95),
        "slip_ratio_mean_abs": _mean(all_wheel_ratio[ss]),
        "slip_ratio_p95_abs": _pct(all_wheel_ratio[ss], 95),
        "wheel_speed_max": _max(np.abs(run["qvel"][:, WHEEL_COLS])),
        "leg_tau_peak": _max(np.abs(tau[:, LEG_COLS])),
        "wheel_tau_peak": _max(np.abs(tau[:, WHEEL_COLS])),
        "leg_tau_rms": _rms(tau[ss][:, LEG_COLS]),
        "wheel_tau_rms": _rms(tau[ss][:, WHEEL_COLS]),
        "tau_sat_frac": _mean(run["tau_sat"][ss]),
        "com_margin_min": _min(run["com_margin"]),
        "com_margin_mean": _mean(run["com_margin"][ss]),
        "com_offset_max": _max(run["com_offset"]),
        "com_offset_mean": _mean(run["com_offset"][ss]),
        "n_support_mean": _mean(run["n_support"][ss]),
        "power_mean": _mean(run["power"][ss]),
        "realtime_factor": float(run["realtime_factor"]),
        "policy_ms_mean": float(run["policy_ms_mean"]),
    }


def run_set(policy, args):
    rt = ev.build_runtime(
        Path(policy).stem, str(policy), None, False, None, height_min=None,
        actuator_args=argparse.Namespace(actuator_model="p50", actuator_report=False),
    )
    rt.spawn_yaw = 0.0
    nominal_h = float(rt.pose_meta["nominal_height"]) if rt.pose_meta else np.nan

    terrain_tokens = {
        "flat": "flat",
        "uneven": f"uneven:{args.uneven_height}",
        "stairs": f"stairs:{args.stair_height}",
    }
    terrains = [t for t in TERRAIN_ORDER if t in args.terrains]
    command_sets = []
    for v in args.commands:
        for terrain in terrains:
            command_sets.append((terrain, float(v), "main", 0))
    if args.vmax:
        for v in args.vmax_commands:
            command_sets.append(("flat", float(v), "vmax", 0))
    if args.latency:
        for ms in args.latency_ms:
            ticks = int(round((ms / 1000.0) / rt.policy_dt))
            command_sets.append(("flat", float(args.latency_vx), "latency", ticks))

    runs = []
    summary_rows = []
    for run_idx, (terrain, vx, phase, delay_ticks) in enumerate(command_sets):
        token = terrain_tokens[terrain]
        path = scenebuild.resolve_scene(token)
        model = load_model(str(path), 0.0, 0.10)
        data = mujoco.MjData(model)
        idx = ev.index_model(model)
        meta = _joint_meta(model)
        cmd = (vx, 0.0, 0.0)
        run_id = f"{phase}_{terrain}_{vx:+.2f}_d{delay_ticks:02d}"
        print(f"[diag] {run_id}  ({run_idx + 1}/{len(command_sets)})")
        run = rollout(
            model, data, rt, idx, cmd, args.duration,
            spawn_dz=0.0, obs_delay_ticks=delay_ticks,
            run_id=run_id, terrain=terrain, phase=phase,
        )
        run["joint_meta"] = meta
        run["mass"] = idx.mass
        run["wheel_radius"] = idx.wheel_radius
        s = summarize_run(run, rt, args.transient)
        run["summary"] = s
        runs.append(run)
        summary_rows.append(s)
        print(f"        vx={s.get('vx_mean', float('nan')):.3f}  "
              f"vmax={s.get('vx_max', float('nan')):.3f}  "
              f"fall={s.get('fell')}  margin={s.get('com_margin_min', float('nan')):.3f}")
    return rt, runs, summary_rows, nominal_h


def aggregate(rt, runs, rows, nominal_h, transient=2.5):
    by_phase = {p: [r for r in rows if r["phase"] == p] for p in ("main", "vmax", "latency")}
    main_runs = [r for r in runs if r["phase"] == "main"]
    main_rows = by_phase["main"]

    def stack(key, cols=None, runs_=None, ss_only=False, transient=transient):
        vals = []
        for r in (runs_ if runs_ is not None else main_runs):
            t = r["t"]
            m = _ss_mask(t, transient) if ss_only else np.ones_like(t, dtype=bool)
            v = r[key]
            if cols is not None:
                v = v[:, cols]
            vals.append(v[m])
        return np.concatenate(vals, axis=0) if vals else np.empty((0,))

    tau = stack("tau", ss_only=True)
    qpos = stack("qpos", cols=LEG_COLS, ss_only=True)
    qvel = stack("qvel", ss_only=True)
    target = stack("target", ss_only=True)
    tau_sat = stack("tau_sat", ss_only=True)
    com_margin = stack("com_margin", ss_only=True)
    com_offset = stack("com_offset", ss_only=True)
    slip = stack("slip_speed", ss_only=True)

    effort_leg = np.asarray(rt.effort[LEG_COLS], dtype=float)
    effort_wheel = np.asarray(rt.effort[WHEEL_COLS], dtype=float)

    joint_range = {}
    for j, name in enumerate(LEG_NAMES):
        meta = main_runs[0]["joint_meta"][name]
        lo, hi = meta["range"]
        actual_lo = float(qpos[:, j].min())
        actual_hi = float(qpos[:, j].max())
        target_lo = float(target[:, LEG_COLS[j]].min())
        target_hi = float(target[:, LEG_COLS[j]].max())
        joint_range[name] = {
            "limit_lo": lo,
            "limit_hi": hi,
            "actual_lo": actual_lo,
            "actual_hi": actual_hi,
            "actual_span": actual_hi - actual_lo,
            "limit_span": (hi - lo) if np.isfinite(hi - lo) else np.nan,
            "range_utilization": (actual_hi - actual_lo) / (hi - lo) if np.isfinite(hi - lo) and (hi - lo) > 0 else np.nan,
            "target_lo": target_lo,
            "target_hi": target_hi,
        }

    wheel_speed_range = {}
    for j, name in enumerate(WHEEL_NAMES):
        v = qvel[:, WHEEL_COLS[j]]
        wheel_speed_range[name] = {
            "speed_min": float(v.min()),
            "speed_max": float(v.max()),
            "speed_abs_p95": _pct(np.abs(v), 95),
            "effort_limit": float(effort_wheel[j]),
        }

    torque_stats = {}
    for j, name in enumerate(JOINT_NAMES):
        t = tau[:, j]
        torque_stats[name] = {
            "mean_abs": _mean(np.abs(t)),
            "rms": _rms(t),
            "p95_abs": _pct(np.abs(t), 95),
            "max_abs": _max(np.abs(t)),
            "effort_limit": float(rt.effort[j]),
            "utilization": _max(np.abs(t)) / float(rt.effort[j]) if rt.effort[j] > 0 else np.nan,
            "saturation_fraction": _mean(tau_sat[:, j]),
        }

    drift = {}
    for j, name in enumerate(LEG_NAMES):
        err = target[:, LEG_COLS[j]] - qpos[:, j]
        zero = [r for r in main_runs if abs(float(r["cmd"][0])) < 1e-9]
        zero_drift = np.nan
        if zero:
            zq = np.concatenate([r["qpos"][_ss_mask(r["t"], transient)][:, LEG_COLS[j]] for r in zero])
            zero_drift = float(np.mean(zq) - rt.default_joint_pos[LEG_COLS[j]])
        drift[name] = {
            "err_mean": _mean(err),
            "err_mean_abs": _mean(np.abs(err)),
            "err_rms": _rms(err),
            "err_max_abs": _max(np.abs(err)),
            "zero_cmd_offset_from_default": zero_drift,
        }
    for j, name in enumerate(WHEEL_NAMES):
        verr = target[:, WHEEL_COLS[j]] - qvel[:, WHEEL_COLS[j]]
        drift[name] = {
            "velocity_err_mean": _mean(verr),
            "velocity_err_mean_abs": _mean(np.abs(verr)),
            "velocity_err_rms": _rms(verr),
            "velocity_err_max_abs": _max(np.abs(verr)),
        }

    terrain_dev = {}
    for terrain in TERRAIN_ORDER:
        rr = [r for r in main_runs if r["terrain"] == terrain]
        if not rr:
            continue
        q = np.concatenate([r["qpos"][_ss_mask(r["t"], transient)][:, LEG_COLS] for r in rr], axis=0)
        dev = q - rt.default_joint_pos[LEG_COLS]
        terrain_dev[terrain] = {
            name: {
                "mean_dev": float(np.mean(dev[:, j])),
                "mean_abs_dev": float(np.mean(np.abs(dev[:, j]))),
                "rms_dev": float(np.sqrt(np.mean(dev[:, j] ** 2))),
                "max_abs_dev": float(np.max(np.abs(dev[:, j]))),
            }
            for j, name in enumerate(LEG_NAMES)
        }

    terrain_dev_by_cmd = {}
    for terrain in TERRAIN_ORDER:
        for v in sorted({float(r["cmd"][0]) for r in main_runs if r["terrain"] == terrain}):
            rr = [r for r in main_runs if r["terrain"] == terrain and abs(float(r["cmd"][0]) - v) < 1e-9]
            if not rr:
                continue
            q = np.concatenate([r["qpos"][_ss_mask(r["t"], transient)][:, LEG_COLS] for r in rr], axis=0)
            dev = q - rt.default_joint_pos[LEG_COLS]
            key = f"{terrain}@{v:+.2f}"
            terrain_dev_by_cmd[key] = {
                name: float(np.mean(np.abs(dev[:, j]))) for j, name in enumerate(LEG_NAMES)
            }

    lat_rows = by_phase["latency"]
    latency = []
    for r in lat_rows:
        latency.append({
            "delay_ms": r["obs_delay_ms"],
            "vx_mean": r["vx_mean"],
            "vx_err_rms": r["vx_err_rms"],
            "alive_frac": r["alive_frac"],
            "fell": r["fell"],
            "accel_max": r["accel_max"],
        })
    latency.sort(key=lambda x: x["delay_ms"])

    vmax_runs = main_runs + [r for r in runs if r["phase"] == "vmax"]
    vmax_run = max(vmax_runs, key=lambda r: _max(r["vx"], -np.inf))
    imax = int(np.argmax(vmax_run["vx"]))
    q_at_vmax = vmax_run["qpos"][imax]
    tau_at_vmax = vmax_run["tau"][imax]
    vmax = {
        "run_id": vmax_run["run_id"],
        "terrain": vmax_run["terrain"],
        "cmd_vx": float(vmax_run["cmd"][0]),
        "vx_max": float(vmax_run["vx"][imax]),
        "speed_max": float(np.hypot(vmax_run["vx"][imax], vmax_run["vy"][imax])),
        "t_s": float(vmax_run["t"][imax]),
        "wheel_speed_max": float(np.max(np.abs(vmax_run["qvel"][:, WHEEL_COLS]))),
        "wheel_tau_max": float(np.max(np.abs(vmax_run["tau"][:, WHEEL_COLS]))),
        "height": float(vmax_run["pz"][imax]),
        "joint_pos": {name: float(q_at_vmax[i]) for i, name in enumerate(JOINT_NAMES)},
        "joint_dev": {name: float(q_at_vmax[i] - rt.default_joint_pos[i]) for i, name in enumerate(JOINT_NAMES)},
        "joint_tau": {name: float(tau_at_vmax[i]) for i, name in enumerate(JOINT_NAMES)},
        "per_terrain_vmax": {
            t: _max([_max(r["vx"], -np.inf) for r in main_runs if r["terrain"] == t])
            for t in TERRAIN_ORDER if any(r["terrain"] == t for r in main_runs)
        },
    }

    accel = {
        "max": _max([r["accel_max"] for r in main_rows]),
        "p95": _pct([r["accel_p95"] for r in main_rows], 95),
        "by_terrain": {
            t: {
                "max": _max([r["accel_max"] for r in main_rows if r["terrain"] == t]),
                "rms": _mean([r["accel_rms"] for r in main_rows if r["terrain"] == t]),
            } for t in TERRAIN_ORDER if any(r["terrain"] == t for r in main_rows)
        },
        "by_cmd": {
            f"{v:+.2f}": _max([r["accel_max"] for r in main_rows if abs(r["cmd_vx"] - v) < 1e-9])
            for v in sorted({r["cmd_vx"] for r in main_rows})
        },
    }
    jerk = {
        "body_rms": _mean([r["jerk_rms"] for r in main_rows]),
        "body_p95": _pct([r["jerk_p95"] for r in main_rows], 95),
        "body_max": _max([r["jerk_max"] for r in main_rows]),
        "action_rms": _mean([r["action_jerk_rms"] for r in main_rows]),
        "action_max": _max([r["action_jerk_max"] for r in main_rows]),
        "by_terrain": {
            t: {
                "body_rms": _mean([r["jerk_rms"] for r in main_rows if r["terrain"] == t]),
                "action_rms": _mean([r["action_jerk_rms"] for r in main_rows if r["terrain"] == t]),
            } for t in TERRAIN_ORDER if any(r["terrain"] == t for r in main_rows)
        },
    }
    com = {
        "margin_min": _min(com_margin),
        "margin_p5": _pct(com_margin, 5),
        "margin_mean": _mean(com_margin),
        "offset_max": _max(com_offset),
        "offset_mean": _mean(com_offset),
        "by_terrain": {
            t: {
                "margin_min": _min(np.concatenate([r["com_margin"][_ss_mask(r["t"], transient)] for r in main_runs if r["terrain"] == t]))
                if any(r["terrain"] == t for r in main_runs) else np.nan,
                "margin_mean": _mean(np.concatenate([r["com_margin"][_ss_mask(r["t"], transient)] for r in main_runs if r["terrain"] == t]))
                if any(r["terrain"] == t for r in main_runs) else np.nan,
                "offset_max": _max(np.concatenate([r["com_offset"][_ss_mask(r["t"], transient)] for r in main_runs if r["terrain"] == t]))
                if any(r["terrain"] == t for r in main_runs) else np.nan,
            } for t in TERRAIN_ORDER if any(r["terrain"] == t for r in main_runs)
        },
    }
    slip_stats = {
        "speed_mean": _mean(slip),
        "speed_p95": _pct(slip, 95),
        "ratio_mean_abs": _mean([r["slip_ratio_mean_abs"] for r in main_rows]),
        "ratio_p95_abs": _pct([r["slip_ratio_p95_abs"] for r in main_rows], 95),
        "by_terrain": {
            t: {
                "speed_mean": _mean([r["slip_speed_mean"] for r in main_rows if r["terrain"] == t]),
                "ratio_mean_abs": _mean([r["slip_ratio_mean_abs"] for r in main_rows if r["terrain"] == t]),
            } for t in TERRAIN_ORDER if any(r["terrain"] == t for r in main_rows)
        },
        "per_wheel_mean_ratio": {
            WHEEL_LABEL[j]: _mean(np.abs(slip_ratio[:, j])) for j in range(len(WHEEL_COLS))
        } if (slip_ratio := stack("slip_ratio", ss_only=True)).size else {},
    }
    rates = {
        "policy_hz": float(1.0 / rt.policy_dt),
        "policy_dt_s": float(rt.policy_dt),
        "history_len": int(rt.num_obs_history // rt.num_one_step_obs),
        "history_span_ms": float((rt.num_obs_history // rt.num_one_step_obs - 1) * rt.policy_dt * 1000.0),
        "train_sim_dt_s": 0.005,
        "train_physics_hz": 200.0,
        "train_decimation": 4,
        "eval_sim_dt_s": float(runs[0]["sim_s"]) if runs else np.nan,
        "eval_physics_hz": None,
        "eval_decimation": None,
        "policy_ms_mean": _mean([r["policy_ms_mean"] for r in rows]),
        "realtime_factor_mean": _mean([r["realtime_factor"] for r in rows]),
        "latency_ticks": 0,
        "actuator_delay_train_steps": [1, 4],
        "actuator_delay_train_ms": [5.0, 20.0],
    }
    if runs:
        model = mujoco.MjModel.from_xml_path(str(scenebuild.resolve_scene("flat")))
        rates["eval_sim_dt_s"] = float(model.opt.timestep)
        rates["eval_physics_hz"] = float(1.0 / model.opt.timestep)
        rates["eval_decimation"] = int(round(rt.policy_dt / model.opt.timestep))

    return {
        "actuator_range": {"leg_joints": joint_range, "wheel_speeds": wheel_speed_range},
        "actuator_torque": torque_stats,
        "actuator_drift": drift,
        "terrain_joint_deviation": {"by_terrain": terrain_dev, "by_terrain_cmd": terrain_dev_by_cmd},
        "sensor_latency": {"sweep": latency, "configured": rates},
        "rates": rates,
        "slipping": slip_stats,
        "vmax": vmax,
        "acceleration": accel,
        "jerk": jerk,
        "com_limit": com,
        "runs": rows,
        "nominal_height": nominal_h,
    }


def plot_actuator_range(stats, rt, out):
    leg = stats["actuator_range"]["leg_joints"]
    names = list(leg)
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    lo = np.array([leg[n]["limit_lo"] for n in names])
    hi = np.array([leg[n]["limit_hi"] for n in names])
    alo = np.array([leg[n]["actual_lo"] for n in names])
    ahi = np.array([leg[n]["actual_hi"] for n in names])
    ax.fill_between(x, lo, hi, color="#dddddd", label="hard joint limit")
    ax.vlines(x, alo, ahi, color="#1f77b4", lw=5, label="observed range")
    d = rt.default_joint_pos[LEG_COLS]
    ax.scatter(x, d, color="#d62728", zorder=5, label="default stance")
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("_joint", "").replace("_", "\n") for n in names], fontsize=7)
    ax.set_ylabel("joint position [rad]")
    ax.set_title("Leg joint range vs limits")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, loc="best")
    ax = axes[1]
    ws = stats["actuator_range"]["wheel_speeds"]
    wn = list(ws)
    wmax = np.array([ws[n]["speed_abs_p95"] for n in wn])
    wpeak = np.array([ws[n]["speed_max"] for n in wn])
    ax.bar(np.arange(len(wn)) - 0.18, wmax, width=0.36, label="|speed| p95", color="#1f77b4")
    ax.bar(np.arange(len(wn)) + 0.18, wpeak, width=0.36, label="|speed| max", color="#ff7f0e")
    ax.axhline(45.0, color="#d62728", ls="--", lw=1, label="no-load 45 rad/s")
    ax.axhline(40.0, color="#2ca02c", ls=":", lw=1, label="practical 40 rad/s")
    ax.set_xticks(np.arange(len(wn)))
    ax.set_xticklabels(wn, fontsize=8)
    ax.set_ylabel("wheel speed [rad/s]")
    ax.set_title("Wheel speed range")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7)
    fig.suptitle("Actuator range", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "01_actuator_range.png", dpi=150)
    plt.close(fig)


def plot_actuator_torque(runs, stats, rt, out):
    main = [r for r in runs if r["phase"] in ("main", "vmax")]
    tau = np.concatenate([r["tau"] for r in main], axis=0)
    qvel = np.concatenate([r["qvel"] for r in main], axis=0)
    sat = np.concatenate([r["tau_sat"] for r in main], axis=0)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    ax = axes[0, 0]
    ax.hist(np.abs(tau[:, LEG_COLS]).ravel(), bins=70, color="#1f77b4", alpha=0.8)
    ax.set_title("Leg torque magnitude")
    ax.set_xlabel("|tau| [N m]")
    ax.set_ylabel("samples")
    ax.grid(alpha=0.25)
    ax = axes[0, 1]
    ax.hist(np.abs(tau[:, WHEEL_COLS]).ravel(), bins=70, color="#ff7f0e", alpha=0.8)
    ax.set_title("Wheel torque magnitude")
    ax.set_xlabel("|tau| [N m]")
    ax.set_ylabel("samples")
    ax.grid(alpha=0.25)
    ax = axes[1, 0]
    ax.scatter(qvel[:, WHEEL_COLS].ravel(), tau[:, WHEEL_COLS].ravel(),
               s=5, alpha=0.25, color="#ff7f0e", label="wheel samples")
    v = np.linspace(-50, 50, 400)
    tau_hi = np.minimum(14.0 * (1.0 - v / 45.0), 14.0)
    tau_lo = np.maximum(14.0 * (-1.0 - v / 45.0), -14.0)
    ax.plot(v, tau_hi, "k--", lw=1, label="DC envelope")
    ax.plot(v, tau_lo, "k--", lw=1)
    ax.set_xlim(-50, 50)
    ax.set_ylim(-16, 16)
    ax.set_xlabel("wheel speed [rad/s]")
    ax.set_ylabel("wheel torque [N m]")
    ax.set_title("Wheel torque-speed operating points")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
    ax = axes[1, 1]
    names = [n.replace("_joint", "") for n in JOINT_NAMES]
    satf = np.array([stats["actuator_torque"][n]["saturation_fraction"] for n in JOINT_NAMES])
    peak = np.array([stats["actuator_torque"][n]["max_abs"] for n in JOINT_NAMES])
    ax.bar(np.arange(len(names)), satf * 100.0, color="#2ca02c")
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names, rotation=70, fontsize=6)
    ax.set_ylabel("samples at limit [%]")
    ax.set_title("Torque saturation fraction")
    ax.grid(axis="y", alpha=0.25)
    ax2 = ax.twinx()
    ax2.plot(np.arange(len(names)), peak, color="#d62728", marker=".", lw=1, label="peak")
    ax2.set_ylabel("peak |tau| [N m]")
    ax2.legend(fontsize=7, loc="upper right")
    fig.suptitle("Actuator torque", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "02_actuator_torque.png", dpi=150)
    plt.close(fig)


def plot_actuator_drift(runs, stats, rt, out):
    main = [r for r in runs if r["phase"] == "main"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    names = LEG_NAMES
    x = np.arange(len(names))
    rms = np.array([stats["actuator_drift"][n]["err_rms"] for n in names])
    mx = np.array([stats["actuator_drift"][n]["err_max_abs"] for n in names])
    z = np.array([stats["actuator_drift"][n]["zero_cmd_offset_from_default"] for n in names])
    ax.bar(x - 0.2, rms, width=0.4, label="tracking RMS", color="#1f77b4")
    ax.bar(x + 0.2, mx, width=0.4, label="max |error|", color="#ff7f0e")
    ax.plot(x, z, "ko-", ms=3, lw=1, label="zero-cmd offset")
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("_joint", "").replace("_", "\n") for n in names], fontsize=7)
    ax.set_ylabel("position error [rad]")
    ax.set_title("Leg actuator tracking / drift")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7)
    ax = axes[1]
    for terrain in TERRAIN_ORDER:
        rr = [r for r in main if r["terrain"] == terrain and abs(float(r["cmd"][0])) < 1e-9]
        if not rr:
            continue
        r = rr[0]
        err = np.mean(np.abs((r["target"] - r["qpos"])[:, LEG_COLS]), axis=1)
        ax.plot(r["t"], err, label=TERRAIN_LABEL[terrain], color=TERRAIN_COLOR[terrain], lw=1.2)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("mean |target - q| [rad]")
    ax.set_title("Zero-command drift")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
    fig.suptitle("Actuator drift", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "03_actuator_drift.png", dpi=150)
    plt.close(fig)


def plot_terrain_deviation(runs, stats, rt, out):
    main = [r for r in runs if r["phase"] == "main"]
    terrains = [t for t in TERRAIN_ORDER if any(r["terrain"] == t for r in main)]
    names = LEG_NAMES
    mat = np.zeros((len(terrains), len(names)))
    for i, t in enumerate(terrains):
        for j, n in enumerate(names):
            mat[i, j] = stats["terrain_joint_deviation"]["by_terrain"][t][n]["mean_abs_dev"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    im = ax.imshow(mat, aspect="auto", cmap="viridis")
    ax.set_yticks(np.arange(len(terrains)))
    ax.set_yticklabels([TERRAIN_LABEL[t] for t in terrains])
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels([n.replace("_joint", "").replace("_", "\n") for n in names], fontsize=6)
    ax.set_title("Mean |joint deviation| from default [rad]")
    for i in range(len(terrains)):
        for j in range(len(names)):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                    color="white" if mat[i, j] < mat.max() * 0.6 else "black", fontsize=5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax = axes[1]
    cmds = sorted({float(r["cmd"][0]) for r in main})
    for t in terrains:
        for j, n in enumerate(names):
            if n not in ("FL_thigh_joint", "FL_calf_joint", "RL_thigh_joint", "RL_calf_joint"):
                continue
            vals = []
            for v in cmds:
                rr = [r for r in main if r["terrain"] == t and abs(float(r["cmd"][0]) - v) < 1e-9]
                if not rr:
                    vals.append(np.nan)
                    continue
                q = rr[0]["qpos"][rr[0]["t"] >= 2.5][:, rt.policy_joint_index(n) if hasattr(rt, "policy_joint_index") else JOINT_NAMES.index(n)]
                vals.append(float(np.mean(q) - rt.default_joint_pos[JOINT_NAMES.index(n)]))
            ls = "-" if "thigh" in n else "--"
            ax.plot(cmds, vals, ls, marker="o", ms=3, color=TERRAIN_COLOR[t],
                    alpha=0.85, label=f"{TERRAIN_LABEL[t]} {n.replace('_joint','')}")
    ax.set_xlabel("forward command [m/s]")
    ax.set_ylabel("mean deviation [rad]")
    ax.set_title("Thigh / calf deviation vs command")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=5, ncol=2)
    fig.suptitle("Terrain-to-joint-position deviation", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "04_terrain_joint_deviation.png", dpi=150)
    plt.close(fig)


def plot_latency_rates(stats, out):
    lat = stats["sensor_latency"]["sweep"]
    rates = stats["rates"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    ax = axes[0]
    if lat:
        d = [x["delay_ms"] for x in lat]
        ax.plot(d, [x["vx_err_rms"] for x in lat], "o-", color="#1f77b4", label="vx RMSE")
        ax.set_xlabel("observation delay [ms]")
        ax.set_ylabel("vx RMSE [m/s]")
        ax.grid(alpha=0.25)
        ax2 = ax.twinx()
        ax2.plot(d, [100.0 * x["alive_frac"] for x in lat], "s--", color="#d62728", label="upright")
        ax2.set_ylabel("upright [%]")
        ax2.set_ylim(0, 105)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="best")
    ax.set_title("Sensor-delay sweep (flat, 1.5 m/s)")
    ax = axes[1]
    labels = ["train physics", "eval physics", "policy"]
    vals = [rates["train_physics_hz"], rates["eval_physics_hz"], rates["policy_hz"]]
    ax.bar(labels, vals, color=["#1f77b4", "#ff7f0e", "#2ca02c"])
    ax.set_yscale("log")
    ax.set_ylabel("rate [Hz]")
    ax.set_title("Configured rates")
    for i, v in enumerate(vals):
        ax.text(i, v * 1.15, f"{v:.0f}", ha="center", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Latency and rates", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "05_latency_rates.png", dpi=150)
    plt.close(fig)


def plot_slipping(runs, stats, out):
    main = [r for r in runs if r["phase"] == "main"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    ax = axes[0]
    for terrain in TERRAIN_ORDER:
        cmds, vals = [], []
        for r in sorted([x for x in main if x["terrain"] == terrain], key=lambda x: x["cmd"][0]):
            cmds.append(float(r["cmd"][0]))
            vals.append(float(r["summary"]["slip_speed_mean"]))
        if cmds:
            ax.plot(cmds, vals, "o-", color=TERRAIN_COLOR[terrain], label=TERRAIN_LABEL[terrain])
    ax.set_xlabel("forward command [m/s]")
    ax.set_ylabel("mean |omega r - vx| [m/s]")
    ax.set_title("Wheel slip speed")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
    ax = axes[1]
    ratio = np.concatenate([np.abs(r["slip_ratio"]) for r in main], axis=0)
    labels = WHEEL_LABEL
    data = [ratio[:, j] for j in range(len(WHEEL_COLS))]
    bp = ax.boxplot(data, tick_labels=labels, showfliers=False, patch_artist=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("#ff7f0e")
        patch.set_alpha(0.65)
    ax.set_ylabel("|slip ratio|")
    ax.set_title("Per-wheel slip ratio")
    ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Slipping", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "06_slipping.png", dpi=150)
    plt.close(fig)


def plot_vmax(runs, stats, rt, out):
    main = [r for r in runs if r["phase"] == "main"]
    vmax = stats["vmax"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1, 1.4]})
    ax = axes[0]
    for terrain in TERRAIN_ORDER:
        rr = sorted([r for r in main if r["terrain"] == terrain], key=lambda x: x["cmd"][0])
        if not rr:
            continue
        ax.plot([float(r["cmd"][0]) for r in rr], [r["summary"]["vx_mean"] for r in rr],
                "o-", color=TERRAIN_COLOR[terrain], label=TERRAIN_LABEL[terrain])
        ax.scatter([float(r["cmd"][0]) for r in rr], [r["summary"]["vx_max"] for r in rr],
                   marker="x", color=TERRAIN_COLOR[terrain], alpha=0.8)
    ax.axhline(vmax["vx_max"], color="k", ls=":", lw=1, label=f"vmax {vmax['vx_max']:.3f} m/s")
    ax.set_xlabel("forward command [m/s]")
    ax.set_ylabel("forward speed [m/s]")
    ax.set_title("Speed response (line=mean, x=max)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
    ax = axes[1]
    names = [n for n in LEG_NAMES]
    dev = np.array([vmax["joint_dev"][n] for n in names])
    ax.bar(np.arange(len(names)), dev, color="#1f77b4")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels([n.replace("_joint", "").replace("_", "\n") for n in names], fontsize=6)
    ax.set_ylabel("q(vmax) - default [rad]")
    ax.set_title(f"Joint positions at vmax ({vmax['run_id']})")
    ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Vmax and joint posture", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "07_vmax_joint_positions.png", dpi=150)
    plt.close(fig)


def plot_acceleration(runs, stats, out):
    main = [r for r in runs if r["phase"] == "main"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    ax = axes[0]
    for terrain in TERRAIN_ORDER:
        rr = sorted([r for r in main if r["terrain"] == terrain and r["cmd"][0] > 0],
                    key=lambda x: x["cmd"][0])
        if not rr:
            continue
        r = rr[-1]
        a = np.gradient(r["vx"], r["t"][1] - r["t"][0])
        ax.plot(r["t"], a, color=TERRAIN_COLOR[terrain], lw=1.2,
                label=f"{TERRAIN_LABEL[terrain]} cmd {float(r['cmd'][0]):.1f}")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("acceleration [m/s^2]")
    ax.set_title("Acceleration at highest positive command")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
    ax = axes[1]
    rows = [r for r in main if r["cmd"][0] > 0]
    labels = [f"{r['terrain']}@{float(r['cmd'][0]):.1f}" for r in rows]
    vals = [r["summary"]["accel_max"] for r in rows]
    ax.bar(np.arange(len(vals)), vals, color="#ff7f0e")
    ax.set_xticks(np.arange(len(vals)))
    ax.set_xticklabels(labels, rotation=70, fontsize=6)
    ax.set_ylabel("max acceleration [m/s^2]")
    ax.set_title("Max acceleration by terrain/command")
    ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Acceleration", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "08_acceleration.png", dpi=150)
    plt.close(fig)


def plot_jerk(runs, stats, out):
    main = [r for r in runs if r["phase"] == "main"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    ax = axes[0]
    for r in main:
        a = np.gradient(r["vx"], r["t"][1] - r["t"][0])
        j = np.gradient(a, r["t"][1] - r["t"][0])
        ax.hist(j[np.isfinite(j)], bins=60, histtype="step", density=True, alpha=0.4,
                color=TERRAIN_COLOR[r["terrain"]], label=f"{r['terrain']}@{float(r['cmd'][0]):.1f}")
    ax.set_xlabel("body jerk [m/s^3]")
    ax.set_ylabel("density")
    ax.set_title("Body jerk distribution")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=5, ncol=2)
    ax = axes[1]
    labels = [f"{r['terrain']}@{float(r['cmd'][0]):.1f}" for r in main]
    vals = [r["summary"]["action_jerk_rms"] for r in main]
    ax.bar(np.arange(len(vals)), vals, color="#2ca02c")
    ax.set_xticks(np.arange(len(vals)))
    ax.set_xticklabels(labels, rotation=70, fontsize=6)
    ax.set_ylabel("action jerk RMS")
    ax.set_title("Action jerk")
    ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Jerk distribution", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "09_jerk.png", dpi=150)
    plt.close(fig)


def plot_com(runs, stats, out):
    main = [r for r in runs if r["phase"] == "main"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), gridspec_kw={"width_ratios": [1, 1]})
    ax = axes[0]
    for terrain in TERRAIN_ORDER:
        rr = [r for r in main if r["terrain"] == terrain and abs(float(r["cmd"][0]) - 1.0) < 1e-9]
        if not rr:
            continue
        r = rr[0]
        ax.plot(r["t"], r["com_margin"], color=TERRAIN_COLOR[terrain], lw=1.2,
                label=TERRAIN_LABEL[terrain])
    ax.axhline(0, color="k", ls="--", lw=1, label="support boundary")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("CoM support margin [m]")
    ax.set_title("CoM margin at 1.0 m/s")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
    ax = axes[1]
    sample = None
    for r in main:
        if r["terrain"] == "flat" and abs(float(r["cmd"][0]) - 1.0) < 1e-9:
            sample = r
            break
    if sample is not None:
        idx = int(np.argmin(np.abs(sample["t"] - 4.0)))
        pts = np.asarray(sample["support_points"][idx], dtype=float)
        com = np.asarray(sample["com"][idx], dtype=float)
        if pts.shape[0] >= 3:
            try:
                hull = ConvexHull(pts)
                poly = pts[hull.vertices]
            except Exception:
                poly = pts
        else:
            poly = pts
        if poly.shape[0] >= 3:
            ax.add_patch(Polygon(poly, closed=True, fill=True, alpha=0.18, color="#1f77b4"))
            ax.plot(np.r_[poly[:, 0], poly[0, 0]], np.r_[poly[:, 1], poly[0, 1]],
                    color="#1f77b4", lw=1)
        ax.scatter(pts[:, 0], pts[:, 1], color="#1f77b4", s=30, label="support points")
        ax.scatter(com[0], com[1], color="#d62728", marker="x", s=80, label="CoM")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_title(f"Support polygon, flat 1.0 m/s (t={sample['t'][idx]:.2f}s)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    fig.suptitle("CoM stability limit", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "10_com_limit.png", dpi=150)
    plt.close(fig)


def write_samples(runs, path):
    cols = ["run_id", "terrain", "phase", "cmd_vx", "delay_ms", "t",
            "vx", "vy", "wz", "vx_world", "vy_world", "px", "py", "pz",
            "gx", "gy", "gz", "com_x", "com_y", "com_z", "com_margin",
            "com_offset", "n_support", "slip_speed_mean", "slip_ratio_mean"]
    for p in ("qpos", "qvel", "target", "tau", "action"):
        for n in JOINT_NAMES:
            cols.append(f"{p}_{n}")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in runs:
            n = len(r["t"])
            for i in range(n):
                row = [
                    r["run_id"], r["terrain"], r["phase"], float(r["cmd"][0]),
                    float(r["obs_delay_ticks"] * 0.02 * 1000.0), float(r["t"][i]),
                    float(r["vx"][i]), float(r["vy"][i]), float(r["wz"][i]),
                    float(r["vx_world"][i]), float(r["vy_world"][i]),
                    float(r["px"][i]), float(r["py"][i]), float(r["pz"][i]),
                    float(r["gx"][i]), float(r["gy"][i]), float(r["gz"][i]),
                    float(r["com"][i][0]), float(r["com"][i][1]), float(r["com"][i][2]),
                    float(r["com_margin"][i]), float(r["com_offset"][i]),
                    int(r["n_support"][i]),
                    float(np.mean(np.abs(r["slip_speed"][i]))),
                    float(np.mean(np.abs(r["slip_ratio"][i]))),
                ]
                for p in ("qpos", "qvel", "target", "tau", "action"):
                    row.extend(float(v) for v in r[p][i])
                w.writerow(row)


def write_summary(stats, rows, path):
    lines = ["# Best-model diagnostics", ""]
    lines.append(f"Policy: `{stats['policy']}`")
    lines.append(f"Checkpoint mtime: {stats.get('checkpoint_mtime', 'n/a')}")
    lines.append("")
    lines.append("## Rates")
    r = stats["rates"]
    lines.append(f"- policy: {r['policy_hz']:.1f} Hz (dt {r['policy_dt_s']*1000:.1f} ms), "
                 f"history {r['history_len']} frames ({r['history_span_ms']:.0f} ms)")
    lines.append(f"- training physics: {r['train_physics_hz']:.0f} Hz, decimation {r['train_decimation']}")
    lines.append(f"- eval physics: {r['eval_physics_hz']:.0f} Hz, decimation {r['eval_decimation']}")
    lines.append(f"- policy inference: {r['policy_ms_mean']:.3f} ms mean; "
                 f"eval real-time factor {r['realtime_factor_mean']:.2f}x")
    lines.append("")
    lines.append("## Key stats")
    for section in ("actuator_range", "actuator_torque", "actuator_drift",
                    "terrain_joint_deviation", "sensor_latency", "rates",
                    "slipping", "vmax", "acceleration", "jerk", "com_limit"):
        lines.append(f"### {section}")
        lines.append("```json")
        lines.append(json.dumps(_clean(stats[section]), indent=2)[:12000])
        lines.append("```")
    lines.append("")
    lines.append("## Runs")
    lines.append("| run | terrain | cmd | delay ms | fell | vx mean | vx max | slip | com margin min |")
    lines.append("|---|---|---:|---:|---|---:|---:|---:|---:|")
    for s in rows:
        lines.append(f"| {s['run_id']} | {s['terrain']} | {s['cmd_vx']:+.2f} | "
                     f"{s['obs_delay_ms']:.0f} | {s['fell']} | {s['vx_mean']:.3f} | "
                     f"{s['vx_max']:.3f} | {s['slip_speed_mean']:.3f} | "
                     f"{s['com_margin_min']:.3f} |")
    path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="submission_rma2_fix_full/final.pt")
    ap.add_argument("--out", default="analysis/best_model_diagnostics")
    ap.add_argument("--duration", type=float, default=6.0)
    ap.add_argument("--transient", type=float, default=2.5)
    ap.add_argument("--terrains", nargs="+", default=["flat", "uneven", "stairs"],
                    choices=["flat", "uneven", "stairs"])
    ap.add_argument("--commands", nargs="+", type=float, default=[0.0, 1.0, 2.0, 3.0])
    ap.add_argument("--vmax", action="store_true", default=True)
    ap.add_argument("--no-vmax", dest="vmax", action="store_false")
    ap.add_argument("--vmax-commands", nargs="+", type=float, default=[3.2, 3.4])
    ap.add_argument("--latency", action="store_true", default=True)
    ap.add_argument("--no-latency", dest="latency", action="store_false")
    ap.add_argument("--latency-vx", type=float, default=1.5)
    ap.add_argument("--latency-ms", nargs="+", type=float, default=[0.0, 20.0, 40.0, 80.0, 160.0])
    ap.add_argument("--uneven-height", type=float, default=0.10)
    ap.add_argument("--stair-height", type=float, default=0.10)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.terrains = ["flat"]
        args.commands = [1.0]
        args.duration = 2.0
        args.vmax = False
        args.latency = False

    policy = Path(args.policy)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rt, runs, rows, nominal_h = run_set(policy, args)
    stats = aggregate(rt, runs, rows, nominal_h, args.transient)
    stats["policy"] = str(policy)
    stats["checkpoint_mtime"] = time.strftime(
        "%Y-%m-%d %H:%M:%S", time.localtime(policy.stat().st_mtime))

    (out / "stats.json").write_text(json.dumps(_clean(stats), indent=2) + "\n")
    with open(out / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        w.writeheader()
        w.writerows(rows)
    write_summary(stats, rows, out / "summary.md")
    write_samples(runs, out / "samples.csv")

    plot_actuator_range(stats, rt, out)
    plot_actuator_torque(runs, stats, rt, out)
    plot_actuator_drift(runs, stats, rt, out)
    plot_terrain_deviation(runs, stats, rt, out)
    plot_latency_rates(stats, out)
    plot_slipping(runs, stats, out)
    plot_vmax(runs, stats, rt, out)
    plot_acceleration(runs, stats, out)
    plot_jerk(runs, stats, out)
    plot_com(runs, stats, out)

    print(f"[diag] wrote {out}")
    print(f"[diag] vmax={stats['vmax']['vx_max']:.3f} m/s on {stats['vmax']['run_id']}")
    print(f"[diag] com margin min={stats['com_limit']['margin_min']:.3f} m")
    print(f"[diag] slip mean={stats['slipping']['speed_mean']:.3f} m/s")
    print(f"[diag] latency={[x['delay_ms'] for x in stats['sensor_latency']['sweep']]}")


if __name__ == "__main__":
    main()
