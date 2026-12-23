"""Copy of the organisers' evaluation rollout as used by the kit's orgsim.rollout (read-only original), with the sim2real
hooks of s2r.py added. With s2r None or profile off every added line is skipped and the arithmetic is the original's,
including deploy.yaml's linear motor law. With a sim2real profile on, torque is clipped by the measured motors
(s2r_plant.py; PLANT = "legacy" keeps deploy.yaml's law there too)."""
from __future__ import annotations

import math
import os

import numpy as np

import s2r_plant as _plant
from copykit.orgsim import _mods, _rpy, _yaw, Log, TILT_FALL

POST_STEP: list = []  # callbacks f(data) after every mj_step (terra soft ground, etc.)
PLANT = os.environ.get("S2R_PLANT", "p50")   # motors of a sim2real run: p50 (measured) or legacy (deploy.yaml)
_PLANT_SAID: set = set()


def rollout(model, data, rt, idx, segs, pushes=(), driver=None, dash=False, lane_half=2.5, stop_s=6.0,
            cmd_fn=None, on_step=None, log=True, s2r=None):
    """segs: [(duration s, vx, wz)]. driver(y, yaw) -> wz replaces the segment's wz while vx > 0.
    pushes: [(t s, (fx, fy, fz) N, duration s)]. dash: switch to a zero command for stop_s once x >= 100 m.
    cmd_fn(t, pos, yaw) -> (vx, vy, wz) replaces the command (live driving, copykit.drive); on_step(model, data) runs
    after every physics step and ends the rollout when it returns False; log=False keeps no log. Defaults: unchanged."""
    m = _mods()
    mj, E, drv = m["mujoco"], m["E"], m["drv"]
    NUM_JOINTS, WHEEL_COLS = E.NUM_JOINTS, E.WHEEL_COLS
    import torch
    sim_dt = model.opt.timestep
    decimation = max(1, int(round(rt.policy_dt / sim_dt)))
    duration = float(sum(s[0] for s in segs))
    max_steps = int(duration / sim_dt)
    pos_mask = np.array([k == "position" for k in rt.per_joint_kind], dtype=bool)
    qpos_idx_arr = np.asarray(idx.qpos_idx, dtype=int)
    dof_idx_arr = np.asarray(idx.dof_idx, dtype=int)
    pose_cmd = rt.cmd_pose
    # A stateful exported policy (generator phase, speed reference, launch latch, histories) keeps its state from
    # one rollout to the next: this loop, like the organisers' battery it copies, loads the policy once and never
    # resets it. DARK_ORG_RESET=1 resets it before every rollout (clean, order-independent numbers for diagnosis).
    # Default 0 = the organisers' behaviour; use it with one worker for a reproducible carry-over gate.
    if os.environ.get("DARK_ORG_RESET", "0") == "1" and rt.kind != "mlp" and hasattr(rt.policy, "reset"):
        rt.policy.reset()
    # --- their reset, verbatim
    mj.mj_resetData(model, data)
    data.qpos[idx.floating_base_qadr + 2] = rt.spawn_z
    qadr = idx.floating_base_qadr
    data.qpos[qadr + 3] = 1.0; data.qpos[qadr + 4] = 0.0; data.qpos[qadr + 5] = 0.0; data.qpos[qadr + 6] = 0.0
    for i in range(NUM_JOINTS):
        data.qpos[idx.qpos_idx[i]] = rt.default_joint_pos[i]
    mj.mj_forward(model, data)
    if s2r is not None:
        s2r.begin_episode(model, idx, rt, data.time, sim_dt, decimation)
    measured = _plant.actuator_for(rt, PLANT)
    if s2r is not None and PLANT not in _PLANT_SAID:
        _PLANT_SAID.add(PLANT)
        print(f"[s2r] {measured.describe() if PLANT == 'p50' else 'plant legacy: deploy.yaml linear law'}"
              f" (sim2real profiles; profile off keeps deploy.yaml's law)", flush=True)
    obs_history = np.zeros(rt.num_obs_history, dtype=np.float32)
    history_primed = False
    last_action = np.zeros(NUM_JOINTS, dtype=np.float32)
    targets = rt.default_joint_pos.copy()
    for i in range(NUM_JOINTS):
        if rt.per_joint_kind[i] == "velocity":
            targets[i] = 0.0
    ctrl_targets = targets
    edges = np.cumsum([s[0] for s in segs])
    L = {k: [] for k in ("t", "base_pos", "true_lin_vel_b", "true_ang_vel_b", "true_rpy", "cmd", "action_raw", "obs_q",
                         "true_dq", "tau_ratio", "tau")}
    term = "completed" if dash else "timeout"
    stop_at = None
    cmd_vel = np.zeros(3, dtype=np.float32)
    step = 0
    while step < max_steps:
        t = data.time
        s2r_on = s2r is not None and s2r.active
        if s2r_on:
            if s2r.fresh:
                s2r.reset_runtime(step, ctrl_targets)
            s2r.snapshot(data, idx, qpos_idx_arr, dof_idx_arr)
        if (s2r.policy_tick(step, decimation) if s2r_on else step % decimation == 0):
            jpos = np.array([data.qpos[idx.qpos_idx[i]] for i in range(NUM_JOINTS)], dtype=np.float32)
            jvel = np.array([data.qvel[idx.dof_idx[i]] for i in range(NUM_JOINTS)], dtype=np.float32)
            # Geometric slope: the floor is tilted and gravity stays world-down. The body quaternion
            # already carries the slope, so this is the IMU reading. The rig's imu_quat correction is
            # for a slope modelled as tilted gravity; applying it here would count the slope twice.
            rot = drv._rot_from_quat(data.xquat[idx.base_id])
            proj_grav = (rot.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
            ang_vel = (rot.T @ data.cvel[idx.base_id][:3]).astype(np.float32)
            lin_vel = drv.root_link_lin_vel_b(data, idx.base_id, rot)
            pos = data.xpos[idx.base_id].copy()
            roll, pitch, yaw = _rpy(rot)
            # --- command (addition 1)
            k = int(np.searchsorted(edges, t, side="right"))
            vx, wz = (0.0, 0.0) if k >= len(segs) else (float(segs[k][1]), float(segs[k][2]))
            vy = float(segs[k][3]) if k < len(segs) and len(segs[k]) > 3 else 0.0   # optional strafe command
            if dash and stop_at is None and pos[0] >= 100.0:
                stop_at = t
            if stop_at is not None:
                vx, wz, vy = 0.0, 0.0, 0.0
                if t - stop_at >= stop_s:
                    break
            elif driver is not None and vx > 0.0:
                wz = float(driver(float(pos[1]), yaw))
            if cmd_fn is not None:
                vx, vy, wz = (float(c) for c in cmd_fn(float(t), pos, yaw))
            cmd_vel = np.array([vx, vy, wz], dtype=np.float32)
            # --- sim2real: what the sensors report (delayed, noisy); the true values above stay for logs and fall checks
            jpos_o, jvel_o, grav_o, angv_o = jpos, jvel, proj_grav, ang_vel
            if s2r_on:
                if s2r.obs_delay_on:
                    qd_, vd_, quat_, w_ = s2r.delayed()
                    rot_d = drv._rot_from_quat(quat_)
                    jpos_d = qd_.astype(np.float32); jvel_d = vd_.astype(np.float32)
                    grav_d = (rot_d.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32); angv_d = (rot_d.T @ w_).astype(np.float32)
                else:
                    jpos_d, jvel_d, grav_d, angv_d = jpos, jvel, proj_grav, ang_vel
                jpos_o, jvel_o, grav_o, angv_o = s2r.sense(jpos_d, jvel_d, grav_d, angv_d)
            # --- their observation build, verbatim (sensor values)
            joint_pos_rel = jpos_o - rt.default_joint_pos
            for j in WHEEL_COLS:
                joint_pos_rel[j] = 0.0
            jvel_for_obs = jvel_o[rt.legacy_jvel_perm] if rt.legacy_jvel_perm is not None else jvel_o
            def _term(name, raw, scale=1.0):
                clip = rt.term_clips.get(name)
                if clip is not None:
                    raw = np.clip(raw, clip[0], clip[1])
                return raw * scale
            parts = [_term("velocity_commands", cmd_vel), _term("base_ang_vel", angv_o, rt.ang_vel_scale),
                     _term("projected_gravity", grav_o), _term("joint_pos_rel", joint_pos_rel),
                     _term("joint_vel_rel", jvel_for_obs, rt.joint_vel_scale), _term("last_action", last_action)]
            if rt.has_pose_cmd:
                parts.append(_term("pose_commands", pose_cmd))
            current_obs = np.concatenate(parts).astype(np.float32)
            if not history_primed and rt.backfill_history:
                obs_history = np.tile(current_obs, rt.num_obs_history // rt.num_one_step_obs)
            else:
                obs_history = np.concatenate([current_obs, obs_history[: rt.num_obs_history - rt.num_one_step_obs]])
            history_primed = True
            if not rt.is_v2:
                obs_history = np.clip(obs_history, -100.0, 100.0)
            obs_history = obs_history.astype(np.float32)
            net_in = drv._policy_input(obs_history, rt.history_layout, rt.num_one_step_obs, rt.has_pose_cmd)
            with torch.no_grad():
                obs_t = torch.from_numpy(net_in).unsqueeze(0)
                a = rt.policy.act_inference(obs_t) if rt.kind == "mlp" else rt.policy(obs_t)
                actions = a.squeeze(0).cpu().numpy().astype(np.float32)
            if not np.all(np.isfinite(actions)):
                actions = np.zeros(NUM_JOINTS, dtype=np.float32)
            if rt.raw_action_clip is not None:
                actions = np.clip(actions, -rt.raw_action_clip, rt.raw_action_clip)
            last_action = actions.copy()
            for a_ in range(NUM_JOINTS):
                j = int(rt.action_to_joint[a_])
                if rt.per_joint_kind[j] == "position":
                    raw_t = float(rt.default_joint_pos[j]) + float(actions[a_]) * float(rt.per_joint_scale[j])
                else:
                    raw_t = float(actions[a_]) * float(rt.per_joint_scale[j])
                targets[j] = float(np.clip(raw_t, rt.target_lo[j], rt.target_hi[j]))
            ctrl_targets = targets
            if s2r_on:
                s2r.push_targets(step, targets)
            tau_des = np.where(pos_mask, rt.kp * (targets - jpos) + rt.kd * (-jvel), rt.kd * (targets - jvel))
            tau_app, lo, hi = (measured if s2r_on else rt.actuator).clip(tau_des, jvel)
            lim = np.where(tau_app >= 0, np.abs(hi), np.abs(lo))
            ratio = np.where(lim > 1e-9, np.abs(tau_app) / np.maximum(lim, 1e-9), 0.0)
            # --- log (addition)
            if log:
              L["t"].append(float(t)); L["base_pos"].append(pos); L["true_lin_vel_b"].append(np.asarray(lin_vel, float))
              L["true_ang_vel_b"].append(ang_vel.astype(float)); L["true_rpy"].append((roll, pitch, yaw))
              L["cmd"].append(cmd_vel.astype(float)); L["action_raw"].append(actions.astype(float)); L["obs_q"].append(jpos.astype(float))
              L["true_dq"].append(jvel.astype(float)); L["tau_ratio"].append(ratio.astype(float))
              L["tau"].append(np.asarray(tau_app, dtype=float))
            # --- stop conditions (addition): the competition's fall rule, a lane exit in a dash
            tilt = math.acos(max(-1.0, min(1.0, -float(proj_grav[2]))))
            if not np.isfinite(pos).all():
                term = "sim_unstable"; break
            if tilt > TILT_FALL:
                term = "tilt"; break
            if dash and abs(pos[1]) > lane_half:
                term = "lane_exit"; break
        # --- pushes (addition 2)
        data.xfrc_applied[idx.base_id, :] = 0.0
        for (tp, f, dur) in pushes:
            if tp <= t < tp + dur:
                data.xfrc_applied[idx.base_id, :3] += np.asarray(f, dtype=float)
        # --- their physics-rate torque law, verbatim
        q_step = data.qpos[qpos_idx_arr]
        dq_step = data.qvel[dof_idx_arr]
        if s2r_on:
            tau_step = s2r.torque(rt, s2r.targets_at(step), q_step, dq_step, pos_mask, t, actuator=measured)
        else:
            tau_step_des = np.where(pos_mask, rt.kp * (ctrl_targets - q_step) + rt.kd * (-dq_step),
                                    rt.kd * (ctrl_targets - dq_step))
            tau_step = rt.actuator.clip(tau_step_des, dq_step)[0]
        for i in range(NUM_JOINTS):
            if idx.act_idx[i] >= 0 and np.isfinite(tau_step[i]):
                data.ctrl[idx.act_idx[i]] = tau_step[i]
        mj.mj_step(model, data)
        for f in POST_STEP:
            f(data)
        step += 1
        if on_step is not None and on_step(model, data) is False:
            term = "user_stop"; break
    steps = {k: np.asarray(v, dtype=float) for k, v in L.items()}
    return Log(steps, term)

