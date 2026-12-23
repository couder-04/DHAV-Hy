"""Official-physics rollout engine with medium-to-harsh perturbations and safety checks."""

from __future__ import annotations

import math
import zlib
from typing import Any

import mujoco
import numpy as np
import torch

from official_contract import (
    ContactProbe,
    HardwareActuator,
    SelfContactProbe,
    build_official_runtime,
    build_randomized_model,
    drv,
    infer_obs_noise,
    load_deploy_yaml,
    official_eval,
    reset_policy_state,
)

GRAVITY_M_S2 = 9.81
LEGS = ("FL", "FR", "RL", "RR")
WHEEL_COLS = np.asarray(drv.WHEEL_COLUMN_IDX, dtype=int)
LEG_COLS = np.asarray([i for i in range(drv.NUM_JOINTS) if i not in drv.WHEEL_COLUMN_IDX], dtype=int)


def _command_at(schedule: list[list[float]], t_s: float) -> np.ndarray:
    cmd = np.zeros(3, dtype=np.float32)
    for row in schedule:
        if t_s >= float(row[0]):
            cmd = np.asarray(row[1:4], dtype=np.float32)
        else:
            break
    return cmd


def _apply_pushes(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    base_id: int,
    pushes: list[dict[str, Any]],
    t_s: float,
    air_cda: float,
) -> None:
    data.xfrc_applied[base_id] = 0.0
    for push in pushes:
        t0 = float(push["t"])
        dur = float(push.get("dur", 0.1))
        if t0 <= t_s < t0 + dur:
            force = np.asarray(
                [float(push["fx"]), float(push["fy"]), float(push.get("fz", 0.0))],
                dtype=np.float64,
            )
            site = str(push.get("site", "com"))
            if site == "com":
                point = data.xipos[base_id]
            else:
                hip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{site}_hip_link")
                point = data.xpos[hip_id] if hip_id >= 0 else data.xipos[base_id]
            data.xfrc_applied[base_id, :3] += force
            data.xfrc_applied[base_id, 3:] += np.cross(point - data.xipos[base_id], force)
    if air_cda > 0.0:
        v_base = data.cvel[base_id][3:6]
        data.xfrc_applied[base_id, :3] += -0.5 * 1.225 * air_cda * np.linalg.norm(v_base) * v_base


def _grade_rollout(summary: dict[str, Any], checks: dict[str, Any]) -> tuple[bool, bool, list[str]]:
    """Apply hard safety gates and scenario-specific tracking checks."""
    hard_reasons: list[str] = []
    if summary["fell"]:
        hard_reasons.append(f"fell(t={summary['fell_at_s']}s)")
    if summary["self_contact_steps"] > int(checks.get("max_self_contact", 0)):
        hard_reasons.append(f"self_contact({summary['self_contact_steps']})")
    if summary["knee_min_m"] < float(checks.get("min_knee_m", 0.08)):
        hard_reasons.append(f"knee_low({summary['knee_min_m']:.3f}m)")
    if summary["roll_maxabs_deg"] > float(checks.get("max_roll_deg", 35.0)):
        hard_reasons.append(f"roll({summary['roll_maxabs_deg']:.1f}deg)")
    if summary["pitch_maxabs_deg"] > float(checks.get("max_pitch_deg", 30.0)):
        hard_reasons.append(f"pitch({summary['pitch_maxabs_deg']:.1f}deg)")

    reasons = list(hard_reasons)
    if summary["hip_abs_max_rolling"] > float(checks.get("max_hip_rad", 0.15)):
        reasons.append(f"hip_splay({summary['hip_abs_max_rolling']:.3f}rad)")

    max_lane = checks.get("max_lane_m")
    if max_lane is not None and summary["lane_max_m"] > float(max_lane):
        reasons.append(f"lane_exit({summary['lane_max_m']:.2f}m)")

    max_creep = checks.get("max_creep_m")
    if max_creep is not None and summary["standstill_creep_m"] > float(max_creep):
        reasons.append(f"creep({summary['standstill_creep_m']:.3f}m)")

    min_vx_ratio = checks.get("min_vx_ratio")
    if min_vx_ratio is not None and summary["vx_ratio"] < float(min_vx_ratio):
        reasons.append(f"slow_vx({summary['vx_ratio']:.2f}x)")

    min_yaw_ratio = checks.get("min_yaw_ratio")
    if min_yaw_ratio is not None and summary["yaw_ratio"] < float(min_yaw_ratio):
        reasons.append(f"yaw_ratio({summary['yaw_ratio']:.2f})")

    min_contact_all = checks.get("min_contact_all")
    if min_contact_all is not None and summary["contact_all_frac"] < float(min_contact_all):
        reasons.append(f"wheel_bounce({summary['contact_all_frac']:.2f})")

    return len(hard_reasons) == 0, len(reasons) == 0, reasons


def run_scenario(job: dict[str, Any]) -> dict[str, Any]:
    """Run one benchmark scenario under dark-main physics and return graded metrics."""
    torch.set_num_threads(1)
    policy_path = job["policy"]
    deploy_path = job["deploy"]
    world = dict(job.get("world") or {})
    terrain = str(job.get("terrain", "flat"))
    duration_s = float(job.get("duration_s", 18.0))
    sched = job["cmd_sched"]
    tag = str(job["tag"])

    deploy_cfg = load_deploy_yaml(deploy_path)
    rt = build_official_runtime(policy_path, deploy_path, label=tag)
    reset_policy_state(rt, deploy_cfg)
    noise_cfg = infer_obs_noise(deploy_cfg)

    model = build_randomized_model(terrain, world)
    data = mujoco.MjData(model)
    idx = official_eval.index_model(model)
    actuator = HardwareActuator(rt.actuator, world)
    foot_probe = ContactProbe(model, drv.FOOT_GEOM_NAMES)
    self_probe = SelfContactProbe(model)

    calf_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_calf_link") for leg in LEGS]
    wheel_body_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_wheel") for leg in LEGS]

    sim_dt = float(model.opt.timestep)
    base_decimation = max(1, int(round(rt.policy_dt / sim_dt)))
    loop_rate = float(world.get("loop_rate", 0.0))
    decimation = max(1, int(round(base_decimation * (1.0 + loop_rate))))
    max_steps = int(round(duration_s / sim_dt))

    pos_mask = np.array([k == "position" for k in rt.per_joint_kind], dtype=bool)
    qpos_arr = np.asarray(idx.qpos_idx, dtype=int)
    dof_arr = np.asarray(idx.dof_idx, dtype=int)
    kp = rt.kp * float(world.get("kp_scale", 1.0))
    kd = rt.kd * float(world.get("kd_scale", 1.0))
    wheel_gain = float(world.get("wheel_gain", 1.0))

    seed = int(world.get("seed", zlib.crc32(tag.encode())))
    rng = np.random.default_rng(seed)

    # Reset pose using official init_pos_z + default_joint_pos
    mujoco.mj_resetData(model, data)
    qadr = idx.floating_base_qadr
    data.qpos[qadr + 2] = float(rt.spawn_z) + float(job.get("spawn_dz", 0.0))
    spawn_yaw = float(job.get("spawn_yaw", 0.0))
    data.qpos[qadr + 3] = math.cos(0.5 * spawn_yaw)
    data.qpos[qadr + 4] = 0.0
    data.qpos[qadr + 5] = 0.0
    data.qpos[qadr + 6] = math.sin(0.5 * spawn_yaw)
    data.qpos[qpos_arr] = rt.default_joint_pos
    if job.get("v0"):
        data.qvel[0] = float(job["v0"])
        data.qvel[dof_arr[WHEEL_COLS]] = float(job["v0"]) / max(idx.wheel_radius, 0.086)
    mujoco.mj_forward(model, data)

    start_mode = str(world.get("start_mode", "normal"))
    if start_mode == "tilted":
        data.qvel[3:5] = rng.uniform(-1.5, 1.5, 2)
    elif start_mode == "kicked":
        data.qvel[0:2] = rng.uniform(-1.0, 1.0, 2)

    # Sensor errors & latency queues
    noise_mult = float(world.get("obs_noise_mult", 1.0))
    gyro_bias = rng.uniform(-1.0, 1.0, 3) * float(world.get("gyro_bias", 0.0))
    grav_bias = rng.uniform(-1.0, 1.0, 3) * float(world.get("grav_bias", 0.0))
    grav_alpha = min(1.0, rt.policy_dt / max(float(world.get("grav_lag_s", 0.02)), 1e-3))
    jzero = rng.uniform(-1.0, 1.0, drv.NUM_JOINTS) * float(world.get("joint_zero", 0.0))
    jzero[WHEEL_COLS] = 0.0

    obs_delay_ticks = max(0, int(round(float(world.get("obs_delay_ms", 0.0)) / (rt.policy_dt * 1000.0))))
    drop_p = float(world.get("drop_p", 0.0))
    cmd_delay_s = float(world.get("cmd_delay_ms", 0.0)) / 1000.0
    jitter_s = float(world.get("jitter_ms", 0.0)) / 1000.0
    air_cda = float(world.get("air_cda", 0.0))
    pushes = list(job.get("pushes") or [])

    obs_history = np.zeros(rt.num_obs_history, dtype=np.float32)
    history_primed = False
    last_action = np.zeros(drv.NUM_JOINTS, dtype=np.float32)
    targets = np.where(pos_mask, rt.default_joint_pos, 0.0).astype(np.float64)
    active_targets = targets.copy()
    pending_targets: list[tuple[float, np.ndarray]] = []
    sensor_queue: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    last_sensed: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
    grav_filtered: np.ndarray | None = None
    g_unit = model.opt.gravity / max(float(np.linalg.norm(model.opt.gravity)), 1e-9)

    # Telemetry accumulators
    ticks_t, ticks_vx, ticks_vy, ticks_wz = [], [], [], []
    ticks_cmd_vx, ticks_cmd_vy, ticks_cmd_wz = [], [], []
    ticks_gz, ticks_roll, ticks_pitch, ticks_py = [], [], [], []
    ticks_knee, ticks_hip, ticks_same_wheel = [], [], []
    ticks_grf_all_contact = []
    grf_win_max: list[float] = []
    grf_win_sum: list[float] = []
    grf_win_all_contact: list[bool] = []
    self_steps = 0
    self_pairs: dict[str, int] = {}
    energy_j = 0.0
    fell = False
    fell_at_s: float | None = None
    t_100m: float | None = None

    for step in range(max_steps):
        t_s = step * sim_dt
        if step % decimation == 0:
            cmd = _command_at(sched, t_s)
            jpos = data.qpos[qpos_arr].astype(np.float32)
            jvel = data.qvel[dof_arr].astype(np.float32)
            rot = drv._rot_from_quat(data.xquat[idx.base_id])
            proj_grav = (rot.T @ g_unit).astype(np.float32)
            ang_vel = (rot.T @ data.cvel[idx.base_id][:3]).astype(np.float32)
            lin_vel = drv.root_link_lin_vel_b(data, idx.base_id, rot)

            # Bias & filtering
            ang_vel_s = ang_vel + gyro_bias.astype(np.float32)
            grav_filtered = (
                proj_grav.copy()
                if grav_filtered is None
                else grav_filtered + grav_alpha * (proj_grav - grav_filtered)
            )
            grav_s = (grav_filtered + grav_bias).astype(np.float32)
            jpos_rel = (jpos - rt.default_joint_pos + jzero).astype(np.float32)
            jpos_rel[WHEEL_COLS] = 0.0
            jvel_s = jvel[rt.legacy_jvel_perm] if rt.legacy_jvel_perm is not None else jvel.copy()

            # Official deploy.yaml uniform noise scaled by noise_mult
            if noise_mult > 0.0:
                ang_vel_s += rng.uniform(
                    -noise_cfg["base_ang_vel"] * noise_mult,
                    noise_cfg["base_ang_vel"] * noise_mult,
                    3,
                ).astype(np.float32)
                grav_s += rng.uniform(
                    -noise_cfg["projected_gravity"] * noise_mult,
                    noise_cfg["projected_gravity"] * noise_mult,
                    3,
                ).astype(np.float32)
                leg_noise = rng.uniform(
                    -noise_cfg["joint_pos_rel"] * noise_mult,
                    noise_cfg["joint_pos_rel"] * noise_mult,
                    drv.NUM_JOINTS,
                ).astype(np.float32)
                leg_noise[WHEEL_COLS] = 0.0
                jpos_rel += leg_noise
                jvel_s += rng.uniform(
                    -noise_cfg["joint_vel_rel"] * noise_mult,
                    noise_cfg["joint_vel_rel"] * noise_mult,
                    drv.NUM_JOINTS,
                ).astype(np.float32)

            sensor_queue.append((ang_vel_s, grav_s, jpos_rel, jvel_s))
            if len(sensor_queue) > obs_delay_ticks + 1:
                sensor_queue.pop(0)
            sensed = sensor_queue[0]
            if drop_p > 0.0 and last_sensed is not None and rng.random() < drop_p:
                sensed = last_sensed
            last_sensed = sensed
            ang_obs, grav_obs, qrel_obs, dq_obs = sensed

            def _term(name: str, raw: np.ndarray, scale: float = 1.0) -> np.ndarray:
                clip = rt.term_clips.get(name)
                if clip is not None:
                    raw = np.clip(raw, clip[0], clip[1])
                return raw * scale

            parts = [
                _term("velocity_commands", cmd),
                _term("base_ang_vel", ang_obs, rt.ang_vel_scale),
                _term("projected_gravity", grav_obs),
                _term("joint_pos_rel", qrel_obs),
                _term("joint_vel_rel", dq_obs, rt.joint_vel_scale),
                _term("last_action", last_action),
            ]
            if rt.has_pose_cmd:
                parts.append(_term("pose_commands", rt.cmd_pose))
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
            with torch.no_grad():
                obs_t = torch.from_numpy(net_in).unsqueeze(0)
                act_t = rt.policy.act_inference(obs_t) if rt.kind == "mlp" else rt.policy(obs_t)
                actions = act_t.squeeze(0).cpu().numpy().astype(np.float32)
            if not np.all(np.isfinite(actions)):
                actions = np.zeros(drv.NUM_JOINTS, dtype=np.float32)
            if rt.raw_action_clip is not None:
                actions = np.clip(actions, -rt.raw_action_clip, rt.raw_action_clip)
            last_action = actions.copy()

            mapped = np.empty(drv.NUM_JOINTS, dtype=np.float64)
            for a_idx in range(drv.NUM_JOINTS):
                j_idx = int(rt.action_to_joint[a_idx])
                act_val = float(actions[a_idx])
                if rt.per_joint_kind[j_idx] == "position":
                    raw_t = float(rt.default_joint_pos[j_idx]) + act_val * float(rt.per_joint_scale[j_idx])
                else:
                    raw_t = act_val * wheel_gain * float(rt.per_joint_scale[j_idx])
                mapped[j_idx] = float(np.clip(raw_t, rt.target_lo[j_idx], rt.target_hi[j_idx]))

            if cmd_delay_s <= 0.0 and jitter_s <= 0.0:
                active_targets = mapped
            else:
                apply_at = t_s + cmd_delay_s + (float(rng.uniform(0.0, jitter_s)) if jitter_s > 0.0 else 0.0)
                pending_targets.append((apply_at, mapped))
                pending_targets.sort(key=lambda item: item[0])

            # Self-contact & cross-leg clearance check (official dark-main SelfContactProbe)
            sc_count, _, _ = self_probe.read(model, data)
            if sc_count > 0:
                self_steps += 1

            # Record tick metrics
            ticks_t.append(t_s)
            ticks_vx.append(float(lin_vel[0]))
            ticks_vy.append(float(lin_vel[1]))
            ticks_wz.append(float(ang_vel[2]))
            ticks_cmd_vx.append(float(cmd[0]))
            ticks_cmd_vy.append(float(cmd[1]))
            ticks_cmd_wz.append(float(cmd[2]))
            ticks_gz.append(float(proj_grav[2]))
            ticks_roll.append(math.degrees(math.atan2(-proj_grav[1], -proj_grav[2])))
            ticks_pitch.append(math.degrees(math.asin(max(-1.0, min(1.0, float(proj_grav[0]))))))
            ticks_py.append(float(data.xpos[idx.base_id][1]))
            ticks_knee.append(float(min(data.xpos[cid][2] for cid in calf_ids)))
            ticks_hip.append(float(np.max(np.abs(jpos[0::4]))))
            w_pos = data.xpos[wheel_body_ids]
            ticks_same_wheel.append(
                float(min(np.linalg.norm(w_pos[0] - w_pos[2]), np.linalg.norm(w_pos[1] - w_pos[3])))
            )
            if grf_win_all_contact:
                ticks_grf_all_contact.append(bool(np.mean(grf_win_all_contact) >= 0.5))
                grf_win_all_contact.clear()

            if t_100m is None and data.xpos[idx.base_id][0] >= 100.0:
                t_100m = round(t_s, 2)

            if float(proj_grav[2]) >= -math.sqrt(1.0 - 0.9**2) or data.xpos[idx.base_id][2] < 0.12:
                fell = True
                fell_at_s = round(t_s, 2)
                break

        while pending_targets and pending_targets[0][0] <= t_s + 1e-9:
            active_targets = pending_targets.pop(0)[1]

        q_step = data.qpos[qpos_arr]
        dq_step = data.qvel[dof_arr]
        tau_des = np.where(
            pos_mask,
            kp * (active_targets - q_step) + kd * (-dq_step),
            kd * (active_targets - dq_step),
        )
        tau_step = actuator.clip(tau_des, dq_step)
        actuator.update_sag(tau_step, dq_step)
        for j_idx in range(drv.NUM_JOINTS):
            if idx.act_idx[j_idx] >= 0 and np.isfinite(tau_step[j_idx]):
                data.ctrl[idx.act_idx[j_idx]] = tau_step[j_idx]

        _apply_pushes(model, data, idx.base_id, pushes, t_s, air_cda)
        mujoco.mj_step(model, data)
        energy_j += float(np.abs(tau_step * dq_step).sum()) * sim_dt

        normal, _, _ = foot_probe.read(model, data)
        grf_win_sum.append(float(normal.sum()))
        grf_win_max.append(float(normal.max()))
        grf_win_all_contact.append(bool(np.all(normal > 1.0)))

    vx_arr = np.asarray(ticks_vx, dtype=np.float64)
    vy_arr = np.asarray(ticks_vy, dtype=np.float64)
    wz_arr = np.asarray(ticks_wz, dtype=np.float64)
    cmd_vx_arr = np.asarray(ticks_cmd_vx, dtype=np.float64)
    cmd_vy_arr = np.asarray(ticks_cmd_vy, dtype=np.float64)
    cmd_wz_arr = np.asarray(ticks_cmd_wz, dtype=np.float64)
    t_arr = np.asarray(ticks_t, dtype=np.float64)

    # Steady window after 1.5 s transient (or scenario-configured window)
    ss_start = float(job.get("transient_s", 1.5))
    ss = t_arr >= ss_start if (t_arr >= ss_start).sum() >= 3 else np.ones_like(t_arr, dtype=bool)
    e_vx = vx_arr[ss] - cmd_vx_arr[ss]
    e_vy = vy_arr[ss] - cmd_vy_arr[ss]
    e_wz = wz_arr[ss] - cmd_wz_arr[ss]

    win_50 = min(50, max(1, len(vx_arr)))
    peak_1s = float(np.convolve(vx_arr, np.ones(win_50) / win_50, "valid").max()) if len(vx_arr) else 0.0
    speed_mean = float(np.hypot(vx_arr[ss], vy_arr[ss]).mean()) if len(vx_arr) else 0.0
    x_end = float(data.xpos[idx.base_id][0])
    body_wt = idx.mass * GRAVITY_M_S2

    # Creep on zero-command windows
    # Braking is not creep: after each drop to zero command allow 1 s + |v| / (2 m/s^2) to stop.
    # (0.25 m of "creep" is not reachable by any robot that is stopping from 7 m/s.)
    zero_cmd = (np.abs(cmd_vx_arr) < 1e-4) & (np.abs(cmd_vy_arr) < 1e-4) & (np.abs(cmd_wz_arr) < 1e-4)
    stopping = np.zeros_like(zero_cmd)
    for k0 in np.flatnonzero(zero_cmd & ~np.r_[False, zero_cmd[:-1]]):
        allow_s = 1.0 + abs(float(vx_arr[k0])) / 2.0
        stopping |= (t_arr >= t_arr[k0]) & (t_arr < t_arr[k0] + allow_s)
    zero_mask = zero_cmd & ~stopping & (t_arr >= 2.0)
    creep_m = float(np.abs(vx_arr[zero_mask]).sum() * rt.policy_dt) if zero_mask.any() else 0.0

    # Non-stepping rolling hip abduction check: only active after >= 2.5 s in low-speed straight rolling (after braking/push recovery)
    hip_arr = np.asarray(ticks_hip, dtype=np.float64)
    hip_abs_max = float(hip_arr.max()) if len(hip_arr) else 0.0
    in_push_rec = np.zeros_like(t_arr, dtype=bool)
    for push in pushes:
        t0 = float(push["t"])
        in_push_rec |= (t_arr >= t0) & (t_arr <= t0 + 1.5)
    sprint_recent = np.zeros_like(t_arr, dtype=bool)
    last_fast_t = -1e9
    for idx_t in range(len(t_arr)):
        if abs(cmd_vx_arr[idx_t]) >= 3.2 or abs(vx_arr[idx_t]) >= 3.2:
            last_fast_t = t_arr[idx_t]
        if t_arr[idx_t] - last_fast_t <= 2.5:
            sprint_recent[idx_t] = True
    if job.get("checks", {}).get("check_hip_only_straight", True):
        rolling_straight = (
            (np.abs(cmd_vx_arr) < 3.2)
            & (np.abs(vx_arr) < 3.2)
            & (np.abs(cmd_vy_arr) < 0.05)
            & (np.abs(cmd_wz_arr) < 0.1)
            & (~in_push_rec)
            & (~sprint_recent)
            & (t_arr >= 1.5)
        )
        hip_rolling = float(hip_arr[rolling_straight].max()) if rolling_straight.any() else 0.0
    else:
        hip_rolling = 0.0

    # Command tracking ratios for active non-zero segments
    pos_vx = cmd_vx_arr > 0.5
    vx_ratio = float((vx_arr[pos_vx] / cmd_vx_arr[pos_vx]).mean()) if pos_vx.any() else 1.0
    pos_wz = np.abs(cmd_wz_arr) > 0.2
    yaw_ratio = float((wz_arr[pos_wz] / cmd_wz_arr[pos_wz]).mean()) if pos_wz.any() else 1.0

    summary = {
        "tag": tag,
        "category": str(job.get("category", "general")),
        "severity": str(job.get("severity", "medium")),
        "terrain": terrain,
        "fell": bool(fell),
        "fell_at_s": fell_at_s,
        "alive_frac": round(float(np.mean(np.asarray(ticks_gz) < -math.sqrt(1.0 - 0.9**2))) if ticks_gz else 0.0, 3),
        "x_end_m": round(x_end, 2),
        "t_100m_s": t_100m,
        "peak_1s_m_s": round(peak_1s, 2),
        "speed_mean_m_s": round(speed_mean, 2),
        "vx_ratio": round(vx_ratio, 3),
        "yaw_ratio": round(yaw_ratio, 3),
        "track_lin_exp": round(float(np.exp(-(e_vx**2 + e_vy**2) / 0.25).mean()) if len(e_vx) else 0.0, 3),
        "track_yaw_exp": round(float(np.exp(-(e_wz**2) / 0.25).mean()) if len(e_wz) else 0.0, 3),
        "self_contact_steps": int(self_steps),
        "self_pairs": dict(self_probe.pair_counts),
        "min_clearance_m": round(float(self_probe.min_clearance), 4) if math.isfinite(self_probe.min_clearance) else 0.1,
        "knee_min_m": round(float(np.min(ticks_knee)) if ticks_knee else 0.0, 3),
        "same_side_min_m": round(float(np.min(ticks_same_wheel)) if ticks_same_wheel else 0.0, 3),
        "hip_abs_max": round(hip_abs_max, 3),
        "hip_abs_max_rolling": round(hip_rolling, 3),
        "roll_maxabs_deg": round(float(np.max(np.abs(ticks_roll))) if ticks_roll else 0.0, 1),
        "pitch_maxabs_deg": round(float(np.max(np.abs(ticks_pitch))) if ticks_pitch else 0.0, 1),
        "lane_max_m": round(float(np.max(np.abs(ticks_py))) if ticks_py else 0.0, 2),
        "standstill_creep_m": round(creep_m, 3),
        "contact_all_frac": round(float(np.mean(ticks_grf_all_contact)) if ticks_grf_all_contact else 1.0, 3),
        "grf_foot_peak_bw": round(float(np.max(grf_win_max) / body_wt) if grf_win_max else 0.0, 2),
        "cot": round(energy_j / max(body_wt * max(x_end, 0.1), 1e-3), 3),
        "world": world,
    }
    safety_passed, passed, reasons = _grade_rollout(summary, dict(job.get("checks") or {}))
    summary["safety_passed"] = safety_passed
    summary["passed"] = passed
    summary["fail_reasons"] = reasons
    return summary
