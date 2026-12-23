"""Metrics from trial logs. Definitions are documented in README.md."""

from __future__ import annotations

import math

import numpy as np

from .scenarios import EnvSpec, Trial
from .sim import FALL_REASONS, TrialLog

G = 9.81
RECOVERY_WINDOW_S = 0.5


def _f(x, nd=4):
    if x is None:
        return None
    x = float(x)
    return None if not math.isfinite(x) else round(x, nd)


def _rmse(e):
    e = np.asarray(e)
    return float(np.sqrt(np.mean(e ** 2))) if e.size else None


def _rolling_max(v, n):
    if len(v) < n or n < 1:
        return float(np.mean(v)) if len(v) else None
    c = np.cumsum(np.insert(v, 0, 0.0))
    return float(np.max((c[n:] - c[:-n]) / n))


def trial_metrics(env: EnvSpec, trial: Trial, log: TrialLog) -> dict:
    a = log.arrays()
    n = len(a["t"])
    dt = log.dt
    out: dict = {
        "trial": trial.name,
        "termination_reason": log.termination,
        "fell": log.termination in FALL_REASONS,
        "completed": log.termination == "completed",
        "episode_length_s": _f(n * dt, 3),
        "scheduled_length_s": _f(trial.duration, 3),
        "total_mass_kg": _f(log.total_mass, 3),
    }
    if trial.payload is not None:
        out["payload"] = {"mass_kg": trial.payload.mass, "com_offset_m": list(trial.payload.pos)}
    if n == 0:
        return out
    vel, ang, cmd, meas = a["lin_vel_b"], a["ang_vel_b"], a["cmd"], a["measure"].astype(bool)
    pos = a["pos"]
    x0 = getattr(log, "x_start", 0.0)
    stand0 = trial.schedule[0].duration if trial.schedule[0].label == "stand" else 0.0
    moving_t = max(n * dt - stand0, dt)
    progress = float(pos[-1, 0] - x0)
    out["progress_m"] = _f(progress, 3)
    out["progress_speed_mps"] = _f(progress / moving_t)
    fwd = meas & (cmd[:, 0] > 0)
    out["mean_vx_mps"] = _f(np.mean(vel[fwd, 0])) if fwd.any() else None
    out["max_forward_speed_mps"] = _f(_rolling_max(vel[:, 0], max(1, int(round(1.0 / dt)))))
    if env.course_end is not None:
        out["course_length_m"] = env.course_end
        out["course_progress_frac"] = _f(min(1.0, max(0.0, progress / (env.course_end - x0))))
        out["course_time_s"] = _f(n * dt, 3) if out["completed"] else None

    # tracking (settle windows excluded)
    if meas.any():
        e = vel[meas] - np.c_[cmd[meas, 0], cmd[meas, 1], np.zeros(meas.sum())]
        out["rmse_vx"] = _f(_rmse(e[:, 0]))
        out["rmse_vy"] = _f(_rmse(e[:, 1]))
        out["rmse_yaw_rate"] = _f(_rmse(ang[meas, 2] - cmd[meas, 2]))
        out["rmse_lin_xy"] = _f(float(np.sqrt(np.mean(np.sum(e[:, :2] ** 2, axis=1)))))
    # energy / COT
    d_xy = float(np.sum(np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1))) if n > 1 else 0.0
    out["path_length_m"] = _f(d_xy, 3)
    out["energy_j"] = _f(log.energy_j, 2)
    out["mean_power_w"] = _f(log.energy_j / (n * dt), 2)
    out["cot"] = _f(log.energy_j / (log.total_mass * G * d_xy)) if d_xy > 1.0 else None
    # safety
    out["joint_limit_violation_steps"] = int(np.sum(a["limit_violation"]))
    out["joint_limit_violation_frac"] = _f(np.mean(a["limit_violation"]))
    out["joint_limit_violations_by_joint"] = {k: v for k, v in log.joint_limit_counts.items() if v}
    out["max_joint_limit_overshoot_rad"] = _f(log.max_limit_overshoot)
    out["self_collision_steps"] = int(np.sum(a["self_collision"]))
    # leg-leg contacts: a body of one leg touching a body of another leg
    lc = a["leg_collision"].astype(bool) if a["leg_collision"].size else np.zeros(n, bool)
    out["leg_collision_steps"] = int(np.sum(lc))
    out["leg_collision_s"] = _f(np.sum(lc) * dt, 3)
    out["leg_collision_frac"] = _f(np.mean(lc))
    lat = np.abs(cmd[:, 1]) > 1e-6
    out["leg_collision_frac_under_vy"] = _f(np.mean(lc[lat])) if lat.any() else None
    out["torque_saturation_frac"] = _f(np.mean(a["torque_saturated"]))
    # actuator limits actually reached (joint side)
    if log.max_abs_torque:
        tq, lim_t = np.asarray(log.max_abs_torque), np.asarray(log.torque_limit)
        sp, lim_v = np.asarray(log.max_abs_speed), np.asarray(log.velocity_limit)
        out["max_abs_torque_nm"] = [_f(v, 3) for v in tq]
        out["max_abs_joint_speed_rads"] = [_f(v, 3) for v in sp]
        out["torque_within_limits"] = bool(np.all(tq <= lim_t + 1e-6))
        out["max_speed_over_limit_ratio"] = _f(float(np.max(sp / lim_v)))
        out["overspeed_frac"] = _f(np.mean(a["overspeed"])) if a["overspeed"].size else 0.0
    out["max_abs_roll_deg"] = _f(np.degrees(np.max(np.abs(a["rpy"][:, 0]))), 2)
    out["max_abs_pitch_deg"] = _f(np.degrees(np.max(np.abs(a["rpy"][:, 1]))), 2)
    out["min_height_above_ground_m"] = _f(np.min(a["height_above_ground"]))

    if env.dash is not None and log.dash:
        out["dash"] = dash_metrics(env, log, a)
    if env.score_kind == "stand":
        d = np.linalg.norm(pos[:, :2] - pos[0, :2], axis=1)
        out["max_drift_m"] = _f(np.max(d), 3)
        out["final_drift_m"] = _f(d[-1], 3)

    # per segment
    segs = []
    starts = np.cumsum([0.0] + [s.duration for s in trial.schedule])
    for k, s in enumerate(trial.schedule):
        idx = (a["seg"] == k)
        if not idx.any():
            break
        mi = idx & meas
        seg = {"label": s.label, "cmd": [s.vx, s.vy, s.wz],
               "finished": bool(n * dt >= starts[k + 1] - 1e-6)}
        if mi.any():
            seg.update({
                "mean_vx": _f(np.mean(vel[mi, 0])), "mean_vy": _f(np.mean(vel[mi, 1])),
                "mean_yaw_rate": _f(np.mean(ang[mi, 2])),
                "rmse_vx": _f(_rmse(vel[mi, 0] - s.vx)), "rmse_vy": _f(_rmse(vel[mi, 1] - s.vy)),
                "rmse_yaw_rate": _f(_rmse(ang[mi, 2] - s.wz)),
            })
        segs.append(seg)
    out["segments"] = segs

    # pushes
    if log.push_events:
        res = []
        for ev in log.push_events:
            r = dict(ev)
            if ev["applied"]:
                t0 = ev["start_s"] + ev["duration_s"]
                after = a["t"] >= t0
                win = after & (a["t"] <= t0 + 3.0)
                if win.any():
                    i0 = int(np.argmax(after))
                    r["peak_lateral_speed_mps"] = _f(np.max(np.abs(vel[win, 1])))
                    r["peak_tilt_deg"] = _f(np.degrees(np.max(np.abs(a["rpy"][win, :2]))), 2)
                    ok = ((np.abs(vel[:, 1] - cmd[:, 1]) < 0.25) & (np.abs(ang[:, 2] - cmd[:, 2]) < 0.3)
                          & (np.max(np.abs(a["rpy"][:, :2]), axis=1) < math.radians(10)))
                    need = max(1, int(round(RECOVERY_WINDOW_S / dt)))
                    rec = None
                    run = 0
                    for i in range(i0, n):
                        run = run + 1 if ok[i] else 0
                        if run >= need:
                            rec = a["t"][i - need + 1] - t0
                            break
                    r["recovery_time_s"] = _f(rec, 3)
                r["survived"] = not (out["fell"] and a["t"][-1] <= t0 + 3.0)
            res.append(r)
        out["pushes"] = res
    return out


def _stop_index(spd: np.ndarray, i0: int, thr: float, need: int) -> int | None:
    run = 0
    for i in range(i0, len(spd)):
        run = run + 1 if spd[i] < thr else 0
        if run >= need:
            return i - need + 1
    return None


def _wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def dash_metrics(env: EnvSpec, log: TrialLog, a: dict) -> dict:
    """Dash 100 m: sprint time, speed tracking, heading/lateral drift and the stop."""
    dsh, info, dt = env.dash, log.dash, log.dt
    t, pos, rpy, vel_b, ang = a["t"], a["pos"], a["rpy"], a["lin_vel_b"], a["ang_vel_b"]
    meas, seg = a["measure"].astype(bool), a["seg"]
    x0 = getattr(log, "x_start", 0.0)
    g = dsh.go_segment
    go_vx = float(info["go_cmd"][0])
    t_go, t_cross, t_stop = info["go_start_s"], info["t_cross_s"], info["t_stop_s"]
    # world-frame horizontal velocity by finite differences of the trunk position
    v_w = np.vstack([np.zeros((1, 2)), np.diff(pos[:, :2], axis=0) / dt]) if len(t) > 1 else np.zeros((len(t), 2))
    spd = np.linalg.norm(v_w, axis=1)
    out: dict = {"distance_m": dsh.distance, "commanded_vx_mps": _f(go_vx),
                 "crossed": t_cross is not None}
    go = seg == g
    i_go0 = int(np.argmax(go)) if go.any() else None
    i_go_end = (int(np.nonzero(go)[0][-1]) if go.any() else None)
    out["time_to_distance_s"] = _f(t_cross - t_go, 3) if t_cross is not None else None
    out["avg_speed_mps"] = _f(dsh.distance / (t_cross - t_go)) if t_cross is not None else None
    out["progress_m"] = _f(float(np.max(pos[:, 0]) - x0), 3)
    out["progress_frac"] = _f(min(1.0, max(0.0, (float(np.max(pos[:, 0])) - x0) / dsh.distance)))
    if go.any():
        n1 = max(1, int(round(1.0 / dt)))
        out["peak_speed_mps"] = _f(_rolling_max(v_w[go, 0], n1))
        gm = go & meas
        if gm.any():
            out["rmse_vx"] = _f(_rmse(vel_b[gm, 0] - go_vx))
            out["mean_vx_mps"] = _f(np.mean(vel_b[gm, 0]))
            out["speed_tracking_err_frac"] = _f(abs(np.mean(vel_b[gm, 0]) - go_vx) / max(go_vx, 1e-6))
            out["rmse_vy"] = _f(_rmse(vel_b[gm, 1]))
            out["rmse_yaw_rate"] = _f(_rmse(ang[gm, 2]))
            out["mean_abs_vy_mps"] = _f(np.mean(np.abs(vel_b[gm, 1])))
        yaw0 = float(rpy[i_go0, 2]) if i_go0 is not None else 0.0
        y0 = float(pos[i_go0, 1]) if i_go0 is not None else 0.0
        yd = np.degrees(_wrap(rpy[go, 2] - yaw0))
        out["yaw_drift_deg"] = _f(yd[-1], 3)
        out["max_abs_yaw_drift_deg"] = _f(np.max(np.abs(yd)), 3)
        out["lateral_offset_m"] = _f(float(pos[i_go_end, 1]) - y0, 3)
        out["max_abs_lateral_offset_m"] = _f(np.max(np.abs(pos[go, 1] - y0)), 3)
    # the stop
    out["stop_commanded"] = t_stop is not None
    out["stopped"] = False
    out["stop_time_s"] = out["stop_distance_m"] = None
    if t_stop is not None:
        after = np.nonzero(t > t_stop + 1e-9)[0]
        if after.size:
            i_s = int(after[0])
            need = max(1, int(round(0.5 / dt)))
            i_st = _stop_index(spd, i_s, dsh.stop_speed_mps, need)
            p_s = pos[max(i_s - 1, 0), :2]
            out["speed_at_stop_cmd_mps"] = _f(spd[max(i_s - 1, 0)])
            if i_st is not None:
                out["stopped"] = True
                out["stop_time_s"] = _f(t[i_st] - t_stop, 3)
                out["stop_distance_m"] = _f(np.linalg.norm(pos[i_st, :2] - p_s), 3)
            else:
                out["stop_distance_m"] = _f(np.linalg.norm(pos[-1, :2] - p_s), 3)
    out["lane_exit"] = log.termination == "lane_exit"
    out["stalled"] = log.termination == "stalled"
    return out


def env_metrics(env: EnvSpec, trial_results: list[dict], logs: list[TrialLog]) -> dict:
    """Headline numbers for the env, pooled over its trials."""
    falls = [r for r in trial_results if r["fell"]]
    first_bad = next((r for r in trial_results if r["termination_reason"] not in ("timeout", "completed")), None)
    head: dict = {
        "fell": bool(falls),
        "falls": len(falls),
        "trials": len(trial_results),
        "termination_reason": first_bad["termination_reason"] if first_bad else trial_results[0]["termination_reason"],
        "episode_length_s": _f(sum(r["episode_length_s"] for r in trial_results), 3),
    }
    if env.course_end is not None:
        head["completed"] = all(r["completed"] for r in trial_results)
        head["course_progress_frac"] = _f(np.mean([r.get("course_progress_frac") or 0.0 for r in trial_results]))
        head["course_time_s"] = trial_results[0].get("course_time_s") if len(trial_results) == 1 else None
    def pool(key, agg=np.mean):
        v = [r[key] for r in trial_results if r.get(key) is not None]
        return _f(agg(v)) if v else None
    head["forward_speed_mps"] = pool("mean_vx_mps")
    head["progress_speed_mps"] = pool("progress_speed_mps")
    head["max_forward_speed_mps"] = pool("max_forward_speed_mps", np.max)
    # pooled RMSE: sqrt of mean square over trials weighted equally
    for k in ("rmse_vx", "rmse_vy", "rmse_yaw_rate"):
        v = [r[k] for r in trial_results if r.get(k) is not None]
        head[k] = _f(math.sqrt(np.mean(np.square(v)))) if v else None
    e = sum(l.energy_j for l in logs)
    w = sum(l.total_mass * G * (r.get("path_length_m") or 0.0) for l, r in zip(logs, trial_results))
    d_tot = sum((r.get("path_length_m") or 0.0) for r in trial_results)
    head["cot"] = _f(e / w) if d_tot > 1.0 else None
    head["energy_j"] = _f(e, 2)
    head["joint_limit_violation_steps"] = int(sum(r.get("joint_limit_violation_steps", 0) for r in trial_results))
    head["self_collision_steps"] = int(sum(r.get("self_collision_steps", 0) for r in trial_results))
    head["leg_collision_steps"] = int(sum(r.get("leg_collision_steps", 0) for r in trial_results))
    head["leg_collision_s"] = _f(sum(r.get("leg_collision_s") or 0.0 for r in trial_results), 3)
    head["torque_within_limits"] = all(r.get("torque_within_limits", True) for r in trial_results)
    head["overspeed_frac"] = pool("overspeed_frac", np.max)

    if env.id == "flat_speed_sweep":
        segs = trial_results[0]["segments"]
        held = [s for s in segs if s["cmd"][0] > 0 and s["finished"] and s.get("mean_vx") is not None]
        # a step counts only if the trial was still running when it ended
        head["max_stable_speed_mps"] = _f(max((s["mean_vx"] for s in held), default=0.0))
        ok = [s["cmd"][0] for s in held if s["mean_vx"] >= 0.9 * s["cmd"][0]]
        head["max_tracked_command_mps"] = _f(max(ok, default=0.0))
        head["speed_steps"] = [{"cmd_vx": s["cmd"][0], "mean_vx": s.get("mean_vx"),
                                "finished": s["finished"]} for s in segs if s["cmd"][0] > 0]
    if env.dash is not None:
        head["dash"] = trial_results[0].get("dash")
    if env.score_kind == "stand":
        head["max_drift_m"] = pool("max_drift_m", np.max)
    if env.id in ("push_recovery", "mixed_course", "stand_push_250n"):
        pushes = [p for r in trial_results for p in r.get("pushes", [])]
        applied = [p for p in pushes if p["applied"]]
        head["pushes_applied"] = len(applied)
        head["pushes_survived"] = sum(1 for p in applied if p.get("survived"))
        rt = [p["recovery_time_s"] for p in applied if p.get("recovery_time_s") is not None]
        head["mean_recovery_time_s"] = _f(np.mean(rt)) if rt else None
        head["pushes_recovered"] = len(rt)
    if env.id == "payload_shift":
        head["trials_survived"] = sum(1 for r in trial_results if not r["fell"])
        head["worst_rmse_vx"] = pool("rmse_vx", np.max)
        head["worst_max_tilt_deg"] = _f(max(max(r.get("max_abs_roll_deg") or 0, r.get("max_abs_pitch_deg") or 0)
                                            for r in trial_results), 2)
    return head
