"""Per-episode metrics and per-scenario aggregation (pure numpy, tested on synthetic logs)."""

from __future__ import annotations

import numpy as np

FALL_TILT_DEG = 60.0
FALL_MIN_HEIGHT_M = 0.15


def tilt_deg_from_gravity(proj_grav) -> float:
    """Angle between the body z axis and vertical: arccos(-g_z)."""
    return float(np.degrees(np.arccos(np.clip(-proj_grav[2], -1.0, 1.0))))


def rpy_deg_from_quat_wxyz(quat_wxyz) -> tuple[float, float, float]:
    """(roll_deg, pitch_deg, yaw_deg) from (w, x, y, z) quaternion."""
    w, x, y, z = (float(v) for v in quat_wxyz)
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = np.degrees(np.arctan2(sinr_cosp, cosr_cosp))
    sinp = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = np.degrees(np.arcsin(sinp))
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = np.degrees(np.arctan2(siny_cosp, cosy_cosp))
    return float(roll), float(pitch), float(yaw)


def is_fall(tilt_deg: float, base_height: float, tilt_limit=FALL_TILT_DEG, min_height=FALL_MIN_HEIGHT_M) -> bool:
    return bool(tilt_deg > tilt_limit or base_height < min_height)


def episode_metrics(log: dict, mass_kg: float, g: float = 9.81, settle_s: float = 1.0,
                    lane_width_m: float | None = None) -> dict:
    """``log`` holds arrays sampled once per policy step: t, cmd (N,3), v_body (N,3) = (vx, vy, yaw rate) in the body
    frame, tilt, height, power (N,),
    fell (bool), dist (N,) distance travelled along the field axis."""
    t = np.asarray(log["t"])
    cmd = np.asarray(log["cmd"])
    v = np.asarray(log["v_body"])
    ok = t >= settle_s
    err = (v - cmd)[ok] if ok.any() else np.zeros((1, 3))
    rmse = np.sqrt(np.mean(err ** 2, axis=0))
    dist = float(np.asarray(log["dist"])[-1] - np.asarray(log["dist"])[0]) if len(t) else 0.0
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.02
    energy = float(np.sum(np.maximum(np.asarray(log["power"]), 0.0)) * dt)   # positive mechanical work, J
    cot = energy / (mass_kg * g * abs(dist)) if abs(dist) > 0.5 else None
    # Sustained 1-s rolling mean peak speed (50 steps at 50 Hz)
    win = max(1, int(round(1.0 / max(dt, 1e-4))))
    if len(v) >= win:
        cs = np.cumsum(np.insert(v[:, 0], 0, 0.0))
        peak_1s = float(np.max((cs[win:] - cs[:-win]) / win))
    else:
        peak_1s = float(np.max(v[:, 0])) if len(t) else 0.0
    # Command tracking ratios & exponential tracking scores (from hil/official_bench_package)
    cmd_ok = cmd[ok] if ok.any() else cmd
    v_ok = v[ok] if ok.any() else v
    mean_cmd_vx = float(np.mean(cmd_ok[:, 0])) if len(cmd_ok) else 0.0
    mean_cmd_wz = float(np.mean(cmd_ok[:, 2])) if len(cmd_ok) else 0.0
    mean_vx = float(np.mean(v_ok[:, 0])) if len(v_ok) else 0.0
    mean_wz = float(np.mean(v_ok[:, 2])) if len(v_ok) else 0.0
    vx_ratio = (mean_vx / mean_cmd_vx) if abs(mean_cmd_vx) > 0.1 else None
    yaw_ratio = (mean_wz / mean_cmd_wz) if abs(mean_cmd_wz) > 0.1 else None
    track_lin_exp = float(np.mean(np.exp(-np.sum((v_ok[:, :2] - cmd_ok[:, :2]) ** 2, axis=1) / 0.25))) if len(v_ok) else 0.0
    track_yaw_exp = float(np.mean(np.exp(-((v_ok[:, 2] - cmd_ok[:, 2]) ** 2) / 0.25))) if len(v_ok) else 0.0
    roll = np.asarray(log["roll_deg"]) if "roll_deg" in log and len(log["roll_deg"]) else np.zeros(len(t))
    pitch = np.asarray(log["pitch_deg"]) if "pitch_deg" in log and len(log["pitch_deg"]) else np.zeros(len(t))
    y_arr = np.asarray(log["y"]) if "y" in log and len(log["y"]) else np.zeros(len(t))
    lane_max = float(np.max(np.abs(y_arr - y_arr[0]))) if len(y_arr) else 0.0
    max_abs_y = float(np.max(np.abs(y_arr))) if "y" in log and len(log["y"]) else None
    final_y = float(y_arr[-1]) if "y" in log and len(log["y"]) else None
    lane_violation = bool(max_abs_y > lane_width_m / 2.0) if (max_abs_y is not None and lane_width_m is not None) else None
    regen = np.asarray(log["regen_power"]) if "regen_power" in log and len(log["regen_power"]) else None
    peak_regen = float(np.max(regen)) if regen is not None else None
    q_arr = np.asarray(log["q"]) if "q" in log and len(log["q"]) else np.zeros((0, 16))
    if len(q_arr) and q_arr.ndim == 2 and q_arr.shape[1] >= 13:
        hip_abs = np.max(np.abs(q_arr[:, [0, 4, 8, 12]]), axis=1)
        hip_abs_max = float(np.max(hip_abs))
        roll_mask = (np.abs(v[:, 0]) > 0.3) & (np.abs(cmd[:, 2]) < 0.1)
        hip_abs_max_rolling = float(np.max(hip_abs[roll_mask])) if np.any(roll_mask) else 0.0
    else:
        hip_abs_max, hip_abs_max_rolling = 0.0, 0.0
    grf = np.asarray(log["grf_bw"]) if "grf_bw" in log and len(log["grf_bw"]) else None
    grf_peak = float(np.max(grf)) if grf is not None and np.any(np.isfinite(grf)) else None
    comp = np.asarray(log["compute_ms"]) if "compute_ms" in log and len(log["compute_ms"]) else None
    out = {
        "fell": bool(log["fell"]), "fall_time_s": float(t[-1]) if log["fell"] else None,
        "rmse_vx": float(rmse[0]), "rmse_vy": float(rmse[1]), "rmse_wz": float(rmse[2]),
        "peak_vx": float(np.max(v[:, 0])) if len(t) else 0.0, "peak_1s_m_s": peak_1s,
        "mean_vx": mean_vx, "vx_ratio": vx_ratio, "yaw_ratio": yaw_ratio,
        "track_lin_exp": track_lin_exp, "track_yaw_exp": track_yaw_exp,
        "peak_tilt_deg": float(np.max(log["tilt"])) if len(t) else 0.0,
        "roll_maxabs_deg": float(np.max(np.abs(roll))) if len(roll) else 0.0,
        "pitch_maxabs_deg": float(np.max(np.abs(pitch))) if len(pitch) else 0.0,
        "hip_abs_max": hip_abs_max, "hip_abs_max_rolling": hip_abs_max_rolling,
        "lane_max_m": lane_max, "grf_foot_peak_bw": grf_peak,
        "distance_m": dist, "energy_j": energy, "cost_of_transport": cot, "duration_s": float(t[-1]) if len(t) else 0.0,
        "peak_mech_power_w": float(np.max(log["power"])) if len(log["power"]) else 0.0,
    }
    if max_abs_y is not None:
        out["max_abs_y_m"] = max_abs_y
        out["final_y_m"] = final_y
    if lane_violation is not None:
        out["lane_violation"] = lane_violation
    if peak_regen is not None:
        out["peak_regen_w"] = peak_regen
    if comp is not None and len(comp):
        out["compute_ms"] = {
            "p50": float(np.percentile(comp, 50)),
            "p95": float(np.percentile(comp, 95)),
            "p99": float(np.percentile(comp, 99)),
            "max": float(np.max(comp)),
        }
    return out


def aggregate(rows: list[dict]) -> dict:
    """Success rate (no fall), fall rate, mean tracking error and energy proxy over episodes of one scenario."""
    n = len(rows)
    falls = sum(r["fell"] for r in rows)
    def mean(k):
        v = [r[k] for r in rows if r.get(k) is not None]
        return float(np.mean(v)) if v else None
    return {"episodes": n, "success_rate": (n - falls) / n if n else None, "fall_rate": falls / n if n else None,
            "rmse_vx": mean("rmse_vx"), "rmse_vy": mean("rmse_vy"), "rmse_wz": mean("rmse_wz"),
            "peak_vx": mean("peak_vx"), "cost_of_transport": mean("cost_of_transport"),
            "energy_j": mean("energy_j"), "peak_tilt_deg": mean("peak_tilt_deg")}
