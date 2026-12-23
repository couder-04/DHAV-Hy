"""Suite v1.2 per-trial ("point") metrics, from the step record.

Recorded at every point (benchmark section 4):

* ``survival``: 1 if the trial ended without a fall / termination (timeout or
  course completed) and the peak tilt stayed below 70 deg;
* ``mean_vx_mps`` / ``mean_abs_vx_err``: forward speed and |vx - cmd| averaged
  over the measured samples (the first 1 s after a command change excluded) of
  the trial's last commanded segment; ``mean_abs_vy_err``, ``mean_abs_wz_err``;
* ``peak_vx_mps``: maximum of the 0.5 s rolling mean forward speed;
* ``cot``: Sum|tau * qdot| * dt / (g * Sum m_t * d_t) - equivalently
  E / (m g d) = P / (m g v); m includes the payload once it is attached;
* ``sat95_share``: share of (step, joint) samples with |tau| >= 95% of the
  available torque; ``sat80_max_run_s``: longest contiguous time any joint
  spent above 80% of the available torque;
* ``peak_tilt_deg``: max(|roll|, |pitch|).

Plus hardware-load inputs (torque rates, action rate, slip, peak contact
force), support margin and lateral load transfer, and NaN / collision flags.
"""

from __future__ import annotations

import math

import numpy as np

from .contract import WHEEL_MASK
from .metrics import G
from .rewards import TERMINATION_TILT_DEG
from .sim import TrialLog

SAT_HIGH, SAT_GATE = 0.95, 0.80
GATE_RUN_S = 0.1
SURVIVE = ("timeout", "completed")


def _f(x, nd=4):
    if x is None:
        return None
    x = float(x)
    return round(x, nd) if math.isfinite(x) else None


def _rolling_mean_max(v, n):
    if len(v) == 0:
        return None
    if len(v) < n:
        return float(np.mean(v))
    c = np.cumsum(np.insert(v, 0, 0.0))
    return float(np.max((c[n:] - c[:-n]) / n))


def _max_run(mask: np.ndarray) -> int:
    best = cur = 0
    for x in mask:
        cur = cur + 1 if x else 0
        best = max(best, cur)
    return best


def point_metrics(env, trial, log: TrialLog) -> dict:
    s = log.steps
    n = int(s.get("_n", 0))
    dt = log.dt
    out: dict = {"trial": trial.name, "termination_reason": log.termination}
    if trial.meta:
        out["meta"] = trial.meta
    if n == 0:
        out.update(survival=0, nan=True)
        return out
    rpy = s["true_rpy"]
    tilt = np.degrees(np.max(np.abs(rpy[:, :2]), axis=1))
    peak_tilt = float(np.max(tilt))
    surv = int(log.termination in SURVIVE and peak_tilt < TERMINATION_TILT_DEG)
    v = s["true_lin_vel_b"]
    cmd = s["cmd"][:, :3]
    w = s["true_ang_vel_b"]
    seg = s["seg"].astype(int)
    meas = s["measure"].astype(bool)
    last = len(trial.schedule) - 1
    if env.dash is not None:
        last = env.dash.go_segment
    sel = meas & (seg == last)
    out["survival"] = surv
    out["peak_tilt_deg"] = _f(peak_tilt, 2)
    out["episode_length_s"] = _f(n * dt, 3)
    c_last = trial.schedule[last]
    out["cmd"] = [c_last.vx, c_last.vy, c_last.wz]
    if sel.any():
        out["mean_vx_mps"] = _f(np.mean(v[sel, 0]))
        out["mean_vy_mps"] = _f(np.mean(v[sel, 1]))
        out["mean_wz_rads"] = _f(np.mean(w[sel, 2]))
        out["mean_abs_vx_err"] = _f(np.mean(np.abs(v[sel, 0] - cmd[sel, 0])))
        out["mean_abs_vy_err"] = _f(np.mean(np.abs(v[sel, 1] - cmd[sel, 1])))
        out["mean_abs_wz_err"] = _f(np.mean(np.abs(w[sel, 2] - cmd[sel, 2])))
        out["rmse_vx"] = _f(np.sqrt(np.mean((v[sel, 0] - cmd[sel, 0]) ** 2)))
        out["rmse_vy"] = _f(np.sqrt(np.mean((v[sel, 1] - cmd[sel, 1]) ** 2)))
        out["rmse_wz"] = _f(np.sqrt(np.mean((w[sel, 2] - cmd[sel, 2]) ** 2)))
        out["measured_s"] = _f(sel.sum() * dt, 3)
    else:
        out["mean_vx_mps"] = 0.0 if not surv else None
        out["measured_s"] = 0.0
    out["peak_vx_mps"] = _f(_rolling_mean_max(v[:, 0], max(1, round(0.5 / dt))))
    pos = s["base_pos"]
    dd = np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1) if n > 1 else np.zeros(0)
    mass = s["mass"][1:] if n > 1 else np.zeros(0)
    md = float(np.sum(mass * dd))
    out["path_length_m"] = _f(float(np.sum(dd)), 3)
    out["energy_j"] = _f(float(s["energy_cum"][-1]), 2)
    out["cot"] = _f(float(s["energy_cum"][-1]) / (G * md)) if np.sum(dd) > 1.0 else None
    out["mass_kg"] = _f(float(s["mass"][-1]), 3)
    ratio = s["tau_ratio"]
    out["sat95_share"] = _f(float(np.mean(ratio >= SAT_HIGH)))
    run = max(_max_run(ratio[:, j] > SAT_GATE) for j in range(ratio.shape[1]))
    out["sat80_max_run_s"] = _f(run * dt, 3)
    out["sat80_gate_ok"] = run * dt <= GATE_RUN_S + 1e-9
    leg = ~WHEEL_MASK
    tau = s["tau"]
    if n > 2:
        dtau = np.diff(tau, axis=0) / dt
        out["leg_torque_rate_rms"] = _f(np.sqrt(np.mean(dtau[:, leg] ** 2)), 2)
        out["wheel_torque_rate_rms"] = _f(np.sqrt(np.mean(dtau[:, ~leg] ** 2)), 2)
    out["action_rate_rms"] = _f(np.sqrt(np.mean(s["action_rate"] ** 2)))
    slip = s["wheel_slip"]
    con = s["wheel_contact"].astype(bool)
    out["slip_rms_mps"] = _f(np.sqrt(np.mean(slip[con] ** 2))) if con.any() else None
    fz = s["wheel_contact_force"][:, :, 0]
    out["peak_contact_force_n"] = _f(float(np.max(fz)), 1)
    sm = s["support_margin"]
    out["min_support_margin_m"] = _f(np.nanmin(sm)) if np.isfinite(sm).any() else None
    left, right = fz[:, 0] + fz[:, 2], fz[:, 1] + fz[:, 3]
    tot = left + right
    ok = (tot > 1.0) & meas
    out["max_lateral_load_transfer"] = _f(np.max(np.abs(left[ok] - right[ok]) / tot[ok])) if ok.any() else None
    out["self_collision_s"] = _f(float(np.sum(s["self_collision"])) * dt, 3)
    out["trunk_contact"] = bool(np.any(s["trunk_contact"])) or log.termination == "trunk_contact"
    finite = all(np.all(np.isfinite(s[k])) for k in ("action_raw", "true_q", "true_dq", "tau"))
    out["nan"] = (not finite) or log.termination == "sim_unstable"
    yaw = s["true_rpy"][:, 2]
    out["yaw_drift_deg"] = _f(math.degrees(abs(float(yaw[-1]))), 2)
    out["lateral_drift_m"] = _f(float(pos[-1, 1]), 3)
    out["reward_sums"] = {k[7:]: _f(float(np.sum(s[k])), 4) for k in s if k.startswith("reward/")}
    if env.dash is not None and log.dash:
        out["dash"] = _dash(log, s, dt)
    return out


def _dash(log, s, dt) -> dict:
    d = log.dash
    t = s["t"]
    go = d["go_start_s"]
    vx = s["true_lin_vel_b"][:, 0]
    target = d["go_cmd"][0]
    n = max(1, round(0.2 / dt))
    c = np.cumsum(np.insert(vx, 0, 0.0))
    roll = np.full(len(vx), np.nan)
    if len(vx) >= n:
        roll[n - 1:] = (c[n:] - c[:-n]) / n
    hit = np.nonzero((t >= go) & (roll >= 0.9 * target))[0]
    out = {"go_speed_mps": _f(target, 3),
           "time_to_speed_s": _f(t[hit[0]] - go, 3) if len(hit) else None,
           "crossed": d.get("t_cross_s") is not None,
           "time_100m_s": _f(d["t_cross_s"] - go, 3) if d.get("t_cross_s") is not None else None}
    if out["crossed"]:
        i = int(np.searchsorted(t, d["t_cross_s"] - 1e-9))
        i = min(i, len(t) - 1)
        out["heading_drift_deg"] = _f(math.degrees(abs(float(s["true_rpy"][i, 2]))), 2)
        out["lateral_drift_m"] = _f(abs(float(s["base_pos"][i, 1])), 3)
        sel = (t >= go) & (t <= d["t_cross_s"])
        if sel.sum() > 2:
            dd = np.linalg.norm(np.diff(s["base_pos"][sel, :2], axis=0), axis=1)
            e = float(s["energy_cum"][sel][-1] - s["energy_cum"][sel][0])
            md = float(np.sum(s["mass"][sel][1:] * dd))
            out["cot_go"] = _f(e / (G * md)) if md > 0 else None
    return out
