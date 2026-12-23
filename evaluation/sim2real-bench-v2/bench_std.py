#!/usr/bin/env python3
"""Standard sim2real benchmark: one fixed, versioned set of headless runs for ANY exported policy, scored into numbers.

    python bench_std.py POLICY.pt [--suite standard] [--profiles standard] [--seeds 0,1,2] [--workers 2] [--out DIR]
                                  [--only prefix,...] [--vxmax V]

POLICY needs its deploy.yaml next to it. Writes DIR/<policy>_<suite>_<profiles>_<time>.{md,json} (default DIR = runs/bench)
and prints one line per run. Same seeds + same profile = same episodes for every policy, so files are directly comparable.
Uses the sim2real drive world (drive_world_s2r.py, s2r.py); old gate cases are scored by gate_s2r.score.

Suites (BENCH_VERSION below; change it whenever a case or metric changes):
  quick     dash100, dash100_steer, hold_5, regear_7
  standard  quick + hold_7, rough_full, pitch_full, slip_full, rough_6, slip_6, roll_flat_2, roll_rough_2, turn_5, spin, push_5, hip_push_5
  stairs    obstacles_15 (track 4 at 1.5 m/s), temple_1 (track 5 at 1.0 m/s, whole course), temple_2 / _24 / _3 (stair entry
            at 2.0 / 2.4 / 3.0 m/s, 25 s): stair entry / exit, report how far it gets
  evsweep   the evaluator's flat sweep: vx -2..3, vy +-1.5, wz +-2 (26 runs x 8 s), commands NOT clipped
  full      standard + stairs + evsweep

Metrics of the 100 m dash (track 6, 4 s standstill, then full stick; command goes to 0 when the base passes the 100 m mark):
  t100 (s, from the command to 100 m), avg speed = 100 / t100, peak vx, time to 5 m/s, drift at 100 m (lateral offset and
  heading change; dash100 is hands-off wz = 0, dash100_steer has the lane-keeping driver), stopping distance and time
  (from the 100 m mark until |vx| < 0.1 m/s for 0.5 s), peak |roll| / |pitch| while running and while braking, COT over
  the run = positive joint mechanical work / (m g d) with m = the simulated robot's mass (battery definition; no motor or
  electrical losses). A run that leaves the lane (|offset| > 4 m, into a neighbouring track) is cut there and marked lane_exit.
Speed hold (hold_5 / hold_7, steered, track 6): mean speed and the longest dwell below 60 % of the command after 4 s
  ("stuck in low rolling"). regear_7: 7 -> 2 -> 7 m/s; time until it is back above 80 % of 7 m/s, and the longest dwell.
Pass criteria (provisional, in CRIT): no fall, no self-collision (ANY robot-robot contact, as the evaluator counts it), no lane exit, hold dwell <= 1.5 s, regear recovery <= 4 s; old cases as gate_s2r.
Every case, old ones included: no self-collision ("even if it falls once / self collides once, it's a fail", organisers
  10 Nov). drive_world_s2r.py records robot-on-robot contacts at every physics step; one before the run is cut fails it.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D))
import gate_s2r as G  # noqa: E402

BENCH_VERSION = "std-2 (3 Dec: self-collision fails a run)"
TRACK_Y = {0: 0.0, 1: 10.0, 2: 20.0, 4: 40.0, 5: 50.0, 6: 60.0, 8: 80.0}
LANE_EXIT_M = 4.0
CRIT = {"self_contact_steps": 0,   # evaluator rule: ANY robot-robot contact = self-collision (no force threshold)
        "self_force_n": 0.0, "hold_dwell_s": 1.5, "regear_recover_s": 4.0, "stuck_share": 0.6, "regear_share": 0.8}
G.TRACK_Y.update(TRACK_Y)


def cases(vmax, wzmax):
    old = G.cases(vmax, wzmax)
    C = {
        "dash100": dict(track=6, secs=34, cmd="4:11,0,0", steer=False, kind="dash", v=vmax, t_cmd=4.0, stop_x=98.5),
        "dash100_steer": dict(track=6, secs=34, cmd="4:11,0", steer=True, kind="dash", v=vmax, t_cmd=4.0, stop_x=98.5),
        "hold_5": dict(track=6, secs=30, cmd="2:5,0", steer=True, kind="hold", v=min(5, vmax), t_cmd=2.0),
        "hold_5_t0": dict(track=6, secs=28, cmd="0:5,0", steer=True, kind="hold", v=min(5, vmax), t_cmd=0.0),
        "hold_5_nosteer": dict(track=6, secs=30, cmd="2:5,0", steer=False, kind="hold", v=min(5, vmax), t_cmd=2.0),
        "regear_7": dict(track=6, secs=32, cmd="2:7,0;12:2,0;20:7,0", steer=True, kind="regear", v=min(7, vmax), t_cmd=2.0, t_up=20.0),
        "hold_7": dict(track=6, secs=30, cmd="2:7,0", steer=True, kind="hold", v=min(7, vmax), t_cmd=2.0),
    }
    C["pitch_full"] = dict(track=8, secs=22, cmd="1:11,0", steer=True, kind="run", v=vmax)   # football pitch, full stick
    for n in ("rough_full", "slip_full", "rough_6", "slip_6", "roll_flat_2", "roll_rough_2", "turn_5", "spin", "push_5", "hip_push_5"):
        C[n] = old[n]
    C["obstacles_15"] = dict(track=4, secs=80, cmd="1:1.5,0", steer=True, kind="course", v=min(1.5, vmax))
    C["temple_1"] = dict(track=5, secs=170, cmd="1:1.0,0", steer=True, kind="course", v=min(1.0, vmax))
    for c in (2.0, 2.4, 3.0):                                   # stair ENTRY at speed (transition topple, 30 Nov): 25 s is enough
        C[f"temple_{c:g}".replace(".", "")] = dict(track=5, secs=25, cmd=f"1:{c:g},0", steer=True, kind="course", v=min(c, vmax))
    # Evaluator flat sweep (starter-repo eval script): one 8 s run per command value per axis, commands NOT clipped to
    # the deploy.yaml ranges (their script only clamps pose commands). Pass = no fall, no self-contact.
    for v in (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
        C[f"ev_vx_{v:+g}"] = dict(track=0, secs=8, cmd=f"0:{v:g},0,0", steer=False, kind="evsweep", v=v, noclip=True)
    for v in (-1.5, -1.0, -0.5, 0.5, 1.0, 1.5):
        C[f"ev_vy_{v:+g}"] = dict(track=0, secs=8, cmd=f"0:0,{v:g},0", steer=False, kind="evsweep", v=0.0, noclip=True)
    for v in (-2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0):
        C[f"ev_wz_{v:+g}"] = dict(track=0, secs=8, cmd=f"0:0,0,{v:g}", steer=False, kind="evsweep", v=0.0, noclip=True)
    return C


SUITES = {"quick": ["dash100", "dash100_steer", "hold_5", "regear_7"]}
SUITES["diag"] = ["hold_5", "hold_5_t0", "hold_5_nosteer"]   # 30 Nov: rolling-trap diagnosis (not part of standard)
SUITES["standard"] = SUITES["quick"] + ["hold_7", "rough_full", "pitch_full", "slip_full", "rough_6", "slip_6", "roll_flat_2", "roll_rough_2", "turn_5", "spin", "push_5", "hip_push_5"]
SUITES["stairs"] = ["obstacles_15", "temple_1", "temple_2", "temple_24", "temple_3"]
SUITES["evsweep"] = [n for n in cases(11.0, 0.5) if n.startswith("ev_")]
SUITES["full"] = SUITES["standard"] + SUITES["stairs"] + SUITES["evsweep"]


def run_case(policy, vmax, name, cs, profile, seed, tmp):
    log = os.path.join(tmp, f"{name}_{profile}_s{seed}.npz")
    args = [str(D / "run_world.sh"), "--policy", policy, "--vx-max", f"{vmax:g}", "--track", str(cs["track"]), "--test-s", str(cs["secs"]),
            "--test-cmd", cs["cmd"], "--test-log", log, "--test-vx", "0", "--test-jitter", str(seed), "--s2r", profile, "--s2r-seed", str(seed)]
    if cs.get("ev"):
        args += ["--test-events", cs["ev"]]
    if cs["steer"]:
        args += ["--test-steer"]
    if cs.get("noclip"):
        args += ["--test-noclip"]
    if cs.get("stop_x") is not None:
        args += ["--test-stop-x", f"{cs['stop_x']:g}"]
    t0 = time.time()
    r = subprocess.run(args, capture_output=True, text=True)
    if not os.path.exists(log):
        return {"error": (r.stdout + r.stderr)[-400:]}
    z = np.load(log)
    L, mass, s2r_json = z["log"], float(z["mass"]), str(z["s2r"])
    probe = z["probe"] if "probe" in z.files else None
    names = [str(n) for n in z["probe_names"]] if "probe_names" in z.files else []
    sc = z["selfcol"] if "selfcol" in z.files else None
    sc_pairs = str(z["selfcol_pairs"]) if "selfcol_pairs" in z.files else ""
    os.remove(log)
    m = score(L, cs, s2r_json, mass) if cs["kind"] in ("dash", "hold", "regear", "course", "evsweep") else G.score(L, cs, s2r_json)
    check_self_collision(m, L, cs["track"], sc, sc_pairs)
    if probe is not None and probe.size and len(probe) == len(L):          # share of policy steps each router weight was > 0.5
        t = L[:, 0]; on = t >= cs.get("t_cmd", 1.0)
        m["gear_share"] = {n: round(float(np.mean(probe[on, i] > 0.5)), 3) for i, n in enumerate(names) if n.split(".")[-1] in ("w", "gear_tgt", "mode")}
    if L.shape[1] >= 64:                                     # self-collision columns 62 (max N), 63 (contacts)
        up = np.arange(len(L)) < (int(np.argmax(L[:, 1] > 0.5)) if (L[:, 1] > 0.5).any() else len(L))
        sf = L[up, 62]
        m["self_contact_max_n"] = round(float(sf.max()), 1) if len(sf) else 0.0
        m["self_contact_steps"] = int((L[up, 63] > 0).sum())
        bad = m["self_contact_steps"] > CRIT["self_contact_steps"]
        m["checks"].append(("no self-collision", not bad, f"self-contact in {m['self_contact_steps']} policy steps, peak {m['self_contact_max_n']} N (evaluator rule: any contact fails)"))
        m["pass"] = m["pass"] and not bad
    m["wall_s"] = round(time.time() - t0, 1)
    return m


def _cut(L, track):
    """Index range that counts: before the first fall and before leaving the lane (|offset| > LANE_EXIT_M)."""
    fell = L[:, 1] > 0.5
    y = L[:, 3] - TRACK_Y[track]
    k_fall = int(np.argmax(fell)) if fell.any() else len(L)
    out = np.abs(y) > LANE_EXIT_M
    k_lane = int(np.argmax(out)) if out.any() else len(L)
    return min(k_fall, k_lane), bool(fell.any() and k_fall <= k_lane), bool(out.any() and k_lane < k_fall)


def latency_model(profile):
    """The profile's timing faults in one phrase (s2r.RANGES), so a result states which delays it was judged under."""
    import s2r
    r = s2r.RANGES.get(profile) or {}
    if not r.get("act_delay_ms") and not r.get("obs_delay_ms"):
        return f"`{profile}` none"

    def span(k):
        v = r.get(k) or 0.0
        return f"{v[0]:g}..{v[1]:g}" if isinstance(v, (tuple, list)) else f"{v:g}"
    return (f"`{profile}` command delay {span('act_delay_ms')} ms ±{r.get('act_jitter_ms') or 0:g}, sensor age "
            f"{span('obs_delay_ms')} ms ±{r.get('obs_jitter_ms') or 0:g}, loop jitter ±{r.get('loop_jitter_ms') or 0:g} ms, "
            f"frame drop {100 * (r.get('obs_dropout') or 0):g} %")


def check_self_collision(m, L, track, sc, pairs_json=""):
    """Add the organisers' self-collision rule to a scored run m (bench or gate kind) and redo m["pass"].

    sc: drive_world_s2r.py's per-log-row record [physics substeps with a robot-on-robot contact, peak normal force N].
    Contacts after the run is cut (fall, lane exit) are counted in selfcol_after_cut, not scored. Without sc (a log
    from before 3 Dec) m["self_collided"] is None and no check is added."""
    if sc is None or len(sc) != len(L):
        m["self_collided"] = None
        return m
    sc = np.asarray(sc, dtype=float).reshape(len(L), 2)
    k_end = _cut(L, track)[0]
    hit = np.flatnonzero(sc[:, 0] > 0)
    inw = hit[hit < k_end]
    m["self_collided"] = bool(len(inw))
    m["selfcol_steps"] = int(sc[inw, 0].sum())
    m["selfcol_peak_n"] = _f(sc[inw, 1].max(), 1) if len(inw) else 0.0
    m["selfcol_first_t"] = _f(L[inw[0], 0]) if len(inw) else None
    m["selfcol_after_cut"] = int(len(hit) - len(inw))
    m["selfcol_pairs"] = json.loads(pairs_json) if pairs_json else {}
    worst = next(iter(m["selfcol_pairs"]), "?")
    m["checks"].append(("no self-collision", not len(inw),
                        f"{m['selfcol_steps']} physics steps in contact from t={m['selfcol_first_t']} s, peak "
                        f"{m['selfcol_peak_n']} N, worst {worst}" if len(inw) else ""))
    m["pass"] = all(c[1] for c in m["checks"])
    return m


def _dwell(mask, dt):
    """Longest run of True, in seconds."""
    best = cur = 0
    for b in mask:
        cur = cur + 1 if b else 0
        best = max(best, cur)
    return best * dt


def _f(v, n=2):
    return None if v is None else round(float(v), n)


def _absmax_or_none(arr, ndigits=1):
    a = np.asarray(arr)
    if a.size == 0:
        return None
    return _f(np.abs(a).max(), ndigits)


def score(L, cs, s2r_json, mass):
    t = L[:, 0]; kind = cs["kind"]
    k_end, fell, lane_exit = _cut(L, cs["track"])
    up = np.arange(len(t)) < k_end
    x, y = L[:, 2], L[:, 3] - TRACK_Y[cs["track"]]
    roll, pitch, yaw = np.degrees(L[:, 5]), np.degrees(L[:, 6]), np.degrees(np.unwrap(L[:, 7]))
    vx = L[:, 8]; tau, dq = L[:, 17:33], L[:, 33:49]
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.02
    rows = []

    def chk(name, ok, text=""):
        rows.append((name, bool(ok), text))
    m = {"fell": fell, "lane_exit": lane_exit, "v_cmd": cs.get("v"), "mass_kg": round(mass, 2), "s2r": s2r_json}
    if fell:
        m["fall_t"], m["fall_x"] = _f(t[k_end], 1), _f(x[k_end], 1)
    chk("no fall", not fell, f"fell at t={t[min(k_end, len(t) - 1)]:.1f}, x={x[min(k_end, len(t) - 1)]:.0f}" if fell else "")
    chk("in lane", not lane_exit, f"left the lane at x={x[min(k_end, len(t) - 1)]:.0f}" if lane_exit else "")

    if kind == "dash":
        k0 = int(np.argmax(t >= cs["t_cmd"])); x0, y0, yaw0 = x[k0], y[k0], yaw[k0]
        hit = up & (x >= cs["stop_x"])
        i100 = int(np.argmax(hit)) if hit.any() else None
        run = up & (np.arange(len(t)) >= k0) & (np.arange(len(t)) < (i100 if i100 is not None else len(t)))
        m["peak_vx"] = _f(vx[run].max()) if run.any() else None
        i5 = np.flatnonzero(run & (vx >= 5.0))
        m["t_to_5ms"] = _f(t[i5[0]] - cs["t_cmd"]) if len(i5) else None
        m["roll_max_run"] = _f(np.abs(roll[run]).max(), 1) if run.any() else None
        m["pitch_max_run"] = _f(np.abs(pitch[run]).max(), 1) if run.any() else None
        if i100 is not None:
            m["t100"] = _f(t[i100] - cs["t_cmd"], 3)
            m["avg_speed"] = _f((x[i100] - x0) / max(t[i100] - cs["t_cmd"], 1e-3))
            m["drift_100_m"] = _f(y[i100] - y0)
            m["heading_100_deg"] = _f(yaw[i100] - yaw0, 1)
            d = max(x[i100] - x0, 1e-3)
            p = np.clip(tau[run] * dq[run], 0, None).sum(1)
            m["cot"] = _f(float(np.sum(p) * dt) / (mass * 9.81 * d), 3)
            br = up & (np.arange(len(t)) >= i100)
            m["v_at_100"] = _f(vx[i100])
            still = br & (np.abs(vx) < 0.1)
            ks = None
            idx = np.flatnonzero(br)
            for k in idx:                                             # first point from which it stays still for 0.5 s
                w = still[k:k + 25]
                if len(w) == 25 and w.all():
                    ks = k; break
            m["stop_dist"] = _f(x[ks] - x[i100]) if ks is not None else None
            m["stop_time"] = _f(t[ks] - t[i100]) if ks is not None else None
            m["roll_max_brake"] = _f(np.abs(roll[br]).max(), 1) if br.any() else None
            m["pitch_max_brake"] = _f(np.abs(pitch[br]).max(), 1) if br.any() else None
            m["lane_max_m"] = _f(np.abs(y[up & (np.arange(len(t)) <= i100)] - y0).max())
        chk("100 m reached", i100 is not None, f"t100 {m.get('t100')} s, avg {m.get('avg_speed')} m/s, peak {m['peak_vx']}")
        chk("stopped", m.get("stop_dist") is not None, f"stop {m.get('stop_dist')} m in {m.get('stop_time')} s from {m.get('v_at_100')} m/s")
    elif kind in ("hold", "regear"):
        v = cs["v"]; s = up & (t >= cs["t_cmd"] + 4.0)
        if kind == "hold":
            m["speed"] = _f(vx[s].mean()) if s.any() else 0.0
            m["stuck_dwell_s"] = _f(_dwell(vx[s] < CRIT["stuck_share"] * v, dt))
            m["stuck_share"] = _f(np.mean(vx[s] < CRIT["stuck_share"] * v), 3) if s.any() else None
            chk("no low-speed dwell", m["stuck_dwell_s"] <= CRIT["hold_dwell_s"],
                f"longest {m['stuck_dwell_s']} s below {CRIT['stuck_share'] * v:.1f} m/s (<= {CRIT['hold_dwell_s']}), mean {m['speed']} m/s")
        else:
            a = up & (t >= cs["t_up"])
            k = np.flatnonzero(a & (vx >= CRIT["regear_share"] * v))
            m["recover_s"] = _f(t[k[0]] - cs["t_up"]) if len(k) else None
            late = up & (t >= cs["t_up"] + 2.0)
            m["stuck_dwell_s"] = _f(_dwell(vx[late] < CRIT["stuck_share"] * v, dt))
            m["speed_after"] = _f(vx[late].mean()) if late.any() else None
            chk("re-accelerates", m["recover_s"] is not None and m["recover_s"] <= CRIT["regear_recover_s"],
                f"back above {CRIT['regear_share'] * v:.1f} m/s after {m['recover_s']} s (<= {CRIT['regear_recover_s']}), dwell {m['stuck_dwell_s']} s")
    elif kind == "evsweep":
        s_ = up & (t >= 2.5)                                       # their transient
        m["vx"] = _f(L[s_, 8].mean()) if s_.any() else None; m["vy"] = _f(L[s_, 9].mean()) if s_.any() else None
        m["wz"] = _f(L[s_, 13].mean()) if s_.any() else None
        m["roll_max"] = _f(np.abs(roll[up]).max(), 1); m["pitch_max"] = _f(np.abs(pitch[up]).max(), 1)
        chk("tracking (info)", True, f"cmd {L[-1, 14:17].round(2).tolist()} got vx {m['vx']} vy {m['vy']} wz {m['wz']}")
    elif kind == "course":
        m["x_end"] = _f(x[up].max() if up.any() else x[0], 1)
        m["speed"] = _f(vx[up & (t > 2)].mean()) if (up & (t > 2)).any() else None
        m["roll_max"] = _absmax_or_none(roll[up], 1)
        m["pitch_max"] = _absmax_or_none(pitch[up], 1)
        chk("progress (info)", True, f"reached x {m['x_end']} m, mean {m['speed']} m/s")
    m["checks"] = rows
    m["pass"] = all(r[1] for r in rows)
    return m


# ------------------------------------------------------------------------------------------------ report
KEYS = {   # what goes into the summary table per kind (old gate kinds use their own metric names)
    "dash": ["t100", "avg_speed", "peak_vx", "t_to_5ms", "drift_100_m", "heading_100_deg", "stop_dist", "stop_time",
             "roll_max_run", "pitch_max_run", "roll_max_brake", "pitch_max_brake", "cot"],
    "hold": ["speed", "stuck_dwell_s", "stuck_share"], "regear": ["recover_s", "stuck_dwell_s", "speed_after"],
    "course": ["x_end", "speed", "roll_max", "pitch_max"], "run": ["speed", "x_end", "roll_max", "roll_rms", "lane_max"],
    "roll": ["speed", "contact_all", "cot", "legvel_rms"], "turn": ["ratio", "speed"], "spin": ["ratio", "drift"],
    "push": ["roll_max", "dy_push_dir"], "evsweep": ["vx", "vy", "wz", "roll_max", "pitch_max"],
}


def agg(vals):
    v = [float(x) for x in vals if isinstance(x, (int, float)) and x is not None and np.isfinite(x)]
    if not v:
        return "-"
    if len(v) == 1:
        return f"{v[0]:.2f}"
    return f"{np.mean(v):.2f} [{min(v):.2f}..{max(v):.2f}]"


def report(out, names, C, profiles, seeds, head):
    md = [head, "", "| case | profile | pass | falls | lane exit | self-coll. | metrics: mean [min..max] over seeds |",
          "|---|---|---|---|---|---|---|"]
    tot = {"runs": 0, "pass": 0, "falls": 0, "lane": 0, "selfcol": 0, "err": 0}
    for p in profiles:
        for n in names:
            rs = [out.get(f"{p}/s{s}/{n}", {}) for s in seeds]
            ok = [r for r in rs if "error" not in r]
            tot["runs"] += len(rs); tot["err"] += len(rs) - len(ok)
            np_ = sum(r.get("pass", False) for r in ok); nf = sum(r.get("fell", False) for r in ok); nl = sum(r.get("lane_exit", False) for r in ok)
            known = [r for r in ok if r.get("self_collided") is not None]
            ns = sum(bool(r["self_collided"]) for r in known)
            tot["pass"] += np_; tot["falls"] += nf; tot["lane"] += nl; tot["selfcol"] += ns
            mets = "; ".join(f"{k} {agg([r.get(k) for r in ok])}" for k in KEYS.get(C[n]["kind"], []))
            err = f" ({len(rs) - len(ok)} errors)" if len(ok) < len(rs) else ""
            md.append(f"| {n} | {p} | {np_}/{len(rs)}{err} | {nf} | {nl} | {ns if known else '-'} | {mets} |")
    md += ["", f"**Total: {tot['pass']}/{tot['runs']} runs pass, {tot['falls']} falls, {tot['lane']} lane exits, "
               f"{tot['selfcol']} self-collisions, {tot['err']} errors.**"]
    return "\n".join(md), tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("--suite", default="standard", choices=list(SUITES))
    ap.add_argument("--profiles", default="standard"); ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--workers", type=int, default=2); ap.add_argument("--only", default="")
    ap.add_argument("--vxmax", type=float, default=None); ap.add_argument("--out", default=str(D / "runs" / "bench"))
    ap.add_argument("--tag", default="", help="label in the file name (default: policy folder name)")
    a = ap.parse_args()
    workers = max(1, min(3, a.workers))                                  # laptop rule: at most 3 sims at once
    pol = os.path.abspath(a.policy)
    tw = yaml.safe_load(open(Path(pol).parent / "deploy.yaml"))["twist_command"]
    vmax = float(a.vxmax if a.vxmax else tw["lin_vel_x"][1]); wzmax = float(tw["ang_vel_z"][1])
    C = cases(vmax, wzmax)
    names = [n for n in SUITES[a.suite] if not a.only or any(n.startswith(p) for p in a.only.split(","))]
    profiles = a.profiles.split(","); seeds = [int(s) for s in a.seeds.split(",")]
    tmp = tempfile.mkdtemp(prefix="benchstd_")
    jobs = [(p, s, n) for p in profiles for n in names for s in seeds]
    tag = a.tag or Path(pol).parent.name
    head = (f"# Benchmark {BENCH_VERSION}: {tag}/{Path(pol).name}\n\nsuite `{a.suite}`, profiles `{a.profiles}`, seeds `{a.seeds}`, "
            f"vx max {vmax:g}, wz max {wzmax:g}, started {time.strftime('%Y-%m-%d %H:%M')}\n\n"
            f"Latency here is all MODEL (simulated per episode; no Pi, Mac or cable in the loop, so no RIG part): "
            + "; ".join(latency_model(p) for p in profiles))
    print(f"[bench] {len(jobs)} runs, {workers} workers", flush=True)
    out = {}
    with ThreadPoolExecutor(workers) as ex:
        for (p, s, n), r in zip(jobs, ex.map(lambda j: run_case(pol, vmax, j[2], C[j[2]], j[0], j[1], tmp), jobs)):
            out[f"{p}/s{s}/{n}"] = r
            if "error" in r:
                print(f"[run] {p} s{s} {n} ERROR {r['error'][-200:]!r}", flush=True); continue
            bad = [c for c in r["checks"] if not c[1]]
            txt = "; ".join(f"{c[0]}: {c[2]}" for c in (bad or [c for c in r["checks"] if c[2]]))
            print(f"[run] {p} s{s} {n} {'PASS' if r['pass'] else 'FAIL'} {txt}", flush=True)
    md, tot = report(out, names, C, profiles, seeds, head)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    stem = Path(a.out) / f"{tag}_{a.suite}_{'+'.join(profiles)}_{time.strftime('%m%d_%H%M')}"
    Path(f"{stem}.md").write_text(md + "\n")
    Path(f"{stem}.json").write_text(json.dumps({"version": BENCH_VERSION, "policy": pol, "suite": a.suite, "profiles": profiles,
                                                "seeds": seeds, "vmax": vmax, "crit": CRIT, "runs": out}, indent=1,
                                               default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(md, flush=True)
    print(f"[bench] done {tot['pass']}/{tot['runs']} pass, {tot['falls']} falls, {tot['selfcol']} self-collisions -> {stem}.md",
          flush=True)


if __name__ == "__main__":
    main()
