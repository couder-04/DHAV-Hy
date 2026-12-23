#!/usr/bin/env python3
"""Sim2real gate: runs a policy through a fixed set of headless cases in the sim2real drive world and scores PASS/FAIL.

    python gate_s2r.py POLICY.pt OUT.txt [--profiles nominal,hard] [--seeds 0,1,2] [--workers 1] [--only a,b] [--vxmax V]

POLICY needs its deploy.yaml next to it. Commands are clipped to the deploy.yaml ranges like the GUI does: the forward
top speed is the declared lin_vel_x maximum (--vxmax overrides), so "cmd 11" is full stick = the declared maximum.
Each (profile, seed) pair is a separate episode set (parameters sampled from s2r.py, seeded). Thresholds: GATE below
(provisional, change them there). Log columns as in the battery: 0 t, 1 fell, 2-4 base pos, 5-7 roll/pitch/yaw, 8-10 body
lin vel, 11-13 body ang vel, 14-16 command, 17-32 torque, 33-48 joint vel, 49 applied side force, 50-53 wheel contact fraction of substeps, 54-57 mean normal force N, 58-61 wheel-centre clearance above ground m.
Joint order per leg: hip (ab/ad), thigh, calf, wheel; legs FL FR RL RR.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

D = Path(__file__).resolve().parent
TRACK_Y = {0: 0.0, 1: 10.0, 2: 20.0, 6: 60.0}
MASS = 22.9                                   # robot without payload (the battery's COT reference)
HIP = [0, 4, 8, 12]; LEG = [i for i in range(16) if i % 4 != 3]

GATE = {                                       # provisional thresholds
    "rough_roll_max_deg": 15.0, "rough_roll_rms_deg": 5.0, "rough_wz_rms": 0.5, "rough_lane_m": 0.5,
    "slip_lane_exit_m": 2.0,                   # |offset| beyond this = left the 4 m lane
    "peak_vx": 9.0,
    "launch_pitch_max_deg": 30.0, "launch_roll_max_deg": 20.0,
    "contact_frac": 0.99, "down_force_share": 0.05,   # wheel down = in contact in >= 50 % of the 40 substeps, or mean normal force > this share of its static load
                         # share of policy steps (t > 4 s) with all four wheels down (see down_force_share)
    "hands_off_lateral_m": 2.0,
    "turn_ratio": (0.7, 1.3), "spin_drift_m": 1.5,
    "brake_pitch_max_deg": 30.0, "brake_v_end": 0.5,
    "push_roll_max_deg": 35.0,
}
TURN_FRAC = 0.8                                # wz command in the turn-tracking cases, as a share of the deploy.yaml limit


def cases(vmax, wzmax):
    """name -> dict(track, secs, cmd, ev, steer, kind, ...). cmd strings are 't:vx,vy,wz;...' (wz omitted = steered / zero)."""
    C = {}
    for tr, nm in ((2, "rough"), (1, "slip")):
        C[f"{nm}_full"] = dict(track=tr, secs=22, cmd="1:11,0", steer=True, kind="run", v=min(11, vmax))
        C[f"{nm}_6"] = dict(track=tr, secs=26, cmd="1:6,0", steer=True, kind="run", v=min(6, vmax))
    C["peak_full"] = dict(track=6, secs=26, cmd="1:11,0", steer=True, kind="peak", v=vmax)
    for tr, nm in ((0, "flat"), (2, "rough")):
        for c in (1, 2, 3):
            C[f"roll_{nm}_{c}"] = dict(track=tr, secs=14, cmd=f"1:{c},0", steer=True, kind="roll", v=min(c, vmax))
    for c in (5, 7, 9):
        C[f"hands_off_{c}"] = dict(track=6, secs=33, cmd=f"4:{c},0,0", steer=False, kind="hands", v=min(c, vmax))  # 4 s standstill first (real robots stand before a run; lets in-file gyro-bias estimators settle)
    for c in (2, 5, 8):
        C[f"turn_{c}"] = dict(track=0, secs=10, cmd=f"1:{c},0,{-TURN_FRAC * wzmax:.4f}", steer=False, kind="turn",
                              v=min(c, vmax), wz=-TURN_FRAC * wzmax)
    C["spin"] = dict(track=0, secs=9, cmd=f"1:0,0,{-wzmax:.4f}", steer=False, kind="spin", v=0.0, wz=-wzmax)
    C["brake_full"] = dict(track=6, secs=16, cmd="1:11,0;10:0,0", steer=True, kind="brake", v=vmax, tb=10.0)
    for c, tp in ((2, 4), (5, 5)):
        C[f"push_{c}"] = dict(track=0, secs=9, cmd=f"1:{c},0", ev=f"{tp}:push left", steer=True, kind="push", v=min(c, vmax))
    # Off-center front-hip pushes at speed (MK9 / combined_v1 failure mode: roll + yaw torque r x F)
    C["hip_push_5"] = dict(track=0, secs=9, cmd="1:5,0", ev="5:hip push left 250", steer=True, kind="push", v=min(5, vmax))
    C["hip_push_6"] = dict(track=0, secs=9, cmd="1:6,0", ev="5:hip push left 200", steer=True, kind="push", v=min(6, vmax))
    return C


def run_case(policy, vmax, name, cs, profile, seed, tmp):
    log = os.path.join(tmp, f"{name}_{profile}_s{seed}.npz")
    args = [str(D / "run_world.sh"), "--policy", policy, "--vx-max", f"{vmax:g}", "--track", str(cs["track"]), "--test-s", str(cs["secs"]),
            "--test-cmd", cs["cmd"], "--test-log", log, "--test-vx", "0", "--test-jitter", str(seed), "--s2r", profile, "--s2r-seed", str(seed)]
    if cs.get("ev"):
        args += ["--test-events", cs["ev"]]
    if cs["steer"]:
        args += ["--test-steer"]
    r = subprocess.run(args, capture_output=True, text=True)
    if not os.path.exists(log):
        return {"error": (r.stdout + r.stderr)[-300:]}
    z = np.load(log)
    return score(z["log"], cs, str(z["s2r"]))


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else float("nan")


def score(L, cs, s2r_json):
    t, kind = L[:, 0], cs["kind"]
    fell = L[:, 1] > 0.5
    k_fall = int(np.argmax(fell)) if fell.any() else len(t)
    up = np.arange(len(t)) < k_fall
    roll, pitch, yaw = np.degrees(L[:, 5]), np.degrees(L[:, 6]), np.degrees(L[:, 7])
    x, y = L[:, 2], L[:, 3] - TRACK_Y[cs["track"]]
    vx, wz, rollrate = L[:, 8], L[:, 13], L[:, 11]
    dq = L[:, 33:49]; tau = L[:, 17:33]
    dt = np.diff(t, prepend=t[0])
    rows = []                                                # (check, ok, text)

    def chk(name, ok, text):
        rows.append((name, bool(ok), text))
    m = {"fell": bool(fell.any()), "v_cmd": cs.get("v"), "s2r": s2r_json}
    chk("no fall", not fell.any(), f"fell at t={t[k_fall]:.1f}, x={x[k_fall]:.0f}" if fell.any() else "")

    if kind == "run":                                        # rough / slippery: metrics on the 0..100 m stretch
        on = up & (x > 3.0) & (x < 100.0)
        if on.sum() < 5:
            on = up
        m.update(speed=float(vx[on].mean()) if on.any() else 0.0, x_end=float(x[up][-1]) if up.any() else 0.0,
                 roll_max=float(np.abs(roll[on]).max()), roll_rms=rms(roll[on]), wz_rms=rms(wz[on]), lane_max=float(np.abs(y[on]).max()))
        if cs["track"] == 2:
            chk("roll max", m["roll_max"] <= GATE["rough_roll_max_deg"], f"{m['roll_max']:.1f} deg (<= {GATE['rough_roll_max_deg']:g})")
            chk("roll rms", m["roll_rms"] <= GATE["rough_roll_rms_deg"], f"{m['roll_rms']:.1f} deg (<= {GATE['rough_roll_rms_deg']:g})")
            chk("yaw rate rms", m["wz_rms"] <= GATE["rough_wz_rms"], f"{m['wz_rms']:.2f} rad/s (<= {GATE['rough_wz_rms']:g})")
            chk("lane error", m["lane_max"] <= GATE["rough_lane_m"], f"{m['lane_max']:.2f} m (<= {GATE['rough_lane_m']:g})")
        else:
            chk("no lane exit", m["lane_max"] <= GATE["slip_lane_exit_m"], f"max offset {m['lane_max']:.2f} m (<= {GATE['slip_lane_exit_m']:g})")
        chk("reached 100 m", True, f"x end {m['x_end']:.0f} m, mean speed {m['speed']:.2f} m/s (info)")
    elif kind == "peak":
        v_up = vx[up]
        m["peak_vx"] = float(v_up.max()) if len(v_up) else 0.0
        i100 = np.argmax(x >= 98.5) if (x >= 98.5).any() else None
        m["t100_stand"] = float(t[i100] - 1.0) if i100 is not None else None       # 100 m from the standing start point (cmd at t = 1 s)
        i0 = np.argmax(x >= 0.0) if (x >= 0.0).any() else None
        i100b = np.argmax(x >= 100.0) if (x >= 100.0).any() else None
        m["t_lap_0_100"] = float(t[i100b] - t[i0]) if (i0 is not None and i100b is not None) else None
        cr = up & (x >= 60.0) & (x <= 100.0)
        m["cruise"] = float(vx[cr].mean()) if cr.any() else None
        i5 = np.argmax(vx >= 5.0) if (vx >= 5.0).any() else None
        m["t_to_5ms"] = float(t[i5] - 1.0) if i5 is not None else None
        w = up & (t >= 1.0) & (t <= (t[i5] + 2.0 if i5 is not None else 6.0))
        m["launch_roll_max"] = float(np.abs(roll[w]).max()) if w.any() else None
        m["launch_pitch_max"] = float(np.abs(pitch[w]).max()) if w.any() else None
        chk("peak vx", m["peak_vx"] >= GATE["peak_vx"], f"{m['peak_vx']:.2f} m/s (>= {GATE['peak_vx']:g})")
        chk("100 m reached", m["t100_stand"] is not None, f"t100 from standstill {m['t100_stand']}, lap 0-100 m {m['t_lap_0_100']}, cruise 60-100 m {m['cruise']}")
        chk("launch pitch", (m["launch_pitch_max"] or 0) <= GATE["launch_pitch_max_deg"], f"{m['launch_pitch_max']} deg, 5 m/s after {m['t_to_5ms']} s (<= {GATE['launch_pitch_max_deg']:g})")
        chk("launch roll", (m["launch_roll_max"] or 0) <= GATE["launch_roll_max_deg"], f"{m['launch_roll_max']} deg (<= {GATE['launch_roll_max_deg']:g})")
    elif kind == "roll":
        s = up & (t > 4.0)
        p = np.clip(tau * dq, 0, None); dist = float(np.sum(vx[s] * dt[s]))
        m.update(speed=float(vx[s].mean()) if s.any() else 0.0, legvel_rms=rms(dq[s][:, LEG]),
                 cot=float(np.sum(p[s].sum(1) * dt[s]) / (MASS * 9.81 * max(dist, 1e-3))))
        down = (L[:, 50:54] >= 0.5) | (L[:, 54:58] > GATE["down_force_share"] * MASS * 9.81 / 4)    # per policy step, from all substeps
        m["contact_all"] = float(np.mean(down[s].all(1))) if s.any() else 0.0
        m["contact_per_wheel"] = [round(float(v), 3) for v in down[s].mean(0)] if s.any() else None
        m["wheel_clearance_mean_mm"] = round(float(np.mean(L[s][:, 58:62])) * 1000, 1) if s.any() else None
        m["wheel_clearance_max_mm"] = round(float(np.max(L[s][:, 58:62])) * 1000, 1) if s.any() else None
        chk("wheels in contact", m["contact_all"] >= GATE["contact_frac"], f"all four {m['contact_all']:.3f} of steps (>= {GATE['contact_frac']:g}), per wheel {m['contact_per_wheel']}, clearance mean/max {m['wheel_clearance_mean_mm']}/{m['wheel_clearance_max_mm']} mm")
        chk("legs quiet (info)", True, f"leg joint speed rms {m['legvel_rms']:.2f} rad/s, COT {m['cot']:.3f}, speed {m['speed']:.2f} m/s")
    elif kind == "hands":
        s = up & (t > 7.0)
        m.update(speed=float(vx[s].mean()) if s.any() else 0.0, heading_end=float(yaw[up][-1]) if up.any() else None,
                 heading_max=float(np.abs(yaw[s]).max()) if s.any() else None, lateral_end=float(y[up][-1]) if up.any() else None,
                 lateral_max=float(np.abs(y[up]).max()) if up.any() else None, x_end=float(x[up][-1]) if up.any() else None,
                 hip_vel_rms=rms(dq[s][:, HIP]), roll_rate_rms=rms(rollrate[s]))
        x_rel = x[up] - x[up][0] if up.any() else x[:1]
        i100 = int(np.argmax(x_rel >= 100.0)) if (x_rel >= 100.0).any() else len(x_rel) - 1
        m["lateral_at_100m"] = float(abs(y[up][i100] - y[up][0])) if up.any() else 99.0
        chk("lateral drift at 100 m (gated again 29 Nov: the user needs a straight 100 m)", m["lateral_at_100m"] <= GATE["hands_off_lateral_m"] and (x_rel >= 100.0).any(),
            f"at 100 m {m['lateral_at_100m']:.2f} m, max {m['lateral_max']:.2f} m, end {m['lateral_end']:.2f} m, heading end {m['heading_end']:.1f} deg, speed {m['speed']:.2f} (<= {GATE['hands_off_lateral_m']:g})")
        chk("hip sway (info)", True, f"hip ab/ad vel rms {m['hip_vel_rms']:.3f} rad/s, roll rate rms {m['roll_rate_rms']:.3f} rad/s")
    elif kind in ("turn", "spin"):
        s = up & (t >= 5.0)
        m["wz_mean"] = float(wz[s].mean()) if s.any() else 0.0
        m["ratio"] = m["wz_mean"] / cs["wz"]
        m["speed"] = float(vx[s].mean()) if s.any() else 0.0
        lo, hi = GATE["turn_ratio"]
        chk("turn-rate tracking", lo <= m["ratio"] <= hi, f"ratio {m['ratio']:.2f} (cmd {cs['wz']:+.2f}, got {m['wz_mean']:+.2f} rad/s, speed {m['speed']:.2f}; {lo:g}..{hi:g})")
        if kind == "spin":
            m["drift"] = float(np.hypot(x[up] - x[0], y[up] - y[0]).max()) if up.any() else None
            chk("spin drift", (m["drift"] or 99) <= GATE["spin_drift_m"], f"max {m['drift']:.2f} m from the start (<= {GATE['spin_drift_m']:g})")
    elif kind == "brake":
        tb = cs["tb"]; w = up & (t >= tb) & (t < tb + 4)
        k0 = int(np.argmin(np.abs(t - tb)))
        m.update(v_at_brake=float(vx[k0]), stop_dist=float(x[min(len(x) - 1, k0 + 200)] - x[k0]), pitch_max=float(np.abs(pitch[w]).max()) if w.any() else None,
                 roll_max=float(np.abs(roll[w]).max()) if w.any() else None, v_end=float(vx[up][-25:].mean()) if up.any() else None)
        chk("brake pitch", m["pitch_max"] is not None and m["pitch_max"] <= GATE["brake_pitch_max_deg"], f"{(m['pitch_max'] if m['pitch_max'] is not None else float('nan')):.1f} deg from {m['v_at_brake']:.2f} m/s, stop distance {m['stop_dist']:.1f} m (<= {GATE['brake_pitch_max_deg']:g})")
        chk("stopped", abs(m["v_end"] or 99) <= GATE["brake_v_end"], f"end speed {(m['v_end'] if m['v_end'] is not None else float('nan')):.2f} m/s (<= {GATE['brake_v_end']:g})")
    elif kind == "push":
        f = L[:, 49]; on = np.where(np.abs(f) > 1)[0]
        if len(on):
            k0 = on[0]; w = up & (t >= t[k0]) & (t < t[k0] + 3)
            m["roll_max"] = float(np.abs(roll[w]).max()) if w.any() else None
            m["dy_push_dir"] = float(np.sign(f[k0]) * (y[min(len(y) - 1, k0 + 150)] - y[k0]))
            chk("roll after push", (m["roll_max"] or 0) <= GATE["push_roll_max_deg"], f"{m['roll_max']} deg, moved {m['dy_push_dir']:.2f} m sideways in 3 s (<= {GATE['push_roll_max_deg']:g})")
        else:
            chk("push applied", False, "no push in log")
    m["checks"] = rows
    m["pass"] = all(r[1] for r in rows)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy"); ap.add_argument("out")
    ap.add_argument("--profiles", default="nominal,hard"); ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--workers", type=int, default=1); ap.add_argument("--only", default="", help="comma list of case-name prefixes")
    ap.add_argument("--vxmax", type=float, default=None, help="top forward command (default: lin_vel_x max of the deploy.yaml)")
    a = ap.parse_args()
    pol = os.path.abspath(a.policy)
    tw = yaml.safe_load(open(Path(pol).parent / "deploy.yaml"))["twist_command"]
    vmax = float(a.vxmax if a.vxmax else tw["lin_vel_x"][1]); wzmax = float(tw["ang_vel_z"][1])
    C = cases(vmax, wzmax)
    names = [n for n in C if not a.only or any(n.startswith(p) for p in a.only.split(","))]
    profiles = a.profiles.split(","); seeds = [int(s) for s in a.seeds.split(",")]
    tmp = tempfile.mkdtemp(prefix="s2rgate_")
    jobs = [(p, s, n) for p in profiles for s in seeds for n in names]
    out = {}; lines = [f"# gate_s2r  policy {Path(pol).parent.name}/{Path(pol).name}  vx max {vmax:g}  wz max {wzmax:g}  profiles {a.profiles}  seeds {a.seeds}",
                       "# thresholds (provisional): " + json.dumps(GATE)]
    with ThreadPoolExecutor(a.workers) as ex:
        for (p, s, n), r in zip(jobs, ex.map(lambda j: run_case(pol, vmax, j[2], C[j[2]], j[0], j[1], tmp), jobs)):
            out[f"{p}/s{s}/{n}"] = r
            if "error" in r:
                line = f"{p:<8} s{s} {n:<14} ERROR {r['error']!r}"
            else:
                bad = [c for c in r["checks"] if not c[1]]
                line = f"{p:<8} s{s} {n:<14} {'PASS' if r['pass'] else 'FAIL'}  " + "; ".join(f"{c[0]}: {c[2]}" if c[2] else c[0] for c in (bad or r["checks"][1:]) if c[2] or bad)
            print(line, flush=True); lines.append(line)
    lines.append("")
    for p in profiles:
        for s in seeds:
            rs = [out[f"{p}/s{s}/{n}"] for n in names]
            ok = sum(1 for r in rs if r.get("pass")); lines.append(f"SUMMARY {p} s{s}: {ok}/{len(rs)} rows PASS, falls {sum(1 for r in rs if r.get('fell'))}")
    print("\n".join(lines[-len(profiles) * len(seeds):]))
    Path(a.out).write_text("\n".join(lines) + "\n")
    Path(a.out + ".json").write_text(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


if __name__ == "__main__":
    main()
