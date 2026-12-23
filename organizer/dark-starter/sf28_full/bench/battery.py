#!/usr/bin/env python3
"""Robustness battery in the drive world (organisers' 0.5 ms physics, P50 legs, commands clipped to deploy.yaml).
Each case runs the instrumented copy of the drive world headless and scores its per-step log.

    python battery.py POLICY.pt OUT.txt [--only a,b] [--workers 2] [--seeds 0]

Columns of the log: 0 t, 1 fell, 2-4 base pos, 5-7 roll/pitch/yaw, 8-10 body lin vel, 11-13 body ang vel,
14-16 command, 17-32 actuator torque, 33-48 actuator joint vel, 49 applied lateral force (push + gust).
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
MASS = 22.9          # robot without payload (model subtree mass 32.9 includes the 10 kg payload body)
LEG = [i for i in range(16) if i % 4 != 3]
WHL = [3, 7, 11, 15]

# name: (track, seconds, command schedule, events, steer, kind)
CASES = {
    "cot_1":   (0, 10, "1:1,0", "", True, "cot"),
    "cot_2":   (0, 10, "1:2,0", "", True, "cot"),
    "cot_3":   (0, 10, "1:3,0", "", True, "cot"),
    "cot_5":   (0, 10, "1:5,0", "", True, "cot"),
    "brake_4": (0, 10, "1:4,0;6:0,0", "", True, "brake"),
    "brake_7": (0, 11, "1:7,0;7:0,0", "", True, "brake"),
    "brake_9": (6, 13, "1:11,0;9:0,0", "", True, "brake"),
    "brake_9half": (6, 13, "1:11,0;9:4,0", "", True, "brake"),
    "push_0":  (0, 6, "1:0,0", "3:push left", False, "push"),
    "push_2":  (0, 8, "1:2,0", "4:push left", True, "push"),
    "push_5":  (0, 8, "1:5,0", "5:push left", True, "push"),
    "push_9":  (6, 11, "1:11,0", "8:push left", True, "push"),
    "push_2r": (0, 8, "1:2,0", "4:push right", True, "push"),
    "rough_2": (2, 25, "1:2,0", "", True, "run"),
    "rough_4": (2, 25, "1:4,0", "", True, "run"),
    "rough_6": (2, 25, "1:6,0", "", True, "run"),
    "rough_9": (2, 20, "1:11,0", "", True, "run"),
    "field_4": (3, 30, "1:4,0", "", True, "run"),
    "field_9": (3, 20, "1:11,0", "", True, "run"),
    "pitch_6": (8, 25, "1:6,0", "", True, "run"),
    "pitch_9": (8, 20, "1:11,0", "", True, "run"),
    "wash_4":  (10, 30, "1:4,0", "", True, "run"),
    "wash_9":  (10, 20, "1:11,0", "", True, "run"),
    "hills_4": (7, 30, "1:4,0", "", True, "run"),
    "hills_9": (7, 20, "1:11,0", "", True, "run"),
    "slip_6":  (1, 25, "1:6,0", "", True, "run"),
    "marble_6": (9, 25, "1:6,0", "", True, "run"),
    "gusts_4": (12, 30, "1:4,0", "", True, "run"),
    "obst_1.5": (4, 80, "1:1.5,0", "", True, "run"),
    "temple_2": (5, 90, "1:2,0", "", True, "run"),
    "temple_1": (5, 120, "1:1,0", "", True, "run"),
    "temple_2.4": (5, 90, "1:2.4,0", "", True, "run"),
    "temple_3": (5, 90, "1:3,0", "", True, "run"),
}


def _last_cmd_time(cmds):
    """Return the last command timestamp as float, or None when unparseable."""
    if isinstance(cmds, str):
        parts = [p for p in cmds.split(";") if p.strip()]
        if not parts:
            return None
        head = parts[-1].split(":", 1)[0].strip()
        try:
            return float(head)
        except Exception:
            return None
    if isinstance(cmds, (list, tuple)) and len(cmds):
        last = cmds[-1]
        if isinstance(last, (list, tuple)) and len(last):
            try:
                return float(last[0])
            except Exception:
                return None
        if isinstance(last, dict):
            for k in ("t", "time", "ts"):
                if k in last:
                    try:
                        return float(last[k])
                    except Exception:
                        return None
    return None


def score(L, kind, cmds):
    t = L[:, 0]; fell = bool(L[:, 1].max() > 0.5)
    roll, pitch = np.degrees(L[:, 5]), np.degrees(L[:, 6])
    vx, vy = L[:, 8], L[:, 9]
    tau, dq = L[:, 17:33], L[:, 33:49]
    dt = np.diff(t, prepend=t[0])
    up = np.where(L[:, 1] < 0.5)[0]
    out = {"fell": fell}
    if fell:
        k = int(np.argmax(L[:, 1] > 0.5)); out["t_fall"] = float(t[k]); out["x_fall"] = float(L[k, 2])
    if kind == "cot":
        m = (t > 4.0) & (L[:, 1] < 0.5)
        p = np.clip(tau * dq, 0, None)
        dist = np.sum(vx[m] * dt[m])
        out["v"] = float(vx[m].mean())
        out["cot"] = float(np.sum(p[m].sum(1) * dt[m]) / (MASS * 9.81 * max(dist, 1e-3)))
        out["cot_leg"] = float(np.sum(p[m][:, LEG].sum(1) * dt[m]) / (MASS * 9.81 * max(dist, 1e-3)))
        out["legvel_rms"] = float(np.sqrt((dq[m][:, LEG] ** 2).mean()))
        out["roll_rms"] = float(np.sqrt((roll[m] ** 2).mean()))
    elif kind == "brake":
        tb = _last_cmd_time(cmds)
        if tb is None:
            tb = float(t[0]) if len(t) else 0.0
            out["input_warning"] = "invalid_cmd_schedule"
        m = (t >= tb) & (t < tb + 4)
        if not np.any(m):
            m = (t >= tb)
        if not np.any(m):
            m = np.ones(len(t), dtype=bool)
        out["v_at_brake"] = float(vx[np.argmin(np.abs(t - tb))])
        out["roll_max"] = float(np.abs(roll[m]).max()); out["pitch_max"] = float(np.abs(pitch[m]).max())
        out["pitch_rate_max"] = float(np.degrees(np.abs(L[m, 12]).max()))
        out["z_min"] = float(L[m, 4].min())
        k0 = int(np.argmin(np.abs(t - tb)))
        out["stop_dist"] = float(L[min(len(L) - 1, k0 + 200), 2] - L[k0, 2])
        out["v_end"] = float(vx[-25:].mean())
    elif kind == "push":
        f = L[:, 49]; on = np.where(np.abs(f) > 1)[0]
        if len(on):
            k0 = on[0]; sgn = np.sign(f[k0]); m = (t >= t[k0]) & (t < t[k0] + 3)
            yw = L[:, 4 - 1]  # base y (world)
            out["roll_max"] = float(np.abs(roll[m]).max())
            out["dy_push_dir"] = float(sgn * (L[min(len(L) - 1, k0 + 150), 3] - L[k0, 3]))
            out["vy_peak"] = float((sgn * vy[m]).max())
            # did the legs step: leg joint velocity rms in the 1 s after the push vs the 1 s before
            pre = (t >= t[k0] - 1) & (t < t[k0]); post = (t >= t[k0]) & (t < t[k0] + 1)
            out["leg_act_post/pre"] = float(np.sqrt((dq[post][:, LEG] ** 2).mean()) / max(1e-3, np.sqrt((dq[pre][:, LEG] ** 2).mean())))
            out["v_drop"] = float(vx[pre].mean() - vx[post].min())
    else:
        out["roll_rms"] = float(np.sqrt((roll[up] ** 2).mean())) if len(up) else 0.0
        out["roll_max"] = float(np.abs(roll[up]).max()) if len(up) else 0.0
        out["pitch_max"] = float(np.abs(pitch[up]).max()) if len(up) else 0.0
        out["v_mean"] = float(vx[(t > 3) & (L[:, 1] < 0.5)].mean()) if np.any((t > 3) & (L[:, 1] < 0.5)) else 0.0
        out["x_end"] = float(L[up[-1], 2]) if len(up) else 0.0
    if L.shape[1] >= 66:
        m = L[:, 1] < 0.5
        out["st_mode_frac"] = float((L[m, 59] > 0.5).mean()); out["w_st_mean"] = float(L[m, 60].mean())
        out["st_first_x"] = float(L[m][np.argmax(L[m, 59] > 0.5), 2]) if np.any(L[m, 59] > 0.5) else -1.0
    return out


def run_case(policy, name, seed, tmp, vxmax):
    tr, secs, cmd, ev, steer, kind = CASES[name]
    log = os.path.join(tmp, f"{name}_s{seed}.npz")
    args = [str(D / "run_core.sh"), "--policy", policy, "--vx-max", str(vxmax), "--track", str(tr), "--test-s", str(secs),
            "--test-cmd", cmd, "--test-log", log, "--test-vx", "0"]
    if ev:
        args += ["--test-events", ev]
    if steer:
        args += ["--test-steer"]
    if seed >= 0:
        args += ["--test-jitter", str(seed)]
    r = subprocess.run(args, capture_output=True, text=True)
    txt = r.stdout + r.stderr
    fin = re.search(r"finished at (\S+)", txt)
    laps = re.findall(r"\[lap\] .*time=([\d.]+)", txt)
    if not os.path.exists(log):
        return name, seed, {"error": txt[-400:]}
    L = np.load(log)["log"]
    cmds = [(float(a.split(":")[0]), a.split(":")[1]) for a in cmd.split(";")]
    o = score(L, kind, cmds)
    o["lap"] = float(laps[0]) if laps else None
    return name, seed, o


def fmt(o):
    return "  ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in o.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy"); ap.add_argument("out")
    ap.add_argument("--only", default=""); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seeds", default="0"); ap.add_argument("--vxmax", type=float, default=11.0)
    a = ap.parse_args()
    names = [n for n in CASES if not a.only or any(n.startswith(p) for p in a.only.split(","))]
    seeds = [int(s) for s in a.seeds.split(",")]
    pol = os.path.abspath(a.policy)
    os.makedirs(D / "logs", exist_ok=True); tmp = tempfile.mkdtemp(prefix="st_", dir=str(D / "logs"))
    jobs = [(n, s) for n in names for s in seeds]
    with open(a.out, "w") as fo, ThreadPoolExecutor(a.workers) as ex:
        fo.write(f"# battery {pol}\n")
        for name, seed, o in ex.map(lambda j: run_case(pol, j[0], j[1], tmp, a.vxmax), jobs):
            line = f"{name:<12} s{seed}  {fmt(o)}"
            print(line, flush=True); fo.write(line + "\n"); fo.flush()


if __name__ == "__main__":
    main()
