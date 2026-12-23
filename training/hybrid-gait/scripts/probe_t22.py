#!/usr/bin/env python3
"""Single-process frontier profiler for T22 speed-limit exploration.

Logs speed metrics (t_100, vx_peak, vx_sust, rim), posture (pitch, roll, min base z),
and safety failure modes (falls, lane exits, self-collisions, non-wheel floor contacts)
using copykit.orgsim in a single process.

Usage (from work/ with `source local.env`):
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. $PY runs/T22_speed-limit/probe_t22.py <policy/final.pt> [--n 1] [--cmd 7.0] [--payload]
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

import copykit.orgsim as O
import copykit.probes as P

WHEEL_COLS = [3, 7, 11, 15]
WHEEL_R = 0.086


def _geom_name(model, gid: int) -> str:
    try:
        import mujoco
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        return nm or ""
    except Exception:
        return ""


def dash_trace(rt, cmd: float = 7.0, driver: str = "suite", seed: int = 0, payload: bool = False) -> dict:
    E = O._mods()["E"]
    mj = O._mods()["mujoco"]
    key = ((10.0, (0.0, 0.0, 0.07)) if payload else None, None, None, None)
    if O._M.get("model_key") != key:
        model = O.build_model(key[0], None)
        O._M.update(model_key=key, model=model, data=mj.MjData(model), idx=E.index_model(model))
    model, data, idx = O._M["model"], O._M["data"], O._M["idx"]

    drv_fn = P.HumanDriver(seed) if driver == "human" else O.suite_driver
    segs = [(1.0, 0.0, 0.0), (30.0, cmd, 0.0), (6.0, 0.0, 0.0)]

    nonwheel_floor_steps = 0
    self_col_steps = 0
    min_z = 99.0
    name_cache = {}

    def on_step(m, d):
        nonlocal nonwheel_floor_steps, self_col_steps, min_z
        if int(round(d.time / m.opt.timestep)) % 4 != 0:
            return True
        if d.time >= 1.0:
            z = float(d.xpos[idx.base_id][2])
            if z < min_z:
                min_z = z
        nw_floor = False
        sc = False
        for c_i in range(d.ncon):
            c = d.contact[c_i]
            g1, g2 = int(c.geom1), int(c.geom2)
            b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
            if b1 > 0 and b2 > 0:
                sc = True
            elif (b1 == 0) ^ (b2 == 0):
                rg = g2 if b1 == 0 else g1
                if rg not in name_cache:
                    name_cache[rg] = _geom_name(m, rg)
                if "wheel" not in name_cache[rg].lower():
                    nw_floor = True
        if nw_floor:
            nonwheel_floor_steps += 1
        if sc:
            self_col_steps += 1
        return True

    log = O.rollout(model, data, rt, idx, segs, driver=drv_fn, dash=True, on_step=on_step)
    job = dict(test="G_driven", seed=seed, payload=payload, dash=True, driver=driver,
               segs=[(1.0, 0, 0, "stand"), (30.0, cmd, 0, "go"), (6.0, 0, 0, "stop")])
    row = P.analyse(job, log)
    s = log.steps
    t = np.asarray(s["t"], dtype=float)
    v = np.asarray(s["true_lin_vel_b"], dtype=float)
    dq = np.asarray(s["true_dq"], dtype=float)
    rpy = np.asarray(s["true_rpy"], dtype=float)
    if row.get("t_100") is not None and row.get("t_100") == row.get("t_100"):
        end_t = 1.0 + row["t_100"]
        dash_mask = (t >= 1.0) & (t <= end_t)
    else:
        dash_mask = t >= 1.0
    vx_dash = v[dash_mask, 0] if dash_mask.any() else v[:, 0]
    sust_mask = (t >= 6.0) & dash_mask
    vx_sust = float(v[sust_mask, 0].mean()) if sust_mask.sum() > 25 else float("nan")
    rim_dash = np.abs(dq[dash_mask][:, WHEEL_COLS]).mean(axis=1) * WHEEL_R if dash_mask.any() else np.zeros(1)
    roll_max = float(np.degrees(np.abs(rpy[:, 0]).max())) if len(rpy) else 0.0
    stop_d = row.get("stop_dist")
    return {
        "driver": driver,
        "seed": seed,
        "payload": payload,
        "cmd": cmd,
        "t_100": None if row.get("t_100") is None or row.get("t_100") != row.get("t_100") else round(float(row["t_100"]), 3),
        "vx_peak": round(float(vx_dash.max()), 3),
        "vx_sust": None if math.isnan(vx_sust) else round(vx_sust, 3),
        "rim_peak": round(float(rim_dash.max()), 3),
        "fell": bool(row["fell"]),
        "lane_exit": bool(row.get("lane_exit", False)),
        "y_max": round(float(row.get("y_max", 0.0)), 3),
        "peak_pitch_deg": round(float(row.get("peak_pitch_deg", 0.0)), 2),
        "peak_roll_deg": round(roll_max, 2),
        "min_z": round(min_z if min_z < 50.0 else 0.0, 3),
        "self_col": self_col_steps,
        "nw_floor": nonwheel_floor_steps,
        "stop_dist": None if stop_d is None or stop_d != stop_d else round(float(stop_d), 3),
        "term": row["term"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", type=str)
    ap.add_argument("--cmd", type=float, default=7.0)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--payload", action="store_true")
    a = ap.parse_args()
    rt = O.load_policy(os.path.abspath(a.policy))
    dashes = []
    for s in range(a.n):
        for drv in ("suite", "human"):
            dashes.append(dash_trace(rt, cmd=a.cmd, driver=drv, seed=s, payload=a.payload))
    for d in dashes:
        print(d, flush=True)


if __name__ == "__main__":
    main()
