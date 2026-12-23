#!/usr/bin/env python3
"""Switch + braking probe for the afterburner composite, in the organisers' physics (copykit.orgsim, flat ground).

Scenarios (each from standing, policy reset before every run):
  dash_stopT   full stick (11) for T s, then zero command (stop from the speed reached at T)
  cruise7_up   7.0 for 6 s, then 11 (the 7 -> sprint switch), stop after 8 more s
  partialX     dash 10 s, then release to X m/s (5 / 7 / 7.5 / 8)
  drift        dash with the stick's vy = -0.09 offset seen in live driving, stop after 12 s
Reports per run: fall, peak |pitch|/|roll| in the 1.5 s after the switch-in and in the 3 s after the release,
speed at release, stop distance, min base height after release.

    python probe.py --policy .../final.pt [--out res.json] [--only dash_stop12,cruise7_up] [--workers 2]
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys

import numpy as np

V = 11.0


def scenarios():
    S = {}
    for T in (4, 6, 8, 10, 12, 15):
        S[f"dash_stop{T}"] = dict(segs=[(T, V, 0.0), (4.0, 0.0, 0.0)], rel=T)
    S["cruise7_up"] = dict(segs=[(6.0, 7.0, 0.0), (8.0, V, 0.0), (4.0, 0.0, 0.0)], rel=14.0, up=6.0)
    S["cruise65_up"] = dict(segs=[(6.0, 6.5, 0.0), (8.0, V, 0.0), (4.0, 0.0, 0.0)], rel=14.0, up=6.0)
    for X in (5.0, 7.0, 7.5, 8.0):
        S[f"partial{X:g}"] = dict(segs=[(10.0, V, 0.0), (4.0, X, 0.0), (3.0, 0.0, 0.0)], rel=10.0)
    S["drift"] = dict(segs=[(12.0, V, 0.0, -0.09), (4.0, 0.0, 0.0, 0.0)], rel=12.0)
    S["reverse_tap"] = dict(segs=[(12.0, V, 0.0), (1.0, -0.5, 0.0), (3.0, 0.0, 0.0)], rel=12.0)
    # switch-in variety (each also ends with a stop)
    for c in (6.0, 6.8, 7.5):
        S[f"sw_cruise{c:g}"] = dict(segs=[(5.0, c, 0.0), (7.0, V, 0.0), (4.0, 0.0, 0.0)], rel=12.0, up=5.0)
    for d in (0.5, 1.3):
        S[f"sw_wait{d:g}"] = dict(segs=[(d, 0.0, 0.0), (10.0, V, 0.0), (4.0, 0.0, 0.0)], rel=10.0 + d)
    S["sw_ramp"] = dict(segs=[(0.5, 2.0, 0.0), (0.5, 4.0, 0.0), (0.5, 6.0, 0.0), (0.5, 8.0, 0.0), (9.0, V, 0.0),
                              (4.0, 0.0, 0.0)], rel=11.0)
    S["sw_turn"] = dict(segs=[(11.0, V, 0.1), (4.0, 0.0, 0.0)], rel=11.0)
    S["sw_driftp"] = dict(segs=[(11.0, V, 0.0, 0.05), (4.0, 0.0, 0.0, 0.0)], rel=11.0)
    S["sw_drift2"] = dict(segs=[(11.0, V, 0.0, -0.06), (4.0, 0.0, 0.0, 0.0)], rel=11.0)
    S["sw_vmax9"] = dict(segs=[(11.0, 9.0, 0.0), (4.0, 0.0, 0.0)], rel=11.0)
    # live-stick realism: sideways leak on the forward stick, small steering corrections, hands-off straight
    for vy in (0.06, 0.12, 0.2):
        S[f"live_vy{vy:g}"] = dict(segs=[(16.0, V, 0.0, vy), (3.0, 0.0, 0.0)], rel=16.0)
    S["live_wz"] = dict(segs=[(2.0, V, 0.0), (1.0, V, 0.15), (2.0, V, -0.2), (1.0, V, 0.1), (2.0, V, -0.15), (1.0, V, 0.2),
                              (7.0, V, 0.0), (3.0, 0.0, 0.0)], rel=16.0)
    S["handsoff"] = dict(segs=[(16.0, V, 0.0), (3.0, 0.0, 0.0)], rel=16.0)
    S["handsoff7"] = dict(segs=[(16.0, 7.0, 0.0), (3.0, 0.0, 0.0)], rel=16.0)
    S["handsoff3"] = dict(segs=[(16.0, 3.0, 0.0), (3.0, 0.0, 0.0)], rel=16.0)
    # strafe / spin, then straight away a forward command
    for vx in (1.0, 3.0, 7.0, 11.0):
        S[f"lat2fwd{vx:g}"] = dict(segs=[(3.0, 0.0, 0.0, 0.5), (8.0, vx, 0.0, 0.0), (3.0, 0.0, 0.0)], rel=11.0, chg=3.0)
    S["latmix2fwd"] = dict(segs=[(3.0, 0.0, 0.0, -0.5), (8.0, 5.0, 0.0, -0.15), (3.0, 0.0, 0.0)], rel=11.0, chg=3.0)
    S["spin2fwd"] = dict(segs=[(3.0, 0.0, 0.5), (8.0, 7.0, 0.0), (3.0, 0.0, 0.0)], rel=11.0, chg=3.0)
    for v in (2.0, 3.0, 5.0):
        S[f"stop{v:g}"] = dict(segs=[(5.0, v, 0.0), (6.0, 0.0, 0.0)], rel=5.0)
    S["dash_stop12L"] = dict(segs=[(12.0, V, 0.0), (8.0, 0.0, 0.0)], rel=12.0)
    S["stop7L"] = dict(segs=[(10.0, 7.0, 0.0), (8.0, 0.0, 0.0)], rel=10.0)
    S["fwd2lat"] = dict(segs=[(4.0, 2.0, 0.0), (3.0, 0.0, 0.0, 0.5), (4.0, 3.0, 0.0), (3.0, 0.0, 0.0)], rel=11.0, chg=7.0)
    return S


def _router(pol):
    """Find the afterburner router inside the nested wrappers (stair -> lateral -> router), for its state."""
    stack = [pol]
    while stack:
        m = stack.pop()
        if hasattr(m, "v_ema") and hasattr(m, "engaged"):
            return m
        for n in ("base", "sub", "inner", "fast", "hyb"):
            if hasattr(m, n):
                try:
                    stack.append(getattr(m, n))
                except Exception:
                    pass
    return None


def run_one(args):
    policy, name, sc = args
    os.environ["DARK_ORG_RESET"] = "1"
    from copykit import orgsim
    import mujoco
    rt = orgsim.load_policy(policy)
    pl = os.environ.get("PROBE_PAYLOAD")              # "mass,x,y,z" in the base frame, e.g. "10,0,0,0.07"
    payload = (float(pl.split(",")[0]), tuple(float(v) for v in pl.split(",")[1:4])) if pl else None
    model = orgsim.build_model(payload, None)
    data = mujoco.MjData(model)
    idx = orgsim._mods()["E"].index_model(model)
    r = _router(rt.policy)
    eng = []

    def on_step(m, d):
        if r is not None and (len(eng) == 0 or d.time - eng[-1][0] >= 0.0199):
            eng.append((d.time, float(r.w[0]), float(r.v_ema[0]),
                        float(r.d_leg_last[0]) if hasattr(r, "d_leg_last") else 0.0))
        return True

    log = orgsim.rollout(model, data, rt, idx, sc["segs"], on_step=on_step)
    s = log.steps
    t = s["t"]; rpy = np.degrees(s["true_rpy"]); vx = s["true_lin_vel_b"][:, 0]; pos = s["base_pos"]
    out = {"name": name, "term": log.termination, "fell": log.termination == "tilt", "t_end": float(t[-1])}
    rel = sc["rel"]
    k = int(np.searchsorted(t, rel))
    if k < len(t):
        out["v_release"] = float(vx[k])
        w = (t >= rel) & (t < rel + 3.0)
        out["rel_pitch"] = float(np.abs(rpy[w, 1]).max()); out["rel_roll"] = float(np.abs(rpy[w, 0]).max())
        out["rel_zmin"] = float(pos[w, 2].min())
        stopped = np.where((t > rel) & (np.abs(vx) < 0.3))[0]
        out["stop_dist"] = float(pos[stopped[0], 0] - pos[k, 0]) if len(stopped) else None
        out["stop_time"] = float(t[stopped[0]] - rel) if len(stopped) else None
        yw = np.degrees(np.unwrap(np.radians(rpy[:, 2])))
        out["rel_dyaw"] = float(yw[-1] - yw[k])
    out["v_max"] = float(vx.max())
    out["x_at_rel"] = float(pos[min(k, len(t) - 1), 0])
    if eng:
        E = np.array(eng)
        on = np.where(E[:, 1] > 0.01)[0]
        if len(on):
            te = float(E[on[0], 0]); out["t_engage"] = te
            ke = int(np.searchsorted(t, te))
            out["v_engage"] = float(vx[min(ke, len(t) - 1)])
            w = (t >= te) & (t < te + 1.5)
            out["eng_pitch"] = float(np.abs(rpy[w, 1]).max()); out["eng_roll"] = float(np.abs(rpy[w, 0]).max())
            off = np.where((E[:, 0] > te) & (E[:, 1] < 0.01))[0]
            out["t_handback"] = float(E[off[0], 0]) if len(off) else None
            if out["t_handback"] is not None:
                kh = int(np.searchsorted(t, out["t_handback"]))
                out["v_handback"] = float(vx[min(kh, len(t) - 1)])
    if "up" in sc:
        w = (t >= sc["up"]) & (t < sc["up"] + 2.0)
        out["up_pitch"] = float(np.abs(rpy[w, 1]).max()); out["up_roll"] = float(np.abs(rpy[w, 0]).max())
    # whole-run peaks
    out["peak_pitch"] = float(np.abs(rpy[:, 1]).max()); out["peak_roll"] = float(np.abs(rpy[:, 0]).max())
    if os.environ.get("PROBE_TRACE"):
        kk = np.arange(0, len(t), 1)
        out["trace"] = {"t": t[kk].tolist(), "roll": rpy[kk, 0].tolist(), "pitch": rpy[kk, 1].tolist(),
                        "vx": vx[kk].tolist(), "cmd": s["cmd"][kk, 0].tolist(),
                        "w": [float(np.interp(tt, [e[0] for e in eng], [e[1] for e in eng])) for tt in t[kk]] if eng else [],
                        "v_ema": [float(np.interp(tt, [e[0] for e in eng], [e[2] for e in eng])) for tt in t[kk]] if eng else [],
                        "d_leg": [float(np.interp(tt, [e[0] for e in eng], [e[3] for e in eng])) for tt in t[kk]] if eng else []}
    yawr = np.radians(rpy[:, 2]); wzb = s["true_ang_vel_b"][:, 2]; vyb = s["true_lin_vel_b"][:, 1]
    if "chg" in sc:
        w = (t >= sc["chg"]) & (t < sc["chg"] + 3.0)
        out["chg_roll"] = float(np.abs(rpy[w, 0]).max()); out["chg_pitch"] = float(np.abs(rpy[w, 1]).max())
        out["chg_wz"] = float(np.abs(wzb[w]).max()); out["chg_vy"] = float(np.abs(vyb[w]).max())
        out["chg_dyaw"] = float(np.degrees(np.abs(np.unwrap(yawr[w]) - yawr[w][0]).max()))
    out["t100"] = None
    hit = np.where(pos[:, 0] >= 100.0)[0]
    if len(hit):
        out["t100"] = float(t[hit[0]])
        out["y100"] = float(pos[hit[0], 1]); out["yaw100"] = float(rpy[hit[0], 2])
    out["yaw_end"] = float(rpy[-1, 2]); out["y_end"] = float(pos[-1, 1]); out["x_end"] = float(pos[-1, 0])
    out["engaged"] = "t_engage" in out
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--out")
    ap.add_argument("--only")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    S = scenarios()
    names = a.only.split(",") if a.only else list(S)
    jobs = [(os.path.abspath(a.policy), n, S[n]) for n in names]
    with mp.get_context("spawn").Pool(a.workers) as p:
        res = p.map(run_one, jobs, chunksize=1)
    keys = (os.environ.get("PROBE_KEYS", "").split(",") if os.environ.get("PROBE_KEYS") else
            ["term", "v_engage", "eng_pitch", "eng_roll", "up_pitch", "v_release", "rel_pitch", "rel_roll", "rel_zmin",
             "stop_dist", "v_handback", "v_max", "t100"])
    print(f"{'run':14s} " + " ".join(f"{k[:9]:>9s}" for k in keys))
    for r in res:
        row = []
        for k in keys:
            v = r.get(k)
            row.append(f"{v:>9s}" if isinstance(v, str) else ("        -" if v is None else f"{v:9.2f}"))
        print(f"{r['name']:14s} " + " ".join(row))
    print(f"falls {sum(r['fell'] for r in res)}/{len(res)}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
