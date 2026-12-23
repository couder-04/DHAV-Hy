"""Run from the folder root with sim/ on PYTHONPATH (see drive.sh). Stair probe in the organisers' physics: flat run-up, stairs up, flat top (optionally stairs down + flat).
usage: probe.py POLICY --h 0.10 --n 10 --tread 0.30 --vx 7.5 [--dur 20] [--down] [--save out.npz]"""
import argparse, os, sys, numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("policy"); ap.add_argument("--h", type=float, default=0.10); ap.add_argument("--n", type=int, default=10)
ap.add_argument("--tread", type=float, default=0.30); ap.add_argument("--vx", type=float, default=7.5)
ap.add_argument("--x0", type=float, default=6.0); ap.add_argument("--top", type=float, default=30.0)
ap.add_argument("--dur", type=float, default=20.0); ap.add_argument("--down", action="store_true")
ap.add_argument("--vy", type=float, default=0.0); ap.add_argument("--wz", type=float, default=0.0)
ap.add_argument("--save", default=""); ap.add_argument("--reset", action="store_true")
a = ap.parse_args()
from copykit import orgsim
import mujoco
mj = orgsim._mods()["mujoco"]; E = orgsim._mods()["E"]

def stairs_ground(x0, n, h, tread, top, down):
    B = []; x = x0; W = 3.0
    for i in range(n):
        B.append((x, x + tread, -W, W, h * (i + 1), 0.8)); x += tread
    if not down:
        B.append((x, x + top, -W, W, h * n, 0.8)); return {"boxes": B}, x
    B.append((x, x + 3.0, -W, W, h * n, 0.8)); x += 3.0
    for i in range(n - 1):
        B.append((x, x + tread, -W, W, h * (n - 1 - i), 0.8)); x += tread
    return {"boxes": B}, x

ground, x_end = stairs_ground(a.x0, a.n, a.h, a.tread, a.top, a.down)
model = orgsim.build_model(None, ground); data = mujoco.MjData(model); idx = E.index_model(model)
rt = orgsim.load_policy(a.policy)
if a.reset and hasattr(rt.policy, "reset"): rt.policy.reset()
modes = []
def cmd_fn(t, p, y): return (a.vx, a.vy, a.wz) if t > 1.0 else (0.0, 0.0, 0.0)
def on_step(m, d, n=[0]):
    n[0] += 1
    if n[0] % 40 == 0:
        md = getattr(rt.policy, "smode", None)
        modes.append(float(md[0]) if md is not None else np.nan)
    return True
log = orgsim.rollout(model, data, rt, idx, [(a.dur, 0, 0)], cmd_fn=cmd_fn, on_step=on_step)
S = log.steps; P = S["base_pos"]; t = S["t"]
top_z = a.h * a.n
fell = log.termination in ("tilt", "sim_unstable")
x_stairs_end = a.x0 + a.n * a.tread
reach = t[np.argmax(P[:, 0] > x_stairs_end + 0.6)] if (P[:, 0] > x_stairs_end + 0.6).any() else None
md = np.full(len(t), np.nan); md[:min(len(t), len(modes))] = modes[:len(t)]
txt = (f"h={a.h:.2f} n={a.n} vx={a.vx:.1f} term={log.termination} fell={fell} t_end={t[-1]:.1f} x_end={P[-1,0]:.2f} "
       f"z_end={P[-1,2]:.2f} y_end={P[-1,1]:+.2f} top_reached_t={reach}")
if np.isfinite(md).any():
    on = md > 0.5; ch = np.flatnonzero(np.diff(on.astype(int)))
    txt += " | stair-mode switches: " + " ".join(f"{'ON' if on[i+1] else 'OFF'}@{t[i+1]:.2f}s x={P[i+1,0]:.2f}" for i in ch[:12])
    if (~on & (P[:, 0] > x_stairs_end + 0.4)).any():
        k = np.argmax(~on & (P[:, 0] > x_stairs_end + 0.4) & (t > (reach or 0) - 5)); txt += f" | off-on-top x={P[k,0]:.2f}"
    vx_top = S["true_lin_vel_b"][:, 0][P[:, 0] > x_stairs_end + 3]
    if len(vx_top): txt += f" | max vx on top {vx_top.max():.2f}"
print(txt, flush=True)
if a.save:
    np.savez(a.save, mode=md, x_stairs_end=x_stairs_end, x0=a.x0, **S)
