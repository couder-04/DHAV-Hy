"""Roughness signal candidates: windowed RMS of roll/pitch rate in the dash, flat vs field layouts (dev seeds 300+, no push)."""
import sys, os, numpy as np
import copykit.probes as P
P._init(os.path.abspath(sys.argv[1]))
def stats(job):
    log = P._simulate_org(job); s = log.steps
    t = np.asarray(s["t"]); w = np.asarray(s["true_ang_vel_b"]); v = np.asarray(s["true_lin_vel_b"])[:, 0]
    m = (t > 3.0) & (v > 4.0)
    if m.sum() < 50: return None
    r = np.sqrt(w[m, 0] ** 2 + w[m, 1] ** 2)
    k = 25  # 0.5 s
    ema = np.convolve(r ** 2, np.ones(k) / k, mode="valid") ** 0.5
    return float(np.median(ema)), float(np.percentile(ema, 90)), float(ema.max()), float(v[m].mean())
out = {"flat": [], "field": []}
for s in range(300, 312):
    segs = [(1.0, 0, 0, "stand"), (16.0, 6.0, 0, "go")]
    base = dict(test="G_gate", seed=s, payload=(s % 2 == 1), dash=True, driver="human", segs=segs, pushes=[])
    a = stats(dict(base)); b = stats(dict(base, field_seed=s))
    if a: out["flat"].append(a)
    if b: out["field"].append(b)
for k, v in out.items():
    v = np.array(v); print(k, "n", len(v), "median/p90/max of 0.5s-RMS (rad/s) -> mean over runs:", np.round(v[:, :3].mean(0), 2), "| per-run p90:", np.round(np.sort(v[:, 1]), 2), "| mean speed", np.round(v[:, 3].mean(), 2))
