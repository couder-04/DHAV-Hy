"""Launch-stall metric (T16H): standing start, full stick (7 m/s), organisers' physics, 3 seeds.

Reports per seed: time spent at 3.0-3.5 m/s forward speed before first reaching 5 m/s, time to 4 / 5 m/s, distance
at 12 s, and the 100 m time when it is reached. Usage: python runs/hole/launch_metric.py <final.pt> [out.json]
"""
import json
import sys

import numpy as np

from copykit import orgsim

pol = sys.argv[1]
rt = orgsim.load_policy(pol)
rows = []
for seed in (0, 1, 2):
    np.random.seed(seed)
    job = dict(test="launch", seed=seed, segs=[(0.5, 0, 0, "stand"), (26.0, 7.0, 0, "go")])
    log = orgsim.run_job(rt, job)
    t = np.asarray(log.steps["t"], float)
    v = np.asarray(log.steps["true_lin_vel_b"], float)[:, 0]
    x = np.asarray(log.steps["base_pos"], float)[:, 0]
    go = t >= 0.5
    if go.sum() < 3:                          # scratch guard: fell before the go command
        rows.append(dict(seed=seed, t_100=None, ended_before_go=True)); continue
    t, v, x = t[go] - 0.5, v[go], x[go] - x[go][0]
    def first(th):
        i = np.argmax(v >= th)
        return float(t[i]) if v.max() >= th else None
    t5 = first(5.0)
    pre = t <= (t5 if t5 is not None else t[-1])
    dt = float(np.median(np.diff(t)))
    stall = float(((v >= 3.0) & (v < 3.5) & pre).sum() * dt)
    i100 = np.argmax(x >= 100.0)
    rows.append(dict(seed=seed, t_band_3_35=round(stall, 2), t_to_4=first(4.0), t_to_5=t5,
                     x_12s=round(float(x[np.searchsorted(t, 12.0) - 1]), 1),
                     t_100=round(float(t[i100]), 2) if x.max() >= 100 else None,
                     v_max=round(float(v.max()), 2)))
for r in rows:
    print(r)
if len(sys.argv) > 2:
    json.dump(rows, open(sys.argv[2], "w"), indent=1)
