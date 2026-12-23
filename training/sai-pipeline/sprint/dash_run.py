#!/usr/bin/env python3
"""Flat 100 m dash from standing at a constant stick speed, in the repo-like physics, no rails. Usage: dash_run.py --policy P --deploy D --v 6.5 --out R.json [--video V.mp4]"""
import argparse, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gauntlet as G
ap = argparse.ArgumentParser()
ap.add_argument("--policy", required=True); ap.add_argument("--deploy", required=True)
ap.add_argument("--v", type=float, required=True); ap.add_argument("--out", required=True); ap.add_argument("--video", default=None)
a = ap.parse_args()
sc = dict(name="dash", kind="dash", dist=100.0, cmd=(a.v, 0.0, 0.0), t_max=60.0)
if a.video: sc["video"] = a.video
r = G.rollout((a.policy, a.deploy, sc))
r["v"] = a.v
json.dump(r, open(a.out, "w"), indent=1)
print(json.dumps({k: r.get(k) for k in ("v", "finished", "t_finish", "fell", "mean_speed", "peak_1s", "peak_inst", "x_end", "y_end", "max_tilt", "sat80_leg", "sat80_wheel")}), flush=True)
