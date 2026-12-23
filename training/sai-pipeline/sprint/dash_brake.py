#!/usr/bin/env python3
"""100 m dash from standing at a constant stick speed, then a stop command at the line; runs 25 s after the line. No rails.
Reports finish time, drift, and whether it stopped and stayed up. Usage: dash_brake.py --policy P --deploy D --v 6.5 --out R.json [--video V.mp4]"""
import argparse, json, sys, types
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

src = (HERE / "gauntlet.py").read_text()
old = '            if sc["kind"] == "yaw" and t >= sc["yaw_at"]:\n                cmd[2] = sc["yaw_rate"]'
assert src.count(old) == 1, "gauntlet.py layout changed (command hook)"
src = src.replace(old, '            if sc["kind"] == "sched":\n                cmd[0] = SCHED(float(d.xpos[base][0]), t)')
old_box = "dr.rectangle((10, 10, 470, 150)"
assert src.count(old_box) == 1, "gauntlet.py layout changed (HUD box)"
src = src.replace(old_box, "dr.rectangle((10, 10, 640, 180)")
old_hud = 'f"stick {cmd[0]:.2f} m/s, evaluator physics 2 kHz")):'
assert src.count(old_hud) == 1, "gauntlet.py layout changed (HUD text)"
src = src.replace(old_hud, 'f"stick {cmd[0]:.2f} m/s", "NOW: " + LABEL(float(d.xpos[base][0]), t))):')
G = types.ModuleType("gauntlet_sched"); G.__file__ = str(HERE / "gauntlet.py")
sys.modules["gauntlet_sched"] = G
exec(compile(src, str(HERE / "gauntlet.py"), "exec"), G.__dict__)

ap = argparse.ArgumentParser()
ap.add_argument("--policy", required=True); ap.add_argument("--deploy", required=True)
ap.add_argument("--v", type=float, required=True); ap.add_argument("--out", required=True); ap.add_argument("--video", default=None)
a = ap.parse_args()

LINE = 100.0
state = {"t_line": None}
def sched(x, t):
    if x >= LINE:
        if state["t_line"] is None: state["t_line"] = t
        return 0.0
    return a.v
def label(x, t):
    return "BRAKE: stop command after the 100 m line" if x >= LINE else "100 m dash"
G.SCHED = sched; G.LABEL = label

t_after = 25.0
sc = dict(name="dash_brake", kind="sched", cmd=(a.v, 0.0, 0.0), t_max=60.0)      # long enough to reach the line and then 25 s more at any speed >= 2
if a.video: sc["video"] = a.video
r = G.rollout((a.policy, a.deploy, sc))
tl = state["t_line"]
reached = tl is not None
stopped = reached and abs(r.get("steady_last_3s", 9.0)) < 0.2 and not r.get("fell")
r.update(v=a.v, line=LINE, reached_line=reached, t_line=None if tl is None else round(tl, 2), stopped=bool(stopped),
         stop_distance_m=None if not reached else round(r["x_end"] - LINE, 2))
json.dump(r, open(a.out, "w"), indent=1)
print(json.dumps({k: r.get(k) for k in ("v", "reached_line", "t_line", "fell", "stopped", "stop_distance_m", "y_end", "peak_inst", "max_tilt", "steady_last_3s")}), flush=True)
