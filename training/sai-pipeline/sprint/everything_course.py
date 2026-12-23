#!/usr/bin/env python3
"""One straight corridor with everything on it, run at one constant stick speed from standing:
flat run-up, three 6 cm hurdles, 10 cm stairs up / landing / down, a 10 degree ramp to a 0.3 m deck and back down, a 10 cm curb,
a flat run, then a stop command. Low side rails keep the robot in a 4 m lane (it has no steering). --shift moves the whole course to change stride phase.
Usage: showcase_course_v6.py --policy P --deploy D --v 5.0 [--shift 0] [--video V.mp4] --out R.json"""
import argparse, json, math, sys, types
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mujoco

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
ap.add_argument("--out", required=True); ap.add_argument("--video", default=None)
ap.add_argument("--v", type=float, required=True); ap.add_argument("--shift", type=float, default=0.0)
a = ap.parse_args()

HW = 2.0            # half width of the lane, m
S = a.shift
# ---- layout (x positions, m) ----
HURDLES = [40.0 + S, 45.0 + S, 50.0 + S]; HURDLE_H = 0.06
ST_X, ST_N, ST_RISE, ST_TREAD = 58.0 + S, 5, 0.10, 1.0
ST_UP = (ST_X, ST_X + ST_N * ST_TREAD); LAND = (ST_UP[1], ST_UP[1] + 3.0); ST_DOWN = (LAND[1], LAND[1] + ST_N * ST_TREAD)
RAMP_DEG, RAMP_H = 10.0, 0.3
RUN = RAMP_H / math.tan(math.radians(RAMP_DEG)); RL = RAMP_H / math.sin(math.radians(RAMP_DEG))
R0 = ST_DOWN[1] + 6.0
RAMP_UP = (R0, R0 + RUN); DECK = (RAMP_UP[1], RAMP_UP[1] + 3.0); RAMP_DOWN = (DECK[1], DECK[1] + RUN)
CURB_X, CURB_H = RAMP_DOWN[1] + 8.0, 0.10
STOP_AT = CURB_X + 22.0
OBST = [("hurdle 1", HURDLES[0] + 0.15), ("hurdle 2", HURDLES[1] + 0.15), ("hurdle 3", HURDLES[2] + 0.15), ("stairs up", ST_UP[1]), ("landing", LAND[1]),
        ("stairs down", ST_DOWN[1]), ("ramp up", RAMP_UP[1]), ("deck", DECK[1]), ("ramp down", RAMP_DOWN[1]), ("curb", CURB_X + 0.15)]

def add_course(spec):
    wb = spec.worldbody
    def box(name, cx, cz, hx, hz, rgba, pitch=0.0, hy=HW):
        g = wb.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, hy, hz], pos=[cx, 0.0, cz], rgba=rgba)
        g.quat = [math.cos(pitch / 2), 0.0, math.sin(pitch / 2), 0.0]
        g.contype, g.conaffinity = 1, 1
        return g
    for i, x in enumerate(HURDLES):
        box(f"hurdle{i}", x, HURDLE_H / 2, 0.15, HURDLE_H / 2, [0.9, 0.3, 0.2, 1])
    step = [0.35, 0.5, 0.75, 1]
    for i in range(ST_N):
        z = ST_RISE * (i + 1); box(f"up{i}", ST_X + ST_TREAD * i + ST_TREAD / 2, z / 2, ST_TREAD / 2, z / 2, step)
    box("landing", LAND[0] + 1.5, ST_RISE * ST_N / 2, 1.5, ST_RISE * ST_N / 2, [0.6, 0.6, 0.65, 1])
    for i in range(ST_N):
        z = ST_RISE * (ST_N - i - 1)
        if z > 0: box(f"down{i}", ST_DOWN[0] + ST_TREAD * i + ST_TREAD / 2, z / 2, ST_TREAD / 2, z / 2, step)
    al = math.radians(RAMP_DEG); t = 0.05
    box("ramp_up", RAMP_UP[0] + RUN / 2 + t * math.sin(al), RAMP_H / 2 - t * math.cos(al), RL / 2, t, [0.85, 0.55, 0.25, 1], -al)
    box("deck", DECK[0] + 1.5, RAMP_H / 2, 1.5, RAMP_H / 2, [0.6, 0.6, 0.65, 1])
    box("ramp_down", DECK[1] + RUN / 2 - t * math.sin(al), RAMP_H / 2 - t * math.cos(al), RL / 2, t, [0.85, 0.55, 0.25, 1], al)
    box("curb", CURB_X, CURB_H / 2, 0.15, CURB_H / 2, [0.9, 0.6, 0.2, 1])
    L = (STOP_AT + 10.0) / 2
    for s in (-1, 1):                                   # low, slippery side rails
        g = wb.add_geom(name=f"rail{s}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[L, 0.05, 0.25], pos=[L - 3.0, s * (HW + 0.05), 0.25], rgba=[0.8, 0.8, 0.9, 0.25])
        g.contype, g.conaffinity = 1, 1; g.friction = [0.05, 0.005, 0.0001]

def build(sc):
    spec = mujoco.MjSpec.from_file(str(G.SCENE)); add_course(spec); return spec.compile()
G.build_model = build

def sched(x, t):
    return 0.0 if x >= STOP_AT else a.v

def label(x, t):
    if x >= STOP_AT: return "BRAKE: stop command (stick 0)"
    if x < HURDLES[0] - 1.0: return "run-up"
    if x < HURDLES[-1] + 1.0: return "hurdles (6 cm)"
    if x < ST_UP[0]: return "flat"
    if x < ST_UP[1]: return "stairs up (10 cm)"
    if x < LAND[1]: return "landing"
    if x < ST_DOWN[1]: return "stairs down"
    if x < RAMP_UP[0]: return "flat"
    if x < DECK[0]: return "ramp up (10 deg)"
    if x < RAMP_DOWN[0]: return "deck (0.3 m)"
    if x < RAMP_DOWN[1]: return "ramp down"
    if x < CURB_X - 1.0: return "flat"
    if x < CURB_X + 1.5: return "curb (10 cm)"
    return "flat run to the stop"

G.SCHED = sched; G.LABEL = label
sc = dict(name="course", kind="sched", cmd=(a.v, 0.0, 0.0), t_max=40.0 + 1.6 * STOP_AT / max(a.v, 1.0))
if a.video: sc["video"] = a.video
r = G.rollout((a.policy, a.deploy, sc))
far = r["fell"]["x"] if r.get("fell") else r["x_end"]
passed = [n for n, xe in OBST if far >= xe + 0.5]
failed_at = None
if r.get("fell") or far < STOP_AT - 0.5:
    nxt = [n for n, xe in OBST if far < xe + 0.5]
    failed_at = nxt[0] if nxt else "stop"
done = (r.get("fell") is None) and r["x_end"] >= STOP_AT - 0.5
r.update(v=a.v, shift=a.shift, completed=bool(done), passed=passed, failed_at=failed_at, stop_at=STOP_AT)
json.dump(r, open(a.out, "w"), indent=1)
print(json.dumps({k: r.get(k) for k in ("v", "shift", "completed", "failed_at", "fell", "x_end", "y_end", "peak_inst", "max_tilt")}), flush=True)
