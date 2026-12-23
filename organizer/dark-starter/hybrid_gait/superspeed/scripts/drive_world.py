"""Drive a policy live in the organisers' physics, in one world with several 100 m tracks side by side.
Gamepad (Linux joystick device, no extra packages) and keyboard, real time, HUD with speed, lap timer, friction.

    python scripts/drive_world.py --policy candidates/F3v9_lat/final.pt [--js /dev/input/js0] [--js-debug]

Tracks (all run from x = 0 to x = 100, start line at x = 0, finish line at x = 100, lanes 4 m wide):
    0  flat          y =  0   plane of the organisers' scene
    1  slippery      y = 10   grass-like 1 cm bumps, friction changes every 5 m, some spots 0.08-0.15
    2  rough         y = 20   random bumps up to 5 cm, friction 0.8
    3  field course  y = 30   the team's field course layout (bumpy patches, mixed friction, low obstacles)
    4  obstacles     y = 40   ramp up/down, 8 cm stairs up/down, speed bumps, rubble, side slope, pillar slalom,
                              steep 18 deg ramp onto a platform, 10 cm drop, 12 cm stairs, finish
    5  temple        y = 50   mountain-temple stairs: 7 flights x 18 steps up (rise 9-13 cm, uneven per step, treads
                              0.30-0.38 m, short landings, ~13.5 m climb), summit, then down to the ground by alternating
                              12-15 deg ramps and 10-step stair flights; finish line at the bottom (x ~ 130)
You can drive off one track and onto another; they are all in the same world.

Gamepad (Xbox-style layout; run with --js-debug to see your pad's axis / button numbers, then set --axes / --buttons):
    left stick up/down     forward / back (squared curve, full up = top speed)
    left stick left/right  strafe
    right stick left/right turn
    Y   teleport to the start line of the next track        X   previous track
    B   teleport back to the start of the current track (use after a fall)
    A   hold: slow mode (stick gives at most 2 m/s, for fine strafing)
Keyboard (letters are left to the viewer): arrows = vx / vy steps, , . = turn, BACKSPACE stop, DELETE zero strafe+turn,
    PAGE UP / PAGE DOWN = next / previous track, HOME = back to the start of the current track.
The command is clipped to the policy's declared range from deploy.yaml, except forward speed: --vx-max (default 7.5).
"""
import argparse, os, struct, sys, threading, time, fcntl
from pathlib import Path
import numpy as np, yaml

ap = argparse.ArgumentParser()
ap.add_argument("--policy", required=True)
ap.add_argument("--js", default="/dev/input/js0")
ap.add_argument("--js-debug", action="store_true", help="print raw gamepad events and exit with Ctrl+C")
ap.add_argument("--axes", default="0,1,3", help="axis numbers: strafe, forward, turn")
ap.add_argument("--buttons", default="0,1,2,3", help="button numbers: A, B, X, Y")
ap.add_argument("--minutes", type=float, default=60.0)
ap.add_argument("--vx-max", type=float, default=7.5, help="top forward command (the policy may saturate lower itself)")
ap.add_argument("--test", action="store_true", help="no viewer: build the world, drive each track briefly, print")
ap.add_argument("--test-vx", type=float, default=3.0, help="forward command used by --test")
ap.add_argument("--test-s", type=float, default=6.0, help="seconds per track in --test")
ap.add_argument("--test-steer", action="store_true", help="--test only: steer like a driver (heading + lane centre), not hands-off")
ap.add_argument("--track", type=int, default=-1, help="start on this track (with --test: test only this track)")
a = ap.parse_args()

# ---------------------------------------------------------------- gamepad (Linux joystick API, 8-byte events)
class Pad:
    def __init__(self, path):
        self.ax = {}; self.bt = {}; self.ok = False; self.edges = []
        try:
            self.f = open(path, "rb", buffering=0); self.ok = True
            threading.Thread(target=self._run, daemon=True).start()
        except OSError as e:
            print(f"[pad] no gamepad at {path} ({e}); keyboard only", flush=True)
    def _run(self):
        while True:
            ev = self.f.read(8)
            if not ev or len(ev) < 8: self.ok = False; return
            _, val, typ, num = struct.unpack("IhBB", ev)
            init = typ & 0x80; typ &= 0x7F
            if a.js_debug and not init: print(("button" if typ == 1 else "axis"), num, val, flush=True)
            if typ == 2: self.ax[num] = val / 32767.0
            elif typ == 1:
                if val and not self.bt.get(num) and not init: self.edges.append(num)
                self.bt[num] = bool(val)
    def axis(self, n, dz=0.12):
        v = self.ax.get(n, 0.0)
        return 0.0 if abs(v) < dz else np.sign(v) * (abs(v) - dz) / (1 - dz)
    def pop(self):
        e, self.edges = self.edges, []
        return e

pad = Pad(a.js)
if a.js_debug:
    print("move sticks / press buttons; Ctrl+C to quit");
    while True: time.sleep(1)
AX_STRAFE, AX_FWD, AX_TURN = (int(x) for x in a.axes.split(","))
B_A, B_B, B_X, B_Y = (int(x) for x in a.buttons.split(","))

# ---------------------------------------------------------------- world
from copykit import orgsim
from copykit.gate_course import _bumps, field_ground
import mujoco

TRACKS = [("flat", 0.0), ("slippery", 10.0), ("rough", 20.0), ("field course", 30.0), ("obstacles", 40.0), ("temple", 50.0)]
HALF_W = 2.0
FINISH = {k: 100.0 for k in range(len(TRACKS))}          # finish-line x per track (temple sets its own below)

def world():
    """Returns (ground dict for the geoms, friction rectangles for the HUD)."""
    rng = np.random.default_rng(7)
    hf, boxes, rects = [], [], []
    y = TRACKS[1][1]                                     # slippery grass: 20 segments of 5 m
    for i in range(20):
        mu = float(rng.choice([0.08, 0.12, 0.15])) if rng.random() < 0.3 else float(rng.uniform(0.25, 0.9))
        H = _bumps(rng, 5.0, 2 * HALF_W, 0.01, cell=0.1, ramp=0.0001)
        hf.append((5.0 * i, 5.0 * (i + 1), y - HALF_W, y + HALF_W, H, mu)); rects.append((5.0 * i, 5.0 * (i + 1), y - HALF_W, y + HALF_W, mu))
    y = TRACKS[2][1]                                     # rough: 10 m blocks of bumps up to 5 cm
    for i in range(10):
        H = _bumps(rng, 10.0, 2 * HALF_W, 0.05, cell=0.25, ramp=0.5 if i in (0, 9) else 0.0001)
        hf.append((10.0 * i, 10.0 * (i + 1), y - HALF_W, y + HALF_W, H, 0.8)); rects.append((10.0 * i, 10.0 * (i + 1), y - HALF_W, y + HALF_W, 0.8))
    fg = field_ground(0); y = TRACKS[3][1]               # the team's field course, shifted onto its lane
    for x0, x1, y0, y1, H, mu in fg["hfields"]:
        hf.append((x0, x1, y0 + y, y1 + y, H, mu)); rects.append((x0, x1, y0 + y, y1 + y, mu))
    for x0, x1, y0, y1, h, mu in fg["boxes"]:
        boxes.append((x0, x1, y0 + y, y1 + y, h, mu))
    y = TRACKS[4][1]; rects.append((0.0, 100.0, y - HALF_W, y + HALF_W, 0.8))
    xs = np.linspace(0, 10, 201); ys = np.linspace(0, 2 * HALF_W, 81)                    # banked 9 deg, eased in over 1.5 m
    Hs = np.tan(np.radians(9)) * ys[:, None] * np.clip(np.minimum(xs, 10 - xs) / 1.5, 0, 1)[None, :]
    hf.append((45.0, 55.0, y - HALF_W, y + HALF_W, Hs, 0.8))
    return {"hfields": hf, "boxes": boxes}, rects

def obstacle_course(y):
    """Solid pieces for the obstacle track: list of (kind, params). Boxes are (cx, cy, cz, hx, hy, hz, pitch, roll)."""
    rng = np.random.default_rng(11); P = []
    def ramp(x0, h, deg, up=True):                       # inclined slab from ground to height h (or back down)
        th = np.radians(deg); L = h / np.tan(th); d = 0.05
        xm, zm = x0 + L / 2, h / 2; nx, nz = (-np.sin(th), np.cos(th)) if up else (np.sin(th), np.cos(th))
        P.append((xm - d * nx, y, zm - d * nz, h / np.sin(th) / 2 + 0.05, HALF_W, d, -th if up else th, 0.0)); return x0 + L
    def block(x0, x1, top, y0=-HALF_W, y1=HALF_W):
        P.append(((x0 + x1) / 2, y + (y0 + y1) / 2, top / 2, (x1 - x0) / 2, (y1 - y0) / 2, top / 2, 0.0, 0.0))
    def stairs(x0, n, rise, tread, up=True, base=0.0):
        for i in range(n):
            top = base + rise * (i + 1) if up else base - rise * i
            if up: block(x0 + i * tread, x0 + n * tread + 0.6, top)
            else: block(x0 + i * tread, x0 + (i + 1) * tread, top)
        return x0 + n * tread
    x = ramp(4.0, 0.25, 10); block(x, x + 2.0, 0.25); ramp(x + 2.0, 0.25, 10, up=False)            # 1. ramp 10 deg
    x = stairs(13.0, 4, 0.08, 0.35); block(x, x + 1.0, 0.32)                                        # 2. stairs up
    for i in range(4): block(x + 1.0 + i * 0.35, x + 1.35 + i * 0.35, 0.32 - 0.08 * (i + 1) + 1e-3)  #    stairs down
    for k in range(6): P.append(("cyl", 22.0 + 1.6 * k, y, 0.0, 0.05 + 0.01 * (k % 3)))            # 3. speed bumps
    for _ in range(70):                                                                             # 4. rubble 3-8 cm
        cx, cy = rng.uniform(33, 41), rng.uniform(-HALF_W + 0.2, HALF_W - 0.2); h = rng.uniform(0.03, 0.08); sx = rng.uniform(0.08, 0.25)
        P.append((cx, y + cy, h / 2, sx, rng.uniform(0.08, 0.25), h / 2, 0.0, rng.uniform(-0.2, 0.2)))
    # 5. side slope (9 deg bank) is a height field, see world()
    for k in range(5):                                                                              # 6. pillar slalom
        block(58.0 + 3.0 * k, 58.4 + 3.0 * k, 0.6, *((-HALF_W, 0.3) if k % 2 == 0 else (-0.3, HALF_W)))
    x = ramp(74.0, 0.40, 18); block(x, x + 2.0, 0.40)                                               # 7. steep ramp + platform
    block(x + 2.0, x + 4.0, 0.30)                                                                   #    10 cm drop
    stairs(x + 4.0, 2, 0.12, 0.5, up=False, base=0.30 - 0.12)                                       # 8. 12 cm stairs down
    for _ in range(45):                                                                             # 9. big rubble 6-12 cm
        cx, cy = rng.uniform(84, 91), rng.uniform(-HALF_W + 0.2, HALF_W - 0.2); h = rng.uniform(0.06, 0.12)
        P.append((cx, y + cy, h / 2, rng.uniform(0.1, 0.3), rng.uniform(0.1, 0.3), h / 2, 0.0, rng.uniform(-0.3, 0.3)))
    block(93.0, 94.0, 0.10); block(96.0, 97.0, 0.15)                                                # 10. 10 cm and 15 cm curbs
    return P

def temple_course(y):
    """Mountain-temple stairs, then a mixed ramp / stair descent. Returns (pieces as in obstacle_course, finish x)."""
    rng = np.random.default_rng(23); P = []
    def box(x0, x1, z0, z1):                              # solid block from z0 to z1 across the lane
        P.append(((x0 + x1) / 2, y, (z0 + z1) / 2, (x1 - x0) / 2, HALF_W, (z1 - z0) / 2, 0.0, 0.0))
    def slope(x0, z0, deg, drop):                         # descending slab, top surface from (x0, z0) to (x0 + L, z0 - drop)
        th = np.radians(deg); L = drop / np.tan(th); d = 0.05
        xm, zm = x0 + L / 2, z0 - drop / 2
        P.append((xm - d * np.sin(th), y, zm - d * np.cos(th), L / np.cos(th) / 2 + 0.05, HALF_W, d, th, 0.0))
        return x0 + L, z0 - drop
    x, z = 3.0, 0.0                                       # 3 m flat run-up
    for f in range(7):                                    # ascent: 7 flights of 18 steps
        rise, tread = rng.uniform(0.09, 0.13), rng.uniform(0.30, 0.38)
        for _ in range(18):
            z += float(np.clip(rise + rng.uniform(-0.01, 0.01), 0.07, 0.14)); box(x, x + tread, 0.0, z); x += tread
        land = 3.0 if f == 6 else rng.uniform(0.9, 1.5)  # landing (the last one is the summit)
        box(x, x + land, 0.0, z); x += land
    while z > 0.05:                                       # descent: ramp, landing, 10-step flight, landing, ...
        x, z = slope(x, z, rng.uniform(12, 15), min(1.0, z)); box(x, x + 1.0, 0.0, max(z, 1e-3)) if z > 1e-3 else None; x += 1.0
        if z <= 0.05: break
        rise = rng.uniform(0.09, 0.12); n = int(min(10, np.floor(z / rise)))
        for _ in range(n):
            z -= rise; box(x, x + 0.32, 0.0, max(z, 1e-3)); x += 0.32
        if z > 0.05: box(x, x + 1.0, 0.0, z); x += 1.0
    if z > 1e-3: x, z = slope(x, z, 10, z)
    return P, x + 3.0

def mu_color(mu):
    t = float(np.clip((mu - 0.08) / 0.8, 0, 1))          # low friction = pale blue (ice), high = grass green
    return [0.55 * (1 - t) + 0.15 * t, 0.75 * (1 - t) + 0.55 * t, 0.95 * (1 - t) + 0.15 * t, 1.0]

def build():
    """orgsim.build_model's scene path (their scene + their robot), plus our tracks, lines and colours."""
    m = orgsim._mods(); mj, E, SB = m["mujoco"], m["E"], m["SB"]
    with open(orgsim.shadow_dir() / ".scene.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        spec = mj.MjSpec.from_file(str(SB.resolve_scene(E.terrain_to_token("flat", 0.08, 0.06))))
        fcntl.flock(lk, fcntl.LOCK_UN)
    ground, rects = world(); wb = spec.worldbody; colors = {}
    for i, (x0, x1, y0, y1, H, mu) in enumerate(ground["hfields"]):
        H = np.asarray(H, dtype=np.float64); top = max(float(H.max()), 1e-4)
        h = spec.add_hfield(name=f"hf{i}", size=[(x1 - x0) / 2, (y1 - y0) / 2, top, 0.01], nrow=H.shape[0],
                            ncol=H.shape[1], userdata=(H / top).ravel().tolist())
        g = wb.add_geom(name=f"hfield{i}", type=mj.mjtGeom.mjGEOM_HFIELD, hfieldname=h.name, pos=[(x0 + x1) / 2, (y0 + y1) / 2, 0.0005])
        g.friction = [float(mu), 0.02, 0.01]; g.condim = 6; g.priority = 2; colors[g.name] = mu_color(mu)
    for i, (x0, x1, y0, y1, top, mu) in enumerate(ground["boxes"]):
        g = wb.add_geom(name=f"obstacle{i}", type=mj.mjtGeom.mjGEOM_BOX, pos=[(x0 + x1) / 2, (y0 + y1) / 2, top / 2],
                        size=[(x1 - x0) / 2, (y1 - y0) / 2, top / 2])
        g.friction = [float(mu), 0.02, 0.01]; g.condim = 6; g.priority = 2; colors[g.name] = [0.6, 0.35, 0.2, 1]
    for i, p in enumerate(obstacle_course(TRACKS[4][1])):
        if p[0] == "cyl":
            _, cx, cy, _, r = p
            g = wb.add_geom(name=f"oc{i}", type=mj.mjtGeom.mjGEOM_CYLINDER, pos=[cx, cy, 0.0], size=[r, HALF_W, 0],
                            quat=[np.cos(np.pi / 4), np.sin(np.pi / 4), 0, 0])
        else:
            cx, cy, cz, hx, hy, hz, pitch, roll = p
            qp = np.array([np.cos(pitch / 2), 0, np.sin(pitch / 2), 0]); qr = np.array([np.cos(roll / 2), np.sin(roll / 2), 0, 0])
            q = np.zeros(4); mujoco.mju_mulQuat(q, qp, qr)
            g = wb.add_geom(name=f"oc{i}", type=mj.mjtGeom.mjGEOM_BOX, pos=[cx, cy, cz], size=[hx, hy, hz], quat=q.tolist())
        g.friction = [0.8, 0.02, 0.01]; g.condim = 6; g.priority = 2; colors[g.name] = [0.55, 0.55, 0.6, 1] if i % 2 else [0.45, 0.45, 0.5, 1]
    tp, FINISH[5] = temple_course(TRACKS[5][1])
    for i, (cx, cy, cz, hx, hy, hz, pitch, _r) in enumerate(tp):
        g = wb.add_geom(name=f"tp{i}", type=mj.mjtGeom.mjGEOM_BOX, pos=[cx, cy, cz], size=[hx, hy, hz],
                        quat=[np.cos(pitch / 2), 0, np.sin(pitch / 2), 0])
        g.friction = [0.8, 0.02, 0.01]; g.condim = 6; g.priority = 2
        colors[g.name] = [0.62, 0.5, 0.38, 1] if i % 2 else [0.55, 0.43, 0.32, 1]   # weathered stone
    for k, (name, y) in enumerate(TRACKS):               # visual only: start (white), finish (red), lane edges
        for nm, x, rgba in (("start", 0.0, [1, 1, 1, 1]), ("finish", FINISH[k], [0.9, 0.1, 0.1, 1])):
            g = wb.add_geom(name=f"{nm}{k}", type=mj.mjtGeom.mjGEOM_BOX, pos=[x, y, 0.07], size=[0.05, HALF_W, 0.002])
            g.contype = 0; g.conaffinity = 0; colors[g.name] = rgba
        for s in (-1, 1):
            g = wb.add_geom(name=f"edge{k}{s}", type=mj.mjtGeom.mjGEOM_BOX, pos=[FINISH[k] / 2, y + s * HALF_W, 0.07], size=[FINISH[k] / 2, 0.03, 0.002])
            g.contype = 0; g.conaffinity = 0; colors[g.name] = [1, 0.85, 0.1, 1]
    model = spec.compile()
    for n, c in colors.items(): model.geom_rgba[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n)] = c
    return model, rects

# ---------------------------------------------------------------- policy + state
tw = yaml.safe_load(open(Path(a.policy).parent / "deploy.yaml"))["twist_command"]
LO = np.array([tw["lin_vel_x"][0], tw["lin_vel_y"][0], tw["ang_vel_z"][0]]); HI = np.array([a.vx_max, tw["lin_vel_y"][1], tw["ang_vel_z"][1]])
rt = orgsim.load_policy(a.policy)
E = orgsim._mods()["E"]
model, RECTS = build(); data = mujoco.MjData(model); idx = E.index_model(model); QA = idx.floating_base_qadr
key_cmd = np.zeros(3); S = {"track": 0, "tele": None, "snap": None, "lap_t0": None, "lap_last": None, "lap_best": None,
                             "prev_x": None, "src": "keyboard", "fell": False, "steps": 0,
                             "vx_max": 0.0, "v_max": 0.0, "vx_max_track": None}

def mu_at(x, y):
    for x0, x1, y0, y1, mu in RECTS:
        if x0 <= x <= x1 and y0 <= y <= y1: return mu
    return None

KEYS = {265: (0, .5), 264: (0, -.5), 263: (1, .25), 262: (1, -.25), 44: (2, .25), 46: (2, -.25)}
def key_cb(k):
    if k in KEYS: i, d = KEYS[k]; key_cmd[i] += d; S["src"] = "keyboard"
    elif k == 259: key_cmd[:] = 0
    elif k == 261: key_cmd[1:] = 0
    elif k == 266: S["tele"] = (S["track"] + 1) % len(TRACKS)
    elif k == 267: S["tele"] = (S["track"] - 1) % len(TRACKS)
    elif k == 268: S["tele"] = S["track"]
    np.clip(key_cmd, LO, HI, out=key_cmd); key_cmd[np.abs(key_cmd) < 1e-9] = 0

def command():
    for b in pad.pop():
        if b == B_Y: S["tele"] = (S["track"] + 1) % len(TRACKS)
        elif b == B_X: S["tele"] = (S["track"] - 1) % len(TRACKS)
        elif b == B_B: S["tele"] = S["track"]
    if pad.ok:
        f, s, w = -pad.axis(AX_FWD), -pad.axis(AX_STRAFE), -pad.axis(AX_TURN)
        if f or s or w or S["src"] == "pad":
            if f or s or w: S["src"] = "pad"
            top = min(2.0, HI[0]) if pad.bt.get(B_A) else HI[0]
            vx = top * f * abs(f) if f > 0 else -LO[0] * f * abs(f)
            c = np.array([vx, (HI[1] if s > 0 else -LO[1]) * s, (HI[2] if w > 0 else -LO[2]) * w])
            return np.clip(c, LO, HI)
    return key_cmd.copy()

def teleport(dat, k):
    dat.qpos[:] = S["snap"]; dat.qvel[:] = 0
    dat.qpos[QA + 0] = -1.5; dat.qpos[QA + 1] = TRACKS[k][1]
    mujoco.mj_forward(model, dat)
    S.update(track=k, lap_t0=None, prev_x=None, fell=False)
    key_cmd[:] = 0

# ---------------------------------------------------------------- HUD
def hud(dat, cmd):
    q = dat.qpos[QA + 3:QA + 7]; yaw = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
    vw = dat.qvel[0:2]; c, s = np.cos(yaw), np.sin(yaw); vb = (c * vw[0] + s * vw[1], -s * vw[0] + c * vw[1])
    x, y = dat.qpos[QA], dat.qpos[QA + 1]
    R = np.zeros(9); mujoco.mju_quat2Mat(R, q); tilt = np.degrees(np.arccos(np.clip(R[8], -1, 1)))
    mu = mu_at(x, y); w = float(getattr(rt.policy, "w", np.zeros(1))[0]) if hasattr(rt.policy, "w") else None
    if hasattr(rt.policy, "smode"):                      # terrain-switched file: w is the stair weight, lateral is inside base
        ws, wl = w, float(rt.policy.base.w[0])
        net = "stair" if ws > 0.99 else (f"blend stair {ws:.1f}" if ws > 0.01 else
              "lateral" if wl > 0.99 else "fast" if wl < 0.01 else f"blend lateral {wl:.1f}")
    else:
        net = "-" if w is None else ("lateral" if w > 0.99 else "hybrid" if w < 0.01 else f"blend {w:.1f}")
    t = dat.time
    lap = "-" if S["lap_t0"] is None else f"{t - S['lap_t0']:.2f} s"
    if not S["fell"] and tilt < 30 and dat.time > 0.1:  # session maxima over all tracks; tumbling/fallen frames ignored
        if vb[0] > S["vx_max"]: S["vx_max"], S["vx_max_track"] = float(vb[0]), S["track"]
        S["v_max"] = max(S["v_max"], float(np.hypot(*vw)))
    left = "\n".join(["track", "command", "speed (body)", "max speed (session)", "position", "heading", "ground friction", "active net",
                      "lap", "last / best", "tilt", "input"])
    right = "\n".join([f"{S['track']} {TRACKS[S['track']][0]}  (Y / PgUp next)",
                       f"vx {cmd[0]:+.2f}  vy {cmd[1]:+.2f}  wz {cmd[2]:+.2f}",
                       f"vx {vb[0]:+.2f}  vy {vb[1]:+.2f}  |v| {np.hypot(*vw):.2f} m/s",
                       f"vx {S['vx_max']:.2f}  |v| {S['v_max']:.2f} m/s" + ("" if S["vx_max_track"] is None else f"  (track {S['vx_max_track']})"),
                       f"x {x:6.1f} m   lane offset {y - TRACKS[S['track']][1]:+.2f} m",
                       f"{np.degrees(yaw):+.0f} deg",
                       "plane" if mu is None else f"{mu:.2f}",
                       net,
                       lap,
                       f"{'-' if S['lap_last'] is None else '%.2f s' % S['lap_last']} / {'-' if S['lap_best'] is None else '%.2f s' % S['lap_best']}",
                       f"{tilt:.0f} deg" + ("   FALLEN - press B / HOME" if S["fell"] else ""),
                       ("gamepad" if S["src"] == "pad" else "keyboard") + ("" if pad.ok else " (no pad)")])
    return left, right, x, tilt

# ---------------------------------------------------------------- loop
sim_dt = model.opt.timestep; every = max(1, int(round(0.02 / sim_dt))); cur = np.zeros(3)
def cmd_fn(t, p, y): return tuple(cur)

def tick(dat, viewer):
    global cur
    if S["snap"] is None: S["snap"] = dat.qpos.copy()
    if S["tele"] is not None: k, S["tele"] = S["tele"], None; teleport(dat, k)
    cur = command()
    left, right, x, tilt = hud(dat, cur)
    if tilt > 70: S["fell"] = True
    px = S["prev_x"]
    if px is not None and abs(dat.qpos[QA + 1] - TRACKS[S["track"]][1]) < HALF_W + 1:
        if px < 0 <= x: S["lap_t0"] = dat.time                         # crossed the start line
        if S["lap_t0"] is not None and px < FINISH[S["track"]] <= x:   # crossed the finish line
            lt = dat.time - S["lap_t0"]; S["lap_last"] = lt; S["lap_t0"] = None
            S["lap_best"] = lt if S["lap_best"] is None else min(S["lap_best"], lt)
    S["prev_x"] = x
    return left, right

if a.test:
    for k in (range(len(TRACKS)) if a.track < 0 else [a.track]):
        S["tele"] = k; cur[:] = 0; seen = {}
        def on_step(mod, dat, n=[0]):
            n[0] += 1
            if n[0] % every == 0:
                tick(dat, None); seen["x"] = dat.qpos[QA]; seen["y"] = dat.qpos[QA + 1]; seen["fell"] = S["fell"]
                wz = 0.0
                if a.test_steer:                                   # driver model: aim at a point 3 m ahead on the lane centre
                    q = dat.qpos[QA + 3:QA + 7]; yaw = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
                    off = dat.qpos[QA + 1] - TRACKS[k][1]
                    wz = float(np.clip(-1.5 * (yaw + np.arctan2(off, 3.0)), LO[2], HI[2]))
                key_cmd[:] = (a.test_vx, 0, wz) if dat.time > 1.0 else 0
                z = dat.qpos[QA + 2]; seen["z"] = max(seen.get("z", -9), z); seen["zend"] = z
                seen["offmax"] = max(seen.get("offmax", 0.0), abs(dat.qpos[QA + 1] - TRACKS[k][1]))
                if S["fell"] and "tfall" not in seen: seen["tfall"] = (dat.time, dat.qpos[QA], z)
                if dat.qpos[QA] >= FINISH[k] and "tfin" not in seen: seen["tfin"] = dat.time
            return True
        orgsim.rollout(model, data, rt, idx, [(a.test_s, 0, 0)], cmd_fn=cmd_fn, on_step=on_step, log=False)
        print(f"track {k} {TRACKS[k][0]:13s} end x {seen['x']:.1f} (finish {FINISH[k]:.1f})  y {seen['y']:.1f}  max lane offset {seen['offmax']:.2f}"
              f"  max z {seen['z']:.2f}  end z {seen['zend']:.2f}  fell {seen['fell']} {seen.get('tfall', '')}"
              f"  finished at {seen.get('tfin', '-')}  max vx (session) {S['vx_max']:.2f} m/s", flush=True)
    sys.exit()

from mujoco import viewer as mjv
if a.track > 0: S["tele"] = a.track
v = mjv.launch_passive(model, data, key_callback=key_cb)
v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING; v.cam.trackbodyid = idx.base_id; v.cam.distance = 3.5; v.cam.elevation = -20
print(__doc__, flush=True)
FONT = mujoco.mjtFont.mjFONT_NORMAL; POS = mujoco.mjtGridPos.mjGRID_TOPLEFT

def on_step(mod, dat, n=[0], t0=[None]):
    n[0] += 1
    if n[0] % every: return True
    if t0[0] is None or dat.time < 1e-9: t0[0] = time.perf_counter() - dat.time
    left, right = tick(dat, v)
    v.set_texts([(FONT, POS, left, right)])
    v.sync()
    lag = dat.time - (time.perf_counter() - t0[0])
    if lag > 0: time.sleep(lag)
    elif lag < -0.5: t0[0] = time.perf_counter() - dat.time                 # fell behind: do not sprint to catch up
    return v.is_running()

while v.is_running():
    orgsim.rollout(model, data, rt, idx, [(a.minutes * 60, 0, 0)], cmd_fn=cmd_fn, on_step=on_step, log=False)
v.close()
