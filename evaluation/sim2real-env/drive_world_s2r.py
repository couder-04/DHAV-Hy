"""Sim2real variant of the drive world (original: release drive_world + instrumented test mode). Adds --s2r PROFILE
(off|nominal|hard) and --s2r-seed N (see s2r.py); with --s2r off the results are bit-identical to the original.

Drive a policy live in the organisers' physics, in one world with several 100 m tracks side by side.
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
    6  drag strip    y = 60   300 m flat, split lines at 100 m and 200 m (top-speed runs), finish at x = 300
    7  hills         y = 70   rolling hills, crest-to-trough height growing 0.2 -> 0.8 m (up to ~12 deg),
                              with a gentle side-to-side twist on top
    8  pitch         y = 80   football pitch: grass bumps up to 1.5 cm, mounds and divots, wet patches (0.35-0.5)
    9  marble hall   y = 90   polished floor 0.30, wet spots 0.12, three 6 mm rugs at 1.1 (grip changes in one step)
   10  washboard     y = 100  corrugated road, ripples shortening 1.2 -> 0.35 m and growing 1 -> 2.5 cm deep
   11  slalom        y = 110  eight solid cones on the lane centre every 12 m: weave around them (go slowly)
   12  gusts         y = 130  five wind zones push sideways, growing 60 -> 130 N, pulsed or steady (blue +y, pink -y)
   13  ramp 15       y = 150  long 15 deg ramp (20 m along the slope, ~5.2 m up), 5 m platform, 15 deg ramp down
   14  ramp 25       y = 160  long 25 deg ramp (15 m along the slope, ~6.3 m up), 5 m platform, 25 deg ramp down
You can drive off one track and onto another; they are all in the same world.
Each finished lap prints one line "[lap] track=<k> name=<name> time=<s> vmax=<m/s>" (and "[split] ..." on the drag
strip), which the launcher (scripts/drive_gui.py) collects into its lap board.

Gamepad (Xbox-style layout; run with --js-debug to see your pad's axis / button numbers, then set --axes / --buttons):
    left stick up/down     forward / back (squared curve, full up = top speed)
    left stick left/right  strafe
    right stick left/right turn
    Y   teleport to the start line of the next track        X   previous track
    B   teleport back to the start of the current track (use after a fall)
    A   hold: slow mode (stick gives at most 2 m/s, for fine strafing)
    D-pad up     load / unload the 10 kg payload (on the base, 7 cm above its centre, as in the verification runs)
    D-pad left   push the robot to its left, 250 N for 0.1 s      D-pad right   same, to its right
    (D-pad as hat axes 6, 7 by default; --dpad buttons:U,D,L,R if your pad reports it as buttons)
Keyboard (letters are left to the viewer): arrows = vx / vy steps, , . = turn, BACKSPACE stop, DELETE zero strafe+turn,
    PAGE UP / PAGE DOWN = next / previous track, HOME = back to the start of the current track,
    INSERT or keypad 8 = payload on / off, keypad 4 / 6 = push left / right,
    END = camera mode: lock (centred on the robot, mouse sets angle and zoom) -> chase (behind it, follows its
    heading) -> off (the viewer's own camera). Start mode with --cam lock|chase|off.
Typed commands on stdin (the launcher's buttons use these): "payload", "push left", "push right".
The command is clipped to the policy's declared range from deploy.yaml, except forward speed: --vx-max (default 7.5).
"""
import argparse, json, os, struct, sys, threading, time, fcntl
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
import numpy as np, yaml

ap = argparse.ArgumentParser()
ap.add_argument("--policy", required=True)
ap.add_argument("--js", default="/dev/input/js0")
ap.add_argument("--js-debug", action="store_true", help="print raw gamepad events and exit with Ctrl+C")
ap.add_argument("--axes", default="0,1,3", help="axis numbers: strafe, forward, turn")
ap.add_argument("--buttons", default="0,1,2,3", help="button numbers: A, B, X, Y")
ap.add_argument("--bumpers", default="4,5", help="bumper button numbers: LB (hip push left), RB (hip push right)")
ap.add_argument("--dpad", default="axes:6,7", help="D-pad: 'axes:H,V' (hat axes) or 'buttons:U,D,L,R'")
ap.add_argument("--cam", default="lock", choices=["lock", "chase", "off"], help="camera mode (END cycles it live)")
ap.add_argument("--payload", action="store_true", help="start with the 10 kg payload loaded")
ap.add_argument("--minutes", type=float, default=60.0)
ap.add_argument("--vx-max", type=float, default=7.5, help="top forward command (the policy may saturate lower itself)")
ap.add_argument("--test", action="store_true", help="no viewer: build the world, drive each track briefly, print")
ap.add_argument("--test-vx", type=float, default=3.0, help="forward command used by --test")
ap.add_argument("--test-s", type=float, default=6.0, help="seconds per track in --test")
ap.add_argument("--test-steer", action="store_true", help="--test only: steer like a driver (heading + lane centre), not hands-off")
ap.add_argument("--test-events", default="", help="--test only: 'time:event,...' in sim seconds, events payload / push left / push right")
ap.add_argument("--test-jitter", type=int, default=-1, help="--test only: seed for small random start offsets (y +-5 cm, yaw +-1 deg, legs +-0.005 rad); -1 = off")
ap.add_argument("--test-cmd", default="", help="--test only: 't:vx,vy,wz;...' piecewise command from sim time t (overrides --test-vx after t)")
ap.add_argument("--test-log", default="", help="--test only: save per-policy-step log (npz) here")
ap.add_argument("--test-x0", type=float, default=0.0, help="--test only: start this far along the track (m)")
ap.add_argument("--s2r", default="off", choices=list(__import__("s2r").PROFILES), help="sim2real profile (s2r.py); also live via stdin 's2r hard 3'")
ap.add_argument("--plant", default=os.environ.get("S2R_PLANT", "p50"), choices=["p50", "legacy"],
                help="motors under a sim2real profile: p50 = measured (P50 legs, 14 N.m / 34 rad/s wheels), legacy = "
                     "deploy.yaml's linear law. Profile off always keeps deploy.yaml's law (the organisers' arithmetic)")
ap.add_argument("--s2r-seed", type=int, default=0, help="seed of the sim2real parameter sampling")
ap.add_argument("--test-noclip", action="store_true", help="--test only: do not clip the scheduled command to the deploy.yaml range (original behaviour)")
ap.add_argument("--test-stop-x", type=float, default=None, help="--test only: once the base passes this x (m), command zero for the rest of the run (100 m dash stop)")
ap.add_argument("--test-video", default="", help="--test only: record an mp4 here (offscreen, side chase camera, 50 fps, overlay)")
ap.add_argument("--test-video-size", default="1280x720", help="--test-video frame size WxH")
ap.add_argument("--track", type=int, default=-1, help="start on this track (with --test: test only this track)")
ap.add_argument("--extra-tracks", action="store_true",
                help="append sim2real_env ramps (15/25) and rand 01..10 after the 13 std tracks")
ap.add_argument("--terra", action="store_true",
                help="also append terra soft grounds (implies --extra-tracks so indices never move)")
a = ap.parse_args()
if a.terra:
    a.extra_tracks = True

# ---------------------------------------------------------------- gamepad (Linux joystick API, 8-byte events)
class Pad:
    def __init__(self, path):
        self.ax = {}; self.bt = {}; self.ok = False; self.edges = []; self.hats = []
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
            if typ == 2:
                old, new = self.ax.get(num, 0.0), val / 32767.0; self.ax[num] = new
                if not init and abs(old) < 0.5 <= abs(new): self.hats.append((num, 1 if new > 0 else -1))
            elif typ == 1:
                if val and not self.bt.get(num) and not init: self.edges.append(num)
                self.bt[num] = bool(val)
    def axis(self, n, dz=0.12):
        v = self.ax.get(n, 0.0)
        return 0.0 if abs(v) < dz else np.sign(v) * (abs(v) - dz) / (1 - dz)
    def pop(self):
        e, self.edges = self.edges, []
        return e
    def pop_hats(self):
        h, self.hats = self.hats, []
        return h

pad = Pad(a.js)
if a.js_debug:
    print("move sticks / press buttons; Ctrl+C to quit");
    while True: time.sleep(1)
AX_STRAFE, AX_FWD, AX_TURN = (int(x) for x in a.axes.split(","))
B_A, B_B, B_X, B_Y = (int(x) for x in a.buttons.split(","))
B_LB, B_RB = (int(x) for x in a.bumpers.split(","))
DPAD_KIND, _dp = a.dpad.split(":"); DPAD = [int(x) for x in _dp.split(",")]   # axes: H, V   buttons: U, D, L, R
PAYLOAD_KG, PAYLOAD_POS, PUSH_N, PUSH_S = 10.0, (0.0, 0.0, 0.07), 250.0, 0.1
EVENTS = []                                              # "payload" / "push left" / "push right" / "hip push ..."

def _stdin():                                            # typed commands (the launcher writes these)
    for line in sys.stdin:
        c = line.strip().lower()
        if c in ("payload", "push left", "push right", "camera") or c.startswith("s2r ") or c.startswith("hip push "):
            EVENTS.append(c)
threading.Thread(target=_stdin, daemon=True).start()

# ---------------------------------------------------------------- world
from copykit import orgsim
from copykit.gate_course import _bumps, field_ground
import mujoco
import track_list
import s2r_rollout as _s2r_rollout_mod

TRACKS = track_list.tracks(a.extra_tracks, a.terra)
N_BASE = len(track_list.BASE)
_N_RAND = 0
_RAND_START_IDX = N_BASE + 2                                # after ramp 15 / ramp 25
RAMPS = {13: (15.0, 20.0), 14: (25.0, 15.0)}                 # long ramp tracks: (slope deg, slope length along surface)
RAMP_MU = 0.8
SOFT_Z = 0.05
SOFT_HALF_W = 2.5
SOFT_PATCHES = []
TERRA = None
if a.extra_tracks or a.terra:
    from random_tracks import (
        N_RAND_TRACKS as _N_RAND,
        build_random_track as _build_rand_track,
    )
HALF_W = 2.0
FINISH = {k: 100.0 for k in range(len(TRACKS))}          # finish-line x per track (temple sets its own below)
FINISH[6] = 300.0
SPLITS = {6: (100.0, 200.0)}
CONES = [10.0 + 12.0 * i for i in range(8)]              # slalom cone x positions (lane centre)
CONE_R = 0.12
# gust zones: (x0, x1, direction +1 = +y, force N, period s, on s); period 0 = steady
GUSTS = [(12.0, 22.0, +1, 60.0, 1.2, 0.3), (30.0, 38.0, -1, 80.0, 1.0, 0.3), (48.0, 56.0, +1, 35.0, 0.0, 0.0),
         (70.0, 78.0, -1, 100.0, 1.5, 0.25), (86.0, 94.0, +1, 130.0, 1.2, 0.2)]   # graded: 18 -> 26 N s per pulse

def gust_force(x, y, t):
    """Sideways force (N, world y) on the base at (x, y) and time t; zero off the gust lane."""
    if abs(y - TRACKS[12][1]) > HALF_W + 1.0: return 0.0
    for x0, x1, s, f, per, on in GUSTS:
        if x0 <= x <= x1 and (per == 0.0 or (t % per) < on): return s * f
    return 0.0

def line_y(k, x):
    """Lane offset of the racing line the headless test driver follows (0 = lane centre; the slalom weaves)."""
    if k == 11 and CONES[0] - 6.0 < x < CONES[-1] + 6.0:
        return 1.0 * np.cos(np.pi * (x - CONES[0]) / 12.0)
    return 0.0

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

    rects.append((0.0, 300.0, TRACKS[6][1] - HALF_W, TRACKS[6][1] + HALF_W, 1.0))      # drag strip: the scene plane

    y = TRACKS[7][1]                                     # hills: 5 m flat, 90 m of hills, 5 m flat
    xs = np.linspace(0, 100, 1001); ys = np.linspace(0, 2 * HALF_W, 41)
    e = np.clip(np.minimum(xs - 5.0, 95.0 - xs) / 3.0, 0, 1)                          # eases in/out over 3 m
    amp = 0.2 + 0.6 * np.clip((xs - 5.0) / 70.0, 0, 1)                                # crest-to-trough height
    base = amp * (1 - np.cos(2 * np.pi * (xs - 5.0) / 12.0)) / 2
    twist = 0.12 * (1 + np.sin(2 * np.pi * xs / 17.0)[None, :] * (ys[:, None] - HALF_W) / HALF_W)
    hf.append((0.0, 100.0, y - HALF_W, y + HALF_W, e[None, :] * (base[None, :] + twist), 0.8))
    rects.append((0.0, 100.0, y - HALF_W, y + HALF_W, 0.8))

    y = TRACKS[8][1]                                     # football pitch: 10 segments of 10 m
    for i in range(10):
        H = _bumps(rng, 10.0, 2 * HALF_W, 0.015, cell=0.25, ramp=0.5 if i in (0, 9) else 0.0001)
        gx, gy = np.meshgrid(np.linspace(0, 10, H.shape[1]), np.linspace(0, 2 * HALF_W, H.shape[0]))
        for _ in range(int(rng.integers(2, 5))):         # mounds (+) and filled divots (a dip in a raised patch)
            cx, cy, r = rng.uniform(1.5, 8.5), rng.uniform(0.5, 3.5), rng.uniform(0.3, 0.6)
            H += rng.uniform(0.015, 0.04) * np.exp(-((gx - cx) ** 2 + (gy - cy) ** 2) / r ** 2)
        mu = float(rng.uniform(0.35, 0.5)) if rng.random() < 0.3 else float(rng.uniform(0.7, 0.9))
        hf.append((10.0 * i, 10.0 * (i + 1), y - HALF_W, y + HALF_W, H, mu)); rects.append((10.0 * i, 10.0 * (i + 1), y - HALF_W, y + HALF_W, mu))

    y = TRACKS[9][1]; floors = []                        # marble hall: thin floor tiles over the plane
    floors.append((0.0, 100.0, y - HALF_W, y + HALF_W, 0.001, 0.30, [0.88, 0.88, 0.86, 1]))
    for cx, cy, s in ((12.0, -0.8, 1.6), (33.0, 0.9, 2.2), (52.0, 0.0, 3.0), (78.0, -1.0, 1.8), (90.0, 1.0, 1.4)):
        floors.append((cx - s / 2, cx + s / 2, y + cy - s / 2, y + cy + s / 2, 0.0015, 0.12, [0.65, 0.8, 0.95, 1]))
    for x0 in (22.0, 45.0, 68.0):
        floors.append((x0, x0 + 3.0, y - HALF_W, y + HALF_W, 0.006, 1.1, [0.55, 0.1, 0.12, 1]))
    rects.extend((x0, x1, y0, y1, mu) for x0, x1, y0, y1, _t, mu, _c in reversed(floors))  # mu_at: first match wins

    y = TRACKS[10][1]                                    # washboard: ripple length 1.2 -> 0.35 m, depth 1 -> 2.5 cm
    xs = np.linspace(0, 100, 2001); u = np.clip((xs - 5.0) / 90.0, 0, 1)
    lam = 1.2 - 0.85 * u; depth = 0.01 + 0.015 * u
    ph = np.concatenate([[0.0], np.cumsum(2 * np.pi * np.diff(xs) / lam[1:])])
    e = np.clip(np.minimum(xs - 5.0, 95.0 - xs) / 1.0, 0, 1)
    Hw = e * depth * (1 - np.cos(ph)) / 2
    hf.append((0.0, 100.0, y - HALF_W, y + HALF_W, np.repeat(Hw[None, :], 21, axis=0), 0.8))
    rects.append((0.0, 100.0, y - HALF_W, y + HALF_W, 0.8))
    return {"hfields": hf, "boxes": boxes, "floors": floors}, rects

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

def ramp_course(y, deg, length):
    """Long ramp track: 3 m flat run-up, ramp up (deg, `length` m along the surface), 5 m platform, ramp back down,
    finish 3 m after the bottom. Returns (pieces as in temple_course, finish x)."""
    th = np.radians(deg); Lh = length * np.cos(th); h = length * np.sin(th); d = 0.05; P = []
    x0 = 3.0                                                # up slab: top surface (x0, 0) -> (x0 + Lh, h)
    P.append((x0 + Lh / 2 + d * np.sin(th), y, h / 2 - d * np.cos(th), length / 2, HALF_W, d, -th, 0.0))
    x1 = x0 + Lh; x2 = x1 + 5.0                             # platform
    P.append(((x1 + x2) / 2, y, h / 2, (x2 - x1) / 2, HALF_W, h / 2, 0.0, 0.0))
    P.append((x2 + Lh / 2 - d * np.sin(th), y, h / 2 - d * np.cos(th), length / 2, HALF_W, d, th, 0.0))  # down slab
    return P, x2 + Lh + 3.0

def soft_patches():
    """Soft-terrain patches for terra tracks (indices 25..29 at y 280..320)."""
    from terra import SoftPatch
    P = []
    base = N_BASE + len(track_list.EXTRA)                   # 25 when EXTRA present
    for k, preset in ((base, "firm_turf"), (base + 1, "wet_grass"), (base + 2, "dry_sand"), (base + 3, "mud")):
        y = TRACKS[k][1]
        P.append(SoftPatch(-4.0, 104.0, y - SOFT_HALF_W, y + SOFT_HALF_W, preset, SOFT_Z))
    y = TRACKS[base + 4][1]
    mixed = [(-4.0, 15.0, "firm_turf"), (15.0, 30.0, "wet_grass"), (30.0, 45.0, "dry_sand"),
             (45.0, 58.0, "foam"), (58.0, 72.0, "mud"), (72.0, 85.0, "marble"), (85.0, 104.0, "firm_turf")]
    for x0, x1, preset in mixed:
        P.append(SoftPatch(x0, x1, y - SOFT_HALF_W, y + SOFT_HALF_W, preset, SOFT_Z))
    return P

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
    for i, (x0, x1, y0, y1, top, mu, rgba) in enumerate(ground["floors"]):                 # marble hall tiles and rugs
        g = wb.add_geom(name=f"floor{i}", type=mj.mjtGeom.mjGEOM_BOX, pos=[(x0 + x1) / 2, (y0 + y1) / 2, top / 2],
                        size=[(x1 - x0) / 2, (y1 - y0) / 2, top / 2])
        g.friction = [float(mu), 0.02, 0.01]; g.condim = 6; g.priority = 2; colors[g.name] = rgba
    for i, cx in enumerate(CONES):                                                           # slalom cones (solid)
        g = wb.add_geom(name=f"cone{i}", type=mj.mjtGeom.mjGEOM_CYLINDER, pos=[cx, TRACKS[11][1], 0.35], size=[CONE_R, 0.35, 0])
        g.friction = [0.8, 0.02, 0.01]; g.condim = 6; g.priority = 2; colors[g.name] = [1.0, 0.45, 0.05, 1]
        g = wb.add_geom(name=f"conestripe{i}", type=mj.mjtGeom.mjGEOM_CYLINDER, pos=[cx, TRACKS[11][1], 0.55], size=[CONE_R + 0.005, 0.05, 0])
        g.contype = 0; g.conaffinity = 0; colors[g.name] = [1, 1, 1, 1]
    for i, (x0, x1, s, f, per, on) in enumerate(GUSTS):                                      # wind zones (visual only)
        g = wb.add_geom(name=f"gust{i}", type=mj.mjtGeom.mjGEOM_BOX, pos=[(x0 + x1) / 2, TRACKS[12][1], 0.004],
                        size=[(x1 - x0) / 2, HALF_W, 0.002])
        g.contype = 0; g.conaffinity = 0; colors[g.name] = [0.3, 0.6, 1.0, 0.55] if s > 0 else [1.0, 0.4, 0.75, 0.55]
        for j in range(3):                                                                   # arrows pointing downwind
            ax = x0 + (x1 - x0) * (j + 1) / 4
            g = wb.add_geom(name=f"gustarrow{i}_{j}", type=mj.mjtGeom.mjGEOM_BOX, pos=[ax, TRACKS[12][1] - s * (HALF_W + 0.6), 0.01],
                            size=[0.08, 0.5, 0.004])
            g.contype = 0; g.conaffinity = 0; colors[g.name] = colors[f"gust{i}"][:3] + [1]
            g = wb.add_geom(name=f"gusttip{i}_{j}", type=mj.mjtGeom.mjGEOM_BOX, pos=[ax, TRACKS[12][1] - s * (HALF_W + 0.1), 0.01],
                            size=[0.18, 0.12, 0.004], quat=[np.cos(np.pi / 8), 0, 0, np.sin(np.pi / 8)])
            g.contype = 0; g.conaffinity = 0; colors[g.name] = colors[f"gust{i}"][:3] + [1]
    for k, xs in SPLITS.items():                                                             # split lines (yellow)
        for j, x in enumerate(xs):
            g = wb.add_geom(name=f"split{k}_{j}", type=mj.mjtGeom.mjGEOM_BOX, pos=[x, TRACKS[k][1], 0.07], size=[0.05, HALF_W, 0.002])
            g.contype = 0; g.conaffinity = 0; colors[g.name] = [1, 0.85, 0.1, 1]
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
    if a.extra_tracks or a.terra:
        for k, (deg, length) in RAMPS.items():                # long ramp tracks
            rp, FINISH[k] = ramp_course(TRACKS[k][1], deg, length)
            rects.append((0.0, FINISH[k], TRACKS[k][1] - HALF_W, TRACKS[k][1] + HALF_W, RAMP_MU))
            for i, (cx, cy, cz, hx, hy, hz, pitch, _r) in enumerate(rp):
                g = wb.add_geom(name=f"rp{k}_{i}", type=mj.mjtGeom.mjGEOM_BOX, pos=[cx, cy, cz], size=[hx, hy, hz],
                                quat=[np.cos(pitch / 2), 0, np.sin(pitch / 2), 0])
                g.friction = [RAMP_MU, 0.02, 0.01]; g.condim = 6; g.priority = 2
                colors[g.name] = [0.5, 0.52, 0.58, 1] if i % 2 else [0.42, 0.44, 0.5, 1]
        for ri in range(_N_RAND):                             # 10 unseen procedural random tracks (rand 01 .. rand 10)
            rk = _RAND_START_IDX + ri
            r_hf, r_boxes, r_rects, r_fx, _segs, _sum = _build_rand_track(ri, y=TRACKS[rk][1], half_w=HALF_W)
            FINISH[rk] = r_fx
            rects.extend(r_rects)
            for j, (x0, x1, y0, y1, H, mu) in enumerate(r_hf):
                H = np.asarray(H, dtype=np.float64); top = max(float(H.max()), 1e-4)
                h = spec.add_hfield(name=f"rhf{ri}_{j}", size=[(x1 - x0) / 2, (y1 - y0) / 2, top, 0.01], nrow=H.shape[0],
                                    ncol=H.shape[1], userdata=(H / top).ravel().tolist())
                g = wb.add_geom(name=f"rhfield{ri}_{j}", type=mj.mjtGeom.mjGEOM_HFIELD, hfieldname=h.name,
                                pos=[(x0 + x1) / 2, (y0 + y1) / 2, 0.0005])
                g.friction = [float(mu), 0.02, 0.01]; g.condim = 6; g.priority = 2; colors[g.name] = mu_color(mu)
            for j, (cx, cy, cz, hx, hy, hz, pitch, roll, mu) in enumerate(r_boxes):
                qp = np.array([np.cos(pitch / 2), 0, np.sin(pitch / 2), 0])
                qr = np.array([np.cos(roll / 2), np.sin(roll / 2), 0, 0])
                q = np.zeros(4); mujoco.mju_mulQuat(q, qp, qr)
                g = wb.add_geom(name=f"rbox{ri}_{j}", type=mj.mjtGeom.mjGEOM_BOX, pos=[cx, cy, cz], size=[hx, hy, hz], quat=q.tolist())
                g.friction = [float(mu), 0.02, 0.01]; g.condim = 6; g.priority = 2
                colors[g.name] = [0.52, 0.50, 0.58, 1] if j % 2 else [0.44, 0.42, 0.50, 1]
    for k, (name, y) in enumerate(TRACKS):               # visual only: start (white), finish (red), lane edges
        z_mark = (SOFT_Z + 0.004) if (a.terra and k >= N_BASE + len(track_list.EXTRA)) else 0.07
        for nm, x, rgba in (("start", 0.0, [1, 1, 1, 1]), ("finish", FINISH[k], [0.9, 0.1, 0.1, 1])):
            g = wb.add_geom(name=f"{nm}{k}", type=mj.mjtGeom.mjGEOM_BOX, pos=[x, y, z_mark], size=[0.05, HALF_W, 0.002])
            g.contype = 0; g.conaffinity = 0; colors[g.name] = rgba
        for s in (-1, 1):
            g = wb.add_geom(name=f"edge{k}{s}", type=mj.mjtGeom.mjGEOM_BOX, pos=[FINISH[k] / 2, y + s * HALF_W, z_mark], size=[FINISH[k] / 2, 0.03, 0.002])
            g.contype = 0; g.conaffinity = 0; colors[g.name] = [1, 0.85, 0.1, 1]
    pb = spec.body("base").add_body(name="drive_payload", pos=list(PAYLOAD_POS))       # 10 kg payload, toggled at run time
    g = pb.add_geom(name="drive_payload_geom", type=mj.mjtGeom.mjGEOM_BOX, size=[0.10, 0.08, 0.05], contype=0, conaffinity=0)
    g.mass = PAYLOAD_KG; colors[g.name] = [0.95, 0.45, 0.1, 1]
    if a.terra:
        from terra import PRESETS
        for i, sp in enumerate(SOFT_PATCHES):
            pre = PRESETS[sp.preset]
            cx, cy = (sp.x0 + sp.x1) / 2.0, (sp.y0 + sp.y1) / 2.0
            hx, hy = (sp.x1 - sp.x0) / 2.0, (sp.y1 - sp.y0) / 2.0
            hz = sp.z_surf / 2.0
            g = wb.add_geom(name=f"softpatch{i}", type=mj.mjtGeom.mjGEOM_BOX, pos=[cx, cy, hz], size=[hx, hy, hz])
            if pre.rigid:
                mu_r = float(pre.mu_surf) if pre.mu_surf is not None else 0.15
                g.friction = [mu_r, 0.005, 0.0005]; g.condim = 6; g.priority = 2
                colors[g.name] = list(pre.rgba)
                ramp_len = 0.30; th = np.arctan2(sp.z_surf, ramp_len); d = 0.015
                L_slab = np.hypot(ramp_len, sp.z_surf)
                for side, rx0, sign in (("in", sp.x0 - ramp_len, +1.0), ("out", sp.x1, -1.0)):
                    xm = rx0 + ramp_len / 2.0; zm = sp.z_surf / 2.0
                    nx, nz = (-sign * np.sin(th), np.cos(th))
                    pitch = -sign * th
                    rg = wb.add_geom(name=f"softramp{i}_{side}", type=mj.mjtGeom.mjGEOM_BOX,
                                     pos=[xm - d * nx, cy, zm - d * nz], size=[L_slab / 2.0, hy, d],
                                     quat=[np.cos(pitch / 2.0), 0.0, np.sin(pitch / 2.0), 0.0])
                    rg.friction = [mu_r, 0.005, 0.0005]; rg.condim = 6; rg.priority = 2
                    colors[rg.name] = list(pre.rgba)
            else:
                g.contype = 0; g.conaffinity = 0
                rgba = list(pre.rgba); rgba[3] = 0.90
                colors[g.name] = rgba
    model = spec.compile()
    for n, c in colors.items(): model.geom_rgba[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n)] = c
    return model, rects

# ---------------------------------------------------------------- policy + state
tw = yaml.safe_load(open(Path(a.policy).parent / "deploy.yaml"))["twist_command"]
LO = np.array([tw["lin_vel_x"][0], tw["lin_vel_y"][0], tw["ang_vel_z"][0]]); HI = np.array([a.vx_max, tw["lin_vel_y"][1], tw["ang_vel_z"][1]])
rt = orgsim.load_policy(a.policy)
# test-mode probe: scalar router / gear state buffers of a stateful exported policy (".w" weights, gear target, roughness, mode)
PROBE_SUF = ("w", "gear_tgt", "r_peak", "mode", "hold", "w_sp", "w_st", "w_lat", "st_mode", "heavy")
try:
    PROBE = [(n, b) for n, b in rt.policy.named_buffers() if b.numel() == 1 and n.split(".")[-1] in PROBE_SUF]
except Exception:
    PROBE = []
PROBE_LOG = []
from s2r import S2R
from s2r_rollout import rollout as rollout_s2r
S2 = S2R(a.s2r, a.s2r_seed)
E = orgsim._mods()["E"]
if a.terra:
    SOFT_PATCHES[:] = soft_patches()
model, RECTS = build(); data = mujoco.MjData(model); idx = E.index_model(model); QA = idx.floating_base_qadr
QD = int(model.jnt_dofadr[[j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE][0]])
PB = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "drive_payload")
PG = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "drive_payload_geom")
# the robot's bodies. The model is compiled with the payload loaded, so body_subtreemass counts its 10 kg even when it
# is switched off: the mass a run had is the sum of body_mass, which set_payload changes
ROBOT_BODIES = np.flatnonzero(model.body_rootid == model.body_rootid[idx.base_id])
_s2r_rollout_mod.PLANT = a.plant
PB_MASS, PB_INERTIA = float(model.body_mass[PB]), model.body_inertia[PB].copy()

WHEEL_G = [next(g for g in range(model.ngeom) if model.geom_bodyid[g] == int(model.jnt_bodyid[int(model.actuator_trnid[i_, 0])]) and model.geom_contype[g])
           for i_ in range(3, model.nu, 4)]
WORLD_G = model.geom_bodyid == 0
_ROBOT_ROOT = int(model.body_rootid[idx.base_id])
ROBOT_G = (model.body_rootid[model.geom_bodyid] == _ROBOT_ROOT) & (model.geom_bodyid != 0)    # every robot geom
SELF_F = [0.0, 0]
SELF_DEBUG = os.environ.get("S2R_SELF_DEBUG", "0") == "1"
_TRACE = [float(v_) for v_ in os.environ["S2R_TRACE"].split(",")] if os.environ.get("S2R_TRACE") else None
_DBG_QA = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{l_}_{k_}_joint")]) for l_ in ("FL", "FR", "RL", "RR") for k_ in ("thigh", "calf")]                                       # max robot-robot contact normal force (N) over the step, contact count
WHEEL_B = [int(model.geom_bodyid[g]) for g in WHEEL_G]
if a.terra:
    from terra import TerraEngine
    TERRA = TerraEngine(model, WHEEL_G, SOFT_PATCHES, n_arc=12, ref_body_id=idx.base_id)
    TERRA.attach()
    _s2r_rollout_mod.POST_STEP.append(TERRA.post_step)
ACC = {"n": 0, "c": np.zeros(4), "f": np.zeros(4)}
SC = {"n": 0, "f": 0.0, "pairs": {}, "total": 0, "first_t": None}
_f6 = np.zeros(6)
def contact_accumulate(dat):
    """Called every physics step: count steps with each wheel touching a world geom, and sum its normal force."""
    ACC["n"] += 1
    if _TRACE and _TRACE[0] <= dat.time <= _TRACE[1]:
        _rl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "RL_calf_joint")
        _qa, _da = int(model.jnt_qposadr[_rl]), int(model.jnt_dofadr[_rl])
        _wf = 0.0
        for _k in range(dat.ncon):
            _c = dat.contact[_k]
            if WHEEL_G[2] in (_c.geom1, _c.geom2):
                mujoco.mj_contactForce(model, dat, _k, _f6); _wf += float(_f6[0])
        with open(os.environ.get("S2R_SELF_DEBUG_FILE", "/dev/null") + ".trace", "a") as _fh:
            _fh.write(f"t {dat.time:.4f} z {dat.qpos[2]:.3f} vz {dat.qvel[2]:+.2f} RLth {dat.qpos[_qa-1]:.2f} RLca {dat.qpos[_qa]:.3f} dq {dat.qvel[_da]:+.1f} "
                      f"tau {dat.actuator_force[10]:+.1f} ctrl {dat.ctrl[10]:+.1f} RLwheelN {_wf:.0f} ncon {dat.ncon}\n")
    n = dat.ncon
    if n == 0: return
    g1 = dat.contact.geom1[:n]; g2 = dat.contact.geom2[:n]
    sc = np.nonzero(ROBOT_G[g1] & ROBOT_G[g2])[0]          # self-collision: both geoms on the robot
    for i in sc:
        mujoco.mj_contactForce(model, dat, int(i), _f6); SELF_F[0] = max(SELF_F[0], float(_f6[0])); SELF_F[1] += 1
        if SELF_DEBUG:
            nm = lambda g: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[g]))
            _ln = f"[self] t={dat.time:.3f} {nm(g1[i])} <-> {nm(g2[i])} {_f6[0]:.0f} N dist {dat.contact.dist[i]*1000:.1f} mm q " + " ".join(f"{dat.qpos[a_]:.2f}" for a_ in _DBG_QA)
            _df = os.environ.get("S2R_SELF_DEBUG_FILE")
            if _df:
                with open(_df, "a") as _fh: _fh.write(_ln + "\n")
            elif _f6[0] > 50.0: print(_ln, flush=True)
    selfcol_accumulate(dat, g1, g2)
    for w, g in enumerate(WHEEL_G):
        idxs = np.nonzero(((g1 == g) & WORLD_G[g2]) | ((g2 == g) & WORLD_G[g1]))[0]
        if len(idxs):
            ACC["c"][w] += 1.0
            for i in idxs:
                mujoco.mj_contactForce(model, dat, int(i), _f6); ACC["f"][w] += _f6[0]
def wheel_contacts(dat):
    """Per wheel (FL FR RL RR) over the policy step just ended: fraction of the physics substeps in contact (4), mean normal
    force N (4, summed over contacts, averaged over all substeps), wheel-centre clearance above the ground below it, m (4)."""
    k = max(ACC["n"], 1)
    fr, fo = ACC["c"] / k, ACC["f"] / k
    ACC["n"] = 0; ACC["c"][:] = 0; ACC["f"][:] = 0
    sf, sn = SELF_F; SELF_F[0] = 0.0; SELF_F[1] = 0
    hh = []
    gid = np.zeros(1, dtype=np.int32); vec = np.array([0.0, 0.0, -1.0])
    for w, b in enumerate(WHEEL_B):
        d = mujoco.mj_ray(model, dat, dat.xpos[b].copy(), vec, None, 1, b, gid)
        hh.append(d - float(idx.wheel_radius) if d >= 0 else -1.0)
    return list(fr) + list(fo) + hh + [sf, float(sn)]
def selfcol_accumulate(dat, g1, g2):
    """Robot-on-robot contacts in this physics step: the organisers fail a run on one. Any contact between two
    non-world bodies counts: the model already drops the parent-child pairs allowed to touch, and the payload box
    has no collision."""
    b1 = model.geom_bodyid[g1]; b2 = model.geom_bodyid[g2]
    hit = np.nonzero((b1 != 0) & (b2 != 0) & (b1 != b2))[0]
    if not len(hit): return
    SC["n"] += 1; SC["total"] += 1
    if SC["first_t"] is None: SC["first_t"] = float(dat.time)
    for i in hit:
        mujoco.mj_contactForce(model, dat, int(i), _f6); f = abs(float(_f6[0]))
        SC["f"] = max(SC["f"], f)
        key = " / ".join(sorted(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(b)) or f"body{b}" for b in (b1[i], b2[i])))
        p = SC["pairs"].setdefault(key, [0, 0.0]); p[0] += 1; p[1] = max(p[1], f)
def selfcol_step():
    """Over the policy step just ended: physics substeps with a self-contact, peak normal force N."""
    out = [SC["n"], SC["f"]]
    SC["n"] = 0; SC["f"] = 0.0
    return out

def set_payload(on):
    """Load (True) or unload the payload: the welded box keeps its place, only its mass, inertia and colour change."""
    model.body_mass[PB] = PB_MASS if on else 0.0
    model.body_inertia[PB] = PB_INERTIA if on else 0.0
    model.geom_rgba[PG, 3] = 1.0 if on else 0.0
    S["payload"] = on
    print(f"[payload] {'on' if on else 'off'} kg={PAYLOAD_KG if on else 0:g}", flush=True)
key_cmd = np.zeros(3); S = {"track": 0, "tele": None, "snap": None, "lap_t0": None, "lap_last": None, "lap_best": None,
                             "prev_x": None, "src": "keyboard", "fell": False, "steps": 0,
                             "vx_max": 0.0, "v_max": 0.0, "vx_max_track": None, "lap_vmax": 0.0, "splits": [],
                             "gust": 0.0, "cam": a.cam, "payload": False, "push_until": -1.0, "push_dir": 0, "push_hip": False, "push_n": PUSH_N}
set_payload(a.payload)                                   # the model is built loaded; start as asked

def mu_at(x, y):
    for x0, x1, y0, y1, mu in RECTS:
        if x0 <= x <= x1 and y0 <= y <= y1: return mu
    return None

KEYS = {265: (0, .5), 264: (0, -.5), 263: (1, .25), 262: (1, -.25), 44: (2, .25), 46: (2, -.25)}
def key_cb(k):
    if k == 269: EVENTS.append("camera")                  # END
    elif k in (260, 328): EVENTS.append("payload")       # INSERT, keypad 8
    elif k == 324: EVENTS.append("push left")            # keypad 4
    elif k == 326: EVENTS.append("push right")           # keypad 6
    elif k in KEYS: i, d = KEYS[k]; key_cmd[i] += d; S["src"] = "keyboard"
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
        elif b == B_LB: EVENTS.append("hip push left 250")
        elif b == B_RB: EVENTS.append("hip push right 250")
        elif DPAD_KIND == "buttons" and b == DPAD[0]: EVENTS.append("payload")
        elif DPAD_KIND == "buttons" and b == DPAD[2]: EVENTS.append("push left")
        elif DPAD_KIND == "buttons" and b == DPAD[3]: EVENTS.append("push right")
    for num, sgn in pad.pop_hats():                      # hat axes: negative = up / left
        if DPAD_KIND != "axes": continue
        if num == DPAD[1] and sgn < 0: EVENTS.append("payload")
        elif num == DPAD[0]: EVENTS.append("push left" if sgn < 0 else "push right")
    if pad.ok:
        f, s, w = -pad.axis(AX_FWD), -pad.axis(AX_STRAFE), -pad.axis(AX_TURN)
        if f or s or w or S["src"] == "pad":
            if f or s or w: S["src"] = "pad"
            top = min(2.0, HI[0]) if pad.bt.get(B_A) else HI[0]
            vx = top * f * abs(f) if f > 0 else -LO[0] * f * abs(f)
            c = np.array([vx, (HI[1] if s > 0 else -LO[1]) * s, (HI[2] if w > 0 else -LO[2]) * w])
            return np.clip(c, LO, HI)
    return key_cmd.copy()

X0 = [0.0]
def teleport(dat, k):
    dat.qpos[:] = S["snap"]; dat.qvel[:] = 0
    dat.qpos[QA + 0] = -1.5 + X0[0]; dat.qpos[QA + 1] = TRACKS[k][1]
    if a.test and a.test_jitter >= 0:                    # reproducible start spread for repeated headless tests
        rng = np.random.default_rng(a.test_jitter); dat.qpos[QA + 1] += rng.uniform(-0.05, 0.05)
        h = np.radians(rng.uniform(-1.0, 1.0)) / 2; dat.qpos[QA + 3:QA + 7] = [np.cos(h), 0.0, 0.0, np.sin(h)]
        for i, qi in enumerate(idx.qpos_idx):
            if i % 4 != 3: dat.qpos[qi] += rng.uniform(-0.005, 0.005)
    dat.qfrc_applied[QD:QD + 3] = 0.0
    if not a.test:                                       # live: every restart is a new sim2real episode (test: the rollout start is)
        S2.begin_episode(model, idx, rt, dat.time, sim_dt, every); print(f"[s2r] {S2.describe()}", flush=True)
    mujoco.mj_forward(model, dat)
    if TERRA is not None:
        TERRA.reset(float(dat.qpos[QA + 0]), float(dat.qpos[QA + 1]))
    S.update(track=k, lap_t0=None, prev_x=None, fell=False, splits=[], gust=0.0, push_until=-1.0)
    key_cmd[:] = 0

# ---------------------------------------------------------------- HUD
torch_zero = np.zeros(1)
def hud(dat, cmd):
    q = dat.qpos[QA + 3:QA + 7]; yaw = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
    vw = dat.qvel[0:2]; c, s = np.cos(yaw), np.sin(yaw); vb = (c * vw[0] + s * vw[1], -s * vw[0] + c * vw[1])
    x, y = dat.qpos[QA], dat.qpos[QA + 1]
    R = np.zeros(9); mujoco.mju_quat2Mat(R, q); tilt = np.degrees(np.arccos(np.clip(R[8], -1, 1)))
    mu = mu_at(x, y); w = float(getattr(rt.policy, "w", np.zeros(1))[0]) if hasattr(rt.policy, "w") else None
    if hasattr(rt.policy, "w_sp") and hasattr(rt.policy, "w_st"):   # unified composite: sprint / stair / lateral weights
        P_ = rt.policy; ws_, wt_, wl_ = float(P_.w_sp[0]), float(P_.w_st[0]), float(P_.w_lat[0])
        net = ("stair" if float(P_.st_mode[0]) > 0.5 else "walk") if wt_ > 0.5 else ("sprint" if ws_ > 0.5 else
              "lateral" if wl_ > 0.5 else "base")
        if 0.05 < max(ws_, wt_, wl_) < 0.95: net += " (blending)"
        if float(getattr(P_, "w_hold", torch_zero)[0]) > 0.5: net += ", wheels held"
    elif hasattr(rt.policy, "smode"):                      # terrain-switched file: w is the stair weight, lateral is inside base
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
        if S["lap_t0"] is not None: S["lap_vmax"] = max(S["lap_vmax"], float(vb[0]))
    k = S["track"]; extra_l, extra_r = [], []
    if k in SPLITS:
        extra_l.append("splits"); extra_r.append("  ".join(f"{int(xs)} m {ts:.2f} s" for xs, ts in S["splits"]) or "-")
    if k == 12:
        extra_l.append("wind"); extra_r.append("calm" if S["gust"] == 0 else f"{S['gust']:+.0f} N sideways")
    extra_l.append("payload"); extra_r.append(f"{PAYLOAD_KG:g} kg on (D-pad up / INSERT to unload)" if S["payload"] else "none (D-pad up / INSERT to load)")
    if dat.time < S["push_until"]:
        extra_l.append("push"); extra_r.append(f"{PUSH_N:.0f} N to the {'left' if S['push_dir'] > 0 else 'right'}")
    left = "\n".join(["track", "command", "speed (body)", "max speed (session)", "position", "heading", "ground friction", "active net",
                      "lap", "last / best", *extra_l, "sim2real", "tilt", "input"])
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
                       *extra_r,
                       S2.hud(),
                       f"{tilt:.0f} deg" + ("   FALLEN - press B / HOME" if S["fell"] else ""),
                       ("gamepad" if S["src"] == "pad" else "keyboard") + ("" if pad.ok else " (no pad)") + f"   camera {S['cam']} (END)"])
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
    if tilt > 70:
        if not S["fell"]: print(f"[fall] track={S['track']} name={TRACKS[S['track']][0]} x={x:.1f}", flush=True)
        S["fell"] = True
    while EVENTS:
        ev = EVENTS.pop(0)
        if ev == "camera":
            S["cam"] = {"lock": "chase", "chase": "off", "off": "lock"}[S["cam"]]; print(f"[camera] {S['cam']}", flush=True)
        elif ev == "payload": set_payload(not S["payload"])
        elif ev.startswith("s2r "):                                  # "s2r hard 3": new profile + seed, restart the current track
            p_ = ev.split()
            try: S2.set_profile(p_[1], int(p_[2]) if len(p_) > 2 else 0); S["tele"] = S["track"]
            except ValueError as e_: print(f"[s2r] {e_}", flush=True)
        else:                                                        # robot-frame push, 0.1 s = 5 policy steps of 20 ms
            toks = ev.split()
            is_hip = ev.startswith("hip push")
            S["push_hip"] = is_hip
            S["push_dir"] = 1 if "left" in toks else -1
            S["push_n"] = float(toks[-1]) if toks and toks[-1].replace(".", "", 1).isdigit() else PUSH_N
            S["push_until"] = dat.time + PUSH_S - 1e-6
            kind_p = "hip push" if is_hip else "push"
            print(f"[push] {kind_p} {'left' if S['push_dir'] > 0 else 'right'} N={S['push_n']:.0f} s={PUSH_S:g} x={x:.1f}", flush=True)
    q = dat.qpos[QA + 3:QA + 7]; yaw = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
    push = S["push_n"] * S["push_dir"] if dat.time < S["push_until"] else 0.0       # along the robot's left (+y body)
    S["gust"] = gust_force(x, dat.qpos[QA + 1], dat.time)            # wind on the gust track (world y, at the base)
    dat.qfrc_applied[QD + 0] = -np.sin(yaw) * push                   # world-frame force on the free joint (the base)
    dat.qfrc_applied[QD + 1] = S["gust"] + np.cos(yaw) * push
    if S["push_hip"] and push != 0.0:
        # Off-center front-hip hit (MK9 HIP_SITES: [0.224, +-0.10, 0.012] in body frame) -> body-frame roll & yaw torque
        r_hip = np.array([0.224, -0.10 * S["push_dir"], 0.012])
        tau_b = np.cross(r_hip, np.array([0.0, push, 0.0]))
        dat.qfrc_applied[QD + 3:QD + 6] = tau_b
    else:
        dat.qfrc_applied[QD + 3:QD + 6] = 0.0
    k = S["track"]; px = S["prev_x"]
    if px is not None and abs(dat.qpos[QA + 1] - TRACKS[k][1]) < HALF_W + 1:
        if px < 0 <= x: S.update(lap_t0=dat.time, lap_vmax=0.0, splits=[])   # crossed the start line
        if S["lap_t0"] is not None and not S["fell"]:
            for xs in SPLITS.get(k, ()):
                if px < xs <= x:
                    S["splits"].append((xs, dat.time - S["lap_t0"]))
                    print(f"[split] track={k} name={TRACKS[k][0]} at={xs:.0f} time={dat.time - S['lap_t0']:.3f}", flush=True)
            if px < FINISH[k] <= x:                                    # crossed the finish line
                lt = dat.time - S["lap_t0"]; S["lap_last"] = lt; S["lap_t0"] = None
                S["lap_best"] = lt if S["lap_best"] is None else min(S["lap_best"], lt)
                print(f"[lap] track={k} name={TRACKS[k][0]} time={lt:.3f} vmax={S['lap_vmax']:.2f} kg={PAYLOAD_KG if S['payload'] else 0:g}", flush=True)
    S["prev_x"] = x
    return left, right

if a.test:
    for k in (range(len(TRACKS)) if a.track < 0 else [a.track]):
        S["tele"] = k; cur[:] = 0; seen = {}
        sched = sorted((float(t), e.strip()) for t, e in (x.split(":", 1) for x in a.test_events.split(",") if x.strip()))
        eff = []                                         # leg actuator effort per policy step (shows the payload's load)
        def on_step(mod, dat, n=[0]):
            n[0] += 1
            contact_accumulate(dat)
            if n[0] % every == 0:
                while sched and dat.time >= sched[0][0]:
                    t_ev, ev = sched.pop(0); w = eff[-50:]
                    print(f"[test] t={dat.time:.2f} {ev}: last 1 s mean |leg torque| {np.mean(w) if w else 0:.2f} N m, "
                          f"lane offset {dat.qpos[QA + 1] - TRACKS[k][1]:+.2f} m, z {dat.qpos[QA + 2]:.3f}", flush=True)
                    EVENTS.append(ev)
                eff.append(float(np.mean(np.abs(dat.actuator_force[[i for i in range(model.nu) if i % 4 != 3]]))))
                tick(dat, None); seen["x"] = dat.qpos[QA]; seen["y"] = dat.qpos[QA + 1]; seen["fell"] = S["fell"]
                wz = 0.0
                if a.test_steer:                                   # driver model: aim at a point 3 m ahead on the lane centre
                    q = dat.qpos[QA + 3:QA + 7]; yaw = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
                    off = dat.qpos[QA + 1] - TRACKS[k][1] - line_y(k, dat.qpos[QA] + 3.0)
                    wz = float(np.clip(-1.5 * (yaw + np.arctan2(off, 3.0)), LO[2], HI[2]))
                c3 = (a.test_vx, 0.0, None) if dat.time > 1.0 else (0.0, 0.0, None)
                for t_c, cc in CMDS:
                    if dat.time >= t_c: c3 = cc
                if a.test_stop_x is not None and (seen.get("stopped") or dat.qpos[QA] >= a.test_stop_x):
                    seen["stopped"] = True; c3 = (0.0, 0.0, 0.0)
                key_cmd[:] = (c3[0], c3[1], wz if c3[2] is None else c3[2])
                if not a.test_noclip: np.clip(key_cmd, LO, HI, out=key_cmd)          # as the GUI's key handler does
                if a.test_log:
                    q = dat.qpos[QA + 3:QA + 7]; R = np.zeros(9); mujoco.mju_quat2Mat(R, q); R = R.reshape(3, 3)
                    rpy = (np.arctan2(R[2, 1], R[2, 2]), -np.arcsin(np.clip(R[2, 0], -1, 1)), np.arctan2(R[1, 0], R[0, 0]))
                    vb = R.T @ dat.qvel[QD:QD + 3]; wb = dat.qvel[QD + 3:QD + 6]
                    tau = dat.actuator_force.copy(); dq = np.array([dat.qvel[d_] for d_ in ADOF])
                    PROBE_LOG.append([float(t_.item()) for _n, t_ in PROBE])
                    SCLOG.append(selfcol_step())
                    MASS.append(float(model.body_mass[ROBOT_BODIES].sum()))
                    LOGR.append(np.concatenate(([dat.time, S['fell']], dat.qpos[QA:QA + 3], rpy, vb, wb, key_cmd, tau, dq, [S['gust'] + (PUSH_N * S['push_dir'] if dat.time < S['push_until'] else 0.0)], wheel_contacts(dat))))
                if VID is not None: vframe(dat)
                z = dat.qpos[QA + 2]; seen["z"] = max(seen.get("z", -9), z); seen["zend"] = z
                seen["offmax"] = max(seen.get("offmax", 0.0), abs(dat.qpos[QA + 1] - TRACKS[k][1]))
                if S["fell"] and "tfall" not in seen: seen["tfall"] = (dat.time, dat.qpos[QA], z)
                if dat.qpos[QA] >= FINISH[k] and "tfin" not in seen: seen["tfin"] = dat.time
            return True
        CMDS = []
        for seg in [x for x in a.test_cmd.split(';') if x.strip()]:
            t_c, v_c = seg.split(':'); v_c = [float(u) for u in v_c.split(',')]
            CMDS.append((float(t_c), (v_c[0], v_c[1] if len(v_c) > 1 else 0.0, v_c[2] if len(v_c) > 2 else None)))
        ADOF = [int(model.jnt_dofadr[model.actuator_trnid[i_, 0]]) for i_ in range(model.nu)]; LOGR = []; SCLOG = []; MASS = []
        SC.update(n=0, f=0.0, pairs={}, total=0, first_t=None)
        VID = None
        if a.test_video:
            import imageio
            from PIL import Image, ImageDraw, ImageFont
            vw, vh = (int(v_) for v_ in a.test_video_size.split("x"))
            model.vis.global_.offwidth = max(model.vis.global_.offwidth, vw); model.vis.global_.offheight = max(model.vis.global_.offheight, vh)
            REND = mujoco.Renderer(model, height=vh, width=vw)
            VCAM = mujoco.MjvCamera(); VCAM.type = mujoco.mjtCamera.mjCAMERA_FREE; VCAM.distance = 3.2; VCAM.elevation = -12.0; VCAM.azimuth = 90.0
            VID = imageio.get_writer(a.test_video, fps=50, codec="libx264", quality=8, macro_block_size=8)
            try: VFONT = ImageFont.truetype("DejaVuSansMono.ttf", 22)
            except OSError: VFONT = ImageFont.load_default()
            VSELF = [0]
            def vframe(dat):
                VCAM.lookat[:] = dat.xpos[idx.base_id]
                REND.update_scene(dat, camera=VCAM); img = Image.fromarray(REND.render()); d_ = ImageDraw.Draw(img)
                q = dat.qpos[QA + 3:QA + 7]; R = np.zeros(9); mujoco.mju_quat2Mat(R, q); R = R.reshape(3, 3)
                pitch = np.degrees(-np.arcsin(np.clip(R[2, 0], -1, 1))); vb = R.T @ dat.qvel[QD:QD + 3]
                P_ = rt.policy; net = "-"
                if hasattr(P_, "w_st"):
                    ws = float(P_.w_st[0]); sm = float(getattr(P_, "st_mode", torch_zero)[0])
                    net = ("STAIR MODE (stair net)" if sm > 0.5 else "stair net (walking)") if ws > 0.5 else ("fast nets" if ws < 0.05 else f"blend {ws:.2f}")
                if LOGR and LOGR[-1][63] > 0: VSELF[0] = 25          # self-contact in the step just logged (hold 0.5 s)
                VSELF[0] = max(VSELF[0] - 1, 0)
                lines = [f"t {dat.time:5.2f} s   x {dat.qpos[QA]:6.2f} m", f"cmd vx {key_cmd[0]:4.2f} m/s   speed {vb[0]:4.2f} m/s",
                         f"pitch {pitch:+5.1f} deg   net: {net}", f"sim2real: {S2.P.get('profile', 'off')} seed {S2.P.get('seed', '-')}"]
                if S["fell"]: lines.append("FALLEN")
                if VSELF[0]: lines.append("SELF-CONTACT")
                d_.rectangle([10, 10, 620, 18 + 30 * len(lines)], fill=(0, 0, 0))
                for i_, l_ in enumerate(lines): d_.text((20, 16 + 30 * i_), l_, fill=(255, 80, 80) if l_ in ("FALLEN", "SELF-CONTACT") else (255, 255, 255), font=VFONT)
                VID.append_data(np.asarray(img))
        if a.test_x0 > 0: X0[0] = a.test_x0
        rollout_s2r(model, data, rt, idx, [(a.test_s, 0, 0)], cmd_fn=cmd_fn, on_step=on_step, log=False, s2r=S2)
        print(f"[s2r] {S2.describe()}", flush=True)
        if VID is not None: VID.close(); print(f"[video] {a.test_video}", flush=True)
        sc_pairs = {p_: {"steps": v_[0], "peak_n": round(v_[1], 1)} for p_, v_ in sorted(SC["pairs"].items(), key=lambda kv: -kv[1][1])}
        print(f"[test] self-collision: {SC['total']} physics steps" + (f" from t={SC['first_t']:.3f} s, {sc_pairs}" if SC["total"] else ""), flush=True)
        if a.test_log:
            # selfcol: one row per log row (policy step): physics substeps with a robot-on-robot contact, peak normal force N
            np.savez_compressed(a.test_log if a.track >= 0 else a.test_log.replace('.npz', f'_{k}.npz'), log=np.array(LOGR), mass=float(np.mean(MASS)) if MASS else float(model.body_mass[ROBOT_BODIES].sum()), track=k, s2r=S2.to_json(),
                                probe=np.array(PROBE_LOG, dtype=np.float32).reshape(len(PROBE_LOG), len(PROBE)), probe_names=np.array([n for n, _ in PROBE]),
                                selfcol=np.array(SCLOG, dtype=np.float64).reshape(len(SCLOG), 2), selfcol_pairs=json.dumps(sc_pairs))
        print(f"track {k} {TRACKS[k][0]:13s} end x {seen['x']:.1f} (finish {FINISH[k]:.1f})  y {seen['y']:.1f}  max lane offset {seen['offmax']:.2f}"
              f"  max z {seen['z']:.2f}  end z {seen['zend']:.2f}  fell {seen['fell']} {seen.get('tfall', '')}"
              f"  finished at {seen.get('tfin', '-')}  max vx (session) {S['vx_max']:.2f} m/s", flush=True)
    sys.exit()

from mujoco import viewer as mjv
if a.track > 0: S["tele"] = a.track % len(TRACKS)
v = mjv.launch_passive(model, data, key_callback=key_cb)
with v.lock():
    v.cam.type = mujoco.mjtCamera.mjCAMERA_FREE; v.cam.distance = 3.5; v.cam.elevation = -20; v.cam.azimuth = 180.0
    v.cam.lookat[:] = data.xpos[idx.base_id]

def camera(dat):
    """Re-applied every frame under the viewer lock, so viewer clicks, Esc, teleports and run restarts cannot unlock
    it. lock: look-at pinned to the base (no smoothing lag), mouse keeps angle and zoom. chase: also turns the view to
    sit behind the robot's heading. off: hands the camera back to the viewer."""
    if S["cam"] == "off": return
    if v.cam.type != mujoco.mjtCamera.mjCAMERA_FREE: v.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    v.cam.lookat[:] = dat.xpos[idx.base_id]
    if S["cam"] == "chase":
        q = dat.xquat[idx.base_id]; yaw = np.degrees(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)))
        d = (yaw - v.cam.azimuth + 180.0) % 360.0 - 180.0          # shortest way round
        v.cam.azimuth = v.cam.azimuth + 0.15 * d
print(__doc__, flush=True)
FONT = mujoco.mjtFont.mjFONT_NORMAL; POS = mujoco.mjtGridPos.mjGRID_TOPLEFT

def on_step(mod, dat, n=[0], t0=[None]):
    n[0] += 1
    if n[0] % every: return True
    if t0[0] is None or dat.time < 1e-9: t0[0] = time.perf_counter() - dat.time
    left, right = tick(dat, v)
    v.set_texts([(FONT, POS, left, right)])
    with v.lock():
        camera(dat)
    v.sync()
    lag = dat.time - (time.perf_counter() - t0[0])
    if lag > 0: time.sleep(lag)
    elif lag < -0.5: t0[0] = time.perf_counter() - dat.time                 # fell behind: do not sprint to catch up
    return v.is_running()

while v.is_running():
    rollout_s2r(model, data, rt, idx, [(a.minutes * 60, 0, 0)], cmd_fn=cmd_fn, on_step=on_step, log=False, s2r=S2)
v.close()
