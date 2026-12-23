"""Test arena: the OFFICIAL robot (full collisions, cylinder wheels, official
solver settings) plus six parallel terrain lanes along +x.

    lane      y      what
    flat      0      plane
    rough     6      heightfield, random 0..5 cm (smooth noise)
    curbs     12     full-width curbs 3..12 cm every 6 m, plus two 10 cm platforms
    bumps     18     rounded speed bumps 4..10 cm every 5 m
    slope     24     8 deg ramp up, plateau, ramp down
    field     30     "football field": green, 35 random small obstacles 3..10 cm

Plus a pool of mocap boxes that the UI can drop in front of the robot.
Changing terrain = teleporting to another lane, so nothing recompiles.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

def _find_xml() -> Path:
    """Robot model file: $ROBOT_XML, else the first non-scene xml under an `xmls` folder in $ROBOT_ROOT,
    ./dark, ../dark or ../../dark relative to the repo."""
    if os.environ.get("ROBOT_XML"):
        return Path(os.environ["ROBOT_XML"]).expanduser().resolve()
    here = Path(__file__).resolve().parent
    roots = [Path(os.environ["ROBOT_ROOT"]).expanduser()] if os.environ.get("ROBOT_ROOT") else []
    roots += [here.parents[0] / "dark", here.parents[1] / "dark", here.parents[2] / "dark"]
    for r in roots:
        if r.is_dir():
            for x in sorted(r.glob("**/xmls/*.xml")):
                if not x.name.startswith("scene"):
                    return x.resolve()
    raise FileNotFoundError("robot model not found: set ROBOT_XML=/path/to/robot.xml")


OFFICIAL_XML = _find_xml()

LANE_LEN = 80.0
LANE_HALF_W = 2.0
LANES = {"flat": 0.0, "rough": 6.0, "curbs": 12.0, "bumps": 18.0, "slope": 24.0, "field": 30.0}
SPAWN_X = 1.0
N_DROP_BOXES = 8
PARK_Y = -40.0   # where unused drop boxes wait


@dataclass
class Arena:
    model: mujoco.MjModel
    drop_body_ids: list[int]
    drop_mocap_ids: list[int]
    drop_geom_ids: list[int]


def _quat_axis(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)
    s = math.sin(angle / 2)
    return [math.cos(angle / 2), axis[0] * s, axis[1] * s, axis[2] * s]


def _box(parent, name, pos, half, rgba, quat=None, collide=True):
    g = parent.add_geom()
    g.name = name
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.size = list(half)
    g.pos = list(pos)
    if quat is not None:
        g.quat = list(quat)
    g.rgba = list(rgba)
    g.contype = 1 if collide else 0
    g.conaffinity = 1 if collide else 0
    g.condim = 3
    return g


def _smooth_noise(rng, nrow, ncol, cell, scale_m):
    """Bilinear value noise in [0, 1] with feature size ~scale_m."""
    gy = int(nrow * cell / scale_m) + 2
    gx = int(ncol * cell / scale_m) + 2
    coarse = rng.random((gy, gx))
    ys = np.linspace(0, gy - 1.001, nrow)
    xs = np.linspace(0, gx - 1.001, ncol)
    y0, x0 = ys.astype(int), xs.astype(int)
    fy, fx = (ys - y0)[:, None], (xs - x0)[None, :]
    c = coarse
    top = c[y0][:, x0] * (1 - fx) + c[y0][:, x0 + 1] * fx
    bot = c[y0 + 1][:, x0] * (1 - fx) + c[y0 + 1][:, x0 + 1] * fx
    return top * (1 - fy) + bot * fy


def build_arena(seed: int = 0) -> Arena:
    rng = np.random.default_rng(seed)
    spec = mujoco.MjSpec.from_file(str(OFFICIAL_XML))
    wb = spec.worldbody

    light = wb.add_light()
    light.pos = [0, 0, 6]
    light.dir = [0, 0, -1]
    light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]

    floor = wb.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [0, 0, 0.05]
    floor.rgba = [0.22, 0.26, 0.3, 1]
    floor.contype = 1
    floor.conaffinity = 1

    # lane borders (visual only) + 10 m distance marks
    for name, y in LANES.items():
        for side in (-1, 1):
            _box(wb, f"{name}_edge{side}", [LANE_LEN / 2, y + side * LANE_HALF_W, 0.001],
                 [LANE_LEN / 2, 0.02, 0.001], [0.9, 0.9, 0.9, 1], collide=False)
        for k in range(1, 8):
            _box(wb, f"{name}_mark{k}", [SPAWN_X + 10 * k, y, 0.001], [0.02, LANE_HALF_W, 0.001],
                 [0.95, 0.8, 0.2, 1], collide=False)

    # ---------------- rough: heightfield ----------------
    cell = 0.1
    ncol, nrow = int(LANE_LEN / cell) + 1, int(2 * LANE_HALF_W / cell) + 1
    elev = 0.6 * _smooth_noise(rng, nrow, ncol, cell, 0.6) + 0.4 * _smooth_noise(rng, nrow, ncol, cell, 0.25)
    ramp = np.clip((np.arange(ncol) * cell - 3.0) / 3.0, 0.0, 1.0)  # flat first 3 m, ramp in over 3 m
    elev = (elev - elev.min()) / (elev.max() - elev.min()) * ramp[None, :]
    hf = spec.add_hfield()
    hf.name = "rough_hf"
    hf.size = [LANE_LEN / 2, LANE_HALF_W, 0.05, 0.05]   # x half, y half, max elevation, base depth
    hf.nrow, hf.ncol = nrow, ncol
    hf.userdata = elev.astype(np.float32).flatten().tolist()
    g = wb.add_geom()
    g.name = "rough_terrain"
    g.type = mujoco.mjtGeom.mjGEOM_HFIELD
    g.hfieldname = "rough_hf"
    g.pos = [LANE_LEN / 2, LANES["rough"], 0.0]
    g.rgba = [0.55, 0.45, 0.35, 1]

    # ---------------- curbs ----------------
    y = LANES["curbs"]
    heights = [0.03, 0.05, 0.07, 0.08, 0.10, 0.12]
    x = 6.0
    k = 0
    while x < LANE_LEN - 4:
        if k in (6, 10):   # two long 10 cm platforms (step up, drive, step down)
            _box(wb, f"curb_plat{k}", [x + 1.5, y, 0.05], [1.5, LANE_HALF_W, 0.05], [0.5, 0.5, 0.58, 1])
            x += 9.0
        else:
            h = heights[k % len(heights)]
            _box(wb, f"curb{k}", [x, y, h / 2], [0.15, LANE_HALF_W, h / 2], [0.5, 0.5, 0.58, 1])
            x += 6.0
        k += 1

    # ---------------- bumps (cylinders across the lane) ----------------
    y = LANES["bumps"]
    for k, x in enumerate(np.arange(6.0, LANE_LEN - 3, 5.0)):
        h = [0.04, 0.06, 0.08, 0.10][k % 4]
        r = 0.35
        g = wb.add_geom()
        g.name = f"bump{k}"
        g.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        g.size = [r, LANE_HALF_W, 0]
        g.pos = [float(x), y, h - r]
        g.quat = _quat_axis([1, 0, 0], math.pi / 2)
        g.rgba = [0.85, 0.65, 0.1, 1]

    # ---------------- slope: up 8 deg, plateau, down ----------------
    y = LANES["slope"]
    ang = math.radians(8.0)
    L = 6.0
    H = L * math.sin(ang)
    t = 0.1
    x0 = 6.0
    run = L * math.cos(ang)
    for name, sgn, xc in (("ramp_up", -1, x0 + run / 2), ("ramp_down", +1, x0 + run + 5.0 + run / 2)):
        q = _quat_axis([0, 1, 0], sgn * ang)
        nz = math.cos(ang)
        _box(wb, name, [xc + sgn * (-t * math.sin(ang)), y, H / 2 - t * nz], [L / 2, LANE_HALF_W, t],
             [0.45, 0.6, 0.75, 1], quat=q)
    _box(wb, "plateau", [x0 + run + 2.5, y, H - t], [2.5, LANE_HALF_W, t], [0.45, 0.6, 0.75, 1])

    # ---------------- football field ----------------
    y = LANES["field"]
    _box(wb, "grass", [LANE_LEN / 2, y, 0.0005], [LANE_LEN / 2, LANE_HALF_W, 0.0005],
         [0.2, 0.5, 0.22, 1], collide=False)
    for k in range(35):
        h = rng.uniform(0.03, 0.10)
        _box(wb, f"field_obs{k}",
             [rng.uniform(6.0, LANE_LEN - 2), y + rng.uniform(-1.7, 1.7), h / 2],
             [rng.uniform(0.04, 0.2), rng.uniform(0.04, 0.35), h / 2],
             [0.6, 0.35, 0.2, 1], quat=_quat_axis([0, 0, 1], rng.uniform(0, math.pi)))

    # ---------------- drop-in obstacle pool (mocap) ----------------
    for k in range(N_DROP_BOXES):
        b = wb.add_body()
        b.name = f"drop{k}"
        b.mocap = True
        b.pos = [k * 1.0, PARK_Y, 0.05]
        _box(b, f"drop{k}_geom", [0, 0, 0], [0.15, 0.6, 0.05], [0.9, 0.2, 0.2, 1])

    model = spec.compile()
    body_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"drop{k}") for k in range(N_DROP_BOXES)]
    return Arena(
        model=model,
        drop_body_ids=body_ids,
        drop_mocap_ids=[int(model.body_mocapid[b]) for b in body_ids],
        drop_geom_ids=[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"drop{k}_geom")
                       for k in range(N_DROP_BOXES)],
    )


if __name__ == "__main__":
    a = build_arena()
    m = a.model
    print("compiled: ngeom", m.ngeom, "timestep", m.opt.timestep, "mass", round(float(m.body_mass.sum()), 3))
