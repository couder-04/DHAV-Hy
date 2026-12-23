"""Deterministic terrain primitives shared by the MuJoCo evaluator and the
mjlab adapter.

A ``Terrain`` is a list of plain primitives (a ground plane, boxes and
heightfields). Builders below produce them from fixed parameters and an
explicit integer seed, so the same suite version always yields bit-identical
geometry. ``Terrain.add_to_spec`` writes the primitives into a ``mujoco.MjSpec``
body; ``Terrain.height_at`` answers "where is the ground under (x, y)" for
termination and metrics.

Coordinates: the robot starts at the origin facing +x; courses run along +x
and are centred on y = 0.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

GROUND_RGBA = (0.42, 0.45, 0.50, 1.0)
STEP_RGBA = (0.70, 0.55, 0.35, 1.0)
SLOPE_RGBA = (0.48, 0.62, 0.48, 1.0)
ROUGH_RGBA = (0.62, 0.55, 0.45, 1.0)


@dataclass(frozen=True)
class Box:
    """Axis-aligned box. ``top`` is the z of its upper face."""

    x0: float
    x1: float
    y0: float
    y1: float
    top: float
    bottom: float = -0.5
    friction: float | None = None
    rgba: tuple[float, float, float, float] = STEP_RGBA
    name: str = ""


@dataclass
class HField:
    """Heightfield over [x0, x1] x [y0, y1]; ``heights[iy, ix]`` in metres (>= 0)."""

    x0: float
    x1: float
    y0: float
    y1: float
    heights: np.ndarray
    friction: float | None = None
    rgba: tuple[float, float, float, float] = ROUGH_RGBA
    name: str = ""
    base: float = 0.1

    @property
    def nx(self) -> int:
        return int(self.heights.shape[1])

    @property
    def ny(self) -> int:
        return int(self.heights.shape[0])

    def sample(self, x: float, y: float) -> float | None:
        if not (self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1):
            return None
        fx = (x - self.x0) / (self.x1 - self.x0) * (self.nx - 1)
        fy = (y - self.y0) / (self.y1 - self.y0) * (self.ny - 1)
        ix, iy = min(int(fx), self.nx - 2), min(int(fy), self.ny - 2)
        tx, ty = fx - ix, fy - iy
        h = self.heights
        return float((1 - tx) * (1 - ty) * h[iy, ix] + tx * (1 - ty) * h[iy, ix + 1]
                     + (1 - tx) * ty * h[iy + 1, ix] + tx * ty * h[iy + 1, ix + 1])


@dataclass
class Terrain:
    boxes: list[Box] = field(default_factory=list)
    hfields: list[HField] = field(default_factory=list)
    plane_z: float = 0.0
    plane_friction: float | None = None
    """None keeps the robot MJCF's default geom friction (1.0)."""

    # ------------------------------------------------------------------
    def height_at(self, x: float, y: float) -> float:
        z = self.plane_z
        for b in self.boxes:
            if b.x0 <= x <= b.x1 and b.y0 <= y <= b.y1:
                z = max(z, b.top)
        for hf in self.hfields:
            h = hf.sample(x, y)
            if h is not None:
                z = max(z, h)
        return z

    def digest(self) -> str:
        """Stable hash of the geometry, used to freeze the suite."""
        m = hashlib.sha256()
        m.update(repr((self.plane_z, self.plane_friction)).encode())
        for b in self.boxes:
            m.update(repr((round(b.x0, 6), round(b.x1, 6), round(b.y0, 6), round(b.y1, 6),
                           round(b.top, 6), round(b.bottom, 6), b.friction)).encode())
        for hf in self.hfields:
            m.update(repr((hf.x0, hf.x1, hf.y0, hf.y1, hf.friction, hf.heights.shape)).encode())
            m.update(np.round(hf.heights, 6).astype("<f8").tobytes())
        return m.hexdigest()[:16]

    # ------------------------------------------------------------------
    def add_to_spec(self, spec: mujoco.MjSpec, body=None, plane: bool = True,
                    prefix: str = "terrain", friction_priority: int = 2) -> list:
        """Add the primitives to ``body`` (default: worldbody). Returns the geoms.

        Terrain geoms that carry their own friction get contact priority
        ``friction_priority``. It must be higher than the robot's wheel geoms
        (priority 1 in the DHAV-Hy MJCF) for the terrain value to govern the
        contact: at equal priority MuJoCo takes the element-wise max of the two
        frictions. Suite v1.1 uses 2; suite v1 used 1 (kept for reproducibility,
        which means the v1 friction patches ran at the wheel's 0.8).
        """
        body = body if body is not None else spec.worldbody
        geoms = []
        if plane:
            g = body.add_geom(name=f"{prefix}_plane", type=mujoco.mjtGeom.mjGEOM_PLANE,
                              size=[0, 0, 0.05], pos=[0, 0, self.plane_z])
            if self.plane_friction is not None:
                g.friction = _friction3(self.plane_friction)
                g.priority = friction_priority
            if _has_material(spec, "envsuite_grid"):
                g.material = "envsuite_grid"
            else:
                g.rgba = GROUND_RGBA
            geoms.append(g)
        for i, b in enumerate(self.boxes):
            hz = 0.5 * (b.top - b.bottom)
            g = body.add_geom(
                name=b.name or f"{prefix}_box{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[0.5 * (b.x1 - b.x0), 0.5 * (b.y1 - b.y0), hz],
                pos=[0.5 * (b.x0 + b.x1), 0.5 * (b.y0 + b.y1), b.bottom + hz],
                rgba=list(b.rgba))
            if b.friction is not None:
                g.friction = _friction3(b.friction)
                g.priority = friction_priority
            geoms.append(g)
        for i, hf in enumerate(self.hfields):
            name = hf.name or f"{prefix}_hfield{i}"
            zmax = float(hf.heights.max())
            zmax_eff = zmax if zmax > 1e-6 else 1e-3
            data = (hf.heights / zmax_eff).astype(np.float32)
            spec.add_hfield(
                name=name,
                size=[0.5 * (hf.x1 - hf.x0), 0.5 * (hf.y1 - hf.y0), zmax_eff, hf.base],
                nrow=hf.ny, ncol=hf.nx, userdata=data.flatten().tolist())
            g = body.add_geom(
                name=f"{name}_geom", type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=name,
                pos=[0.5 * (hf.x0 + hf.x1), 0.5 * (hf.y0 + hf.y1), 0.0], rgba=list(hf.rgba))
            if hf.friction is not None:
                g.friction = _friction3(hf.friction)
                g.priority = friction_priority
            geoms.append(g)
        return geoms


def _friction3(f) -> list[float]:
    """Scalar sliding friction (torsional 0.005, rolling 1e-4) or an explicit
    (sliding, torsional, rolling) triple (v1.2; rolling is a length in metres:
    rolling-resistance coefficient x wheel radius)."""
    if isinstance(f, (tuple, list)):
        return [float(v) for v in f]
    return [float(f), 0.005, 0.0001]


def _has_material(spec: mujoco.MjSpec, name: str) -> bool:
    return any(m.name == name for m in spec.materials)


# ----------------------------------------------------------------------
# Builders. All lengths in metres, all randomness from np.random.default_rng(seed).
# ----------------------------------------------------------------------

def rough_patch(seed: int, x0: float, x1: float, half_width: float, max_height: float,
                cell: float = 0.2, res: float = 0.05, ramp: float = 1.0,
                step: float = 0.005) -> HField:
    """Uniform-random bumps, heights quantised to ``step`` in [0, max_height].

    Heights are drawn on a ``cell``-metre lattice (as the training terrain's
    ``HfRandomUniformTerrainCfg`` does) and bilinearly resampled to ``res``.
    The amplitude ramps in/out over ``ramp`` metres at both ends so the robot
    meets the bumps rather than a wall.
    """
    rng = np.random.default_rng(seed)
    length, width = x1 - x0, 2 * half_width
    ncx, ncy = int(round(length / cell)) + 1, int(round(width / cell)) + 1
    levels = np.arange(0.0, max_height + 1e-9, step)
    coarse = rng.choice(levels, size=(ncy, ncx))
    nx, ny = int(round(length / res)) + 1, int(round(width / res)) + 1
    xs, ys = np.linspace(0, ncx - 1, nx), np.linspace(0, ncy - 1, ny)
    ix = np.minimum(xs.astype(int), ncx - 2)
    iy = np.minimum(ys.astype(int), ncy - 2)
    tx, ty = (xs - ix)[None, :], (ys - iy)[:, None]
    c = coarse
    h = ((1 - tx) * (1 - ty) * c[np.ix_(iy, ix)] + tx * (1 - ty) * c[np.ix_(iy, ix + 1)]
         + (1 - tx) * ty * c[np.ix_(iy + 1, ix)] + tx * ty * c[np.ix_(iy + 1, ix + 1)])
    xpos = np.linspace(0, length, nx)
    env = np.clip(np.minimum(xpos, length - xpos) / max(ramp, 1e-6), 0, 1)
    h = h * env[None, :]
    return HField(x0, x1, -half_width, half_width, h, rgba=ROUGH_RGBA)


def profile_hfield(xs: np.ndarray, zs: np.ndarray, half_width: float,
                   res: float = 0.05, rgba=SLOPE_RGBA) -> HField:
    """Heightfield that is constant across y and follows the polyline (xs, zs)."""
    x0, x1 = float(xs[0]), float(xs[-1])
    nx = int(round((x1 - x0) / res)) + 1
    grid_x = np.linspace(x0, x1, nx)
    z = np.interp(grid_x, xs, zs)
    h = np.tile(z, (3, 1))
    return HField(x0, x1, -half_width, half_width, h, rgba=rgba)


def slope_profile(x_start: float, legs: list[tuple[str, float, float]]):
    """Polyline from (kind, length, angle_deg) legs; kind in up/down/flat."""
    xs, zs = [x_start], [0.0]
    for kind, length, deg in legs:
        dz = length * math.tan(math.radians(deg))
        z = zs[-1] + (dz if kind == "up" else -dz if kind == "down" else 0.0)
        xs.append(xs[-1] + length)
        zs.append(max(z, 0.0))
    return np.array(xs), np.array(zs)


def step_boxes(x_start: float, half_width: float, rise: float,
               treads: list[float], pattern: list[int], rgba=STEP_RGBA) -> tuple[list[Box], float]:
    """Stair sequence. ``pattern[i]`` is the level (in rises) of tread i."""
    boxes, x = [], x_start
    for tread, level in zip(treads, pattern):
        if level > 0:
            boxes.append(Box(x, x + tread, -half_width, half_width, top=level * rise, rgba=rgba))
        x += tread
    return boxes, x


# ======================================================================
# Variant builders (additive; used by envsuite.variants, not by the frozen suites)
# ======================================================================
# Each builder takes ``level`` (0 easy, 1 medium, 2 hard) and an integer ``seed``
# and returns ``(Terrain, course_end)``. Courses run along +x from a flat start
# pad (x < ``VX0``), centred on y = 0, and are fully deterministic.
VX0 = 2.0
VHW = 3.0
_NOM = (1.0, 0.02, 0.0)
PIT_Z = -0.4
"""Floor depth of pit-style terrains (trenches, beams, stepping stones)."""


def _lv(level: int, easy: float, med: float, hard: float) -> float:
    return (easy, med, hard)[max(0, min(2, int(level)))]


def _terr(boxes=(), hfields=(), plane_z: float = 0.0) -> Terrain:
    return Terrain(boxes=list(boxes), hfields=list(hfields), plane_z=plane_z, plane_friction=_NOM)


def _pad(x1: float = VX0, top: float = 0.0) -> Box:
    """Flat start pad from x = -3 to ``x1`` (needed when the floor is a pit)."""
    return Box(-3.0, x1, -VHW, VHW, top=top, friction=_NOM)


def ripples(level: int, seed: int = 0):
    amp = _lv(level, 0.02, 0.04, 0.07)
    wl, end = 0.9, 24.0
    xs = np.linspace(VX0, end, int((end - VX0) / 0.05) + 1)
    ramp = np.clip((xs - VX0) / 2.0, 0, 1)
    zs = 0.5 * amp * (1 - np.cos(2 * math.pi * (xs - VX0) / wl)) * ramp
    hf = profile_hfield(xs, zs, VHW)
    hf.friction = _NOM
    return _terr(hfields=[hf], plane_z=-0.003), end


def stepping_stones(level: int, seed: int = 0):
    gap, size = _lv(level, 0.05, 0.10, 0.15), 0.6
    rng = np.random.default_rng(seed)
    boxes, x = [_pad()], VX0 + gap
    n_x = 14
    n_y = int(2 * VHW / (size + gap))
    for _ in range(n_x):
        for j in range(n_y):
            y0 = -VHW + gap + j * (size + gap)
            top = float(rng.uniform(-0.02, 0.02) * (1 + level))
            boxes.append(Box(x, x + size, y0, y0 + size, top=top, friction=_NOM,
                             rgba=STEP_RGBA))
        x += size + gap
    return _terr(boxes, plane_z=PIT_Z), x


def gap_trench(level: int, seed: int = 0):
    w = _lv(level, 0.10, 0.20, 0.30)
    boxes, x = [_pad()], VX0
    for _ in range(5):
        x += w
        boxes.append(Box(x, x + 3.0, -VHW, VHW, top=0.0, friction=_NOM))
        x += 3.0
    return _terr(boxes, plane_z=PIT_Z), x


def curbs(level: int, seed: int = 0):
    h = _lv(level, 0.04, 0.08, 0.12)
    boxes, x = [], VX0
    for _ in range(5):
        boxes.append(Box(x, x + 1.5, -VHW, VHW, top=h, friction=_NOM))   # up-curb, down-curb at its end
        x += 3.0
    return _terr(boxes), x


def narrow_beam(level: int, seed: int = 0):
    w = _lv(level, 0.80, 0.50, 0.35)
    end = VX0 + 8.0
    return _terr([_pad(), Box(VX0, end, -0.5 * w, 0.5 * w, top=0.0, friction=_NOM),
                  Box(end, end + 2.0, -VHW, VHW, top=0.0, friction=_NOM)], plane_z=PIT_Z), end + 2.0


def scattered_boxes(level: int, seed: int = 0):
    h = _lv(level, 0.03, 0.06, 0.10)
    n = int(_lv(level, 18, 28, 40))
    rng = np.random.default_rng(seed)
    boxes = []
    for _ in range(n):
        sx, sy = rng.uniform(0.2, 0.5, 2)
        cx, cy = rng.uniform(VX0 + 1.0, 24.0), rng.uniform(-VHW + 0.5, VHW - 0.5)
        boxes.append(Box(cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2,
                         top=float(rng.uniform(0.5 * h, h)), friction=_NOM))
    return _terr(boxes), 24.0


def ring_stairs(level: int, seed: int = 0):
    """Square rings rising outward from a flat spawn platform (climb in any direction)."""
    rise, w, plat, k = _lv(level, 0.04, 0.07, 0.10), 0.6, 2.0, 5
    boxes = []
    for i in range(1, k + 1):
        a, b = plat / 2 + (i - 1) * w, plat / 2 + i * w
        top = i * rise
        boxes += [Box(a, b, -b, b, top, friction=_NOM), Box(-b, -a, -b, b, top, friction=_NOM),
                  Box(-a, a, a, b, top, friction=_NOM), Box(-a, a, -b, -a, top, friction=_NOM)]
    edge = plat / 2 + k * w
    boxes.append(Box(edge, edge + 20.0, -VHW - 10, VHW + 10, k * rise, friction=_NOM))
    return _terr(boxes), edge + 6.0


def slope_to_stairs(level: int, seed: int = 0):
    deg, rise = _lv(level, 5.0, 8.0, 12.0), _lv(level, 0.05, 0.08, 0.11)
    xs, zs = slope_profile(VX0, [("up", 4.0, deg), ("flat", 2.0, 0.0)])
    hf = profile_hfield(xs, zs, VHW)
    hf.friction = _NOM
    top0, x = float(zs[-1]), float(xs[-1])
    boxes = []
    for i in range(1, 5):
        boxes.append(Box(x, x + 0.8, -VHW, VHW, top=top0 + i * rise, friction=_NOM))
        x += 0.8
    boxes.append(Box(x, x + 4.0, -VHW, VHW, top=top0 + 4 * rise, friction=_NOM))
    return _terr(boxes, [hf], plane_z=-0.003), x + 4.0


def slippery_strip(level: int, seed: int = 0):
    mu = _lv(level, 0.5, 0.3, 0.15)
    boxes, x = [], VX0 + 1.0
    for _ in range(3):
        boxes.append(Box(x, x + 2.5, -VHW, VHW, top=0.001, friction=(mu, 0.005, 0.0), rgba=SLOPE_RGBA))
        x += 5.0
    return _terr(boxes), x


def obstacle_park(level: int, seed: int = 0):
    """Ripples -> curbs -> scattered boxes -> slippery strip, back to back."""
    parts = [ripples(level, seed), curbs(level, seed), scattered_boxes(level, seed), slippery_strip(level, seed)]
    boxes, hfs, x = [], [], 0.0
    for t, end in parts:
        shift = x - VX0 if x else 0.0
        for b in t.boxes:
            boxes.append(Box(b.x0 + shift, b.x1 + shift, b.y0, b.y1, b.top, b.bottom, b.friction, b.rgba, b.name))
        for hf in t.hfields:
            hfs.append(HField(hf.x0 + shift, hf.x1 + shift, hf.y0, hf.y1, hf.heights, hf.friction, hf.rgba,
                              f"park_hf{len(hfs)}", hf.base))
        x = end + shift + 1.0
    return _terr(boxes, hfs, plane_z=-0.003), x


VARIANT_TERRAINS = {
    "ripples": ripples, "stepping_stones": stepping_stones, "gap_trench": gap_trench,
    "curbs": curbs, "narrow_beam": narrow_beam, "scattered_boxes": scattered_boxes,
    "ring_stairs": ring_stairs, "slope_to_stairs": slope_to_stairs,
    "slippery_strip": slippery_strip, "obstacle_park": obstacle_park,
}
