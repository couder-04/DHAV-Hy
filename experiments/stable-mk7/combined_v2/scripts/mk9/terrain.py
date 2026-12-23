"""MK8_Stable terrain: ONE big heightfield made of tiles. Football-ground conditions, no stairs (organisers: "No stairs").

Changes against the MK7 sprint terrain: the stairs tile is removed; every obstacle is capped at 8 cm (small obstacles on a field);
slopes are 2..12 deg (was up to 25 deg); the rough tile is turf (1-5 cm, two wavelengths).

Layout (world frame):  x = terrain TYPE (columns of tiles, 60 m each)
                       y = difficulty LEVEL (rows of tiles, 8 m each)
A robot is spawned near the start of its tile and drives in +x. Level 0 is almost flat,
level 9 is the hardest. Every tile has a flat 4 m start pad.

Heights are in metres. `build_heightfield()` returns the numpy array; `Terrain` wraps the
JAX lookup used by the environment (height under a point, bilinear).
"""

from __future__ import annotations

import numpy as np

CELL = 0.05                 # m per heightfield cell
TILE_X = 60.0               # m
TILE_Y = 10.0               # m
TILE_NX = int(TILE_X / CELL)   # 1200
TILE_NY = int(TILE_Y / CELL)   # 160
LEVELS = 10
TYPES = ["rough", "field", "bumps", "slopes", "flat", "curbs"]   # must match constants.TERRAIN_TYPES
NTYPES = len(TYPES)
START_PAD = 2.0             # m flat at tile start (shortened for immediate obstacle engagement)
MAX_ELEV = 3.0              # m, hfield size[2]; slopes are built to stay below this
BORDER = 0.4                # m flat strip on the +-y tile edges


def _noise(rng, ny, nx, feature_m):
    """Bilinear value noise in [0, 1] with features of about `feature_m` metres."""
    gy = max(2, int(ny * CELL / feature_m) + 2)
    gx = max(2, int(nx * CELL / feature_m) + 2)
    c = rng.random((gy, gx))
    ys = np.linspace(0, gy - 1.001, ny)
    xs = np.linspace(0, gx - 1.001, nx)
    y0, x0 = ys.astype(int), xs.astype(int)
    fy, fx = (ys - y0)[:, None], (xs - x0)[None, :]
    top = c[y0][:, x0] * (1 - fx) + c[y0][:, x0 + 1] * fx
    bot = c[y0 + 1][:, x0] * (1 - fx) + c[y0 + 1][:, x0 + 1] * fx
    return top * (1 - fy) + bot * fy


def _tile(kind: str, level: int, rng) -> np.ndarray:
    d = level / (LEVELS - 1)                    # 0..1
    h = np.zeros((TILE_NY, TILE_NX), dtype=np.float64)
    x = (np.arange(TILE_NX) + 0.5) * CELL       # metres along the tile

    if kind == "flat":
        h += 0.004 * d * _noise(rng, TILE_NY, TILE_NX, 0.4)

    elif kind == "curbs":                       # sharp full-width bars, 0.3 m long, 2 .. 8 cm
        rise = 0.02 + 0.06 * d
        pos = START_PAD + rng.uniform(6.0, 12.0)
        while pos < TILE_X - 6.0:
            h[:, int(pos / CELL):int((pos + 0.30) / CELL)] = rise
            pos += rng.uniform(8.0, 14.0)

    elif kind == "rough":                       # turf: 1 .. 5 cm peak to peak, 0.3-1 m undulation plus 0.15 m tufts and divots
        amp = 0.01 + 0.04 * d
        h += amp * (0.45 * _noise(rng, TILE_NY, TILE_NX, 0.9) + 0.30 * _noise(rng, TILE_NY, TILE_NX, 0.35) + 0.25 * _noise(rng, TILE_NY, TILE_NX, 0.15))
        for _ in range(int(10 + 40 * d)):       # divots 2-5 cm deep, 0.1-0.3 m wide (relative to the local surface)
            cx, cy = rng.uniform(START_PAD + 0.5, TILE_X - 1.0), rng.uniform(0.8, TILE_Y - 0.8)
            r = rng.uniform(0.05, 0.15)
            ix0, ix1 = int((cx - r) / CELL), int((cx + r) / CELL) + 1
            iy0, iy1 = int((cy - r) / CELL), int((cy + r) / CELL) + 1
            h[iy0:iy1, ix0:ix1] -= (0.02 + 0.03 * d) * rng.uniform(0.5, 1.0)
        np.maximum(h, 0.0, out=h)                # heights stay >= 0; no shift, so the start pad meets the turf without a step

    elif kind == "bumps":                       # rounded speed bumps
        top = 0.03 + 0.05 * d                   # 3 .. 8 cm
        pos = START_PAD + 0.5
        while pos < TILE_X - 6.0:
            hh = top * rng.uniform(0.5, 1.0)
            w = rng.uniform(0.5, 0.9)
            xs = np.arange(int(pos / CELL), int((pos + w) / CELL))
            prof = hh * 0.5 * (1 - np.cos(2 * np.pi * (np.arange(len(xs)) + 0.5) / len(xs)))
            h[:, xs] = np.maximum(h[:, xs], prof[None, :])
            pos += rng.uniform(3.0, 6.0)

    elif kind == "slopes":
        ang = np.radians(2.0 + 10.0 * d)         # 2 .. 12 degrees
        profile = np.zeros(TILE_NX)
        cur, hgt = START_PAD, 0.0
        sign = 1.0
        while cur < TILE_X - 4.0:
            run = rng.uniform(5.0, 9.0)
            a = ang * rng.uniform(0.75, 1.0)
            n = int(run / CELL)
            i0 = int(cur / CELL)
            i1 = min(TILE_NX, i0 + n)
            seg = hgt + sign * np.tan(a) * (np.arange(i1 - i0) + 1) * CELL
            seg = np.clip(seg, 0.0, 2.8)
            profile[i0:i1] = seg
            hgt = seg[-1]
            profile[i1:] = hgt
            cur += run
            if hgt >= 2.8 or rng.random() < 0.5:
                sign = -sign
            if hgt <= 0.0:
                sign = 1.0
        h += profile[None, :]
        h += 0.01 * d * _noise(rng, TILE_NY, TILE_NX, 0.4)

    elif kind == "field":                       # outdoor ground: turf, random blocks, rocks, angled kerbs, slabs, boards
        h += (0.004 + 0.016 * d) * (0.6 * _noise(rng, TILE_NY, TILE_NX, 0.6) + 0.4 * _noise(rng, TILE_NY, TILE_NX, 0.2))
        n_obs = int(20 + 60 * d)
        top = 0.02 + 0.06 * d                   # blocks 2 .. 8 cm
        for _ in range(n_obs):
            cx = rng.uniform(START_PAD + 0.5, TILE_X - 2.0)
            cy = rng.uniform(0.8, TILE_Y - 0.8)
            wx, wy = rng.uniform(0.08, 0.4), rng.uniform(0.08, 0.5)
            hh = top * rng.uniform(0.4, 1.0)
            ix0, ix1 = int((cx - wx / 2) / CELL), int((cx + wx / 2) / CELL) + 1
            iy0, iy1 = int((cy - wy / 2) / CELL), int((cy + wy / 2) / CELL) + 1
            h[iy0:iy1, ix0:ix1] = np.maximum(h[iy0:iy1, ix0:ix1], hh)
        # real outdoor clutter, none of it full width, so one side of the robot meets it first and is yawed:
        # rounded rocks, kerbs and pavement edges at an angle, raised slabs, boards lying around
        def put(cx, cy, hx, hy, ang, prof):
            """Max-combine a rotated rectangle (half sizes hx along its own x, hy along y) whose height is prof(u, v), u, v in -1..1."""
            r = np.hypot(hx, hy) + CELL
            ix0, ix1 = max(0, int((cx - r) / CELL)), min(TILE_NX, int((cx + r) / CELL) + 1)
            iy0, iy1 = max(0, int((cy - r) / CELL)), min(TILE_NY, int((cy + r) / CELL) + 1)
            if ix1 <= ix0 or iy1 <= iy0:
                return
            X, Y = np.meshgrid((np.arange(ix0, ix1) + 0.5) * CELL - cx, (np.arange(iy0, iy1) + 0.5) * CELL - cy)
            u = (np.cos(ang) * X + np.sin(ang) * Y) / hx
            v = (-np.sin(ang) * X + np.cos(ang) * Y) / hy
            inside = (np.abs(u) <= 1.0) & (np.abs(v) <= 1.0)
            h[iy0:iy1, ix0:ix1] = np.where(inside, np.maximum(h[iy0:iy1, ix0:ix1], prof(u, v)), h[iy0:iy1, ix0:ix1])
        lo, hi = START_PAD + 0.5, TILE_X - 1.0
        for _ in range(int(15 + 40 * d)):                                   # rocks: rounded domes
            R = rng.uniform(0.08, 0.35); hh = (0.02 + 0.06 * d) * rng.uniform(0.4, 1.0)
            put(rng.uniform(lo, hi), rng.uniform(0.8, TILE_Y - 0.8), R, R, 0.0,
                lambda u, v, hh=hh: hh * np.clip(1.0 - (u * u + v * v), 0.0, 1.0) ** 0.7)
        for _ in range(int(4 + 8 * d)):                                     # kerbs: partial width, tilted across the path
            hh = (0.02 + 0.06 * d) * rng.uniform(0.5, 1.0)
            put(rng.uniform(lo, hi), rng.uniform(1.0, TILE_Y - 1.0), rng.uniform(0.08, 0.18), rng.uniform(0.3, 1.8),
                np.radians(rng.uniform(-35.0, 35.0)), lambda u, v, hh=hh: hh + 0.0 * u)
        for _ in range(int(2 + 4 * d)):                                     # raised slabs / pavement, sharp edges
            hh = (0.02 + 0.05 * d) * rng.uniform(0.5, 1.0)
            put(rng.uniform(lo, hi), rng.uniform(1.5, TILE_Y - 1.5), rng.uniform(0.5, 1.5), rng.uniform(0.5, 2.0),
                np.radians(rng.uniform(-20.0, 20.0)), lambda u, v, hh=hh: hh + 0.0 * u)
        for _ in range(int(6 + 10 * d)):                                    # boards and debris lying around
            hh = rng.uniform(0.015, 0.03)
            put(rng.uniform(lo, hi), rng.uniform(0.8, TILE_Y - 0.8), rng.uniform(0.4, 1.0), rng.uniform(0.07, 0.15),
                rng.uniform(0.0, np.pi), lambda u, v, hh=hh: hh + 0.0 * u)
    else:
        raise ValueError(kind)

    # flat start pad, flat border strips
    pad = int(START_PAD / CELL)
    h[:, :pad] = 0.0
    b = int(BORDER / CELL)
    h[:b, :] = h[b, :]
    h[-b:, :] = h[-b - 1, :]
    return h


def build_heightfield(seed: int = 0) -> np.ndarray:
    """(LEVELS*TILE_NY, NTYPES*TILE_NX) float32 heights in metres, row = y, col = x."""
    rng = np.random.default_rng(seed)
    out = np.zeros((LEVELS * TILE_NY, NTYPES * TILE_NX), dtype=np.float32)
    for lv in range(LEVELS):
        for ti, kind in enumerate(TYPES):
            out[lv * TILE_NY:(lv + 1) * TILE_NY, ti * TILE_NX:(ti + 1) * TILE_NX] = _tile(kind, lv, rng)
    assert out.min() >= 0.0 and out.max() < MAX_ELEV, (out.min(), out.max())
    return out


def world_size() -> tuple[float, float]:
    """(extent_x, extent_y) in metres of the whole heightfield."""
    return NTYPES * TILE_X, LEVELS * TILE_Y


def tile_origin(level: int, kind_idx: int) -> tuple[float, float]:
    """World (x, y_center) of the start of a tile."""
    return kind_idx * TILE_X, level * TILE_Y + TILE_Y / 2


if __name__ == "__main__":
    import time
    t = time.time()
    hf = build_heightfield(0)
    print("shape", hf.shape, "max", hf.max(), "MB", hf.nbytes / 1e6, "time", round(time.time() - t, 1))
    for lv in (0, 5, 9):
        print("level", lv, [round(float(hf[lv * TILE_NY:(lv + 1) * TILE_NY, i * TILE_NX:(i + 1) * TILE_NX].max()), 3)
                            for i in range(NTYPES)])
