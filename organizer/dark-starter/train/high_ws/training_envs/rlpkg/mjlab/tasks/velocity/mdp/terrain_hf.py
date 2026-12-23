"""gate 3.0: stairs, curbs and grids as heightfields.

Built from boxes these terrains cost 10954 geoms (one robot-step 44 x slower, 9.4 GB for 16 robots);
a heightfield is one geom per tile. A vertical face becomes a one-cell ramp (0.2 m long at the
starter's horizontal scale), so a 10 cm step is a short 27 deg ramp: close enough for a wheel.

Heights are metres on square rings around the spawn platform, so every heading (the reset randomises
yaw) meets the same profile. Stairs follow the suite's gate stairs: up three, down three, repeated.
Imported only by ``terrain_set`` (needs mjlab). Module level so the configs pickle.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

import mujoco
import numpy as np
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput


@dataclass(kw_only=True)
class _HfCfg(SubTerrainCfg):
    horizontal_scale: float = 0.2
    platform_width: float = 3.0
    base_thickness: float = 0.5

    def heights(
        self, ring: np.ndarray, x: np.ndarray, y: np.ndarray, difficulty: float, rng: np.random.Generator
    ) -> np.ndarray:
        raise NotImplementedError

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
        n, m = int(self.size[0] / self.horizontal_scale), int(self.size[1] / self.horizontal_scale)
        x = (np.arange(n) + 0.5) * self.horizontal_scale - self.size[0] / 2.0
        y = (np.arange(m) + 0.5) * self.horizontal_scale - self.size[1] / 2.0
        xx, yy = np.meshgrid(x, y, indexing="ij")
        ring = np.maximum(np.abs(xx), np.abs(yy)) - self.platform_width / 2.0  # > 0 outside the platform
        h = self.heights(ring, xx, yy, float(difficulty), rng)
        h = np.where(ring <= 0.0, 0.0, h)
        lo, hi = float(h.min()), float(h.max())
        span = max(hi - lo, 1e-3)
        field = spec.add_hfield(
            name=f"hfield_{uuid.uuid4().hex}",
            size=[self.size[0] / 2.0, self.size[1] / 2.0, span, self.base_thickness],
            nrow=m,
            ncol=n,
            userdata=((h.T - lo) / span).flatten().astype(np.float32).tolist(),
        )
        geom = spec.body("terrain").add_geom(
            type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=field.name, pos=[self.size[0] / 2.0, self.size[1] / 2.0, lo]
        )
        return TerrainOutput(
            origin=np.array([self.size[0] / 2.0, self.size[1] / 2.0, 0.0]),
            geometries=[TerrainGeometry(geom=geom, hfield=field)],
        )


@dataclass(kw_only=True)
class HfStairsCfg(_HfCfg):
    """Rings of treads: three up, three down, repeated (sign -1 starts downwards; random jitters rises)."""

    rise_range: tuple[float, float] = (0.02, 0.10)
    tread: float = 1.0
    sign: float = 1.0
    random_rises: bool = False

    def heights(self, ring, x, y, difficulty, rng):
        rise = self.rise_range[0] + difficulty * (self.rise_range[1] - self.rise_range[0])
        level = np.ceil(np.maximum(ring, 0.0) / self.tread).astype(int)
        steps = int(level.max()) + 2
        if self.random_rises:
            delta = rise * rng.uniform(0.3, 1.0, steps) * np.where((np.arange(steps) // 3) % 2 == 0, 1.0, -1.0)
        else:
            delta = rise * np.where((np.arange(steps) // 3) % 2 == 0, 1.0, -1.0)
        return self.sign * np.concatenate([[0.0], np.cumsum(delta)])[level]


@dataclass(kw_only=True)
class HfCurbsCfg(_HfCfg):
    """Square rings of curbs; every heading crosses them."""

    height_range: tuple[float, float] = (0.02, 0.10)
    curb_width: float = 0.4
    spacing: float = 3.0

    def heights(self, ring, x, y, difficulty, rng):
        h = self.height_range[0] + difficulty * (self.height_range[1] - self.height_range[0])
        return np.where(np.mod(ring, self.spacing) < self.curb_width, h, 0.0)


@dataclass(kw_only=True)
class HfGridCfg(_HfCfg):
    """Square cells at random heights, each optionally tilted (a plane per cell)."""

    cell: float = 1.0
    height_range: tuple[float, float] = (0.02, 0.10)
    tilt_deg: float = 0.0

    def heights(self, ring, x, y, difficulty, rng):
        h = self.height_range[0] + difficulty * (self.height_range[1] - self.height_range[0])
        ix = np.floor((x - x.min()) / self.cell).astype(int)
        iy = np.floor((y - y.min()) / self.cell).astype(int)
        nx, ny = int(ix.max()) + 1, int(iy.max()) + 1
        out = rng.uniform(0.0, h, (nx, ny))[ix, iy]
        if self.tilt_deg > 0.0:
            t = np.tan(np.radians(self.tilt_deg * max(difficulty, 0.1)))
            gx, gy = rng.uniform(-t, t, (nx, ny))[ix, iy], rng.uniform(-t, t, (nx, ny))[ix, iy]
            out = (
                out
                + gx * ((x - x.min()) % self.cell - self.cell / 2)
                + gy * ((y - y.min()) % self.cell - self.cell / 2)
            )
        return out
