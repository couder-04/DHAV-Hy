"""Race-specific training terrain: curbs a robot cannot drive around.

``RaceCurbRingsTerrainCfg`` puts full square rings of curbs around the spawn
point of a tile. Whatever heading the driver commands, the robot has to cross
every ring, and the outer rings are reached at (or near) full speed, so the
policy is trained on exactly "an unseen curb at top speed", not on obstacles
it can happen to steer around. Curb height grows with the tile's difficulty
row (terrain curriculum), up to 12 cm by default: above the 10 cm test curb,
for margin.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput
from mjlab.terrains.utils import make_plane


@dataclass(kw_only=True)
class RaceCurbRingsTerrainCfg(SubTerrainCfg):
    height_range: tuple[float, float] = (0.03, 0.12)
    """Curb height at difficulty 0 and 1 [m]; each ring draws U(0.6, 1.0) x that."""
    ring_radii: tuple[float, ...] = (2.5, 5.0, 7.5, 10.0)
    """Distance from the spawn point to each ring's centre line [m]."""
    depth_range: tuple[float, float] = (0.15, 0.40)
    """Curb depth along the travel direction [m]."""

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
        body = spec.body("terrain")
        cx, cy = self.size[0] / 2.0, self.size[1] / 2.0
        geoms = [TerrainGeometry(geom=make_plane(body, self.size, 0.0, center_zero=False)[0],
                                 color=(0.5, 0.5, 0.5, 1.0))]
        lo, hi = self.height_range
        h_max = lo + float(difficulty) * (hi - lo)
        half = 0.5 * min(self.size)
        for r in self.ring_radii:
            d = float(rng.uniform(*self.depth_range))
            if r + d >= half:
                continue
            h = max(0.005, float(rng.uniform(0.6, 1.0)) * h_max)
            for px, py, sx, sy in ((cx, cy + r, r + d / 2, d / 2), (cx, cy - r, r + d / 2, d / 2),
                                   (cx + r, cy, d / 2, r - d / 2), (cx - r, cy, d / 2, r - d / 2)):
                g = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(sx, sy, h / 2.0),
                                  pos=(px, py, h / 2.0))
                geoms.append(TerrainGeometry(geom=g, color=(0.82, 0.82, 0.82, 1.0)))
        return TerrainOutput(origin=np.array((cx, cy, 0.0)), geometries=geoms)
