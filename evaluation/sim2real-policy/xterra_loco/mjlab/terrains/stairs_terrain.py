"""A flat-centred stair arena sub-terrain for stair/obstacle training.

mjlab's ``BoxRandomStairsTerrainCfg`` builds a pyramid whose spawn origin is the
TOP platform, so a policy trained on it learns to walk DOWN the stairs (or falls
off the top).  The evaluation staircase starts at the bottom and asks the robot
to climb.  This terrain fixes the spawn side:

    side view (a cut through the centre)

                plateau at h_final
          ________
         /  step k
        /  step 2
       / step 1
      +----------------+  z = 0, flat spawn platform
              ^ spawn

The robot spawns on a flat central platform at z=0.  Concentric square rings of
solid boxes rise outward in every direction, so any command heading meets a
climbable stair.  Beyond the outermost ring the tile is a plateau at the final
height, continuous with the neighbouring tiles.

A vertical riser is required, so the geometry is box-based, not a heightfield.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from mjlab.terrains.terrain_generator import (
    SubTerrainCfg,
    TerrainGeometry,
    TerrainOutput,
)

_THICK = 1.0  # base slab thickness; prevents tunnelling through the floor


@dataclass(kw_only=True)
class BoxStairsArenaTerrainCfg(SubTerrainCfg):
    """Flat spawn platform surrounded by outward-rising stair rings."""

    step_width: float = 0.6
    """Radial width of each stair ring [m]."""
    step_height_range: tuple[float, float] = (0.06, 0.12)
    """Per-ring rise at difficulty 0/1.  Scaled by ``0.5 + 0.5*difficulty``
    inside the builder (same convention as mjlab's stair primitives)."""
    platform_width: float = 2.0
    """Side of the flat central spawn platform [m]."""
    border_width: float = 0.25
    """Flat margin left between the outermost ring and the tile edge [m]."""
    max_steps: int = 8
    """Cap on the number of rings.  Keeps the contact/raycast geometry bounded:
    beyond this the tile becomes a flat plateau at the final height."""

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        body = spec.body("terrain")
        sx, sy = float(self.size[0]), float(self.size[1])
        cx, cy = sx / 2.0, sy / 2.0

        # Base slab: top face at z=0, visible as the central spawn platform.
        base = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(sx / 2.0, sy / 2.0, _THICK / 2.0),
            pos=(cx, cy, -_THICK / 2.0),
        )
        geoms = [TerrainGeometry(geom=base, color=(0.50, 0.50, 0.55, 1.0))]

        half_platform = float(self.platform_width) / 2.0
        max_radius = min(sx, sy) / 2.0 - float(self.border_width)
        n_steps = int(max(0.0, (max_radius - half_platform) / self.step_width))
        n_steps = min(n_steps, int(self.max_steps))

        h_lo, h_hi = self.step_height_range
        scale = 0.5 + 0.5 * float(difficulty)
        h = 0.0
        outer = half_platform
        for k in range(n_steps):
            inner = half_platform + k * self.step_width
            outer = inner + self.step_width
            h += float(rng.uniform(h_lo, h_hi)) * scale
            t = (k + 1) / max(n_steps, 1)
            color = (0.35 + 0.25 * t, 0.45 + 0.20 * t, 0.65, 1.0)
            # Solid ring from the floor to h; the exposed inner face is the riser.
            for sy_ in (1.0, -1.0):
                box = body.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=(outer, self.step_width / 2.0, h / 2.0),
                    pos=(cx, cy + sy_ * (inner + outer) / 2.0, h / 2.0),
                )
                geoms.append(TerrainGeometry(geom=box, color=color))
            for sx_ in (1.0, -1.0):
                box = body.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=(self.step_width / 2.0, inner, h / 2.0),
                    pos=(cx + sx_ * (inner + outer) / 2.0, cy, h / 2.0),
                )
                geoms.append(TerrainGeometry(geom=box, color=color))

        # Outer plateau at the final height, continuous across tile borders.
        if n_steps > 0:
            plateau_color = (0.55, 0.55, 0.60, 1.0)
            for sy_ in (1.0, -1.0):
                box = body.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=(cx, (cy - outer) / 2.0, h / 2.0),
                    pos=(cx, cy + sy_ * (outer + cy) / 2.0, h / 2.0),
                )
                geoms.append(TerrainGeometry(geom=box, color=plateau_color))
            for sx_ in (1.0, -1.0):
                box = body.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=((cx - outer) / 2.0, outer, h / 2.0),
                    pos=(cx + sx_ * (outer + cx) / 2.0, cy, h / 2.0),
                )
                geoms.append(TerrainGeometry(geom=box, color=plateau_color))

        origin = np.array([cx, cy, 0.0])
        return TerrainOutput(origin=origin, geometries=geoms)
