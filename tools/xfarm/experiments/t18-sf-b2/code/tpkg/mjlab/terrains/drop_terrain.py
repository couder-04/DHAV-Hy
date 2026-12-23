"""A single-cliff DROP sub-terrain, for training the landing.

mjlab ships no drop primitive (2026-08-26: the installed
``mjlab.terrains`` exposes 16 ``*TerrainCfg`` classes and none of them is a
cliff), so ``HfDropTerrainCfg`` lives here. The name matches the config the
operator supplied so their ``sub_terrains`` block works verbatim.

What it builds, per 8x8 tile:

    z = h  |=================:
           |   plateau       :
    z = 0  |                 :................
           +--- spawn -------+---- landing ---
                             ^ the cliff

A raised plateau covering the -x half of the tile, a flat apron at z = 0 over
the +x half, and the robot spawned ON the plateau facing the edge. Driving
forward walks it off a cliff of height ``h``; every other heading keeps it on
the plateau until it reaches a tile boundary, where the neighbouring tile is
also at z = 0, so the drop exists on all four sides.

``h`` is interpolated ``min_drop -> drop_height`` by the terrain curriculum's
difficulty, so early rows are a 20 cm step-down and only the top rows are the
full drop. That ramp is the whole point: dropped straight onto a 2 m cliff a
fresh policy learns to stop at the edge, not to land.

Box geometry rather than a heightfield: a cliff is a vertical face, and a
heightfield samples a single-valued surface on a grid, so a true vertical
edge is not representable -- it becomes a ramp one cell wide. The two boxes
here give an exact 90-degree face.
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

_THICK = 1.0  # slab thickness; prevents tunnelling through a thin plate


@dataclass(kw_only=True)
class HfDropTerrainCfg(SubTerrainCfg):
    """A plateau with a vertical cliff down to a flat landing apron."""

    drop_height: float = 2.0
    """Cliff height at difficulty 1.0, in metres."""
    min_drop: float = 0.2
    """Cliff height at difficulty 0.0, in metres."""
    plateau_frac: float = 0.5
    """Fraction of the tile's x extent occupied by the raised plateau."""
    horizontal_scale: float = 0.2
    """Unused; accepted so this reads like the heightfield configs beside it."""
    runway: float | None = None
    """Flat plateau between the +x edge of the spawn square and the cliff, in
    metres. ``None`` keeps the legacy spawn at the plateau centre (runway =
    ``size[0] * plateau_frac / 2 - spawn_size / 2``: 1.25 m on an 8 m tile)."""
    spawn_size: float = 1.5
    """Side of the square reserved for spawning, centred on the origin. Only
    read when ``runway`` is set; it must contain the reset event's
    ``pose_range`` (mjlab default x/y +-0.5, i.e. a 1.0 m square)."""

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        del rng  # deterministic: the curriculum row IS the randomisation
        body = spec.body("terrain")
        sx, sy = float(self.size[0]), float(self.size[1])
        h = float(self.min_drop) + float(difficulty) * (
            float(self.drop_height) - float(self.min_drop))
        px = sx * float(self.plateau_frac)  # plateau x extent

        # Landing apron: spans the WHOLE tile at z = 0, so the foot of the
        # cliff is continuous with the neighbouring tiles.
        apron = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(sx / 2.0, sy / 2.0, _THICK / 2.0),
            pos=(sx / 2.0, sy / 2.0, -_THICK / 2.0),
        )
        # Plateau: the -x half, top face at z = h.
        plateau = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(px / 2.0, sy / 2.0, (h + _THICK) / 2.0),
            pos=(px / 2.0, sy / 2.0, h - (h + _THICK) / 2.0),
        )
        # Spawn on the plateau, set back from the edge so there is room to
        # reach commanded speed before the cliff arrives. With ``runway`` set
        # the spawn square's +x side sits exactly ``runway`` short of the cliff
        # and the plateau behind it is left as rear margin.
        if self.runway is None:
            ox = px / 2.0
        else:
            ox = px - float(self.runway) - float(self.spawn_size) / 2.0
            if ox - float(self.spawn_size) / 2.0 < 0.0:
                raise ValueError(
                    f"runway {self.runway} + spawn_size {self.spawn_size} "
                    f"exceeds the {px} m plateau")
        origin = np.array([ox, sy / 2.0, h])
        return TerrainOutput(
            origin=origin,
            geometries=[
                TerrainGeometry(geom=apron, color=(0.50, 0.50, 0.55, 1.0)),
                TerrainGeometry(geom=plateau, color=(0.62, 0.58, 0.52, 1.0)),
            ],
        )


@dataclass(kw_only=True)
class HfDropPlatformTerrainCfg(SubTerrainCfg):
    """A square pedestal in the tile centre, dropping to flat on all 4 sides.

        top view (8x8 tile)            side view
        +-----------------+
        |      flat       |               +-----+  z = h
        |    +-------+    |               |spawn|
        |    | spawn |    |       ________|     |________  z = 0
        |    +-------+    |
        +-----------------+

    The robot spawns at the pedestal centre, so every heading -- and the
    velocity reset randomises yaw over +-pi -- reaches a lip after
    ``platform_size / 2`` metres, minus however far the reset pose_range
    moved it. ``h`` ramps ``min_drop -> drop_height`` with difficulty, as in
    ``HfDropTerrainCfg``.
    """

    drop_height: float = 2.0
    """Pedestal height at difficulty 1.0, in metres."""
    min_drop: float = 0.2
    """Pedestal height at difficulty 0.0, in metres."""
    platform_size: float = 3.0
    """Side of the square pedestal, in metres."""
    horizontal_scale: float = 0.2
    """Unused; accepted so this reads like the heightfield configs beside it."""

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        del rng  # deterministic: the curriculum row IS the randomisation
        body = spec.body("terrain")
        sx, sy = float(self.size[0]), float(self.size[1])
        h = float(self.min_drop) + float(difficulty) * (
            float(self.drop_height) - float(self.min_drop))
        a = float(self.platform_size)
        if a > min(sx, sy):
            raise ValueError(f"platform_size {a} exceeds the {sx}x{sy} tile")

        # Landing apron over the whole tile at z = 0, continuous with the
        # neighbouring tiles.
        apron = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(sx / 2.0, sy / 2.0, _THICK / 2.0),
            pos=(sx / 2.0, sy / 2.0, -_THICK / 2.0),
        )
        # Pedestal: a x a, centred, top face at z = h.
        platform = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(a / 2.0, a / 2.0, (h + _THICK) / 2.0),
            pos=(sx / 2.0, sy / 2.0, h - (h + _THICK) / 2.0),
        )
        origin = np.array([sx / 2.0, sy / 2.0, h])
        return TerrainOutput(
            origin=origin,
            geometries=[
                TerrainGeometry(geom=apron, color=(0.50, 0.50, 0.55, 1.0)),
                TerrainGeometry(geom=platform, color=(0.62, 0.58, 0.52, 1.0)),
            ],
        )
