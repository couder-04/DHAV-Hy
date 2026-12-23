#!/usr/bin/env python3
"""Frontal area of the robot (projection of its collision geoms onto the y-z plane, overlaps removed) in the standing pose.
Used for the air-drag estimate in configs/environment.yaml (air.frontal_area_m2). Laptop script (MuJoCo only).

    python scripts/frontal_area.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import obs  # noqa: E402


def main() -> int:
    robot = yaml.safe_load((ROOT / "configs/robot.yaml").read_text())
    c = obs.Contract(robot)
    m = mujoco.MjModel.from_xml_path(str(ROOT / "assets/xmls/scene_flat.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    for n, q in zip(c.names, c.default):
        d.qpos[m.joint(n).qposadr[0]] = q
    d.qpos[2] = 0.41
    mujoco.mj_forward(m, d)
    rng = np.random.default_rng(0)
    pts = []
    for g in range(m.ngeom):
        if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:      # visual-only geoms
            continue
        t = m.geom_type[g]
        if t == mujoco.mjtGeom.mjGEOM_PLANE or t == mujoco.mjtGeom.mjGEOM_HFIELD:
            continue
        s = m.geom_size[g]
        n = 3000
        if t == mujoco.mjtGeom.mjGEOM_BOX:
            loc = rng.uniform(-1, 1, (n, 3)) * s
        elif t == mujoco.mjtGeom.mjGEOM_CYLINDER:                       # radius s[0], half-length s[1] along local z
            r, a = s[0] * np.sqrt(rng.uniform(0, 1, n)), rng.uniform(0, 2 * np.pi, n)
            loc = np.stack([r * np.cos(a), r * np.sin(a), rng.uniform(-1, 1, n) * s[1]], 1)
        elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:                        # radius s[0], half-length s[1]
            loc = []
            while len(loc) < n:
                p = rng.uniform(-1, 1, 3) * np.array([s[0], s[0], s[0] + s[1]])
                zc = np.clip(p[2], -s[1], s[1])
                if np.hypot(p[0], p[1]) ** 2 + (p[2] - zc) ** 2 <= s[0] ** 2:
                    loc.append(p)
            loc = np.array(loc)
        elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
            v = rng.normal(size=(n, 3))
            loc = v / np.linalg.norm(v, axis=1, keepdims=True) * s[0] * rng.uniform(0, 1, (n, 1)) ** (1 / 3)
        else:
            continue
        pts.append((loc @ d.geom_xmat[g].reshape(3, 3).T) + d.geom_xpos[g])
    P = np.vstack(pts)
    cell = 0.01
    iy, iz = np.floor(P[:, 1] / cell).astype(int), np.floor(P[:, 2] / cell).astype(int)
    area = len({(a, b) for a, b in zip(iy, iz)}) * cell * cell
    print(f"frontal area (y-z projection of the collision geoms, standing pose, overlaps removed): {area:.3f} m^2")
    print(f"width {np.ptp(P[:, 1]):.3f} m, height {np.ptp(P[:, 2]):.3f} m, bounding rectangle {np.ptp(P[:, 1]) * np.ptp(P[:, 2]):.3f} m^2")
    return 0


if __name__ == "__main__":
    sys.exit(main())
