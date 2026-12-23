"""Field surfaces: materials, named presets, a seeded zone map, and the soft-ground force approximations.

Pure numpy. The Isaac-side `scripts/build_field.py` turns the zone map into colliders with physics materials, and
`scripts/run_policy.py` calls the force functions every physics step. What is a real simulation and what is an
approximation is listed in README.md ("Real simulation versus approximation").

All numbers in presets are ASSUMED engineering values for reasoning about the sim-to-sim gap, not measurements.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

WHEEL_RADIUS_M = 0.086
RR_COEFF_TOL = 5e-4


def rr_to_coeff(rr_m: float) -> float:
    """Metres -> unitless rolling-resistance coefficient (rolling FORCE = coeff x load). Edge conversion only."""
    return float(rr_m) / WHEEL_RADIUS_M


def rr_to_metres(coeff: float) -> float:
    """Unitless coefficient -> metres (rolling TORQUE = value x load). Edge conversion only."""
    return float(coeff) * WHEEL_RADIUS_M


# ----------------------------------------------------------------------
# materials
# ----------------------------------------------------------------------
MATERIAL_KEYS = {
    "static_friction": 0.6, "dynamic_friction": None, "restitution": 0.0,
    "rolling_resistance_m": 0.0,            # METRES (MuJoCo rolling-friction coefficient): drag torque = value * load
    "rolling_resistance_coeff": None,       # unitless value / wheel radius; documentation only, checked, never used
    "compliant_stiffness": 0.0,             # PhysX compliant contact, N/m (0 = rigid)  [VERIFY ON INSTANCE]
    "compliant_damping": 0.0,
    "viscous_drag": 0.0,                    # N per (m/s) on a wheel inside the zone (mud), OFF = 0
    "suction": 0.0,                         # N, time-dependent hold in the zone (mud), OFF = 0
    "suction_tau_s": 1.0,
    "sinkage_k": 0.0,                       # Bekker-like modulus (Pa/m^n), 0 = no sinkage approximation
    "sinkage_n": 1.0, "sinkage_max_m": 0.03,
}


@dataclass
class Material:
    name: str
    static_friction: float = 0.6
    dynamic_friction: float | None = None
    restitution: float = 0.0
    rolling_resistance_m: float = 0.0
    rolling_resistance_coeff: float | None = None   # documentation only (see to_coeff); physics uses the metre value
    compliant_stiffness: float = 0.0
    compliant_damping: float = 0.0
    viscous_drag: float = 0.0
    suction: float = 0.0
    suction_tau_s: float = 1.0
    sinkage_k: float = 0.0
    sinkage_n: float = 1.0
    sinkage_max_m: float = 0.03

    @property
    def dyn(self) -> float:
        return self.static_friction if self.dynamic_friction is None else self.dynamic_friction


def material_from_dict(name: str, d: dict) -> Material:
    bad = set(d) - set(MATERIAL_KEYS)
    if bad:
        raise ValueError(f"material {name!r}: unknown keys {sorted(bad)}")
    coerced = {k: (None if v is None else float(v)) for k, v in d.items()}
    m = Material(name=name, **coerced)
    if m.rolling_resistance_coeff is not None and abs(m.rolling_resistance_coeff - rr_to_coeff(m.rolling_resistance_m)) > RR_COEFF_TOL:
        raise ValueError(f"material {name!r}: rolling_resistance_coeff {m.rolling_resistance_coeff} does not equal "
                         f"rolling_resistance_m / {WHEEL_RADIUS_M} = {rr_to_coeff(m.rolling_resistance_m):.4f}")
    return m


# ----------------------------------------------------------------------
# zone map
# ----------------------------------------------------------------------
@dataclass
class ZoneMap:
    """Raster of material indices over the playable field, plus the material table."""
    x0: float
    y0: float
    cell: float
    grid: np.ndarray                      # [ny, nx] int, index into `materials`
    materials: list[Material]
    mat_index: dict = field(default_factory=dict)

    def material_at(self, x: float, y: float) -> Material:
        ix = int(np.clip((x - self.x0) // self.cell, 0, self.grid.shape[1] - 1))
        iy = int(np.clip((y - self.y0) // self.cell, 0, self.grid.shape[0] - 1))
        return self.materials[int(self.grid[iy, ix])]

    def rects(self) -> list[tuple[float, float, float, float, int]]:
        """Disjoint rectangles (x0, y0, x1, y1, material index) covering the raster exactly (greedy run merge)."""
        return merge_rects(self.grid, self.x0, self.y0, self.cell)


def merge_rects(grid: np.ndarray, x0: float, y0: float, cell: float):
    """Cover an integer raster with few disjoint rectangles: merge horizontal runs, then identical runs stacked
    in consecutive rows."""
    ny, nx = grid.shape
    open_: dict[tuple[int, int, int], list[int]] = {}     # (ix0, ix1, mat) -> [iy_start, iy_last]
    out = []
    for iy in range(ny + 1):
        runs = set()
        if iy < ny:
            row = grid[iy]
            s = 0
            for ix in range(1, nx + 1):
                if ix == nx or row[ix] != row[s]:
                    runs.add((s, ix, int(row[s])))
                    s = ix
        for key in list(open_):
            if key not in runs:
                a, b = open_.pop(key)
                out.append((x0 + key[0] * cell, y0 + a * cell, x0 + key[1] * cell, y0 + (b + 1) * cell, key[2]))
        for key in runs:
            if key in open_:
                open_[key][1] = iy
            else:
                open_[key] = [iy, iy]
    return out


def build_zone_map(field_cfg: dict, base: str, overrides: dict | None = None, seed: int = 0) -> ZoneMap:
    """Zone map for one episode. ``base`` names the material of the whole field; the field config's fixed zones and
    seeded random patches are laid over it. ``overrides`` replaces material parameters (used by the friction and
    rolling-resistance sweeps), e.g. {"static_friction": 0.3}."""
    mats = {n: material_from_dict(n, dict(d)) for n, d in field_cfg["materials"].items()}
    if base not in mats:
        raise KeyError(f"unknown base material {base!r}; known: {sorted(mats)}")
    if overrides:
        m = mats[base]
        for k, v in overrides.items():
            if k not in MATERIAL_KEYS:
                raise KeyError(f"unknown override {k!r}")
            setattr(m, k, v)
        if "static_friction" in overrides and "dynamic_friction" not in overrides:
            m.dynamic_friction = None
    names = list(mats)
    idx = {n: i for i, n in enumerate(names)}
    g = field_cfg["geometry"]
    half_l = g["length_m"] / 2 + g["margin_m"]
    half_w = g["width_m"] / 2 + g["margin_m"]
    cell = float(field_cfg["zones"]["cell_m"])
    nx, ny = int(round(2 * half_l / cell)), int(round(2 * half_w / cell))
    grid = np.full((ny, nx), idx[base], dtype=np.int32)
    x0, y0 = -half_l, -half_w

    def paint(rx0, ry0, rx1, ry1, mat):
        ia, ib = int(np.floor((rx0 - x0) / cell)), int(np.ceil((rx1 - x0) / cell))
        ja, jb = int(np.floor((ry0 - y0) / cell)), int(np.ceil((ry1 - y0) / cell))
        grid[max(ja, 0):max(min(jb, ny), 0), max(ia, 0):max(min(ib, nx), 0)] = idx[mat]

    for z in field_cfg["zones"].get("fixed", []) or []:
        paint(*z["rect"], z["material"])
    pg = field_cfg["zones"].get("random_patches") or {}
    if pg.get("enabled"):
        rng = np.random.default_rng(int(pg.get("seed", seed)) + int(seed))
        for _ in range(int(pg["count"])):
            w, h = rng.uniform(*pg["size_m"], 2)
            cx = rng.uniform(x0 + w / 2, x0 + 2 * half_l - w / 2)
            cy = rng.uniform(y0 + h / 2, y0 + 2 * half_w - h / 2)
            paint(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, str(rng.choice(pg["materials"])))
    return ZoneMap(x0, y0, cell, grid, [mats[n] for n in names], idx)


# ----------------------------------------------------------------------
# soft-ground force approximations (per wheel, per physics step)
# ----------------------------------------------------------------------
def rolling_resistance_torque(rr_m: float, normal_load: float, wheel_omega: float, omega0: float = 1.0) -> float:
    """Resisting wheel-axle torque (N.m) for a rolling-resistance coefficient in METRES: torque = rr_m x N, which is
    exactly what MuJoCo's contact rolling friction (condim 6) produces. Smoothed through zero speed with
    tanh(omega/omega0) so it does not chatter. Opposes wheel rotation. (No wheel radius appears: the metre unit
    is already a torque per newton.)"""
    return -rr_m * max(normal_load, 0.0) * float(np.tanh(wheel_omega / omega0))


def rolling_friction_torque_vec(rr_m: float, normal_load: float, w_wheel_world, ground_normal=(0.0, 0.0, 1.0),
                                omega0: float = 1.0) -> np.ndarray:
    """Emulation of MuJoCo's contact rolling friction (condim 6) as a torque on the WHEEL BODY, world frame.

    MuJoCo's rolling friction resists the relative angular velocity of the two touching bodies about the two axes
    tangent to the contact, with limit rr_m x normal force; the reaction goes to the ground. So: take the wheel's
    angular velocity, drop its component along the ground normal (that is torsional friction, a different term), and
    oppose the rest with magnitude rr_m x N, smoothed with tanh. For a wheel spinning about its axle this is exactly
    `rolling_resistance_torque`; unlike it, this also resists the wheel tilting about the forward axis, which matters
    for the whole-robot dynamics (see README)."""
    w = np.asarray(w_wheel_world, dtype=np.float64)
    n = np.asarray(ground_normal, dtype=np.float64)
    n = n / np.linalg.norm(n)
    w_t = w - float(w @ n) * n
    sp = float(np.linalg.norm(w_t))
    if sp < 1e-9 or rr_m <= 0.0:
        return np.zeros(3)
    return -rr_m * max(normal_load, 0.0) * float(np.tanh(sp / omega0)) * w_t / sp


def viscous_drag_force(c: float, v_world, max_force: float | None = None) -> np.ndarray:
    """Mud viscous drag on a wheel body: F = -c v (N), optionally capped at `max_force` newtons. Uncapped, a linear drag grows without
    limit with speed: c = 20 N s/m gave 180 N per wheel at 9 m/s (3x the robot's weight) and stopped any wheeled robot, which
    was an artefact of the constant and not a result about the policy."""
    f = -c * np.asarray(v_world, dtype=np.float64)
    if max_force is not None:                          # a cap of 0 is a cap: a wheel in the air (zero load) feels no soil drag
        n = float(np.linalg.norm(f))
        if n > max_force:
            f = f * (max(max_force, 0.0) / n)
    return f


def suction_scale(t_in_zone_s: float, tau_s: float) -> float:
    """Time-dependent suction build-up 1 - exp(-t/tau), 0 at entry, saturating at 1."""
    return float(1.0 - np.exp(-max(t_in_zone_s, 0.0) / max(tau_s, 1e-6)))


def suction_force(s0: float, t_in_zone_s: float, tau_s: float, v_world) -> np.ndarray:
    """Hold force opposing wheel-body motion: magnitude s0 * build-up, direction -v/|v| (smoothed)."""
    v = np.asarray(v_world, dtype=np.float64)
    sp = float(np.linalg.norm(v))
    return -s0 * suction_scale(t_in_zone_s, tau_s) * v / max(sp, 0.1)


def bekker_sinkage(normal_load: float, width: float, patch_len: float, k: float, n: float, z_max: float) -> float:
    """Static sinkage z from p = k z^n with pressure p = N / (width * patch_len). Capped at z_max. 0 if k == 0."""
    if k <= 0.0:
        return 0.0
    p = max(normal_load, 0.0) / max(width * patch_len, 1e-9)
    return float(min((p / k) ** (1.0 / n), z_max))


def compaction_resistance(normal_load: float, width: float, patch_len: float, k: float, n: float,
                          z_max: float) -> float:
    """Motion resistance from sinking a plate of the wheel's width: R = b k z^(n+1) / (n+1) (N). A simplified
    Bekker-style compaction term, NOT a validated wheel-soil model (see README)."""
    z = bekker_sinkage(normal_load, width, patch_len, k, n, z_max)
    return float(width * k * z ** (n + 1) / (n + 1)) if z > 0 else 0.0
