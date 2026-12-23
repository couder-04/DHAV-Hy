"""CPU terramechanics force model for MuJoCo (0.5 ms substep, vectorized NumPy).

Implements:
- Bekker-Wong pressure-sinkage with elastic-plastic unloading (K_e) and viscous damping (R)
- Janosi-Hanamoto tangential shear traction vs. accumulated shear displacement j (with optional
  surface friction cap mu_surf for lubricated surfaces such as wet grass, plus slip-sinkage)
- Compaction rolling resistance (from radial normal-stress arc integration) + passive Rankine
  bulldozing resistance on fresh (unrutted) soil depth
- Adaptive wheel-arc midpoint quadrature (default M=12 points over [-theta_c, +theta_c])
- Rolling O(1) ring-buffer 2D sinkage-memory grid (ruts) around the robot
- Spatial terrain patch map supporting homogeneous tracks and mixed-patch fields

Usage with MuJoCo:
    engine = TerraEngine(model, wheel_geoms, patches=..., n_arc=12)
    engine.attach()                 # registers mjcb_passive
    ...
    # after each mj_step(model, data):
    engine.post_step(data)          # commits rut memory & updates stance state once per step
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np


def _cross3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fast inline 3D cross product avoiding np.cross dispatch overhead on small arrays."""
    out = np.empty(np.broadcast_shapes(a.shape, b.shape), dtype=np.float64)
    out[..., 0] = a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1]
    out[..., 1] = a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2]
    out[..., 2] = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    return out


def _dot3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fast inline 3D dot product along last axis."""
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]


@dataclass(frozen=True)
class TerrainPreset:
    """Bekker-Wong + Janosi-Hanamoto + unloading/damping/bulldozing parameters.

    Units:
        n          : [-] Bekker sinkage exponent
        k_c        : [N / m^(n+1)] cohesive modulus
        k_phi      : [N / m^(n+2)] frictional modulus
        c          : [Pa] soil cohesion
        phi_deg    : [deg] internal friction angle
        K          : [m] Janosi-Hanamoto shear deformation modulus
        K_e        : [Pa / m] elastic unloading stiffness (bounded below for passivity)
        R          : [Pa * s / m] vertical impact/plunge soil damping
        R_roll_frac: [-] fraction of R applied to horizontal rolling sweep v_f*sin(theta)
        mu_surf    : [-] optional surface Coulomb cap (None = uncapped c + p tan(phi))
        rho_s      : [kg / m^3] bulk soil density for Rankine bulldozing term
        c_bulldoze : [-] bulldozing multiplier (0 for rooted turf / elastic foam)
        beta_ss    : [-] slip-sinkage softening factor at high wheel slip
        k_res      : [-] residual-to-peak shear ratio for rooted turf/loam (1.0 = pure Janosi-Hanamoto)
        rigid      : bool; True for rigid surfaces (no terramechanics force injected)
        rgba       : visual colour for the soft track patch
        label      : short HUD description
    """
    name: str
    n: float
    k_c: float
    k_phi: float
    c: float
    phi_deg: float
    K: float
    K_e: float
    R: float
    R_roll_frac: float
    mu_surf: Optional[float]
    rho_s: float
    c_bulldoze: float
    beta_ss: float
    k_res: float = 1.0
    rigid: bool = False
    rgba: Tuple[float, float, float, float] = (0.3, 0.5, 0.2, 1.0)
    label: str = ""


# Presets grounded in section 2.2 of the design report (standard terramechanics &
# SCM tables; empirical rolling-resistance and sports-turf/wet-surface tribology literature).
# Parameters marked [GUESSED/TUNED] have no direct target-scale hardware measurements
# and are chosen to match published sinkage, C_rr, traction, and restitution bands.
PRESETS: Dict[str, TerrainPreset] = {
    "firm_turf": TerrainPreset(
        name="firm_turf",
        # Published range: n=0.6-0.8, k_c=20-60 kN/m^(n+1), k_phi=1000-3000 kN/m^(n+2)
        n=0.70,
        k_c=30_000.0,
        k_phi=1_800_000.0,
        # Published range: c=5-20 kPa, phi=20-30 deg, K=0.01-0.02 m
        c=10_000.0,
        phi_deg=26.0,
        K=0.010,
        # [GUESSED/TUNED] Root mat gives mostly elastic recovery -> short-turf C_rr 0.01-0.04
        K_e=1.0e6,          # below secant -> passive floor gives high elastic recovery
        R=1.35e5,           # [GUESSED/TUNED] vertical turf impact damping -> e_v in 0.05-0.25
        R_roll_frac=0.04,   # [GUESSED/TUNED] low rolling rate drag -> C_rr 0.01-0.04 at 1 & 3 m/s
        mu_surf=None,
        rho_s=1500.0,       # [GUESSED/TUNED] loam density (unused when c_bulldoze=0)
        c_bulldoze=0.0,     # [GUESSED/TUNED] rooted turf has no loose bow wave
        beta_ss=3.5,        # [GUESSED/TUNED] turf slip-sinkage tearing at high slip
        k_res=0.60,         # [GUESSED/TUNED] Wong hump-shaped root-mat residual shear ratio
        rigid=False,
        rgba=(0.18, 0.52, 0.16, 1.0),
        label="firm turf",
    ),
    "wet_grass": TerrainPreset(
        name="wet_grass",
        # [GUESSED/TUNED] Report est.: n=0.4-0.7, k_c=10-40 kN/m^(n+1), k_phi=400-1500 kN/m^(n+2)
        n=0.60,
        k_c=18_000.0,
        k_phi=800_000.0,
        # [GUESSED/TUNED] Report est.: c=1-8 kPa, phi=11-22 deg, K=0.015-0.03 m
        c=4_000.0,
        phi_deg=18.0,
        K=0.015,
        # [GUESSED/TUNED] Softer moist turf, moderate elastic recovery -> C_rr 0.03-0.10
        K_e=2.2e7,
        R=6.5e4,            # [GUESSED/TUNED] vertical wet-soil damping -> e_v in 0.05-0.25
        R_roll_frac=0.14,   # [GUESSED/TUNED] -> C_rr 0.03-0.10 at 1 & 3 m/s
        mu_surf=0.38,       # Published lubricated wet grass cap mu ~ 0.2-0.4
        rho_s=1600.0,       # [GUESSED/TUNED]
        c_bulldoze=0.18,    # [GUESSED/TUNED] slight wet surface sod drag
        beta_ss=3.0,        # [GUESSED/TUNED]
        k_res=0.72,         # [GUESSED/TUNED] slick grass-blade shearing drop at high slip
        rigid=False,
        rgba=(0.12, 0.42, 0.28, 1.0),
        label="wet grass",
    ),
    "dry_sand": TerrainPreset(
        name="dry_sand",
        # Published range: n=0.9-1.1, k_c=0-20 kN/m^(n+1), k_phi=800-1600 kN/m^(n+2)
        n=1.05,
        k_c=1_000.0,
        k_phi=1_050_000.0,
        # Published range: c=0-1.0 kPa, phi=28-35 deg, K=0.01-0.02 m
        c=800.0,
        phi_deg=33.0,
        K=0.010,
        # [GUESSED/TUNED] High K_e -> nearly pure plastic rutting, C_rr 0.15-0.30, e < 0.05
        K_e=4.0e7,
        R=4.5e4,            # [GUESSED/TUNED] granular energy dissipation on impact
        R_roll_frac=0.05,   # [GUESSED/TUNED] avoids unphysical sand hydroplaning at 3 m/s
        mu_surf=None,
        rho_s=1600.0,       # Published dry quartz sand bulk density ~1500-1650 kg/m^3
        c_bulldoze=0.20,    # [GUESSED/TUNED] scaled Rankine passive bow-wave drag
        beta_ss=3.5,        # [GUESSED/TUNED] strong granular excavation at high slip
        k_res=1.0,          # Loose sand: monotonic Janosi-Hanamoto (drop via slip-sinkage)
        rigid=False,
        rgba=(0.82, 0.72, 0.48, 1.0),
        label="dry sand",
    ),
    "mud": TerrainPreset(
        name="mud",
        # Published range: n=0.1-0.5, k_c=0-100 kN/m^(n+1), k_phi=10-300 kN/m^(n+2)
        n=0.50,
        k_c=3_500.0,
        k_phi=110_000.0,
        # Published range: c=0.5-5 kPa (mud), phi=2-15 deg, K=0.015-0.05 m
        c=4_800.0,
        phi_deg=14.0,
        K=0.015,
        # [GUESSED/TUNED] Plastic viscous mud -> deep ruts, C_rr 0.10-0.35, e < 0.05
        K_e=3.0e7,
        R=5.5e4,            # [GUESSED/TUNED] strong viscous mud impact damping
        R_roll_frac=0.05,   # [GUESSED/TUNED] avoids unphysical lift-out at 3 m/s
        mu_surf=None,
        rho_s=1750.0,       # [GUESSED/TUNED] wet mud bulk density
        c_bulldoze=0.20,    # [GUESSED/TUNED] cohesive + hydrostatic mud bow-wave drag
        beta_ss=3.5,        # [GUESSED/TUNED] strong wheel sinkage under slip in mud
        k_res=1.0,          # Mud: monotonic Janosi-Hanamoto (drop via slip-sinkage)
        rigid=False,
        rgba=(0.36, 0.25, 0.16, 1.0),
        label="mud",
    ),
    "foam": TerrainPreset(
        name="foam",
        # [GUESSED/TUNED] Linear viscoelastic mat (n=1.0, no plastic rutting)
        n=1.00,
        k_c=0.0,
        k_phi=1_400_000.0,  # [GUESSED/TUNED] ~12 mm static sinkage, ~45 mm peak drop sinkage
        # [GUESSED/TUNED] High grip rubber-on-foam (mu ~ 0.75)
        c=0.0,
        phi_deg=37.0,       # tan(37 deg) = 0.754 (in 0.6-0.9 band)
        K=0.010,            # [GUESSED/TUNED] crisp elastic shear build-up
        K_e=1_400_000.0,    # Purely elastic unloading (= k_phi -> zero permanent rut)
        R=7.5e3,            # [GUESSED/TUNED] viscoelastic impact damping -> e in 0.30-0.60
        R_roll_frac=0.35,   # [GUESSED/TUNED] viscoelastic hysteresis -> C_rr 0.02-0.08 at 1 & 3 m/s
        mu_surf=None,
        rho_s=80.0,         # [GUESSED/TUNED] foam density (unused when c_bulldoze=0)
        c_bulldoze=0.0,     # No bulldozing on a solid foam mat
        beta_ss=0.0,        # No soil excavation on elastic foam
        k_res=1.0,
        rigid=False,
        rgba=(0.30, 0.45, 0.78, 1.0),
        label="foam mat",
    ),
    "marble": TerrainPreset(
        name="marble",
        # Rigid wet marble: handled natively by MuJoCo rigid contacts (no terra force)
        n=1.0,
        k_c=0.0,
        k_phi=0.0,
        c=0.0,
        phi_deg=8.5,        # mu ~ 0.15
        K=0.005,
        K_e=0.0,
        R=0.0,
        R_roll_frac=0.0,
        mu_surf=0.15,
        rho_s=0.0,
        c_bulldoze=0.0,
        beta_ss=0.0,
        k_res=1.0,
        rigid=True,
        rgba=(0.76, 0.85, 0.92, 1.0),
        label="wet marble (rigid)",
    ),
}


@dataclass(frozen=True)
class SoftPatch:
    """Axis-aligned terrain patch in world (x, y) coordinates."""
    x0: float
    x1: float
    y0: float
    y1: float
    preset: str
    z_surf: float = 0.05


def read_wheel_dims(model: mujoco.MjModel, wheel_geoms: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    """Read wheel radius r and width b [m] directly from the MuJoCo wheel collision geoms."""
    radii = np.empty(len(wheel_geoms), dtype=np.float64)
    widths = np.empty(len(wheel_geoms), dtype=np.float64)
    for i, g in enumerate(wheel_geoms):
        gtype = int(model.geom_type[g])
        sz = model.geom_size[g]
        if gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            # MuJoCo cylinder size = (radius, half_length, 0)
            radii[i] = float(sz[0])
            widths[i] = float(2.0 * sz[1])
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            radii[i] = float(sz[0])
            widths[i] = float(2.0 * sz[1] + 2.0 * sz[0])
        elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            radii[i] = float(sz[0])
            widths[i] = float(2.0 * sz[0])
        else:
            radii[i] = float(sz[0]) if sz[0] > 0 else 0.086
            widths[i] = float(2.0 * sz[1]) if sz[1] > 0 else 0.054
    return radii, widths


class RollingRutGrid:
    """O(1) sliding 2D ring-buffer height/sinkage-memory grid centered around the robot.

    Stores permanent plastic rut depth (z_plast) and max historical sinkage (z_max)
    at cell resolution `cell` over a `size * cell` metre square window.
    Default: 256 x 256 cells at 0.015 m = 3.84 m x 3.84 m (fits cleanly in CPU L2 cache).
    """

    def __init__(self, size: int = 256, cell: float = 0.015):
        assert (size & (size - 1)) == 0, "grid size must be a power of 2"
        self.size = int(size)
        self.mask = self.size - 1
        self.half = self.size // 2
        self.cell = float(cell)
        self.inv_cell = 1.0 / self.cell
        self.z_max = np.zeros((self.size, self.size), dtype=np.float32)
        self.z_plast = np.zeros((self.size, self.size), dtype=np.float32)
        self.ix0 = 0
        self.iy0 = 0
        self._initialized = False

    def reset(self, cx: float = 0.0, cy: float = 0.0) -> None:
        self.z_max.fill(0.0)
        self.z_plast.fill(0.0)
        self.ix0 = int(np.floor(cx * self.inv_cell))
        self.iy0 = int(np.floor(cy * self.inv_cell))
        self._initialized = True

    def recenter(self, cx: float, cy: float) -> None:
        """Advance rolling window origin to (cx, cy), clearing only newly entered strips."""
        nx = int(np.floor(cx * self.inv_cell))
        ny = int(np.floor(cy * self.inv_cell))
        if not self._initialized:
            self.reset(cx, cy)
            return
        dx = nx - self.ix0
        dy = ny - self.iy0
        if dx == 0 and dy == 0:
            return
        if abs(dx) >= self.size or abs(dy) >= self.size:
            self.reset(cx, cy)
            return
        m = self.mask
        h = self.half
        if dx > 0:
            cols = np.arange(self.ix0 + h, nx + h) & m
            self.z_max[cols, :] = 0.0
            self.z_plast[cols, :] = 0.0
        elif dx < 0:
            cols = np.arange(nx - h, self.ix0 - h) & m
            self.z_max[cols, :] = 0.0
            self.z_plast[cols, :] = 0.0
        if dy > 0:
            rows = np.arange(self.iy0 + h, ny + h) & m
            self.z_max[:, rows] = 0.0
            self.z_plast[:, rows] = 0.0
        elif dy < 0:
            rows = np.arange(ny - h, self.iy0 - h) & m
            self.z_max[:, rows] = 0.0
            self.z_plast[:, rows] = 0.0
        self.ix0 = nx
        self.iy0 = ny

    def query(self, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized read of (z_max, z_plast) at world coordinates (x, y) of arbitrary shape."""
        gx = np.floor(x * self.inv_cell).astype(np.int64)
        gy = np.floor(y * self.inv_cell).astype(np.int64)
        in_win = (
            (gx >= self.ix0 - self.half) & (gx < self.ix0 + self.half) &
            (gy >= self.iy0 - self.half) & (gy < self.iy0 + self.half)
        )
        ix = gx & self.mask
        iy = gy & self.mask
        zm = np.where(in_win, self.z_max[ix, iy], 0.0)
        zp = np.where(in_win, self.z_plast[ix, iy], 0.0)
        return zm, zp

    def stamp(self, x: np.ndarray, y: np.ndarray, z_max_val: np.ndarray, z_plast_val: np.ndarray) -> None:
        """Vectorized max-commit of (z_max, z_plast) into the rolling grid."""
        gx = np.floor(x * self.inv_cell).astype(np.int64)
        gy = np.floor(y * self.inv_cell).astype(np.int64)
        in_win = (
            (gx >= self.ix0 - self.half) & (gx < self.ix0 + self.half) &
            (gy >= self.iy0 - self.half) & (gy < self.iy0 + self.half) &
            (z_max_val > 1e-6)
        )
        if not np.any(in_win):
            return
        ix = gx[in_win] & self.mask
        iy = gy[in_win] & self.mask
        np.maximum.at(self.z_max, (ix, iy), z_max_val[in_win].astype(np.float32))
        np.maximum.at(self.z_plast, (ix, iy), z_plast_val[in_win].astype(np.float32))


class TerraEngine:
    """Per-wheel vectorized terramechanics engine hooked into MuJoCo via mjcb_passive.

    Design for bit-identical off-patch execution:
    - Maintains a global bounding box of all non-rigid soft patches.
    - When the reference body (base or single wheel) is outside the padded bounding box,
      `passive_cb` returns immediately without touching `data.qfrc_passive`.
    - Inside `passive_cb` (which runs at every RK4 sub-stage), the rut grid is READ-ONLY
      so RK4 stage evaluations see a consistent, stateless force field.
    - `post_step(data)` is called once per accepted physics step (0.5 ms) to advance the
      rolling rut grid and stamp permanent plastic sinkage behind each wheel using the
      cached last evaluation (no redundant force recomputation).
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        wheel_geoms: Sequence[int],
        patches: Sequence[SoftPatch],
        n_arc: int = 12,
        grid_size: int = 256,
        grid_cell: float = 0.015,
        ref_body_id: Optional[int] = None,
        spin_axes_local: Optional[np.ndarray] = None,
    ):
        self.model = model
        self.wheel_geoms = np.asarray(wheel_geoms, dtype=np.int32)
        self.n_wheels = len(self.wheel_geoms)
        self.wheel_bodies = np.array([int(model.geom_bodyid[g]) for g in self.wheel_geoms], dtype=np.int32)
        self.wheel_roots = np.array([int(model.body_rootid[b]) for b in self.wheel_bodies], dtype=np.int32)
        self.ref_body_id = int(ref_body_id) if ref_body_id is not None else int(self.wheel_roots[0])

        self.radii, self.widths = read_wheel_dims(model, self.wheel_geoms)
        self.sim_dt = float(model.opt.timestep)

        # Read wheel spin axis in body frame from the hinge joint driving each wheel body
        if spin_axes_local is not None:
            self.spin_axes = np.asarray(spin_axes_local, dtype=np.float64).reshape(self.n_wheels, 3)
        else:
            axes = np.zeros((self.n_wheels, 3), dtype=np.float64)
            for i, b in enumerate(self.wheel_bodies):
                jnum = int(model.body_jntnum[b])
                jadr = int(model.body_jntadr[b])
                found = False
                for j in range(jadr, jadr + jnum):
                    if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_HINGE):
                        axes[i] = model.jnt_axis[j]
                        found = True
                        break
                if not found:
                    axes[i] = np.array([0.0, 1.0, 0.0])
                axes[i] /= max(np.linalg.norm(axes[i]), 1e-12)
            self.spin_axes = axes

        # Rotational stability cap: explicit tangential damping c_stab <= 0.70 * I_w / (r^2 * dt)
        # Prevents high-frequency wheel spin chatter at standstill with 0.5 ms RK4 step.
        self.c_stab = np.empty(self.n_wheels, dtype=np.float64)
        for i, b in enumerate(self.wheel_bodies):
            I_diag = model.body_inertia[b]
            I_spin = float(np.dot(I_diag, self.spin_axes[i] ** 2))
            if I_spin < 1e-5:
                I_spin = 0.5 * max(float(model.body_mass[b]), 0.5) * (self.radii[i] ** 2)
            self.c_stab[i] = 0.70 * I_spin / max((self.radii[i] ** 2) * self.sim_dt, 1e-9)

        self.n_arc = int(n_arc)
        # Normalized midpoint abscissae in (-1, 1) for adaptive [-theta_c, +theta_c] quadrature
        self._u_arc = -1.0 + (2.0 * np.arange(self.n_arc, dtype=np.float64) + 1.0) / self.n_arc
        self._lat_offs = np.array([-1.0 / 3.0, 0.0, 1.0 / 3.0], dtype=np.float64)

        # Spatial terrain patches (compiled into contiguous arrays for fast vectorized lookup)
        self.patches: List[SoftPatch] = list(patches)
        self._compile_patches()

        # Rolling 2D sinkage-memory grid
        self.grid = RollingRutGrid(size=grid_size, cell=grid_cell)

        # Per-wheel runtime state (updated only in post_step / reset, read-only inside RK4)
        self.stance_zmax = np.zeros(self.n_wheels, dtype=np.float64)
        self.last_sinkage = np.zeros(self.n_wheels, dtype=np.float64)
        self.last_normal_force = np.zeros(self.n_wheels, dtype=np.float64)
        self.last_drag_force = np.zeros(self.n_wheels, dtype=np.float64)
        self.last_preset_idx = np.full(self.n_wheels, -1, dtype=np.int32)
        self._cached_snap = None
        self._attached = False

    def _compile_patches(self) -> None:
        self._preset_names: List[str] = list(PRESETS.keys())
        self._preset_map: Dict[str, int] = {k: i for i, k in enumerate(self._preset_names)}
        self._soft_patches = [p for p in self.patches if not PRESETS[p.preset].rigid]
        n_p = len(self._soft_patches)
        self._p_x0 = np.array([p.x0 for p in self._soft_patches], dtype=np.float64)
        self._p_x1 = np.array([p.x1 for p in self._soft_patches], dtype=np.float64)
        self._p_y0 = np.array([p.y0 for p in self._soft_patches], dtype=np.float64)
        self._p_y1 = np.array([p.y1 for p in self._soft_patches], dtype=np.float64)
        self._p_z = np.array([p.z_surf for p in self._soft_patches], dtype=np.float64)
        self._p_pid = np.array([self._preset_map[p.preset] for p in self._soft_patches], dtype=np.int32)

        # Global AABB around all soft patches (padded by 1.5 m for robot reach) for O(1) fast skip
        if n_p > 0:
            self._bb_x0 = float(self._p_x0.min() - 1.5)
            self._bb_x1 = float(self._p_x1.max() + 1.5)
            self._bb_y0 = float(self._p_y0.min() - 1.5)
            self._bb_y1 = float(self._p_y1.max() + 1.5)
        else:
            self._bb_x0 = self._bb_x1 = self._bb_y0 = self._bb_y1 = 0.0

        # Precomputed preset parameter tables indexed by pid
        self._t_n = np.array([PRESETS[k].n for k in self._preset_names], dtype=np.float64)
        self._t_kc = np.array([PRESETS[k].k_c for k in self._preset_names], dtype=np.float64)
        self._t_kphi = np.array([PRESETS[k].k_phi for k in self._preset_names], dtype=np.float64)
        self._t_c = np.array([PRESETS[k].c for k in self._preset_names], dtype=np.float64)
        self._t_tanphi = np.array([np.tan(np.radians(PRESETS[k].phi_deg)) for k in self._preset_names], dtype=np.float64)
        self._t_Kp = np.array([np.tan(np.pi / 4.0 + np.radians(PRESETS[k].phi_deg) / 2.0) ** 2 for k in self._preset_names], dtype=np.float64)
        self._t_sqrtKp = np.sqrt(self._t_Kp)
        self._t_K = np.array([max(PRESETS[k].K, 1e-4) for k in self._preset_names], dtype=np.float64)
        self._t_Ke = np.array([PRESETS[k].K_e for k in self._preset_names], dtype=np.float64)
        self._t_R = np.array([PRESETS[k].R for k in self._preset_names], dtype=np.float64)
        self._t_Rroll = np.array([PRESETS[k].R * PRESETS[k].R_roll_frac for k in self._preset_names], dtype=np.float64)
        self._t_musurf = np.array([
            1e9 if PRESETS[k].mu_surf is None else float(PRESETS[k].mu_surf)
            for k in self._preset_names
        ], dtype=np.float64)
        self._t_rhos = np.array([PRESETS[k].rho_s for k in self._preset_names], dtype=np.float64)
        self._t_cbull = np.array([PRESETS[k].c_bulldoze for k in self._preset_names], dtype=np.float64)
        self._t_bss = np.array([PRESETS[k].beta_ss for k in self._preset_names], dtype=np.float64)
        self._t_kres = np.array([PRESETS[k].k_res for k in self._preset_names], dtype=np.float64)

    def reset(self, cx: float = 0.0, cy: float = 0.0) -> None:
        """Clear rut grid and per-wheel stance memory (call on teleport / episode reset)."""
        self.grid.reset(cx, cy)
        self.stance_zmax.fill(0.0)
        self.last_sinkage.fill(0.0)
        self.last_normal_force.fill(0.0)
        self.last_drag_force.fill(0.0)
        self.last_preset_idx.fill(-1)
        self._cached_snap = None

    def attach(self) -> None:
        mujoco.set_mjcb_passive(self.passive_cb)
        self._attached = True

    def detach(self) -> None:
        if self._attached:
            mujoco.set_mjcb_passive(None)
            self._attached = False

    def preset_at(self, x: float, y: float) -> Optional[str]:
        """Return preset name at world (x, y) across all patches (including rigid marble), or None."""
        for p in self.patches:
            if p.x0 <= x <= p.x1 and p.y0 <= y <= p.y1:
                return p.preset
        return None

    def _lookup_soft_patches(self, wx: np.ndarray, wy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized lookup of (preset_id, z_surf) for each wheel center (wx, wy). -1 if rigid/off-patch."""
        n_w = wx.shape[0]
        if self._p_x0.size == 0:
            return np.full(n_w, -1, dtype=np.int32), np.zeros(n_w, dtype=np.float64)
        hit = (
            (wx[:, None] >= self._p_x0[None, :]) & (wx[:, None] <= self._p_x1[None, :]) &
            (wy[:, None] >= self._p_y0[None, :]) & (wy[:, None] <= self._p_y1[None, :])
        )
        any_hit = np.any(hit, axis=1)
        first = np.argmax(hit, axis=1)
        pid = np.where(any_hit, self._p_pid[first], -1).astype(np.int32)
        z_s = np.where(any_hit, self._p_z[first], 0.0)
        return pid, z_s

    def _compute_forces(
        self,
        data: mujoco.MjData,
        cache_snap: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Core vectorized terramechanics evaluation for all wheels.

        Returns (F_world [N_w, 3], M_world_about_center [N_w, 3], p_centers [N_w, 3]).
        All forces are evaluated with read-only access to the rolling rut grid.
        """
        n_w = self.n_wheels
        F_out = np.zeros((n_w, 3), dtype=np.float64)
        M_out = np.zeros((n_w, 3), dtype=np.float64)

        p_w = data.geom_xpos[self.wheel_geoms]          # (n_w, 3) wheel centers
        pid, z_surf = self._lookup_soft_patches(p_w[:, 0], p_w[:, 1])
        active_mask = pid >= 0
        if not np.any(active_mask):
            if cache_snap:
                self._cached_snap = (pid, None)
            return F_out, M_out, p_w

        # Wheel orientations & spin axes in world frame
        R_w = data.xmat[self.wheel_bodies].reshape(n_w, 3, 3)
        e_l = (R_w * self.spin_axes[:, None, :]).sum(axis=2)  # (n_w, 3)

        # Forward tangent in wheel plane: e_f = norm(e_l x z_hat) = norm(e_l_y, -e_l_x, 0)
        fx = e_l[:, 1]
        fy = -e_l[:, 0]
        f_norm = np.hypot(fx, fy)
        upright = f_norm > 1e-3
        active_mask &= upright
        if not np.any(active_mask):
            if cache_snap:
                self._cached_snap = (pid, None)
            return F_out, M_out, p_w

        inv_fn = np.where(upright, 1.0 / np.where(upright, f_norm, 1.0), 0.0)
        e_f = np.zeros((n_w, 3), dtype=np.float64)
        e_f[:, 0] = fx * inv_fn
        e_f[:, 1] = fy * inv_fn
        e_d = _cross3(e_l, e_f)                         # (n_w, 3) downward radial in wheel plane
        ez_down = -e_d[:, 2]                            # cos(camber) > 0

        # Penetration of lowest rim point below nominal soft surface z_surf
        z_bot = p_w[:, 2] + self.radii * e_d[:, 2]
        z0 = z_surf - z_bot
        in_ground = active_mask & (z0 > 1e-6) & (ez_down > 0.2)
        if not np.any(in_ground):
            if cache_snap:
                self._cached_snap = (pid, None)
            return F_out, M_out, p_w

        # Slice active grounded wheels only (A <= n_w)
        idx_a = np.nonzero(in_ground)[0]
        p_a = p_w[idx_a]
        pid_a = pid[idx_a]
        z_surf_a = z_surf[idx_a]
        z0_a = z0[idx_a]
        r_a = self.radii[idx_a]
        b_a = self.widths[idx_a]
        ef_a = e_f[idx_a]
        el_a = e_l[idx_a]
        ed_a = e_d[idx_a]
        ez_a = ez_down[idx_a]
        c_stab_a = self.c_stab[idx_a]

        # Wheel spatial velocities from data.cvel (exact relative to subtree_com[rootid])
        b_ids = self.wheel_bodies[idx_a]
        r_ids = self.wheel_roots[idx_a]
        cvel_a = data.cvel[b_ids]
        omega_a = cvel_a[:, :3]
        v_sub_a = cvel_a[:, 3:]
        subcom_a = data.subtree_com[r_ids]
        v_center_a = v_sub_a + _cross3(omega_a, p_a - subcom_a)

        vf_a = _dot3(v_center_a, ef_a)
        vd_a = _dot3(v_center_a, ed_a)                      # vertical plunge rate (+ downward into soil)
        w_spin_a = _dot3(omega_a, el_a)

        # Terrain preset parameters
        n_exp = self._t_n[pid_a]
        k_c = self._t_kc[pid_a]
        k_phi = self._t_kphi[pid_a]
        c_coh = self._t_c[pid_a]
        tanphi = self._t_tanphi[pid_a]
        Kp = self._t_Kp[pid_a]
        sqrtKp = self._t_sqrtKp[pid_a]
        K_sh = self._t_K[pid_a]
        K_e = self._t_Ke[pid_a]
        R_damp = self._t_R[pid_a]
        R_roll = self._t_Rroll[pid_a]
        mu_surf = self._t_musurf[pid_a]
        rho_s = self._t_rhos[pid_a]
        c_bull = self._t_cbull[pid_a]
        beta_ss = self._t_bss[pid_a]
        k_res = self._t_kres[pid_a]

        # Slip-sinkage softening at high wheel slip
        v_rim = r_a * w_spin_a
        v_denom = np.maximum(np.maximum(np.abs(v_rim), np.abs(vf_a)), 0.25)
        slip_mag = np.clip(np.abs(v_rim - vf_a) / v_denom, 0.0, 1.0)
        k_eq = (k_c / b_a + k_phi) / (1.0 + beta_ss * (slip_mag * slip_mag))

        # Adaptive contact half-angle theta_c over submerged arc [-theta_c, +theta_c]
        cos_tc = np.clip(1.0 - z0_a / (r_a * ez_a), 0.05, 1.0)
        theta_c = np.arccos(cos_tc)
        dtheta = (2.0 * theta_c) / self.n_arc
        dA = b_a * r_a * dtheta

        # Quadrature angles (A, M)
        theta = theta_c[:, None] * self._u_arc[None, :]
        sin_t = np.sin(theta)
        cos_t = np.cos(theta)

        # Outward radial normal n_k and forward circumferential tangent t_k: (A, M, 3)
        n_k = sin_t[:, :, None] * ef_a[:, None, :] + cos_t[:, :, None] * ed_a[:, None, :]
        t_k = cos_t[:, :, None] * ef_a[:, None, :] - sin_t[:, :, None] * ed_a[:, None, :]

        # Arc point positions & depth below nominal surface z_k (A, M)
        r_k = r_a[:, None, None] * n_k
        p_k = p_a[:, None, :] + r_k
        z_k = np.maximum(0.0, z_surf_a[:, None] - p_k[:, :, 2])

        # Velocity of rim material points p_k in world frame: (A, M, 3)
        v_k = v_sub_a[:, None, :] + _cross3(omega_a[:, None, :], p_k - subcom_a[:, None, :])
        zdot_k = _dot3(v_k, n_k)

        # Query 2D rolling rut grid (read-only during RK4)
        rut_zm, rut_zp = self.grid.query(p_k[:, :, 0], p_k[:, :, 1])

        # Self-stance unloading depth (alias-free, C0-continuous at BDC and turnaround):
        # - Vertical drop (s_roll=0): remembers peak stance_zmax on this spot through rebound
        # - Steady rolling (s_roll=1): rear soil saw current BDC depth z0_a (not an old overshoot)
        s_roll = np.clip(np.abs(vf_a) / 0.10, 0.0, 1.0)
        z_st_eff = (1.0 - s_roll) * np.maximum(self.stance_zmax[idx_a], z0_a) + s_roll * z0_a
        z_self_peak = np.maximum(
            0.0,
            z_st_eff[:, None] - (1.0 - s_roll[:, None]) * r_a[:, None] * (1.0 - cos_t),
        )
        z_hist = np.where(zdot_k > 0.0, rut_zm, np.maximum(rut_zm, z_self_peak))

        # --- Bekker-Wong pressure-sinkage with thermodynamically passive elastic unloading ---
        z_safe = np.maximum(z_k, 1e-9)
        p_load = k_eq[:, None] * (z_safe ** n_exp[:, None])

        zh_safe = np.maximum(z_hist, 1e-9)
        p_hist = k_eq[:, None] * (zh_safe ** n_exp[:, None])
        min_Ke = np.maximum(1.0, n_exp[:, None]) * (p_hist / zh_safe)
        Ke_eff = np.maximum(K_e[:, None], min_Ke)
        z_plast_eff = np.maximum(rut_zp, np.maximum(0.0, z_hist - p_hist / Ke_eff))

        is_loading = (z_k >= z_hist) & (z_k > 1e-7)
        in_unload = (~is_loading) & (z_k > z_plast_eff)
        p_stat = np.where(
            is_loading,
            p_load,
            np.where(in_unload, Ke_eff * (z_k - z_plast_eff), 0.0),
        )

        in_contact = p_stat > 0.0
        # Decompose normal rate into vertical plunge (vd * cos_t) and rolling sweep (vf * sin_t)
        # so impact damping R sets drop restitution cleanly without unphysical lift-out at 3+ m/s.
        p_damp = R_damp[:, None] * (vd_a[:, None] * cos_t) + R_roll[:, None] * (vf_a[:, None] * sin_t)
        p_k_stress = np.where(in_contact, np.maximum(0.0, p_stat + p_damp), 0.0)

        dFn_mag = p_k_stress * dA[:, None]
        F_norm_k = -dFn_mag[:, :, None] * n_k

        # --- Janosi-Hanamoto tangential shear (longitudinal + lateral) ---
        v_t = _dot3(v_k, t_k)
        v_l = _dot3(v_k, el_a[:, None, :])
        v_slip_mag = np.hypot(v_t, v_l)

        # Soil-residence shear displacement: time a soil element spends under the wheel is
        # arc_dist / max(|vf|, v_min), so j = arc_dist * |v_slip| / max(|vf|, v_min) (~ L * i/(1-i)).
        entry_sign = np.where(vf_a >= 0.0, 1.0, -1.0)
        arc_dist = r_a[:, None] * np.abs(entry_sign[:, None] * theta_c[:, None] - theta)
        v_ground = np.maximum(np.abs(vf_a), 0.15)
        j_k = arc_dist * (v_slip_mag / v_ground[:, None])

        tau_mc = c_coh[:, None] + p_k_stress * tanphi[:, None]
        tau_max = np.minimum(tau_mc, mu_surf[:, None] * p_k_stress)
        u_j = j_k / K_sh[:, None]
        # Monotonic Janosi-Hanamoto (k_res=1.0) or Wong hump-shaped root-mat softening (k_res<1.0)
        soften = k_res[:, None] + (1.0 - k_res[:, None]) * np.exp(-np.maximum(0.0, u_j - 0.7) * 0.70)
        tau_jh = np.where(p_k_stress > 0.0, tau_max * (1.0 - np.exp(-u_j)) * soften, 0.0)

        # Explicit-RK4 rotational damping cap for tiny standstill slip velocities
        A_tot = np.maximum(np.sum(np.where(p_k_stress > 0.0, dA[:, None], 0.0), axis=1), 1e-6)
        tau_stab = (c_stab_a / A_tot)[:, None] * v_slip_mag
        tau_k = np.minimum(tau_jh, tau_stab)

        dFt_mag = tau_k * dA[:, None]
        inv_vs = 1.0 / np.maximum(v_slip_mag, 1e-9)
        dir_t = -(v_t * inv_vs)[:, :, None] * t_k - (v_l * inv_vs)[:, :, None] * el_a[:, None, :]
        F_shear_k = dFt_mag[:, :, None] * dir_t

        # Integrate arc forces and moments about wheel center (r_k x F_norm_k = 0)
        F_arc = np.sum(F_norm_k + F_shear_k, axis=1)
        M_arc = np.sum(_cross3(r_k, F_shear_k), axis=1)

        # --- Passive Rankine bulldozing resistance on fresh (unrutted) soil depth ---
        sgn_v = np.where(vf_a >= 0.0, 1.0, -1.0)
        p_ahead = p_a + (r_a * np.sin(theta_c) * sgn_v)[:, None] * ef_a
        _, rut_ahead_zp = self.grid.query(p_ahead[:, 0], p_ahead[:, 1])
        z_fresh = np.maximum(0.0, z0_a - rut_ahead_zp)
        R_bull = c_bull * b_a * (
            2.0 * c_coh * sqrtKp * z_fresh + 0.5 * rho_s * 9.81 * Kp * (z_fresh * z_fresh)
        ) * np.tanh(vf_a / 0.12)
        F_bull = -R_bull[:, None] * ef_a
        r_bull = (r_a - 0.5 * z0_a)[:, None] * ed_a
        M_bull = _cross3(r_bull, F_bull)

        F_tot = F_arc + F_bull
        M_tot = M_arc + M_bull

        F_out[idx_a] = F_tot
        M_out[idx_a] = M_tot

        if cache_snap:
            p0_a = k_eq * (np.maximum(z0_a, 1e-9) ** n_exp)
            min_Ke0 = np.maximum(1.0, n_exp) * (p0_a / np.maximum(z0_a, 1e-9))
            Ke0 = np.maximum(K_e, min_Ke0)
            zp0_a = np.maximum(0.0, z0_a - p0_a / Ke0)
            self._cached_snap = (
                pid,
                (
                    idx_a, p_a, ef_a, el_a, ed_a, r_a, b_a, theta_c, vf_a,
                    z0_a, zp0_a, v_center_a[:, 2], F_tot[:, 2], -_dot3(F_tot, ef_a),
                ),
            )

        return F_out, M_out, p_w

    def passive_cb(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """MuJoCo mjcb_passive callback: injects wheel terramechanics wrenches into qfrc_passive."""
        if self._p_x0.size == 0:
            return
        ref_p = data.xpos[self.ref_body_id]
        if (
            ref_p[1] < self._bb_y0 or ref_p[1] > self._bb_y1 or
            ref_p[0] < self._bb_x0 or ref_p[0] > self._bb_x1
        ):
            self._cached_snap = None
            return
        F_w, M_w, p_w = self._compute_forces(data, cache_snap=True)
        for i in range(self.n_wheels):
            if F_w[i, 0] != 0.0 or F_w[i, 1] != 0.0 or F_w[i, 2] != 0.0:
                mujoco.mj_applyFT(
                    model, data, F_w[i], M_w[i], p_w[i], int(self.wheel_bodies[i]), data.qfrc_passive
                )

    def post_step(self, data: mujoco.MjData) -> None:
        """Call once per accepted physics step (0.5 ms) to update rut grid, stance memory, and telemetry."""
        snap_pair = self._cached_snap
        if snap_pair is None:
            self.last_sinkage.fill(0.0)
            self.last_normal_force.fill(0.0)
            self.last_drag_force.fill(0.0)
            self.last_preset_idx.fill(-1)
            self.stance_zmax.fill(0.0)
            return

        ref_p = data.xpos[self.ref_body_id]
        self.grid.recenter(float(ref_p[0]), float(ref_p[1]))

        pid, snap = snap_pair
        self.last_preset_idx[:] = pid
        self.last_sinkage.fill(0.0)
        self.last_normal_force.fill(0.0)
        self.last_drag_force.fill(0.0)
        if snap is None:
            self.stance_zmax.fill(0.0)
            return

        idx_a, p_a, ef_a, el_a, ed_a, r_a, b_a, theta_c, vf_a, z0_a, zp0_a, vz_a, fn_a, fd_a = snap
        self.last_sinkage[idx_a] = z0_a
        self.last_normal_force[idx_a] = fn_a
        self.last_drag_force[idx_a] = fd_a

        lifted = self.last_sinkage <= 1e-6
        self.stance_zmax[lifted] = 0.0
        is_rolling = np.abs(vf_a) >= 0.05
        # While rolling onto fresh soil, track current BDC depth; while stationary/dropping, hold peak
        self.stance_zmax[idx_a] = np.where(is_rolling, z0_a, np.maximum(self.stance_zmax[idx_a], z0_a))

        # Stamp ruts behind BDC when rolling (alias-free), or at BDC when rebounding vertically
        is_rebound = (~is_rolling) & (vz_a > 0.01)
        do_stamp = is_rolling | is_rebound
        if not np.any(do_stamp):
            return

        sgn_v = np.where(vf_a >= 0.0, 1.0, -1.0)
        trail_dist = np.where(is_rolling, np.minimum(r_a * np.sin(theta_c) * 0.65, 0.025), 0.0)
        p_bdc = p_a[do_stamp] + (r_a[do_stamp, None] * ed_a[do_stamp])
        p_trail = p_bdc - (trail_dist[do_stamp] * sgn_v[do_stamp])[:, None] * ef_a[do_stamp]

        p_strips = p_trail[:, None, :] + (b_a[do_stamp, None] * self._lat_offs[None, :])[:, :, None] * el_a[do_stamp, None, :]
        zm_val = np.broadcast_to(
            np.where(is_rolling[do_stamp], z0_a[do_stamp], self.stance_zmax[idx_a[do_stamp]])[:, None],
            p_strips.shape[:2],
        )
        zp_val = np.broadcast_to(zp0_a[do_stamp, None], p_strips.shape[:2])
        self.grid.stamp(p_strips[:, :, 0].ravel(), p_strips[:, :, 1].ravel(), zm_val.ravel(), zp_val.ravel())

    def hud_lines(self, x: float, y: float) -> Tuple[str, str]:
        """Return (terrain_label, sinkage_str) for the GUI HUD."""
        p_name = self.preset_at(x, y)
        if p_name is None:
            return "rigid (standard)", "-"
        lbl = PRESETS[p_name].label or p_name
        s_mm = self.last_sinkage * 1000.0
        if self.n_wheels == 4:
            s_txt = f"FL {s_mm[0]:4.1f}  FR {s_mm[1]:4.1f}  RL {s_mm[2]:4.1f}  RR {s_mm[3]:4.1f} mm"
        else:
            s_txt = "  ".join(f"{v:.1f}" for v in s_mm) + " mm"
        return lbl, s_txt


def analytical_bekker_sinkage(
    W: float,
    r: float,
    b: float,
    preset: TerrainPreset,
) -> Tuple[float, float]:
    """Analytical small-sinkage Bekker-Wong (z0 [m], R_c [N]) for a rigid wheel of radius r, width b."""
    if preset.rigid or W <= 0.0:
        return 0.0, 0.0
    D = 2.0 * r
    k_eq = preset.k_c / b + preset.k_phi
    n = preset.n
    z0 = (3.0 * W / (b * (3.0 - n) * k_eq * np.sqrt(D))) ** (2.0 / (2.0 * n + 1.0))
    Rc = b * k_eq * (z0 ** (n + 1.0)) / (n + 1.0)
    return float(z0), float(Rc)
