"""Real-life environment models, independent of the simulator (pure numpy; used by MuJoCo and Isaac backends alike).

What is modelled, all optional and OFF by default (configs/environment.yaml; every number there is tagged SOURCED / ANCHORED /
ASSUMPTION):

  Terrain          uneven pitch: long swells + lumps + divots + a drainage crown, as ONE fixed seeded height grid that both
                   the MuJoCo height field and the Isaac Sim mesh are sampled from (so both simulators see the same ground)
  SurfaceField     spatially varying, correlated friction; wet patches; mud patches; rolling resistance, soil contact
                   stiffness and a compaction-resistance estimate that follow moisture and mud
  Mud              mud picked up by a wheel (extra weight, extra rolling resistance), viscous drag and suction in mud
  AirDrag / Wind   0.5 rho Cd A |v_rel| v_rel on the trunk, with a steady wind plus Ornstein-Uhlenbeck gusts
  SlipFriction     friction falls from its peak towards a sliding value as the wheel slips
  Battery          torque limit shrinks with electrical load and with the energy used
  Thermal          per-joint winding temperature from torque^2, derating the joint's torque limit

Honest limits: PhysX has no soil model. Soft ground is a spring-damper contact (PhysX compliant contact / MuJoCo solref) plus an
explicit compaction-resistance force; mud sticking is an explicit force and weight model, not a granular simulation; the wheel never
leaves a rut. The terrain is rigid.
"""

from __future__ import annotations

import copy
import math
import zlib
from dataclasses import dataclass

import numpy as np
import yaml

from . import ground

G = 9.81


def _rng(seed: int, tag: str) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed) & 0xFFFFFFFF, zlib.crc32(tag.encode())]))


def _smoothstep(s):
    s = np.clip(s, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


class Grid:
    """Regular grid of values over a rectangle with bilinear lookup. Row index = y, column index = x."""

    def __init__(self, x0: float, x1: float, y0: float, y1: float, res: float):
        self.x0, self.y0, self.res = float(x0), float(y0), float(res)
        self.nx = int(round((x1 - x0) / res)) + 1
        self.ny = int(round((y1 - y0) / res)) + 1
        self.x1, self.y1 = self.x0 + (self.nx - 1) * res, self.y0 + (self.ny - 1) * res
        self.xs = self.x0 + res * np.arange(self.nx)
        self.ys = self.y0 + res * np.arange(self.ny)

    def mesh(self):
        return np.meshgrid(self.xs, self.ys)          # X, Y with shape (ny, nx)

    def lookup(self, data: np.ndarray, x, y):
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        fx = np.clip((x - self.x0) / self.res, 0.0, self.nx - 1 - 1e-9)
        fy = np.clip((y - self.y0) / self.res, 0.0, self.ny - 1 - 1e-9)
        ix, iy = np.floor(fx).astype(int), np.floor(fy).astype(int)
        ax, ay = fx - ix, fy - iy
        return ((1 - ax) * (1 - ay) * data[iy, ix] + ax * (1 - ay) * data[iy, ix + 1]
                + (1 - ax) * ay * data[iy + 1, ix] + ax * ay * data[iy + 1, ix + 1])


def _cos_field(rng, n_modes: int, wavelength, X, Y, rms: float) -> np.ndarray:
    """Sum of random plane waves with log-uniform wavelengths, scaled to the requested rms (random-phase spectral synthesis)."""
    lam = np.exp(rng.uniform(np.log(wavelength[0]), np.log(wavelength[1]), n_modes))
    th, ph = rng.uniform(0, 2 * math.pi, n_modes), rng.uniform(0, 2 * math.pi, n_modes)
    k = 2 * math.pi / lam
    out = np.zeros_like(X)
    for i in range(n_modes):
        out += math.sqrt(2.0 / n_modes) * np.cos(k[i] * (math.cos(th[i]) * X + math.sin(th[i]) * Y) + ph[i])
    return rms * out


# ---------------------------------------------------------------------------------------------------- terrain
class Terrain:
    """Height grid z(x, y) of an uneven pitch. Deterministic from (cfg, seed). z = 0 is the nominal pitch level."""

    def __init__(self, cfg: dict, extent, seed: int | None = None):
        self.cfg = cfg
        seed = cfg["seed"] if seed is None else seed
        self.grid = Grid(*extent, cfg["res_m"])
        X, Y = self.grid.mesh()
        rng = _rng(seed, "terrain")
        z = np.zeros_like(X)
        for name in ("swell", "bumps"):
            lay = cfg[name]
            if lay["rms_m"] > 0:
                z += _cos_field(rng, int(lay["modes"]), lay["wavelength_m"], X, Y, float(lay["rms_m"]))
        dv = cfg["divots"]
        area = (self.grid.x1 - self.grid.x0) * (self.grid.y1 - self.grid.y0)
        n_div = int(round(dv["density_per_100m2"] * area / 100.0))
        if n_div > 0 and dv["depth_m"][1] > 0:
            cx = rng.uniform(self.grid.x0, self.grid.x1, n_div)
            cy = rng.uniform(self.grid.y0, self.grid.y1, n_div)
            rad = rng.uniform(*dv["radius_m"], n_div)
            dep = rng.uniform(*dv["depth_m"], n_div)
            for i in range(n_div):                              # local window only: each divot is compact
                r = 3.0 * rad[i] / 2.0
                ia, ib = max(int((cx[i] - r - self.grid.x0) / self.grid.res), 0), min(int((cx[i] + r - self.grid.x0) / self.grid.res) + 2, self.grid.nx)
                ja, jb = max(int((cy[i] - r - self.grid.y0) / self.grid.res), 0), min(int((cy[i] + r - self.grid.y0) / self.grid.res) + 2, self.grid.ny)
                d2 = (X[ja:jb, ia:ib] - cx[i]) ** 2 + (Y[ja:jb, ia:ib] - cy[i]) ** 2
                z[ja:jb, ia:ib] -= dep[i] * np.exp(-d2 / (2.0 * (rad[i] / 2.0) ** 2))
        half_w = max(abs(self.grid.y0), abs(self.grid.y1))
        z += float(cfg["crown_m"]) * (1.0 - (Y / half_w) ** 2)
        self.z = z
        gy, gx = np.gradient(z, self.grid.res)
        self.dzdx, self.dzdy = gx, gy

    def height(self, x, y):
        return self.grid.lookup(self.z, x, y)

    def normal(self, x, y):
        gx, gy = self.grid.lookup(self.dzdx, x, y), self.grid.lookup(self.dzdy, x, y)
        n = np.stack([-gx, -gy, np.ones_like(gx)], axis=-1)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)

    def straightedge_deviation_m(self, length_m: float = 3.0, along: str = "x", n: int = 4000, seed: int = 0) -> np.ndarray:
        """Deviation of the surface below/above a straight line between two points `length_m` apart (the FIFA evenness test),
        sampled at random positions. Returns the maximum |deviation| of each sampled straightedge."""
        rng = _rng(seed, "straightedge")
        out = np.zeros(n)
        t = np.linspace(0.0, 1.0, int(length_m / self.grid.res) + 1)
        for i in range(n):
            x0 = rng.uniform(self.grid.x0, self.grid.x1 - length_m)
            y0 = rng.uniform(self.grid.y0, self.grid.y1 - length_m)
            xs, ys = (x0 + length_m * t, np.full_like(t, y0)) if along == "x" else (np.full_like(t, y0), x0 + length_m * t)
            if along != "x":
                ys = np.clip(ys, self.grid.y0, self.grid.y1)
            h = self.height(xs, ys)
            out[i] = np.max(np.abs(h - (h[0] + (h[-1] - h[0]) * t)))
        return out


# ---------------------------------------------------------------------------------------------------- surface
class SurfaceField:
    """Moisture, mud and friction noise as fields over the pitch; turns them into a `ground.Material` anywhere."""

    def __init__(self, cfg: dict, extent, robot_mass_kg: float = 22.914, seed: int | None = None):
        self.cfg = cfg
        seed = cfg["seed"] if seed is None else seed
        self.grid = Grid(*extent, 0.5)
        X, Y = self.grid.mesh()
        rng = _rng(seed, "surface")
        ell = float(cfg["mu_corr_len_m"])
        self.noise = _cos_field(rng, 40, (ell, 4.0 * ell), X, Y, 1.0)            # unit-variance correlated noise
        area = (self.grid.x1 - self.grid.x0) * (self.grid.y1 - self.grid.y0)

        def blobs(spec, with_level):
            field = np.zeros_like(X)
            n = int(round(spec["density_per_1000m2"] * area / 1000.0))
            for _ in range(n):
                cx, cy = rng.uniform(self.grid.x0, self.grid.x1), rng.uniform(self.grid.y0, self.grid.y1)
                R = rng.uniform(*spec["radius_m"])
                lvl = rng.uniform(*spec["moisture"]) if with_level else 1.0
                d = np.hypot(X - cx, Y - cy)
                field = np.maximum(field, lvl * _smoothstep(1.0 - d / R))
            for cx, cy, R, lvl in (spec.get("fixed") or []):                      # patches placed by hand (e.g. on the dash lane)
                field = np.maximum(field, float(lvl) * _smoothstep(1.0 - np.hypot(X - cx, Y - cy) / float(R)))
            return field

        wet = blobs(cfg["wet_patches"], True)
        mud = blobs(dict(cfg["mud_patches"], moisture=None), False)
        g = float(cfg["weather_moisture"])
        self.moist = 1.0 - (1.0 - g) * (1.0 - np.maximum(wet, mud))               # mud is also wet
        self.mud = mud
        self.m_eff = robot_mass_kg / 4.0                                          # sprung mass per wheel, for the damping

    def sample(self, x, y):
        return (float(self.grid.lookup(self.moist, x, y)), float(self.grid.lookup(self.mud, x, y)), float(self.grid.lookup(self.noise, x, y)))

    def material_at(self, x: float, y: float, mud_cfg: dict | None = None) -> ground.Material:
        c = self.cfg
        w, m, nz = self.sample(x, y)
        lerp = lambda a, b, t: a + (b - a) * t                                     # noqa: E731
        mu = c["mu_dry"] * (1.0 + c["mu_noise_rel"] * nz) * (1.0 - c["mu_wet_drop"] * w)
        mu = lerp(mu, c["mu_mud"], m)
        mu = float(np.clip(mu, c["mu_min"], c["mu_max"]))
        rr = lerp(c["rolling_m_dry"] * (1.0 + c["rolling_wet_gain"] * w), c["rolling_m_mud"], m)
        ks = c["contact_stiffness_N_per_m"]
        k = lerp(lerp(ks["dry"], ks["wet"], w), ks["mud"], m)
        damp = 2.0 * c["contact_damping_ratio"] * math.sqrt(k * self.m_eff)
        sk, sm = c["sinkage_k_Pa"], c["sinkage_max_m"]
        mat = ground.Material(
            name="env", static_friction=mu, dynamic_friction=mu, rolling_resistance_m=float(rr),
            compliant_stiffness=float(k), compliant_damping=float(damp),
            sinkage_k=float(lerp(lerp(sk["dry"], sk["wet"], w), sk["mud"], m)), sinkage_n=float(c["sinkage_n"]),
            sinkage_max_m=float(lerp(lerp(sm["dry"], sm["wet"], w), sm["mud"], m)))
        if mud_cfg and mud_cfg.get("enabled"):
            mat.viscous_drag = float(mud_cfg["viscous_drag_Ns_per_m"] * m)
            mat.suction = float(mud_cfg["suction_N"] * m)
            mat.suction_tau_s = float(mud_cfg["suction_tau_s"])
        return mat


# ---------------------------------------------------------------------------------------------------- air
class Air:
    """Aerodynamic drag on the trunk with wind. F = -0.5 rho CdA |v - w| (v - w); wind = steady + Ornstein-Uhlenbeck gusts."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.cda = float(cfg["cd"]) * float(cfg["frontal_area_m2"])
        self.reset(0)

    def reset(self, seed: int):
        rng = _rng(seed, "wind")
        c = self.cfg
        speed = rng.uniform(*c["wind_mean_mps"])
        ang = rng.uniform(0, 2 * math.pi)
        self.mean = np.array([speed * math.cos(ang), speed * math.sin(ang), 0.0])
        self.gust = np.zeros(3)
        self.rng = rng

    def step(self, dt: float):
        tau, sig = float(self.cfg["gust_tau_s"]), float(self.cfg["gust_sigma_mps"])
        a = math.exp(-dt / tau)
        self.gust = a * self.gust + sig * math.sqrt(1.0 - a * a) * self.rng.standard_normal(3) * np.array([1.0, 1.0, 0.3])

    @property
    def wind(self) -> np.ndarray:
        return self.mean + self.gust

    def force(self, v_world) -> np.ndarray:
        v_rel = np.asarray(v_world, dtype=np.float64) - self.wind
        return -0.5 * float(self.cfg["rho_kg_m3"]) * self.cda * np.linalg.norm(v_rel) * v_rel


# ---------------------------------------------------------------------------------------------------- slip friction
def slip_ratio(omega: float, wheel_r: float, v_fwd: float, floor: float = 0.3) -> float:
    """(wheel rim speed - ground speed) / max(|rim speed|, |ground speed|, floor)."""
    rim = omega * wheel_r
    return (rim - v_fwd) / max(abs(rim), abs(v_fwd), floor)


def slip_friction_scale(slip: float, sliding_ratio: float, slip_scale: float) -> float:
    """1 at zero slip, falling smoothly to `sliding_ratio` at large slip."""
    return sliding_ratio + (1.0 - sliding_ratio) * math.exp(-abs(slip) / slip_scale)


# ---------------------------------------------------------------------------------------------------- deformable soil
class SoilDeformation:
    """Plastic rutting / sinkage memory over the pitch. Wheels compact soft soil under load, leaving a rut that
    subsequent wheels feel and reducing bulldozing resistance when rolling in an already-compacted track."""

    def __init__(self, cfg: dict, extent, res_m: float = 0.20):
        self.cfg = cfg
        self.grid = Grid(*extent, res_m)
        self.rut = np.zeros((self.grid.ny, self.grid.nx), dtype=np.float32)

    def reset(self):
        self.rut.fill(0.0)

    def depth_at(self, x, y):
        return self.grid.lookup(self.rut, x, y)

    def step(self, dt: float, wheel_xy, loads, mats, width: float, patch_len: float):
        recovery = float(self.cfg.get("soil_rut_recovery", 0.15))
        tau = max(float(self.cfg.get("soil_rut_tau_s", 0.12)), 1e-4)
        alpha = 1.0 - math.exp(-dt / tau)
        z_rut = np.zeros(len(wheel_xy), dtype=np.float64)
        dz_fresh = np.zeros(len(wheel_xy), dtype=np.float64)
        for i, ((wx, wy), N, mat) in enumerate(zip(wheel_xy, loads, mats)):
            if mat is None or mat.sinkage_k <= 0.0 or N <= 0.0:
                z_rut[i] = float(self.depth_at(wx, wy))
                continue
            z_eq = ground.bekker_sinkage(float(N), width, patch_len, mat.sinkage_k, mat.sinkage_n, mat.sinkage_max_m)
            z_plastic = z_eq * (1.0 - recovery)
            ix = int(np.clip(round((wx - self.grid.x0) / self.grid.res), 0, self.grid.nx - 1))
            iy = int(np.clip(round((wy - self.grid.y0) / self.grid.res), 0, self.grid.ny - 1))
            cur = float(self.rut[iy, ix])
            dz_fresh[i] = max(z_eq - cur, 0.0)
            if z_plastic > cur:
                new_d = cur + alpha * (z_plastic - cur)
                self.rut[iy, ix] = max(cur, min(new_d, mat.sinkage_max_m))
            z_rut[i] = float(self.rut[iy, ix])
        return z_rut, dz_fresh


# ---------------------------------------------------------------------------------------------------- mud on the wheel
class MudLoad:
    """Mud carried by each wheel. Picked up by distance travelled in mud, thrown off by spin (faster when out of mud)."""

    def __init__(self, cfg: dict, n: int = 4):
        self.cfg, self.n = cfg, n
        self.kg = np.zeros(n)

    def reset(self):
        self.kg[:] = 0.0

    def step(self, dt: float, speed_mps, omega_rad_s, mud_amount):
        c = self.cfg
        speed, om, m = np.abs(np.asarray(speed_mps)), np.abs(np.asarray(omega_rad_s)), np.asarray(mud_amount)
        pick = c["pickup_kg_per_m"] * speed * m * (1.0 - self.kg / c["max_kg"])
        shed = c["shed_per_s"] * np.minimum(om / 30.0, 1.0) * (1.0 + 2.0 * (1.0 - m)) * self.kg
        self.kg = np.clip(self.kg + dt * (pick - shed), 0.0, c["max_kg"])


# ---------------------------------------------------------------------------------------------------- battery and thermal
class Battery:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.soc = float(self.cfg["soc_start"])
        self.sag = 0.0

    def step(self, dt: float, mech_power_w: float, copper_w: float):
        c = self.cfg
        p_el = max(mech_power_w, 0.0) / c["efficiency"] + copper_w
        self.sag = c["sag_per_kW"] * p_el / 1000.0
        self.soc = max(self.soc - p_el * dt / 3600.0 / c["capacity_Wh"], 0.0)

    def scale(self) -> float:
        c = self.cfg
        ocv = 1.0 - c["ocv_drop_at_empty"] * (1.0 - self.soc) ** 2
        return float(max(ocv * (1.0 - self.sag), 0.2))


class Thermal:
    def __init__(self, cfg: dict, n: int = 16):
        self.cfg, self.n = cfg, n
        self.reset()

    def reset(self):
        self.T = np.full(self.n, float(self.cfg["start_C"]))

    def step(self, dt: float, loss_w):
        c = self.cfg
        dT = (np.asarray(loss_w) - (self.T - c["ambient_C"]) / c["resistance_K_per_W"]) / c["heat_capacity_J_per_K"]
        self.T = self.T + dt * dT

    def scale(self) -> np.ndarray:
        c = self.cfg
        f = np.clip((self.T - c["derate_start_C"]) / (c["derate_end_C"] - c["derate_start_C"]), 0.0, 1.0)
        return 1.0 - (1.0 - c["derate_floor"]) * f


# ---------------------------------------------------------------------------------------------------- the whole environment
def load_config(path, preset: str | None = None, sets: dict | None = None) -> dict:
    """environment.yaml -> config dict with a preset (and --env-set style dotted overrides) applied."""
    raw = yaml.safe_load(open(path)) if not isinstance(path, dict) else copy.deepcopy(path)
    presets = raw.pop("presets", {})
    cfg = raw
    over = dict(presets[preset]) if preset else {}
    if preset and preset not in presets:
        raise KeyError(f"unknown environment preset {preset!r}; known: {sorted(presets)}")
    over.update(sets or {})
    for dotted, val in over.items():
        node = cfg
        keys = dotted.split(".")
        for k in keys[:-1]:
            if k not in node:
                raise KeyError(f"unknown environment key {dotted!r}")
            node = node[k]
        if keys[-1] not in node:
            raise KeyError(f"unknown environment key {dotted!r}")
        node[keys[-1]] = val
    return cfg


class Environment:
    def __init__(self, cfg: dict, field_cfg: dict, robot_mass_kg: float = 22.914):
        self.cfg = cfg
        g = field_cfg["geometry"]
        ext = (-(g["length_m"] / 2 + g["margin_m"]), g["length_m"] / 2 + g["margin_m"],
               -(g["width_m"] / 2 + g["margin_m"]), g["width_m"] / 2 + g["margin_m"])
        self.extent = ext
        self.terrain = Terrain(cfg["terrain"], ext) if cfg["terrain"]["enabled"] else None
        self.surface = SurfaceField(cfg["surface"], ext, robot_mass_kg) if cfg["surface"]["enabled"] else None
        self.soil = SoilDeformation(cfg["surface"], ext) if (self.surface is not None and cfg["surface"].get("deformable_soil")) else None
        self.air = Air(cfg["air"]) if cfg["air"]["enabled"] else None
        self.mud = MudLoad(cfg["mud"]) if (cfg["mud"]["enabled"] and self.surface is not None) else None
        self.slip = cfg["slip_friction"] if cfg["slip_friction"]["enabled"] else None
        self.battery = Battery(cfg["battery"]) if cfg["battery"]["enabled"] else None
        self.thermal = Thermal(cfg["thermal"]) if cfg["thermal"]["enabled"] else None

    @property
    def any_enabled(self) -> bool:
        return any(x is not None for x in (self.terrain, self.surface, self.soil, self.air, self.mud, self.slip, self.battery, self.thermal))

    def ground_models(self) -> dict:
        """Flags for the explicit ground forces in the episode loop (compliance, viscous drag, suction, compaction)."""
        s, m = self.surface is not None, self.mud is not None
        soft = s and bool(self.cfg["surface"]["soft_ground"])
        return {"compliant_contact": soft, "viscous_drag": m, "suction": m, "sinkage": soft}

    def reset(self, seed: int):
        """Per-episode state. The terrain and surface are fixed (one pitch); weather, wind, battery, heat, mud and soil ruts start fresh."""
        if self.soil:
            self.soil.reset()
        if self.air:
            self.air.reset(seed)
        if self.mud:
            self.mud.reset()
        if self.battery:
            self.battery.reset()
        if self.thermal:
            self.thermal.reset()

    def ground_z(self, x, y):
        z = 0.0 if self.terrain is None else self.terrain.height(x, y)
        if self.soil is not None:
            z = z - self.soil.depth_at(x, y)
        return z

    def ground_normal(self, x, y):
        return np.array([0.0, 0.0, 1.0]) if self.terrain is None else self.terrain.normal(x, y)

    def material_at(self, x, y) -> ground.Material | None:
        return None if self.surface is None else self.surface.material_at(x, y, self.cfg["mud"])

    def torque_scale(self) -> np.ndarray | float:
        s = 1.0
        if self.battery:
            s = s * self.battery.scale()
        if self.thermal:
            s = s * self.thermal.scale()
        return s

    def describe(self) -> dict:
        d = {k: bool(v is not None) for k, v in (("terrain", self.terrain), ("surface", self.surface), ("soil", self.soil), ("air", self.air),
                                                 ("mud", self.mud), ("slip_friction", self.slip), ("battery", self.battery),
                                                 ("thermal", self.thermal))}
        if self.terrain is not None:
            dev = self.terrain.straightedge_deviation_m(3.0, n=500)
            d["terrain_height_rms_m"] = float(np.std(self.terrain.z))
            d["terrain_range_m"] = [float(self.terrain.z.min()), float(self.terrain.z.max())]
            d["terrain_straightedge_3m_median_max_mm"] = [float(np.median(dev) * 1000), float(np.percentile(dev, 95) * 1000)]
        if self.air:
            d["air_CdA_m2"] = self.air.cda
        return d
