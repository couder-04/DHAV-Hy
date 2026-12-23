"""The Worlds standard (Worlds tab; stages/worlds-and-ranges.md): draw worlds w and commands c.

Rules in code:
- every range is the widest any source tested or built (decided 22 Nov)
- one law per parameter from its constraint: bounds -> uniform, ratio -> log-uniform, count -> Poisson
- an optional nominal share (20 %, proposal) per parameter
- Sobol for even coverage, then rejection: keep only worlds physics says can be held and driven
- soft ground from soil physics (Bekker), not from surface names
- commands: independent of the world (max entropy, proposal 23 Nov) or speed-biased p(c | w) (proposal 22 Nov)

Status of each parameter in the simulator (collect.py): "sim" = applied, "approx" = applied in a simpler
form (see the note), "off" = drawn and saved but not yet applied.
"""
from dataclasses import dataclass
import numpy as np
from scipy.stats import qmc, poisson

G = 9.81
MASS = 22.9                     # robot without payload (kg), dhav1w.xml
R_WHEEL, B_WHEEL = 0.086, 0.054  # wheel radius and width (m), dhav1w.xml line 129
WHEEL_STALL, KNEE_EFFORT = 14.0, 80.0
V_TOP = 8.0                     # PLACEHOLDER for Stage 3's v_max(w): top speed on the best world (m/s)
V_BUS = 48.0                    # nominal bus voltage, 12S LiPo (team: Aux-PPO train/constants.py:164)
DRIVE_EFF = 0.9                 # ASSUMED motor + driver efficiency for the bus current


@dataclass(frozen=True)
class P:
    name: str
    lo: float
    hi: float
    law: str            # uniform | loguniform | int | poisson | bernoulli
    nominal: float
    status: str         # sim | approx | off
    note: str = ""


PARAMS = [
    # ---- ground (list 1/4)
    P("mu", 0.04, 1.6, "loguniform", 0.8, "sim", "wheel geom friction (wheel has contact priority)"),
    P("patch_count", 0, 3, "int", 0, "approx", "grip changes along the path, by distance travelled"),
    P("patch_depth", 0.0, 0.5, "uniform", 0.0, "approx", "mu -> mu*(1 +- depth) per patch"),
    P("patch_len_m", 2.0, 26.0, "uniform", 10.0, "approx", "patch length along the path"),
    P("c_r", 0.0, 0.34, "uniform", 0.116, "sim", "rolling: MuJoCo length d = c_r * r; official d 0.01 = c_r 0.116"),
    P("softness_s", 0.002, 0.05, "loguniform", 0.02, "sim", "wheel solref time constant (hard ground)"),
    P("air_cda", 0.0, 0.25, "uniform", 0.0, "sim", "C_d*A (m^2); F = 0.5*1.225*C_dA*v^2 on the base"),
    # soft ground: soil numbers, Bekker gives sinkage, drag, grip, stickiness (w-fielddist)
    P("soil_on", 0, 1, "bernoulli", 0, "approx", "p = 0.5 (max entropy for a yes/no); sinkage via solref"),
    P("soil_n", 0.5, 1.1, "uniform", 0.8, "approx"),
    P("soil_kc", 0.99, 13.19, "loguniform", 5.27, "approx", "kN/m^(n+1)"),
    P("soil_kphi", 692.0, 1528.0, "loguniform", 1515.0, "approx", "kN/m^(n+2)"),
    P("soil_c_kpa", 1.04, 4.14, "uniform", 1.72, "approx", "cohesion"),
    P("soil_phi_deg", 13.0, 29.0, "uniform", 29.0, "approx", "friction angle"),
    P("grass", 0.0, 1.0, "uniform", 0.0, "approx", "ASSUMED blend toward grass mu 0.48-0.80, c_r 0.04-0.16"),
    P("grass_mu", 0.48, 0.80, "uniform", 0.68, "approx"),
    P("grass_cr", 0.04, 0.16, "uniform", 0.08, "approx"),
    P("turf_bump_m", 0.0, 0.02, "uniform", 0.0, "sim", "half-buried spheres on a 0.25 m grid, scaled by grass"),
    # ---- terrain shapes (list 2/4)
    P("slope_deg", -25.0, 25.0, "uniform", 0.0, "sim", "terrain body pitched about y"),
    P("side_deg", -8.0, 8.0, "uniform", 0.0, "sim", "terrain body rolled about x"),
    P("bump_m", 0.0, 0.10, "uniform", 0.0, "sim", "half-buried spheres (organisers' choice over heightfields)"),
    P("bump_spacing_m", 0.3, 6.0, "loguniform", 1.0, "sim"),
    P("step_m", 0.0, 0.16, "uniform", 0.0, "sim", "a staircase ahead of the spawn"),
    P("step_tread_m", 0.2, 1.0, "uniform", 0.3, "sim"),
    P("step_count", 0, 8, "int", 0, "sim"),
    P("step_random", 0.0, 0.5, "uniform", 0.0, "sim", "each riser x (1 +- this): random stairs"),
    P("obstacle_m", 0.0, 0.15, "uniform", 0.0, "sim", "boxes 0.5-1 m wide; curbs are the same with full width"),
    P("obstacle_count", 0, 6, "int", 0, "sim"),
    P("drop_m", 0.01, 2.0, "loguniform", 0.01, "sim", "spawn on a deck, edge 3 m ahead"),
    P("drop_on", 0, 1, "bernoulli", 0, "sim"),
    P("smooth_noise_m", 0.0, 0.06, "uniform", 0.0, "approx", "smooth rolling ground: large shallow sphere caps"),
    P("smooth_len_m", 1.0, 4.0, "uniform", 2.0, "approx", "ASSUMED: width of one smooth undulation"),
    P("wave_m", 0.0, 0.08, "uniform", 0.0, "sim", "waves: long shallow capsule crests across the path"),
    P("wave_count", 0, 4, "int", 0, "sim"),
    P("wave_len_m", 1.0, 6.0, "uniform", 2.0, "sim", "ASSUMED: chord of one crest"),
    # ---- robot, motors, pushes (list 3/4)
    P("payload_kg", -1.0, 20.0, "uniform", 0.0, "sim", "-1 kg = base made lighter; 20 % at 0"),
    P("payload_x", -0.10, 0.10, "uniform", 0.0, "sim"),
    P("payload_y", -0.10, 0.10, "uniform", 0.0, "sim"),
    P("payload_z", -0.03, 0.21, "uniform", 0.10, "sim"),
    P("link_mass", 0.9, 1.1, "loguniform", 1.0, "sim", "one factor per body"),
    P("joint_friction", 0.05, 0.4, "uniform", 0.05, "sim", "N m; calf x2"),
    P("damping", 0.5, 2.0, "loguniform", 1.0, "sim"),
    P("armature", 0.8, 1.2, "loguniform", 1.0, "sim"),
    P("kp", 0.6, 1.2, "loguniform", 1.0, "sim"),
    P("kd", 0.75, 1.25, "loguniform", 1.0, "sim"),
    P("kt", 0.7, 1.1, "loguniform", 1.0, "sim", "torque per amp: effort and stall x kt, no-load x 1/kt"),
    P("voltage", 0.7, 1.05, "loguniform", 1.0, "sim", "stall x V, no-load speed x V"),
    P("battery_r", 0.02, 0.05, "loguniform", 0.02, "sim", "sag: V = V_bus (1 - I R / V_bus), I = motoring power / V_bus"),
    P("wheel_gain", 0.7, 1.3, "loguniform", 1.0, "sim", "wheel actions x gain"),
    P("wheel_radius", -0.02, 0.02, "uniform", 0.0, "sim", "relative"),
    P("push_count", 0, 6, "poisson", 0, "sim", "Poisson mean 2, capped at 6"),
    P("push_dv", 0.0, 2.2, "uniform", 0.0, "sim", "m/s, over 0.1 s"),
    # ---- timing, sensing (list 4/4)
    P("cmd_delay_ms", 0.0, 60.0, "uniform", 0.0, "approx", "legs; wheels half; sub-tick part as a blend"),
    P("obs_delay_ms", 0.0, 40.0, "uniform", 0.0, "approx", "whole frames (0, 20, 40 ms)"),
    P("jitter_ms", 0.0, 40.0, "uniform", 0.0, "approx", "extra delay per tick, as a blend"),
    P("drop_p", 0.0, 0.10, "uniform", 0.0, "sim", "frame drop: the old frame again"),
    P("loop_rate", -0.30, 0.30, "uniform", 0.0, "sim", "policy period x (1 + this), whole episode"),
    P("smoothing", 0.0, 0.8, "uniform", 0.0, "sim", "driver low-pass on the action"),
    P("errors_on", 0, 1, "bernoulli", 0, "sim", "sensor errors below on/off (half the episodes)"),
    P("gyro_bias", 0.0, 0.04, "uniform", 0.0, "sim", "per axis U[-b, b], plus a random walk"),
    P("grav_bias", 0.0, 0.04, "uniform", 0.0, "sim"),
    P("grav_lag_s", 0.02, 0.10, "uniform", 0.02, "sim"),
    P("joint_zero", 0.0, 0.04, "uniform", 0.0, "sim", "per joint U[-z, z], not wheels"),
    P("rounding", 0.0005, 0.006, "loguniform", 0.0005, "sim"),
    P("play", 0.0, 0.02, "uniform", 0.0, "approx", "dead band on the angle reading"),
    P("flex", 0.0, 0.002, "uniform", 0.0, "approx", "reading = q + flex * tau"),
    # ---- start (list 4/4): 0 standing, 1 moving, 2 tilted, 3 kicked
    P("start", 0, 3, "int", 0, "approx", "moving = command from t 0; tilted/kicked = an impulse in the first 0.1 s"),
    # ---- which driver, which probes (M4)
    P("driver", 0, 0, "int", 0, "sim", "index into the driver list; hi set by draw()"),
    P("probe_on", 0, 1, "bernoulli", 0, "sim", "M4 probes; p set by draw() (default 0)"),
]
NAMES = [p.name for p in PARAMS]
INDEX = {n: i for i, n in enumerate(NAMES)}


# ----------------------------------------------------------------------------- soil (Bekker / Wong)
def bekker(n, kc, kphi, c_kpa, phi_deg, load_n, b=B_WHEEL, d=2 * R_WHEEL):
    """Sinkage z (m), compaction drag c_r, grip mu and stickiness bound F_adh (N) for one wheel.

    z    = [3W / ((3 - n)(kc + b kphi) sqrt(D))]^(2 / (2n + 1))      Bekker wheel sinkage
    c_r  = R_c / W,  R_c = (kc + b kphi) z^(n+1) / (n + 1)            compaction resistance
    mu   = tan(phi) + c A / W,  A = b sqrt(D z)                       Mohr-Coulomb on the contact patch
    F_adh <= c A                                                      cohesion bound on stickiness
    Units: W in kN, kc in kN/m^(n+1), kphi in kN/m^(n+2), c in kPa.
    """
    w = np.asarray(load_n, dtype=np.float64) / 1000.0
    k = kc + b * kphi
    z = (3 * w / ((3 - n) * k * np.sqrt(d))) ** (2 / (2 * n + 1))
    c_r = k * z ** (n + 1) / (n + 1) / w
    area = b * np.sqrt(d * z)
    mu = np.tan(np.radians(phi_deg)) + c_kpa * area / w
    return z, c_r, mu, 1000.0 * c_kpa * area


def cap_radius(chord, height):
    """Radius of a sphere (or cylinder) whose cap above the ground has this chord and height: R = (c^2/4 + h^2) / 2h."""
    return (chord ** 2 / 4 + height ** 2) / (2 * height)


def bus_sag(power_w, r_int, voltage_factor):
    """Battery sag factor on the motors this tick: 1 - I R / V, with I = motoring power / (V * efficiency)."""
    v = V_BUS * voltage_factor
    i = max(power_w, 0.0) / (v * DRIVE_EFF)
    return max(0.5, 1.0 - i * r_int / v)


def surface(w):
    """The ground the wheels feel: mu, c_r, sinkage z, stickiness, turf bumps (derived from w)."""
    load = (MASS + max(w["payload_kg"], 0.0)) * G / 4
    mu, c_r, z, f_adh, turf = w["mu"], w["c_r"], 0.0, 0.0, 0.0
    if w["soil_on"] > 0.5:
        z, cr_s, mu_s, f_adh = bekker(w["soil_n"], w["soil_kc"], w["soil_kphi"], w["soil_c_kpa"],
                                      w["soil_phi_deg"], load)
        g = w["grass"]                                    # ASSUMED linear blend toward grass
        mu = (1 - g) * mu_s + g * w["grass_mu"]
        c_r = (1 - g) * cr_s + g * w["grass_cr"]
        z = (1 - g) * z
        turf = g * w["turf_bump_m"]
    return dict(mu=float(mu), c_r=float(c_r), sink_m=float(z), stick_n=float(f_adh), turf_m=float(turf))


# ----------------------------------------------------------------------------- feasibility
def v_max(w):
    """PLACEHOLDER until Stage 3: top speed scales with the no-load wheel speed (x voltage / kt)."""
    return V_TOP * min(1.0, w["voltage"] / w["kt"])


def checks(w):
    """Physics checks; a world is kept only if all pass. Returns {name: bool}."""
    s = surface(w)
    th, ph = np.radians(abs(w["slope_deg"])), np.radians(abs(w["side_deg"]))
    tan_total = np.hypot(np.tan(th), np.tan(ph))
    mu_low = s["mu"] * (1 - w["patch_depth"] * (w["patch_count"] > 0))
    m = MASS + max(w["payload_kg"], 0.0)
    f_wheel = m * G * (np.sin(th) + s["c_r"] * np.cos(th)) / 4            # to hold speed uphill, per wheel
    tau_wheel = WHEEL_STALL * w["kt"] * w["voltage"]
    tau_knee = m * G / 4 * 0.1                                             # 0.1 m lever, ASSUMED (s2-payload)
    return {
        "grip_holds_slope": mu_low >= tan_total,                           # else it slides with locked wheels
        "wheels_can_climb": f_wheel * R_WHEEL <= tau_wheel,
        "knees_hold_load": tau_knee <= KNEE_EFFORT * w["kt"] * w["voltage"],
    }


# ----------------------------------------------------------------------------- drawing
def _from_unit(p, u):
    """Inverse CDF: one unit number u in [0, 1) -> the parameter's value."""
    if p.law == "uniform":
        return p.lo + u * (p.hi - p.lo)
    if p.law == "loguniform":
        return float(np.exp(np.log(p.lo) + u * (np.log(p.hi) - np.log(p.lo))))
    if p.law == "int":
        return float(min(p.hi, np.floor(p.lo + u * (p.hi - p.lo + 1))))
    if p.law == "poisson":
        return float(min(p.hi, max(0.0, poisson.ppf(u, 2.0))))
    raise ValueError(p.law)


DELAYS = ("cmd_delay_ms", "obs_delay_ms", "jitter_ms")      # always drawn when delays_always (23 Nov), never budgeted
SWITCHES = ("soil_on", "errors_on", "drop_on")                # on/off switches; each one on uses 1 of the budget


def draw(n, seed=0, nominal_share=0.2, n_drivers=1, probe_share=0.0, soil_share=0.5,
         errors_share=0.5, drop_share=0.5, max_tries=50, budget=0, delays_always=False):
    """Draw n feasible worlds. Returns (list of dicts, report).

    budget = 0: the original rule (each parameter nominal with p = nominal_share, switches by their shares).
    budget = K > 0 (difficulty budget, DECIDED 23 Nov, K = 16): k ~ U{0..K}; k parameters picked at random from the
        budgeted pool (all drawn parameters except the delays, plus the 3 switches) take their full-range value, every
        other one stays nominal; a picked switch is on. So a world stacks k hard settings, not ~50; k is saved.
    delays_always: the delays are always drawn from their full range (no nominal share, outside the budget), and
        collect.py no longer switches them off with errors_on (sensor errors only).
    """
    rng = np.random.default_rng(seed)
    cont = [p for p in PARAMS if p.law != "bernoulli" and p.name != "driver"]
    sob = qmc.Sobol(d=len(cont), scramble=True, seed=seed)
    share = {"soil_on": soil_share, "errors_on": errors_share, "drop_on": drop_share, "probe_on": probe_share}
    pool = [p.name for p in cont if not (delays_always and p.name in DELAYS)] + list(SWITCHES)
    worlds, tried, failed, block = [], 0, {}, np.empty((0, len(cont)))
    while len(worlds) < n:
        if tried > max_tries * n:
            raise RuntimeError(f"rejection too high: {len(worlds)} of {n} after {tried} draws")
        if not len(block):
            block = sob.random(1024)                                       # powers of 2 keep Sobol balanced
        U, block = block[0], block[1:]
        tried += 1
        w = {}
        if budget > 0:
            k = int(rng.integers(0, budget + 1))
            hard = set(rng.choice(pool, size=min(k, len(pool)), replace=False).tolist()) if k else set()
            for p, u in zip(cont, U):
                drawn = p.name in hard or (delays_always and p.name in DELAYS)
                w[p.name] = _from_unit(p, u) if drawn else p.nominal
            for name in SWITCHES:
                w[name] = float(name in hard)
            w["probe_on"] = float(rng.random() < probe_share)
            w["k_hard"] = float(k)
        else:
            for p, u in zip(cont, U):
                r = rng.random()                   # always drawn: delays_always must not shift later draws (24 Nov)
                drawn = (delays_always and p.name in DELAYS) or r >= nominal_share
                w[p.name] = _from_unit(p, u) if drawn else p.nominal
            for name, pr in share.items():
                w[name] = float(rng.random() < pr)
        if w["payload_kg"] != 0.0 and rng.random() < 0.2:
            w["payload_kg"] = 0.0                                          # 20 % at exactly 0 (team text)
        ok = checks(w)
        if all(ok.values()):
            w["driver"] = float(len(worlds) % n_drivers)                    # round robin: equal episodes per driver
            w["seed"] = int(rng.integers(0, 2 ** 31 - 1))
            worlds.append(w)
        for k, v in ok.items():
            failed[k] = failed.get(k, 0) + int(not v)
    report = {"kept": n, "drawn": tried, "rejection_rate": 1 - n / tried,
              "failed_by_check": failed, "nominal_share": nominal_share}
    return worlds, report


def n_hard(w):
    """Settings off their nominal value (switches on count 1; delays not counted): the difficulty count of a world
    drawn without a budget, comparable with k_hard."""
    cont = [p for p in PARAMS if p.law != "bernoulli" and p.name not in ("driver",) + DELAYS]
    return sum(w[p.name] != p.nominal for p in cont) + sum(w[s] > 0.5 for s in SWITCHES)


def to_matrix(worlds):
    """Worlds -> (E, P) array in NAMES order, plus the derived surface columns."""
    derived = ["surf_mu", "surf_c_r", "surf_sink_m", "surf_stick_n", "surf_turf_m", "v_max", "k_hard"]
    rows = []
    for w in worlds:
        s = surface(w)
        rows.append([w[n] for n in NAMES] + [s["mu"], s["c_r"], s["sink_m"], s["stick_n"], s["turf_m"], v_max(w),
                                             w.get("k_hard", float(n_hard(w)))])
    return np.asarray(rows, dtype=np.float64), NAMES + derived


# ----------------------------------------------------------------------------- commands
CMD_LO = np.array([-2.0, -1.5, -2.0])
CMD_HI = np.array([V_TOP, 1.5, 2.0])
TOP_SHARE, TOP_FROM = 0.5, 0.8


def command_schedule(w, duration, rng, mode="independent", hold="exponential", driver_range=None):
    """Piecewise-constant commands for one episode: list of (t_start, c_raw, u_driver).

    c_raw goes into the frame (what the stick asks). u = what the driver is told: c with vx clamped to v_max(w).
    mode "independent" (proposal 23 Nov): c ~ p(c), no world in it, so I(c; w) = 0;
        vx ~ 1/2 U[0.8*V_TOP, V_TOP] + 1/2 U[-2, V_TOP]  (max entropy for bounds + one declared top share)
    mode "conditional" (proposal 22 Nov): the same mix, but inside [-2, v_max(w)]
    mode "uniform" (option A, 23 Nov): every component plain uniform on the command box
    mode "driver" (option B, 23 Nov): every component uniform on the driver's trained range (deploy.yaml) inside
        the command box, so the driver is only asked what it was trained for; needs driver_range = (lo, hi)
    hold "exponential": mean 4 s (DECIDED 23 Nov, with mode "independent"); "uniform": 2-6 s.
    """
    vm = v_max(w)
    lo, hi = CMD_LO, CMD_HI
    if mode == "driver":
        if driver_range is None:
            raise ValueError("mode 'driver' needs the driver's range")
        lo, hi = np.maximum(CMD_LO, driver_range[0]), np.minimum(CMD_HI, driver_range[1])
    out, t = [], 0.0
    while t < duration:
        if mode in ("uniform", "driver"):
            c = rng.uniform(lo, hi)
        else:
            top = vm if mode == "conditional" else V_TOP
            if rng.random() < TOP_SHARE:
                vx = rng.uniform(TOP_FROM * top, top)
            else:
                vx = rng.uniform(CMD_LO[0], top)
            c = np.array([vx, rng.uniform(CMD_LO[1], CMD_HI[1]), rng.uniform(CMD_LO[2], CMD_HI[2])])
        u = c.copy()
        u[0] = np.clip(u[0], CMD_LO[0], vm)
        out.append((t, c, u))
        t += rng.uniform(2.0, 6.0) if hold == "uniform" else rng.exponential(4.0)
    return out
