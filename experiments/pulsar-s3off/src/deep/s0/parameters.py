"""Define the world parameter ranges and the persisted column order."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class WorldParameter:
    """Describe a saved parameter and how it is sampled and simulated.

    Simulation status is `sim` for applied, `approx` for a simplified
    implementation, and `off` for values that are only drawn and saved.
    """

    name: str
    lower_bound: float
    upper_bound: float
    distribution: Literal["uniform", "loguniform", "int", "poisson", "bernoulli"]
    nominal_value: float
    simulation_status: Literal["sim", "approx", "off"]
    simulation_note: str = ""


# Table order defines the Sobol coordinates and the saved world columns.
WORLD_PARAMETERS = (
    # Ground and surface properties.
    WorldParameter(
        "mu",
        0.04,
        1.6,
        "loguniform",
        0.8,
        "sim",
        "wheel geom friction (wheel has contact priority)",
    ),
    WorldParameter(
        "patch_count",
        0,
        3,
        "int",
        0,
        "approx",
        "grip changes along the path, by distance travelled",
    ),
    WorldParameter(
        "patch_depth", 0.0, 0.5, "uniform", 0.0, "approx", "mu -> mu*(1 +- depth) per patch"
    ),
    WorldParameter(
        "patch_len_m", 2.0, 26.0, "uniform", 10.0, "approx", "patch length along the path"
    ),
    WorldParameter(
        "c_r",
        0.0,
        0.34,
        "uniform",
        0.116,
        "sim",
        "rolling: MuJoCo length d = c_r * r; official d 0.01 = c_r 0.116",
    ),
    WorldParameter(
        "softness_s",
        0.002,
        0.05,
        "loguniform",
        0.02,
        "sim",
        "wheel solref time constant (hard ground)",
    ),
    WorldParameter(
        "air_cda",
        0.0,
        0.25,
        "uniform",
        0.0,
        "sim",
        "C_d*A (m^2); F = 0.5*1.225*C_dA*v^2 on the base",
    ),
    # Soil coefficients for the Bekker wheel response.
    WorldParameter(
        "soil_on",
        0,
        1,
        "bernoulli",
        0,
        "approx",
        "p = 0.5 (max entropy for a yes/no); sinkage via solref",
    ),
    WorldParameter("soil_n", 0.5, 1.1, "uniform", 0.8, "approx"),
    WorldParameter("soil_kc", 0.99, 13.19, "loguniform", 5.27, "approx", "kN/m^(n+1)"),
    WorldParameter("soil_kphi", 692.0, 1528.0, "loguniform", 1515.0, "approx", "kN/m^(n+2)"),
    WorldParameter("soil_c_kpa", 1.04, 4.14, "uniform", 1.72, "approx", "cohesion"),
    WorldParameter("soil_phi_deg", 13.0, 29.0, "uniform", 29.0, "approx", "friction angle"),
    WorldParameter(
        "grass",
        0.0,
        1.0,
        "uniform",
        0.0,
        "approx",
        "ASSUMED blend toward grass mu 0.48-0.80, c_r 0.04-0.16",
    ),
    WorldParameter("grass_mu", 0.48, 0.80, "uniform", 0.68, "approx"),
    WorldParameter("grass_cr", 0.04, 0.16, "uniform", 0.08, "approx"),
    WorldParameter(
        "turf_bump_m",
        0.0,
        0.02,
        "uniform",
        0.0,
        "sim",
        "half-buried spheres on a 0.25 m grid, scaled by grass",
    ),
    # Terrain geometry.
    WorldParameter("slope_deg", -25.0, 25.0, "uniform", 0.0, "sim", "terrain body pitched about y"),
    WorldParameter("side_deg", -8.0, 8.0, "uniform", 0.0, "sim", "terrain body rolled about x"),
    WorldParameter(
        "bump_m",
        0.0,
        0.10,
        "uniform",
        0.0,
        "sim",
        "half-buried spheres (organisers' choice over heightfields)",
    ),
    WorldParameter("bump_spacing_m", 0.3, 6.0, "loguniform", 1.0, "sim"),
    WorldParameter("step_m", 0.0, 0.16, "uniform", 0.0, "sim", "a staircase ahead of the spawn"),
    WorldParameter("step_tread_m", 0.2, 1.0, "uniform", 0.3, "sim"),
    WorldParameter("step_count", 0, 8, "int", 0, "sim"),
    WorldParameter(
        "step_random", 0.0, 0.5, "uniform", 0.0, "sim", "each riser x (1 +- this): random stairs"
    ),
    WorldParameter(
        "obstacle_m",
        0.0,
        0.15,
        "uniform",
        0.0,
        "sim",
        "boxes 0.5-1 m wide; curbs are the same with full width",
    ),
    WorldParameter("obstacle_count", 0, 6, "int", 0, "sim"),
    WorldParameter(
        "drop_m", 0.01, 2.0, "loguniform", 0.01, "sim", "spawn on a deck, edge 3 m ahead"
    ),
    WorldParameter("drop_on", 0, 1, "bernoulli", 0, "sim"),
    WorldParameter(
        "smooth_noise_m",
        0.0,
        0.06,
        "uniform",
        0.0,
        "approx",
        "smooth rolling ground: large shallow sphere caps",
    ),
    WorldParameter(
        "smooth_len_m",
        1.0,
        4.0,
        "uniform",
        2.0,
        "approx",
        "ASSUMED: width of one smooth undulation",
    ),
    WorldParameter(
        "wave_m",
        0.0,
        0.08,
        "uniform",
        0.0,
        "sim",
        "waves: long shallow capsule crests across the path",
    ),
    WorldParameter("wave_count", 0, 4, "int", 0, "sim"),
    WorldParameter("wave_len_m", 1.0, 6.0, "uniform", 2.0, "sim", "ASSUMED: chord of one crest"),
    # Robot, motors, and pushes.
    WorldParameter(
        "payload_kg", -1.0, 20.0, "uniform", 0.0, "sim", "-1 kg = base made lighter; 20 % at 0"
    ),
    WorldParameter("payload_x", -0.10, 0.10, "uniform", 0.0, "sim"),
    WorldParameter("payload_y", -0.10, 0.10, "uniform", 0.0, "sim"),
    WorldParameter("payload_z", -0.03, 0.21, "uniform", 0.10, "sim"),
    WorldParameter("link_mass", 0.9, 1.1, "loguniform", 1.0, "sim", "one factor per body"),
    WorldParameter("joint_friction", 0.05, 0.4, "uniform", 0.05, "sim", "N m; calf x2"),
    WorldParameter("damping", 0.5, 2.0, "loguniform", 1.0, "sim"),
    WorldParameter("armature", 0.8, 1.2, "loguniform", 1.0, "sim"),
    WorldParameter("kp", 0.6, 1.2, "loguniform", 1.0, "sim"),
    WorldParameter("kd", 0.75, 1.25, "loguniform", 1.0, "sim"),
    WorldParameter(
        "kt",
        0.7,
        1.1,
        "loguniform",
        1.0,
        "sim",
        "torque per amp: effort and stall x kt, no-load x 1/kt",
    ),
    WorldParameter("voltage", 0.7, 1.05, "loguniform", 1.0, "sim", "stall x V, no-load speed x V"),
    WorldParameter(
        "battery_r",
        0.02,
        0.05,
        "loguniform",
        0.02,
        "sim",
        "sag: V = V_bus (1 - I R / V_bus), I = motoring power / V_bus",
    ),
    WorldParameter("wheel_gain", 0.7, 1.3, "loguniform", 1.0, "sim", "wheel actions x gain"),
    WorldParameter("wheel_radius", -0.02, 0.02, "uniform", 0.0, "sim", "relative"),
    WorldParameter("push_count", 0, 6, "poisson", 0, "sim", "Poisson mean 2, capped at 6"),
    WorldParameter("push_dv", 0.0, 2.2, "uniform", 0.0, "sim", "m/s, over 0.1 s"),
    # Timing and sensing.
    WorldParameter(
        "cmd_delay_ms",
        0.0,
        60.0,
        "uniform",
        0.0,
        "approx",
        "legs; wheels half; sub-tick part as a blend",
    ),
    WorldParameter(
        "obs_delay_ms", 0.0, 40.0, "uniform", 0.0, "approx", "whole frames (0, 20, 40 ms)"
    ),
    WorldParameter(
        "jitter_ms", 0.0, 40.0, "uniform", 0.0, "approx", "extra delay per tick, as a blend"
    ),
    WorldParameter("drop_p", 0.0, 0.10, "uniform", 0.0, "sim", "frame drop: the old frame again"),
    WorldParameter(
        "loop_rate", -0.30, 0.30, "uniform", 0.0, "sim", "policy period x (1 + this), whole episode"
    ),
    WorldParameter("smoothing", 0.0, 0.8, "uniform", 0.0, "sim", "driver low-pass on the action"),
    WorldParameter(
        "errors_on", 0, 1, "bernoulli", 0, "sim", "sensor errors below on/off (half the episodes)"
    ),
    WorldParameter(
        "gyro_bias", 0.0, 0.04, "uniform", 0.0, "sim", "per axis U[-b, b], plus a random walk"
    ),
    WorldParameter("grav_bias", 0.0, 0.04, "uniform", 0.0, "sim"),
    WorldParameter("grav_lag_s", 0.02, 0.10, "uniform", 0.02, "sim"),
    WorldParameter(
        "joint_zero", 0.0, 0.04, "uniform", 0.0, "sim", "per joint U[-z, z], not wheels"
    ),
    WorldParameter("rounding", 0.0005, 0.006, "loguniform", 0.0005, "sim"),
    WorldParameter("play", 0.0, 0.02, "uniform", 0.0, "approx", "dead band on the angle reading"),
    WorldParameter("flex", 0.0, 0.002, "uniform", 0.0, "approx", "reading = q + flex * tau"),
    # Start modes are 0 standing, 1 moving, 2 tilted, and 3 kicked.
    WorldParameter(
        "start",
        0,
        3,
        "int",
        0,
        "approx",
        "moving = command from t 0; tilted/kicked = an impulse in the first 0.1 s",
    ),
    # Driver selection and M4 probes.
    WorldParameter("driver", 0, 0, "int", 0, "sim", "index into the configured driver list"),
    WorldParameter("probe_on", 0, 1, "bernoulli", 0, "sim", "M4 probes, disabled by default"),
)
WORLD_PARAMETER_NAMES = tuple(parameter.name for parameter in WORLD_PARAMETERS)
WORLD_PARAMETERS_BY_NAME = {parameter.name: parameter for parameter in WORLD_PARAMETERS}
DERIVED_COLUMN_NAMES = (
    "surf_mu",
    "surf_c_r",
    "surf_sink_m",
    "surf_stick_n",
    "surf_turf_m",
    "v_max",
    "k_hard",
)
SOBOL_PARAMETERS = tuple(
    parameter
    for parameter in WORLD_PARAMETERS
    if parameter.distribution != "bernoulli" and parameter.name != "driver"
)

DELAY_PARAMETER_NAMES = ("cmd_delay_ms", "obs_delay_ms", "jitter_ms")
DIFFICULTY_SWITCH_NAMES = ("soil_on", "errors_on", "drop_on")
SWITCH_THRESHOLD = 0.5
