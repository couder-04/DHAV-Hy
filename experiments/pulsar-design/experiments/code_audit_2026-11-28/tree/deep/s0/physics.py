"""Compute wheel-ground response, battery sag, world feasibility and hard-setting counts."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from deep.s0.parameters import (
    DELAY_PARAMETER_NAMES,
    DIFFICULTY_SWITCH_NAMES,
    SOBOL_PARAMETERS,
    SWITCH_THRESHOLD,
)

GRAVITY_M_S2 = 9.81
ROBOT_MASS_KG = 22.9  # Unloaded robot, from dhav1w.xml.
WHEEL_RADIUS_M = 0.086
WHEEL_WIDTH_M = 0.054
WHEEL_COUNT = 4
WHEEL_STALL_TORQUE_NM = 14.0
KNEE_EFFORT_NM = 80.0
KNEE_LEVER_ARM_M = 0.1  # Assumed for the static payload check.
TOP_SPEED_M_S = 8.0  # Reference speed pending the Stage 3 speed model.
BUS_VOLTAGE_V = 48.0  # Nominal 12S LiPo voltage.
DRIVE_EFFICIENCY = 0.9  # Assumed combined motor and driver efficiency.
MINIMUM_BUS_SAG_FACTOR = 0.5

_HARD_SETTING_PARAMETERS = tuple(
    parameter for parameter in SOBOL_PARAMETERS if parameter.name not in DELAY_PARAMETER_NAMES
)

type Float64Values = np.float64 | NDArray[np.float64]


@dataclass(frozen=True)
class BekkerSoil:
    """Store the Bekker exponent and the soil's pressure and shear inputs.

    The pressure moduli are in kN/m^(exponent + 1) for cohesion and
    kN/m^(exponent + 2) for friction.
    """

    exponent: float
    cohesion_modulus: float
    friction_modulus: float
    cohesion_kpa: float
    friction_angle_deg: float


def bekker_wheel_response(
    soil: BekkerSoil,
    load_n: ArrayLike,
    *,
    wheel_width_m: float = WHEEL_WIDTH_M,
    wheel_diameter_m: float = 2 * WHEEL_RADIUS_M,
) -> tuple[Float64Values, Float64Values, Float64Values, Float64Values]:
    """Compute Bekker sinkage and Mohr-Coulomb traction for one wheel.

    Parameters
    ----------
    soil : BekkerSoil
        Soil coefficients and shear strength.
    load_n : array_like
        Positive vertical load in newtons, scalar or one value per case.
    wheel_width_m, wheel_diameter_m : float
        Contact width and wheel diameter in metres.

    Returns
    -------
    sinkage_m, rolling_resistance, grip, adhesion_n : numpy.float64 or ndarray
        Sinkage in metres, dimensionless compaction resistance and grip,
        and the cohesion bound on adhesion in newtons. Each follows the
        shape of the load input and uses float64.
    """
    load_kn = np.asarray(load_n, dtype=np.float64) / 1000.0
    exponent = soil.exponent
    pressure_modulus = soil.cohesion_modulus + wheel_width_m * soil.friction_modulus
    sinkage_m = (3 * load_kn / ((3 - exponent) * pressure_modulus * np.sqrt(wheel_diameter_m))) ** (
        2 / (2 * exponent + 1)
    )
    rolling_resistance = pressure_modulus * sinkage_m ** (exponent + 1) / (exponent + 1) / load_kn
    contact_area_m2 = wheel_width_m * np.sqrt(wheel_diameter_m * sinkage_m)
    grip = (
        np.tan(np.radians(soil.friction_angle_deg)) + soil.cohesion_kpa * contact_area_m2 / load_kn
    )
    adhesion_n = 1000.0 * soil.cohesion_kpa * contact_area_m2
    return sinkage_m, rolling_resistance, grip, adhesion_n


def cap_radius_m(chord_m: float, height_m: float) -> float:
    """Return the radius of a sphere or cylinder from its exposed cap.

    Parameters
    ----------
    chord_m, height_m : float
        Cap chord and nonzero height in metres.

    Returns
    -------
    float
        Radius in metres.
    """
    return (chord_m**2 / 4 + height_m**2) / (2 * height_m)


def bus_sag_factor(power_w: float, internal_resistance_ohm: float, voltage_factor: float) -> float:
    """Return the motor voltage multiplier for one tick of battery sag.

    Parameters
    ----------
    power_w : float
        Mechanical power in watts. Only motoring power draws current.
    internal_resistance_ohm : float
        Battery internal resistance in ohms.
    voltage_factor : float
        Ratio of the unloaded voltage to the nominal bus voltage.

    Returns
    -------
    float
        Fraction of unloaded bus voltage available at the motors.
    """
    voltage_v = BUS_VOLTAGE_V * voltage_factor
    current_a = max(power_w, 0.0) / (voltage_v * DRIVE_EFFICIENCY)
    return max(MINIMUM_BUS_SAG_FACTOR, 1.0 - current_a * internal_resistance_ohm / voltage_v)


def surface_properties(world_parameters: Mapping[str, float]) -> dict[str, float]:
    """Compute the ground properties at the wheel contact.

    Parameters
    ----------
    world_parameters : Mapping[str, float]
        Drawn world or parameters loaded from a saved world row.

    Returns
    -------
    dict[str, float]
        Grip `mu`, rolling resistance `c_r`, sinkage `sink_m`
        in metres, adhesion `stick_n` in newtons, and turf bump height
        `turf_m` in metres.
    """
    mass_kg = ROBOT_MASS_KG + max(world_parameters["payload_kg"], 0.0)
    wheel_load_n = mass_kg * GRAVITY_M_S2 / WHEEL_COUNT
    grip, rolling_resistance = world_parameters["mu"], world_parameters["c_r"]
    sinkage_m, adhesion_n, turf_height_m = 0.0, 0.0, 0.0
    if world_parameters["soil_on"] > SWITCH_THRESHOLD:
        soil = BekkerSoil(
            world_parameters["soil_n"],
            world_parameters["soil_kc"],
            world_parameters["soil_kphi"],
            world_parameters["soil_c_kpa"],
            world_parameters["soil_phi_deg"],
        )
        soil_sinkage_m, soil_resistance, soil_grip, adhesion_n = bekker_wheel_response(
            soil, wheel_load_n
        )
        grass_share = world_parameters["grass"]
        grip = (1 - grass_share) * soil_grip + grass_share * world_parameters["grass_mu"]
        rolling_resistance = (1 - grass_share) * soil_resistance + grass_share * world_parameters[
            "grass_cr"
        ]
        sinkage_m = (1 - grass_share) * soil_sinkage_m
        turf_height_m = grass_share * world_parameters["turf_bump_m"]
    return {
        "mu": float(grip),
        "c_r": float(rolling_resistance),
        "sink_m": float(sinkage_m),
        "stick_n": float(adhesion_n),
        "turf_m": float(turf_height_m),
    }


def max_speed_m_s(world_parameters: Mapping[str, float]) -> float:
    """Estimate the speed limit in metres per second.

    Parameters
    ----------
    world_parameters : Mapping[str, float]
        Parameters containing the voltage and torque constant factors.

    Returns
    -------
    float
        Reference top speed scaled by relative no-load wheel speed.
    """
    return TOP_SPEED_M_S * min(1.0, world_parameters["voltage"] / world_parameters["kt"])


def feasibility_checks(world_parameters: Mapping[str, float]) -> dict[str, bool | np.bool_]:
    """Check for sufficient grip, uphill wheel torque, and knee support.

    Parameters
    ----------
    world_parameters : Mapping[str, float]
        World values for terrain, payload and drivetrain parameters.

    Returns
    -------
    dict[str, bool or numpy.bool_]
        `grip_holds_slope` for traction, `wheels_can_climb` for
        uphill wheel torque, and `knees_hold_load` for knee support.
    """
    surface = surface_properties(world_parameters)
    slope_rad = np.radians(abs(world_parameters["slope_deg"]))
    side_slope_rad = np.radians(abs(world_parameters["side_deg"]))
    slope_tangent = np.hypot(np.tan(slope_rad), np.tan(side_slope_rad))
    has_patches = world_parameters["patch_count"] > 0
    minimum_grip = surface["mu"] * (1 - world_parameters["patch_depth"] * has_patches)
    mass_kg = ROBOT_MASS_KG + max(world_parameters["payload_kg"], 0.0)
    wheel_force_n = (
        mass_kg
        * GRAVITY_M_S2
        * (np.sin(slope_rad) + surface["c_r"] * np.cos(slope_rad))
        / WHEEL_COUNT
    )
    wheel_torque_nm = WHEEL_STALL_TORQUE_NM * world_parameters["kt"] * world_parameters["voltage"]
    knee_torque_nm = mass_kg * GRAVITY_M_S2 / WHEEL_COUNT * KNEE_LEVER_ARM_M
    knee_effort_nm = KNEE_EFFORT_NM * world_parameters["kt"] * world_parameters["voltage"]
    return {
        "grip_holds_slope": minimum_grip >= slope_tangent,
        "wheels_can_climb": wheel_force_n * WHEEL_RADIUS_M <= wheel_torque_nm,
        "knees_hold_load": knee_torque_nm <= knee_effort_nm,
    }


def world_feasibility_checks(world_parameters: Mapping[str, float]) -> dict[str, bool | np.bool_]:
    """Return the feasibility checks of one world by name.

    Parameters
    ----------
    world_parameters : Mapping[str, float]
        One world's values by parameter name (a `World` or a plain dict).

    Returns
    -------
    dict[str, bool or numpy.bool_]
        The three checks of `feasibility_checks`: `grip_holds_slope`, `wheels_can_climb`,
        `knees_hold_load`.
    """
    return feasibility_checks(world_parameters)


def count_hard_settings(world_parameters: Mapping[str, float]) -> int | np.integer:
    """Count how many settings make a world harder than nominal.

    Delays are always drawn and probes are measurement settings, so neither counts against the
    difficulty budget.

    Parameters
    ----------
    world_parameters : Mapping[str, float]
        One world's values by parameter name (a `World` or a plain dict).

    Returns
    -------
    int or numpy.integer
        Number of budgeted parameters away from their nominal value plus the number of difficulty
        switches that are on. NumPy comparisons can make the sum a NumPy integer.
    """
    changed_parameters = sum(
        world_parameters[parameter.name] != parameter.nominal_value
        for parameter in _HARD_SETTING_PARAMETERS
    )
    active_switches = sum(
        world_parameters[name] > SWITCH_THRESHOLD for name in DIFFICULTY_SWITCH_NAMES
    )
    return changed_parameters + active_switches
