"""Registry of real-world factors the hardware-readiness benchmark covers.

Each ``Factor`` names how it is modelled (``field``: a ``Stress`` or ``Realism``
field, or None where not modelled yet), its nominal value, the sweep levels
(mild .. beyond-spec), and where the range comes from:

* ``datasheet`` - taken from a component datasheet,
* ``measured``  - fitted from real-robot logs (real2sim),
* ``assumed``   - an engineering guess; replace with a measured value when logs exist.

Every range below is ``assumed`` until real-robot data is fitted. Do not read these
numbers as measurements of the DHAV-Hy.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .realism import Realism
from .scenarios import Stress


@dataclass(frozen=True)
class Factor:
    name: str
    group: str            # actuation | timing | sensing | dynamics | contact | simulator
    owner: str            # "stress" | "realism" | "todo"
    field: str | None
    nominal: float
    levels: tuple[float, ...]
    unit: str
    source: str = "assumed"
    note: str = ""


FACTORS: tuple[Factor, ...] = (
    # actuation (existing Stress fields)
    Factor("supply_voltage", "actuation", "stress", "voltage", 1.0, (0.95, 0.85, 0.75, 0.65), "x nominal"),
    Factor("torque_constant", "actuation", "stress", "kt", 1.0, (0.95, 0.85, 0.75, 0.65), "x nominal"),
    Factor("leg_kp", "actuation", "stress", "kp_scale", 1.0, (0.9, 0.75, 0.6, 0.5), "x nominal"),
    # actuation (new)
    Factor("strength_mismatch", "actuation", "realism", "strength_mismatch_std", 0.0, (0.03, 0.06, 0.10, 0.15), "std"),
    Factor("joint_friction", "actuation", "realism", "joint_friction_nm", 0.0, (0.2, 0.5, 1.0, 2.0), "N.m"),
    Factor("battery_sag", "actuation", "realism", "sag_per_kw", 0.0, (0.02, 0.05, 0.10, 0.15), "V-frac / kW"),
    Factor("backlash", "actuation", "realism", "backlash_rad", 0.0, (0.002, 0.005, 0.01, 0.02), "rad",
           note="encoder hysteresis from gear play"),
    Factor("joint_compliance", "actuation", "realism", "compliance_rad_per_nm", 0.0,
           (0.0002, 0.0005, 0.001, 0.002), "rad/(N.m)", note="encoder reads output + c*torque"),
    Factor("thermal_derating", "actuation", "realism", "motor_temp_start_c", 0.0, (85.0, 95.0, 105.0, 115.0),
           "deg C at start", note="winding heats with torque^2; torque scale 1 -> 0.5 between 80 and 120 C"),
    # timing
    Factor("cmd_delay_leg", "timing", "stress", "cmd_delay_leg_s", 0.0, (0.01, 0.02, 0.04, 0.06), "s"),
    Factor("cmd_delay_wheel", "timing", "stress", "cmd_delay_wheel_s", 0.0, (0.01, 0.02, 0.04, 0.06), "s"),
    Factor("obs_delay", "timing", "stress", "obs_delay_s", 0.0, (0.01, 0.02, 0.04, 0.06), "s"),
    Factor("cmd_jitter", "timing", "realism", "cmd_jitter_s", 0.0, (0.005, 0.01, 0.02, 0.04), "s"),
    Factor("frame_drop", "timing", "realism", "frame_drop_prob", 0.0, (0.01, 0.03, 0.06, 0.10), "prob"),
    Factor("action_filter", "timing", "realism", "action_lpf", 0.0, (0.2, 0.4, 0.6, 0.8), "alpha"),
    Factor("control_rate_jitter", "timing", "realism", "rate_jitter_frac", 0.0, (0.05, 0.1, 0.2, 0.3),
           "fraction of period", note="each policy period varies by +-x"),
    # sensing
    Factor("gyro_bias", "sensing", "realism", "gyro_bias_std", 0.0, (0.005, 0.01, 0.02, 0.04), "rad/s"),
    Factor("gravity_bias", "sensing", "realism", "grav_bias_std", 0.0, (0.005, 0.01, 0.02, 0.04), "unit vec"),
    Factor("encoder_offset", "sensing", "realism", "enc_offset_std", 0.0, (0.005, 0.01, 0.02, 0.04), "rad"),
    Factor("encoder_quant", "sensing", "realism", "enc_quant_rad", 0.0, (0.0005, 0.001, 0.003, 0.006), "rad"),
    # dynamics
    Factor("air_drag", "dynamics", "realism", "drag_coeff", 0.0, (0.2, 0.5, 1.0, 2.0), "N/(m/s)^2"),
    Factor("trunk_mass_error", "dynamics", "realism", "mass_scale_std", 0.0, (0.03, 0.06, 0.10, 0.15), "std"),
    Factor("trunk_com_error", "dynamics", "realism", "com_offset_std", 0.0, (0.005, 0.01, 0.02, 0.03), "m"),
    Factor("cable_drag", "dynamics", "realism", "cable_drag_n", 0.0, (1.0, 3.0, 6.0, 10.0), "N",
           note="constant force opposing horizontal motion"),
    Factor("cable_tug", "dynamics", "realism", "cable_tug_std_n", 0.0, (1.0, 2.0, 4.0, 8.0), "N std",
           note="random correlated horizontal tug (tether / swinging payload)"),
    # contact (ground geoms; tyre and ground lumped)
    Factor("wheel_slip", "contact", "realism", "traction_loss", 0.0, (0.2, 0.4, 0.55, 0.7), "friction lost"),
    Factor("rolling_resistance", "contact", "realism", "rolling_resistance", 0.0, (0.001, 0.003, 0.006, 0.012), "m"),
    Factor("tyre_softness", "contact", "realism", "tyre_softness", 0.0, (0.5, 1.0, 2.0, 4.0), "x contact time-constant"),
    # simulator sensitivity: perturb the simulator, not the robot
    Factor("sim_timestep", "simulator", "realism", "sim_dt_scale", 0.0, (0.5, 2.0, 4.0, 8.0), "x timestep",
           note="does the policy rely on one physics step size?"),
    Factor("solver_iterations", "simulator", "realism", "solver_iter_scale", 0.0, (0.5, 0.25, 0.1, 0.05),
           "x iterations", note="looser contact solve"),
)


def modelled() -> tuple[Factor, ...]:
    return tuple(f for f in FACTORS if f.owner != "todo")


def apply(base: tuple[Stress | None, Realism | None], factor: Factor, value: float):
    """Return ``(stress, realism)`` with ``factor`` set to ``value`` (other fields unchanged)."""
    st, rz = base
    if factor.owner == "stress":
        return replace(st or Stress(), **{factor.field: value}), rz
    if factor.owner == "realism":
        return st, replace(rz or Realism(), **{factor.field: value})
    raise ValueError(f"factor {factor.name!r} is not modelled yet")


def load_factors(path=None) -> tuple[Factor, ...]:
    """``FACTORS``, with levels / nominal / source optionally overridden from a YAML file.

    ranges.yaml example (replace guesses with measured numbers when real data exists)::

        cmd_delay_leg:
          levels: [0.008, 0.015, 0.03]
          source: measured
    """
    if not path:
        return FACTORS
    import yaml
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    unknown = set(data) - {f.name for f in FACTORS}
    if unknown:
        raise ValueError(f"unknown factor(s) in {path}: {sorted(unknown)}")
    out = []
    for f in FACTORS:
        o = data.get(f.name)
        if o:
            f = replace(f, levels=tuple(float(x) for x in o.get("levels", f.levels)),
                        nominal=float(o.get("nominal", f.nominal)), source=str(o.get("source", f.source)))
        out.append(f)
    return tuple(out)
