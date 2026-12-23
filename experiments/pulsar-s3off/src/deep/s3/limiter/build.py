"""Build and export the S3 limiter for one robot count from a values file and two measurements.

The values file (e.g. ``values_b0_limiter_2026-12-02.json``) holds the design and approved values;
the conformal k per Gaussian head comes from ``conformal_k.py`` on the frozen S2 run and the B0 A6
torque headroom margin (Q17) from ``values_from_data.py``. No S3 risk head is trained yet, so the
limiter is built without one (p_fall slots 0, risk selection keeps the full target).

``python -m deep.s3.limiter.build --values V --conformal K --measured Q --robots N --output L.pt``
"""

import argparse
import json
import math
from pathlib import Path

from deep.leg_actuators import DEFAULT_LEG_ACTUATOR_LAW
from deep.s3.limiter.belief_layout import GAUSS_HEAD_NAMES
from deep.s3.limiter.config import (
    B0Formulas,
    BeliefBounds,
    DeclaredRange,
    GovernorConfig,
    LimiterConfig,
    PushHoldConfig,
    RiskSelectionConfig,
    SafeModeConfig,
    StanceConfig,
    StandConfig,
    TorqueMarginConfig,
)
from deep.s3.limiter.export import save_limiter
from deep.s3.limiter.limiter import S3Limiter
from deep.s3.limiter.values_from_data import read_values


def conformal_vector(conformal: dict) -> tuple[float, ...]:
    """Return k in GAUSS_HEAD_NAMES order; refuse unbounded k (too few episodes for delta)."""
    if conformal["head_order"] != list(GAUSS_HEAD_NAMES):
        raise ValueError("conformal k was measured for a different Gaussian head order")
    unbounded = [
        name
        for name, k in zip(GAUSS_HEAD_NAMES, conformal["conformal_k"], strict=True)
        if not math.isfinite(k)
    ]
    if unbounded:
        raise ValueError(f"conformal k is unbounded for {unbounded}: too few episodes")
    return tuple(float(k) for k in conformal["conformal_k"])


def spread_thresholds(by_head: dict[str, float]) -> tuple[float, ...]:
    """Return one safe-mode spread threshold per Gaussian head; unnamed heads never trigger."""
    unknown = set(by_head) - set(GAUSS_HEAD_NAMES)
    if unknown:
        raise ValueError(f"unknown safe-mode heads {sorted(unknown)}")
    return tuple(float(by_head.get(name, math.inf)) for name in GAUSS_HEAD_NAMES)


def limiter_config(values: dict, conformal_k: tuple[float, ...], margin: float) -> LimiterConfig:
    """Assemble the limiter config; every field comes from the values file or a measurement."""
    safe_mode = dict(values["safe_mode"])
    safe_mode["spread_threshold"] = spread_thresholds(safe_mode.pop("spread_threshold_by_head"))
    governor = values["governor"]
    return LimiterConfig(
        declared=DeclaredRange(**values["declared"]),
        bounds=BeliefBounds(conformal_k, values["ground_ahead_drop"]),
        stance=StanceConfig(**values["stance"]),
        governor=GovernorConfig(
            accel_max=tuple(governor["accel_max"]),
            jerk_max=tuple(governor["jerk_max"]),
            use_directional_rate_limits=governor["use_directional_rate_limits"],
        ),
        stand=StandConfig(tuple(values["stand"]["deadband"])),
        push_hold=PushHoldConfig(**values["push_hold"]),
        safe_mode=SafeModeConfig(**safe_mode),
        torque_margin=TorqueMarginConfig(
            tuple(values["torque_margin"]["derating"]),
            tuple(values["torque_margin"]["friction_upper_nm"]),
        ),
        risk_selection=RiskSelectionConfig(**values["risk_selection"]),
        lean_max_rad=values["lean_max_rad"],
        stop_distance_budget_m=values["stop_distance_budget_m"],
        is_gravity_pitch_used=values["is_gravity_pitch_used"],
        use_planar_command_speed=values["use_planar_command_speed"],
        clamp_adverse_slope=values["clamp_adverse_slope"],
        b0=B0Formulas(torque_headroom_margin=margin, **values["b0"]),
        leg_actuator_law=values.get("leg_actuator_law", DEFAULT_LEG_ACTUATOR_LAW),
        wheel_max_speed_rad_s=values.get("wheel_max_speed_rad_s"),
        min_moving_vx_cap_m_s=float(values.get("min_moving_vx_cap_m_s", 0.0)),
        min_accel_cap_m_s2=float(values.get("min_accel_cap_m_s2", 0.0)),
        min_brake_cap_m_s2=float(values.get("min_brake_cap_m_s2", 0.0)),
        min_vw_cap_m_s2=float(values.get("min_vw_cap_m_s2", 0.0)),
    )


def build_limiter(
    values_path: Path, conformal_path: Path, measured_path: Path, *, robots: int
) -> S3Limiter:
    """Build the configured limiter from the same three inputs as the CLI."""
    measured = read_values(measured_path)
    margin = measured["torque_headroom_margin"]
    if margin is None:
        raise ValueError(f"{measured_path}: Q17 torque_headroom_margin was not measured")
    config = limiter_config(
        json.loads(values_path.read_text(encoding="utf-8")),
        conformal_vector(json.loads(conformal_path.read_text(encoding="utf-8"))),
        margin,
    )
    return S3Limiter(config, robots)


def applies_measured_margin(values: dict) -> bool:
    """Return False when the values switch the B0 A6 torque-speed cap off.

    The measured torque-headroom margin only tunes that cap; with the cap off (B0 v4 screen,
    4 Dec 2026) there is nothing to apply it to. Without a ``b0`` block the old behaviour stays.
    """
    b0_values = values.get("b0")
    return b0_values is None or bool(b0_values.get("use_torque_speed_cap", True))


def main() -> None:
    """Build the limiter for ``--robots`` environments and save it as TorchScript."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--values", type=Path, required=True)
    parser.add_argument("--conformal", type=Path, required=True, help="conformal_k.py output")
    parser.add_argument("--measured", type=Path, required=True, help="values_from_data.py output")
    parser.add_argument("--robots", type=int, required=True, help="S4 env_count (batch size)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    limiter = build_limiter(args.values, args.conformal, args.measured, robots=args.robots)
    has_margin = applies_measured_margin(json.loads(args.values.read_text()))
    save_limiter(limiter, args.output, values_path=args.measured if has_margin else None)
    margin = read_values(args.measured)["torque_headroom_margin"]
    print(f"saved {args.output} for {args.robots} robots (torque_headroom_margin={margin})")


if __name__ == "__main__":
    main()
