"""Spec section 7 domain randomisation on the starter task (training side).

``SECTION7`` lists every item with its default range and how xfarm maps it:

- ``event``: added/edited as an mjlab event term (``apply_section7``)
- ``task``: already in the starter task; xfarm sets the range
- ``unsupported``: needs a task-side model (actuator/delay/sensor) the starter
  task does not have; reported as a warning and listed in train_summary.json,
  never silently dropped. Add it in the experiment's ``policy.py``.

Payload: training keeps the few-mm COM band (``com_offset_m``, default 0.005)
with no extra mass (``payload: false``). The 10 kg / +14 cm payload is an
evaluation stress axis only (envsuite ``stress_payload_*``, ``dash_standing_payload``).

config.yaml:

    domain_rand:
      section7: true          # false -> task defaults only
      section7_overrides:     # item -> [lo, hi] or null (= skip that item)
        joint_damping_scale: [0.6, 1.6]
"""

from __future__ import annotations

import math
from typing import Any

LEGS = (".*_hip_joint", ".*_thigh_joint", ".*_calf_joint")
LEG_BODIES = (".*_hip_link", ".*_thigh_link", ".*_calf_link")

# item -> (default range, kind, note)
SECTION7: dict[str, tuple[Any, str, str]] = {
    "friction": ((0.04, 1.5), "task", "wheel/ground friction, re-drawn every reset"),
    "push_max_mps": (1.2, "task", "push velocity change up to 1.2 m/s (x/y)"),
    "joint_friction_nm": ((0.05, 0.4), "event", "hip/thigh joint friction (N m, abs)"),
    "calf_friction_nm": ((0.1, 0.8), "event", "calf joint friction (N m, abs)"),
    "joint_damping_scale": ((0.5, 2.0), "event", "leg joint damping x"),
    "rotor_inertia_scale": ((0.8, 1.2), "event", "leg armature x"),
    "link_mass_scale": ((0.9, 1.1), "event", "leg link masses x (mass and inertia scaled together)"),
    "voltage_scale": ((0.85, 1.05), "unsupported", "battery voltage: needs a motor model in the task"),
    "kt_scale": ((0.9, 1.1), "unsupported", "torque constant: needs a motor model in the task"),
    "wheel_vel_gain_scale": ((0.7, 1.3), "unsupported", "wheel velocity-loop gain"),
    "kp_scale": ((0.9, 1.1), "unsupported", "leg Kp: mjlab pd_gains raises on the wheel velocity actuator"),
    "kd_scale": ((0.75, 1.25), "unsupported", "leg Kd: as kp_scale"),
    "wheel_radius_rel": ((-0.02, 0.02), "unsupported", "wheel radius +-2 %: geometry edit"),
    "cmd_delay_legs_ms": ((0, 40), "unsupported", "leg command delay: needs an action-delay wrapper"),
    "cmd_delay_wheels_ms": ((0, 20), "unsupported", "wheel command delay"),
    "obs_delay_ms": ((0, 20), "unsupported", "observation delay"),
    "imu_bias": ((-0.03, 0.03), "unsupported", "IMU bias (optional)"),
    "rolling_resistance": ((0.006, 0.058), "unsupported", "rolling resistance: needs condim-6 wheel contacts"),
    "power_cap": (None, "unsupported", "battery power cap (optional)"),
    "payload": (None, "stress-only", "10 kg / +14 cm payload: evaluation stress only, off in training"),
}


def _event(func, mode: str, params: dict):
    from mjlab.managers.event_manager import EventTermCfg
    return EventTermCfg(func=func, mode=mode, params=params)


def resolved(dr: dict) -> dict[str, Any]:
    over = dr.get("section7_overrides") or {}
    out = {}
    for k, (rng, _kind, _n) in SECTION7.items():
        out[k] = over.get(k, rng)
    unknown = sorted(set(over) - set(SECTION7))
    if unknown:
        out["_unknown"] = unknown
    return out


def apply_section7(env_cfg: Any, dr: dict) -> tuple[list[str], dict]:
    """Returns (warnings, report). report[item] = applied | task-default | skipped | not-applied."""
    warn: list[str] = []
    report: dict[str, str] = {}
    if dr.get("section7", True) is False:
        return warn, {"section7": "disabled"}
    r = resolved(dr)
    for k in r.pop("_unknown", []):
        warn.append(f"domain_rand.section7_overrides.{k}: unknown item")
    ev = env_cfg.events
    if r["friction"] is not None:
        t = ev.get("foot_friction")
        if t is None:
            warn.append("section7.friction: task has no 'foot_friction' event")
            report["friction"] = "not-applied"
        else:
            t.params["ranges"] = tuple(r["friction"])
            t.mode = "reset"
            report["friction"] = "applied"
    if r["push_max_mps"] is not None:
        t = ev.get("push_robot")
        if t is None:
            report["push_max_mps"] = "not-applied"
        else:
            v = float(r["push_max_mps"])
            vr = dict(t.params.get("velocity_range") or {})
            vr.update({"x": (-v, v), "y": (-v, v)})
            t.params["velocity_range"] = vr
            report["push_max_mps"] = "applied"
    try:
        from mjlab.envs.mdp import dr as mdr
        from mjlab.managers.scene_entity_config import SceneEntityCfg
    except Exception as e:  # noqa: BLE001 - mjlab missing (unit tests use a fake)
        mdr = SceneEntityCfg = None
        warn.append(f"section7 events: mjlab unavailable ({e})")
    specs = (
        ("joint_friction_nm", "xf_joint_friction", "joint_friction", "abs", {"joint_names": LEGS[:2]}),
        ("calf_friction_nm", "xf_calf_friction", "joint_friction", "abs", {"joint_names": LEGS[2:]}),
        ("joint_damping_scale", "xf_joint_damping", "joint_damping", "scale", {"joint_names": LEGS}),
        ("rotor_inertia_scale", "xf_rotor_inertia", "joint_armature", "scale", {"joint_names": LEGS}),
        ("link_mass_scale", "xf_link_mass", "pseudo_inertia", None, {"body_names": LEG_BODIES}),
    )
    for item, name, fn, op, sel in specs:
        rng = r[item]
        if rng is None:
            report[item] = "skipped"
            continue
        if mdr is None:
            report[item] = "not-applied"
            continue
        lo, hi = (float(x) for x in rng)
        if fn == "pseudo_inertia":
            # mass and inertia scale together by exp(2 alpha), COM unchanged (dr.body_mass would
            # leave the inertia tensor alone)
            params = {"asset_cfg": SceneEntityCfg("robot", **sel),
                      "alpha_range": (0.5 * math.log(lo), 0.5 * math.log(hi))}
        else:
            params = {"asset_cfg": SceneEntityCfg("robot", **sel), "ranges": (lo, hi), "operation": op}
        ev[name] = _event(getattr(mdr, fn), "startup", params)
        report[item] = "applied"
    for k, (_rng, kind, note) in SECTION7.items():
        if kind == "unsupported" and r.get(k) is not None:
            warn.append(f"section7.{k} {r[k]}: not applied ({note})")
            report[k] = "not-applied"
        elif kind == "stress-only":
            report[k] = "evaluation-only"
    return warn, report


def mapping_markdown() -> str:
    rows = ["| Section 7 item | Default | xfarm | Note |", "|---|---|---|---|"]
    for k, (rng, kind, note) in SECTION7.items():
        rows.append(f"| `{k}` | {rng} | {kind} | {note} |")
    return "\n".join(rows) + "\n"
