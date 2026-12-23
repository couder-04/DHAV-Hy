"""Organiser baseline parity for the HIL (dark/organizer_material + the brief + Aerofreak).

Every constant here is taken from an organiser-owned source. The HIL's job is to apply the behaviours their
hidden evaluator and the real robot use, even when their public sim scripts omit them.

Sources:
  dark/organizer_material/README.md     index into the baseline
  dark/xTerra Robotics.pdf              brief (50 Hz, RPi, RC, 10 kg, COM, 250 N, 70° fall, no self-collision)
  dark/xterra_loco/.../dhav1w_constants.py   final-eval actuator defaults (Aerofreak 2026-11-18)
  dark/scripts/_actuator.py             official DC law
  dark/combined_v2/.../curves.yaml      derated / wheel placeholder
  dark/combined_v2/.../mk9/constants.py evaluator CRR 0.116
  dark/aerofreak_all.pdf                live clarifications
  dark/sf28_full/sim/copykit/orgsim.py  TILT_FALL = 70°
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

# --- brief / dhav1w_constants (parsed without importing mjlab) ----------------
FALL_DEG = 70.0                         # xTerra Robotics.pdf p.5; orgsim.TILT_FALL
FALL_RAD = math.radians(FALL_DEG)
SOFT_JOINT_POS_LIMIT_FACTOR = 0.9

EFFORT_HIP = 40.0
HIP_NO_LOAD = 19.0315
EFFORT_KNEE = 80.0
KNEE_NO_LOAD = HIP_NO_LOAD / 2.0
EFFORT_WHEEL = 14.0                     # measured
WHEEL_NO_LOAD = 45.0                    # PLACEHOLDER (pinned to command clip)
WHEEL_MAX_SPEED = 40.0                  # reachable free-spin; ceiling 40*0.086 = 3.44 m/s
WHEEL_RADIUS = 0.086
STIFFNESS_HIP = 40.0
DAMPING_HIP = 1.0                       # organisers: "kp 40 and kd 1, we have been using"
POLICY_DT = 0.02

# derated (curves.yaml): legs 60% torque, 85% speed; derated_all also scales wheels
LEG_DERATE_TORQUE = 0.60
LEG_DERATE_SPEED = 0.85
WHEEL_DERATE_TORQUE = 0.60
WHEEL_DERATE_SPEED = 0.85

# mk9/constants.py: "rolling resistance (grass); evaluator 0.116"
CRR_EVAL = 0.116
CRR_RANGE = (0.07, 0.14)

# brief robustness
PAYLOAD_KG = 10.0
COM_XY_M = 0.07
COM_Z_M = 0.14
PUSH_N = 250.0
PUSH_S = 0.1

# delay jitter (s2r nominal / hard)
ACT_JITTER_MS_NOMINAL = 2.0
ACT_JITTER_MS_HARD = 4.0


def dhav1w_actuator_table() -> dict:
    """The actuator endpoints the final eval uses by default (Aerofreak: dhav1w_constants, not deploy.yaml)."""
    return {
        "policy_dt": POLICY_DT,
        "hip": {"effort_limit": EFFORT_HIP, "saturation_effort": EFFORT_HIP, "velocity_limit": HIP_NO_LOAD,
                "stiffness": STIFFNESS_HIP, "damping": DAMPING_HIP},
        "thigh": {"effort_limit": EFFORT_HIP, "saturation_effort": EFFORT_HIP, "velocity_limit": HIP_NO_LOAD,
                  "stiffness": STIFFNESS_HIP, "damping": DAMPING_HIP},
        "calf": {"effort_limit": EFFORT_KNEE, "saturation_effort": EFFORT_KNEE, "velocity_limit": KNEE_NO_LOAD,
                 "stiffness": STIFFNESS_HIP, "damping": DAMPING_HIP},
        "wheel": {"effort_limit": EFFORT_WHEEL, "saturation_effort": EFFORT_WHEEL, "velocity_limit": WHEEL_NO_LOAD,
                  "stiffness": 0.0, "damping": 0.5},
        "wheel_max_speed": WHEEL_MAX_SPEED,
        "wheel_radius": WHEEL_RADIUS,
        "rolling_ceiling_mps": WHEEL_MAX_SPEED * WHEEL_RADIUS,
        "soft_joint_pos_limit_factor": SOFT_JOINT_POS_LIMIT_FACTOR,
        "fall_deg": FALL_DEG,
    }


def _joint_group(name: str) -> str | None:
    for key in ("hip", "thigh", "calf", "wheel"):
        if f"_{key}_joint" in name:
            return key
    return None


def compare_deploy(deploy_cfg: dict | None, names: list[str] | None = None) -> dict:
    """Diff the team's deploy.yaml against dhav1w_constants. Mismatches are what the final eval will silently override."""
    cfg = deploy_cfg or {}
    block = cfg.get("actuator") or {}
    kinds = list(block.get("kind") or [])
    effort = list(block.get("effort_limit") or [])
    sat = list(block.get("saturation_effort") or [])
    vnl = list(block.get("velocity_limit") or [])
    table = dhav1w_actuator_table()
    mismatches = []
    checked = 0
    n = len(names) if names else max(len(effort), len(sat), len(vnl), 16)
    names = list(names) if names else [f"j{i}" for i in range(n)]
    for i, jn in enumerate(names[:n]):
        g = _joint_group(jn)
        if g is None:
            continue
        want = table[g]
        for field, key in (("effort_limit", effort), ("saturation_effort", sat), ("velocity_limit", vnl)):
            if i >= len(key) or key[i] is None:
                continue
            checked += 1
            got = float(key[i])
            exp = float(want[field])
            if abs(got - exp) > 1e-3:
                mismatches.append({"joint": jn, "field": field, "deploy": got, "dhav1w": exp})
        if i < len(kinds) and kinds[i] not in (None, "dc_motor"):
            mismatches.append({"joint": jn, "field": "kind", "deploy": kinds[i], "dhav1w": "dc_motor"})
    pdt = cfg.get("policy_dt")
    if pdt is not None and abs(float(pdt) - POLICY_DT) > 1e-9:
        mismatches.append({"joint": "*", "field": "policy_dt", "deploy": float(pdt), "dhav1w": POLICY_DT})
        checked += 1
    return {
        "source": "dhav1w_constants.py",
        "checked": checked,
        "mismatches": mismatches,
        "ok": len(mismatches) == 0,
        "note": "final eval uses dhav1w_constants for actuator blocks / effort / wheel vel clip / policy_dt "
                "(Aerofreak 2026-11-18); deploy.yaml kp/kd stay the team's",
    }


def apply_slope_gravity(model, deg: float, data=None, free_qposadr: int | None = None,
                        mj=None, heading_rad: float = 0.0) -> dict:
    """Tilt gravity so a flat floor behaves like a slope of `deg` rising along `heading_rad` from +x.

    Used for the organiser-reported failure mode: standstill / low-speed hold on a 25° ramp, where their eval of
    this policy fell three times within 3 s of the start. Keeps the existing tracks; only the body force changes.

    When `data` and `free_qposadr` are given, the free joint is also pitched by `deg` so the robot stands *on*
    the virtual slope, then lifted so the lowest geom clears the floor (pitching in place would otherwise bury
    the downhill feet).

    Idempotent: gravity uses ||g|| so re-entry does not compound; the free-joint tilt is always applied from the
    pre-tilt upright quat (stashed on the model), never stacked.
    """
    th = math.radians(float(deg))
    psi = float(heading_rad)
    g = float(np.linalg.norm(model.opt.gravity)) or 9.81
    if getattr(model, "_slope_g0", None) is not None:
        g = float(model._slope_g0)
    else:
        try:
            model._slope_g0 = g
        except Exception:  # noqa: BLE001 — plain mocks may reject setattr
            pass
    model.opt.gravity[:] = [-g * math.sin(th) * math.cos(psi),
                            -g * math.sin(th) * math.sin(psi),
                            -g * math.cos(th)]
    pitched = False
    lift = 0.0
    if data is not None and free_qposadr is not None and abs(th) > 1e-9:
        # freejoint quat is wxyz at qpos[adr+3:adr+7]; tilt about (-sin ψ, cos ψ, 0)
        q0 = getattr(model, "_slope_q0", None)
        z0 = getattr(model, "_slope_z0", None)
        if q0 is None:
            q0 = np.asarray(data.qpos[free_qposadr + 3: free_qposadr + 7], float).copy()
            z0 = float(data.qpos[free_qposadr + 2])
            try:
                model._slope_q0 = q0
                model._slope_z0 = z0
            except Exception:  # noqa: BLE001
                pass
        else:
            data.qpos[free_qposadr + 3: free_qposadr + 7] = q0
            data.qpos[free_qposadr + 2] = z0
        w, x, y, z = (float(v) for v in data.qpos[free_qposadr + 3: free_qposadr + 7])
        half = 0.5 * th
        ax = -math.sin(psi) * math.sin(half)
        ay = math.cos(psi) * math.sin(half)
        aw = math.cos(half)
        data.qpos[free_qposadr + 3] = aw * w - ax * x - ay * y
        data.qpos[free_qposadr + 4] = aw * x + ax * w + ay * z
        data.qpos[free_qposadr + 5] = aw * y - ax * z + ay * w
        data.qpos[free_qposadr + 6] = aw * z + ax * y - ay * x
        pitched = True
        if mj is not None:
            mj.mj_forward(model, data)
            # every non-world geom's bottom; lift so the lowest one sits just above the floor
            z_min = float("inf")
            for gid in range(model.ngeom):
                if int(model.geom_bodyid[gid]) == 0:
                    continue
                zc = float(data.geom_xpos[gid][2])
                # planes have size[2] as spacing; spheres/cylinders/capsules use size[0]; boxes use size[2]
                typ = int(model.geom_type[gid])
                if typ == 0:          # plane
                    continue
                half_h = float(model.geom_size[gid][2 if typ == 6 else 0])  # box=6 uses z half-extent
                if typ in (2, 3):     # sphere, capsule: radius in size[0]
                    half_h = float(model.geom_size[gid][0])
                z_min = min(z_min, zc - half_h)
            if math.isfinite(z_min) and z_min < 0.01:
                lift = 0.01 - z_min
                data.qpos[free_qposadr + 2] += lift
                mj.mj_forward(model, data)
    return {"ramp_deg": float(deg), "heading_rad": float(heading_rad),
            "gravity": [float(v) for v in model.opt.gravity],
            "body_pitched": pitched, "lift_m": round(lift, 4)}


def crr_from_model(model, wheel_geoms=None, ground_geoms=None, wheel_radius: float = WHEEL_RADIUS) -> float:
    """The rolling resistance the model's contacts already deliver, as the evaluator's dimensionless CRR.

    MuJoCo's geom_friction[2] is a rolling-friction coefficient in metres — a torque limit per unit normal
    force — so dividing by the wheel radius gives the same number mk9/constants.py calls CRR. dhav1w.xml
    ships 0.01 on every wheel, which at r = 0.086 is 0.116: the evaluator's grass value is already in the
    model before anyone passes --crr, and sim2real_bench's rolling_scale then scales it per episode.

    Contact parameters follow MuJoCo's own rule: the higher geom_priority dictates them outright, equal
    priority takes the elementwise max. The bench's priority-2 ground therefore overrides the wheel.
    """
    import surfaces
    wheels = surfaces.wheel_geom_ids(model) if wheel_geoms is None else list(wheel_geoms)
    ground = surfaces.ground_geom_ids(model) if ground_geoms is None else list(ground_geoms)
    if not wheels:
        return 0.0
    per_wheel = []
    for w in wheels:
        roll, pw = float(model.geom_friction[w, 2]), int(model.geom_priority[w])
        over = [float(model.geom_friction[g, 2]) for g in ground if int(model.geom_priority[g]) > pw]
        same = [float(model.geom_friction[g, 2]) for g in ground if int(model.geom_priority[g]) == pw]
        if over:
            roll = max(over)
        elif same:
            roll = max([roll, *same])
        per_wheel.append(roll)
    return float(np.mean(per_wheel)) / float(wheel_radius)


def crr_budget(model, crr: float, wheel_geoms=None, ground_geoms=None,
               wheel_radius: float = WHEEL_RADIUS) -> dict:
    """Split a requested total rolling resistance into what the model already has and what is still missing.

    --crr asks for a total, not for a second helping: a run on the organisers' own wheels asking for their
    own 0.116 adds nothing, because the wheels are already rolling at 0.116. Call it once the surface and
    the profile's rolling_scale have been applied, and hand `added` to apply_crr.
    """
    have = crr_from_model(model, wheel_geoms, ground_geoms, wheel_radius)
    want = max(0.0, float(crr or 0.0))
    return {"requested": round(want, 4), "from_model": round(have, 4),
            "added": round(max(0.0, want - have), 4), "total": round(max(want, have), 4),
            "note": "MuJoCo rolling friction on the wheels is the same physics as the evaluator's CRR "
                    "(geom_friction[2] / wheel radius); --crr tops that up, it does not stack on it"}


def apply_crr(model, data, mj, wheel_dofadr: list[int], crr: float, wheel_radius: float = WHEEL_RADIUS) -> None:
    """Organiser-style rolling resistance: tau = -crr * R * N * tanh(dq) on each wheel hinge.

    mk9/env.py applies the same form. N is approximated as total weight / 4 (equal share); good enough for a
    dash and matches the privileged critic's single scalar CRR. Does nothing when crr <= 0.

    `crr` is the resistance still to be ADDED, not the run's total: pass crr_budget(...)["added"], or the
    model's own wheel rolling friction gets charged to the policy twice.
    """
    if crr <= 0.0 or not wheel_dofadr:
        return
    g = abs(float(model.opt.gravity[2])) or 9.81
    # total mass from body_mass; equal share across the four wheels
    mass = float(np.sum(model.body_mass))
    n_per = mass * g / max(len(wheel_dofadr), 1)
    scale = -float(crr) * float(wheel_radius) * n_per
    for adr in wheel_dofadr:
        w = float(data.qvel[adr])
        data.qfrc_applied[adr] += scale * math.tanh(w)


def find_wheel_dofadr(model, mj, names: list[str]) -> list[int]:
    out = []
    for jn in names:
        if "_wheel_joint" not in jn:
            continue
        jid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, jn)
        if jid >= 0:
            out.append(int(model.jnt_dofadr[jid]))
    return out


def mechanical_cot(tau: np.ndarray, dq: np.ndarray, vx: np.ndarray, dt: float, mass: float) -> float | None:
    """Battery COT = positive joint mechanical work / (m g d), same definition as bench_std.py."""
    if tau.size == 0 or mass <= 0 or dt <= 0:
        return None
    p = np.clip(tau * dq, 0.0, None).sum(axis=-1)
    work = float(np.sum(p) * dt)
    dist = float(np.sum(np.maximum(vx, 0.0) * dt))
    if dist < 1e-3:
        return None
    return round(work / (mass * 9.81 * dist), 3)


def brief_pins() -> dict:
    """The robustness numbers the brief commits to, for the report."""
    return {
        "payload_kg": PAYLOAD_KG,
        "com_xy_m": COM_XY_M,
        "com_z_m": COM_Z_M,
        "push_n": PUSH_N,
        "push_s": PUSH_S,
        "fall_deg": FALL_DEG,
        "crr_eval": CRR_EVAL,
        "rolling_ceiling_mps": WHEEL_MAX_SPEED * WHEEL_RADIUS,
        "wheel_noload_placeholder": WHEEL_NO_LOAD,
        "policy_dt": POLICY_DT,
        "onboard": "RPi 4B class",
    }


def organizer_material_paths(xt: Path) -> dict:
    root = xt / "dark"
    return {
        "index": str(root / "organizer_material" / "README.md"),
        "brief": str(root / "xTerra Robotics.pdf"),
        "readme": str(root / "README.md"),
        "constants": str(root / "xterra_loco" / "mjlab" / "assets" / "dhav1w" / "dhav1w_constants.py"),
        "xml": str(root / "xterra_loco" / "mjlab" / "assets" / "dhav1w" / "xmls" / "dhav1w.xml"),
        "actuator_script": str(root / "scripts" / "_actuator.py"),
        "aerofreak": str(root / "aerofreak_all.pdf"),
    }
