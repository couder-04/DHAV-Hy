"""Events the merged drive world applies per episode: payload, pushes; and the torque-dwell statistic."""
from __future__ import annotations

import numpy as np

PAYLOAD_KG = 10.0


def apply_payload(model, kg: float, com_cm=(0.0, 0.0, 14.0)) -> dict:
    """Load the drive world's payload box (body drive_payload) with `kg`, centred at com_cm (cm, trunk frame)."""
    import mujoco
    b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "drive_payload")
    g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "drive_payload_geom")
    if b < 0 or g < 0:
        raise ValueError("this world has no drive_payload body")
    hx, hy, hz = (float(v) for v in model.geom_size[g])
    m = float(kg)
    model.body_pos[b] = np.asarray(com_cm, float) * 0.01
    model.body_mass[b] = m
    model.body_inertia[b] = (m / 3 * (hy * hy + hz * hz), m / 3 * (hx * hx + hz * hz), m / 3 * (hx * hx + hy * hy))
    model.geom_rgba[g, 3] = 1.0 if m > 0 else 0.0
    return {"kg": m, "com_cm": [float(v) for v in com_cm]}


def payload_for_episode(events: dict, organiser_draw: dict, organiser_payload: bool,
                        case_payload: list | None = None):
    """--with payload=V → use V. --without payload (events['payload'] is None) → clear draws only;
    keep case_payload. Else organiser draw if enabled. Never treat --without as wiping the case."""
    if "payload" in events and events["payload"] is not None:          # explicit --with
        v = events["payload"]
        return (float(v[0]), (float(v[1]), float(v[2]), float(v[3])))
    if case_payload is not None:                                       # case wins over --without / draws
        v = case_payload
        return (float(v[0]), (float(v[1]), float(v[2]), float(v[3])))
    if "payload" in events and events["payload"] is None:              # --without, no case
        return None
    if organiser_payload and organiser_draw.get("on"):
        x, y = organiser_draw["com_xy_cm"]
        return (PAYLOAD_KG, (float(x), float(y), float(organiser_draw["com_z_cm"])))
    return None


def pushes_for_episode(events: dict, seed: int, secs: float, organiser: bool, case_pushes: list) -> list:
    """Case pushes always stay. --with push adds/replaces the random push; --without push (None) clears
    only the organiser/factor push, never case_pushes."""
    from cockpit import organiser_events
    out = list(case_pushes)
    if "push" in events:
        if events["push"] is not None:                                 # --with
            n, s = events["push"]
            out += organiser_events(seed, secs, push_n=float(n), push_s=float(s))[0]
        # --without: do not add organiser push; case_pushes already in out
    elif organiser and not case_pushes:
        out += organiser_events(seed, secs)[0]
    return out


def torque_fraction(tau, lo, hi) -> np.ndarray:
    """Applied torque as a share of what the motor can give at this speed, per joint (gate_score.py:
    |tau| / max(|lo|, |hi|)). The larger of the two limits is the motor's size at this speed; the limit on the
    driving side alone goes to zero at the no-load speed, where a coasting wheel would read 100 %."""
    avail = np.maximum(np.abs(np.asarray(lo, float)), np.abs(np.asarray(hi, float)))
    return np.where(avail > 1e-6, np.abs(np.asarray(tau, float)) / np.maximum(avail, 1e-6), 0.0)


def torque_dwell(tau_ratio, dt: float, names, frac: float = 0.8, limit_s: float = 0.1) -> dict:
    """Longest unbroken time one joint spends above `frac` of its available torque (gate_score.py rule:
    fail above 0.1 s), and its joint group as tools/torque_attribution.py names them."""
    over = np.asarray(tau_ratio) > frac
    best, joint = 0, None
    for j in range(over.shape[1]):
        run = longest = 0
        for v in over[:, j]:
            run = run + 1 if v else 0
            longest = max(longest, run)
        if longest > best:
            best, joint = longest, j
    nm = names[joint] if joint is not None else None
    group = next((g for g in ("wheel", "calf", "thigh", "hip") if nm and g in nm.lower()), None)
    return {"longest_s": round(best * dt, 3), "joint": nm, "group": group, "frac": frac,
            "fail": best * dt > limit_s}
