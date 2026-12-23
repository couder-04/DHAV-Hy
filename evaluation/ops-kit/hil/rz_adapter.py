"""envsuite Realism on the HIL rig: the drive-world subset (DriveRealism), the sensing step for body.py and
conversions between the rig's quaternion and envsuite's projected gravity."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

_SIM2REAL = Path(__file__).resolve().parents[2] / "sim2real-bench"
if str(_SIM2REAL) not in sys.path:
    sys.path.insert(0, str(_SIM2REAL))
_HIL = Path(__file__).resolve().parent
if str(_HIL) not in sys.path:
    sys.path.insert(0, str(_HIL))

DRIVE_FIELDS = (
    "action_lpf",
    "wheel_clip",
    "backlash_rad",
    "compliance_rad_per_nm",
    "drag_coeff",
    "wind",
    "cable_drag_n",
    "cable_tug_std_n",
)


class DriveRealism:
    def __init__(self, fields, model, wheel_mask, seed, policy_dt=0.02):
        bad = sorted(set(fields) - set(DRIVE_FIELDS))
        if bad:
            raise ValueError(f"drive world has its own model for {bad}; see factors.yaml")
        from envsuite.realism import Realism, RealismState
        self.wheel = np.asarray(wheel_mask, bool)
        contract = SimpleNamespace(joint_names=[f"j{i}" for i in range(len(self.wheel))], policy_dt=policy_dt)
        self.st = RealismState(Realism(**fields), np.random.default_rng([int(seed), 7919]), model, contract, self.wheel)
        self.st.model = None              # the drive world keeps its own model; no DRIVE_FIELDS entry edits it

    def encoder(self, q):
        return self.st.encoder(q)

    def torque(self, tau, dq, dt):
        return self.st.torque(tau, dq, dt)

    def external_force(self, data, dt):
        return self.st.external_force(data, dt)

    def targets(self, tgt):
        out = self.st.filter_action(np.asarray(tgt, float))
        c = self.st.r.wheel_clip
        return np.where(self.wheel, np.clip(out, -c, c), out) if c else out

    def describe(self):
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(self.st.r).items() if k in DRIVE_FIELDS}


def _qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw])


def proj_grav(q):
    w, x, y, z = (float(v) for v in q)
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return R.T @ np.array([0.0, 0.0, -1.0])


def quat_with_gravity(q, pg):
    """q * r, where r is the smallest body rotation taking pg (normalised) onto the true projected gravity."""
    a = proj_grav(q)
    b = np.asarray(pg, float) / np.linalg.norm(pg)
    v = np.cross(b, a)
    s = float(np.linalg.norm(v))
    if s < 1e-12:
        return np.asarray(q, float).copy()
    ang = math.atan2(s, float(np.dot(b, a)))
    r = np.concatenate(([math.cos(ang / 2)], math.sin(ang / 2) * v / s))
    return _qmul(q, r)


class SenseAtPolicyRate:
    """envsuite rz.sense once per 20 ms; offsets held between 5 ms packets."""

    def __init__(self, rz, policy_dt: float = 0.02):
        self.rz = rz
        self.policy_dt = float(policy_dt)
        self._next_t = 0.0
        self._dq = None          # held (gyro, q, dq) deltas + held projected gravity
        self._held_pg = None
        self._last_true = None

    def apply(self, q, dq, quat, gyro, t):
        q = np.asarray(q, float)
        dq = np.asarray(dq, float)
        quat = np.asarray(quat, float)
        gyro = np.asarray(gyro, float)
        pg = proj_grav(quat)
        if self._held_pg is None or float(t) + 1e-12 >= self._next_t:
            g2, pg2, q2, dq2 = self.rz.sense(gyro, pg, q, dq)
            self._dq = (np.asarray(g2) - gyro, np.asarray(q2) - q, np.asarray(dq2) - dq)
            self._held_pg = np.asarray(pg2, float)
            self._next_t = (math.floor(float(t) / self.policy_dt) + 1) * self.policy_dt
            self._last_true = (g2, q2, dq2)
        else:
            g2 = gyro + self._dq[0]
            q2 = q + self._dq[1]
            dq2 = dq + self._dq[2]
        return q2, dq2, quat_with_gravity(quat, self._held_pg), g2


def split_es(es_plan: dict) -> tuple[dict, dict]:
    """Split an es: plan into (stress fields, realism fields) by envsuite factor owner."""
    from envsuite import factors as ESF
    by = {f.name: f for f in ESF.FACTORS}
    stress, rz = {}, {}
    for name, val in (es_plan or {}).items():
        f = by.get(name)
        if f is None or f.field is None:
            continue
        if f.owner == "stress":
            stress[f.field] = val
        else:
            rz[f.field] = val
    return stress, rz


def envsuite_events(events: dict, seed: int, secs: float) -> dict:
    """Build envsuite Payload / Push dataclasses from a plan['event'] dict."""
    from envsuite.scenarios import Payload, Push
    from cockpit import organiser_events
    out = {"payload": None, "pushes": []}
    pl = (events or {}).get("payload")
    if pl is not None:
        kg, x, y, z = pl
        out["payload"] = Payload(mass=float(kg), pos=(float(x) / 100.0, float(y) / 100.0, float(z) / 100.0))
    push = (events or {}).get("push")
    if push is not None:
        n, s = push
        for t0, force, dur in organiser_events(seed, secs, push_n=float(n), push_s=float(s))[0]:
            out["pushes"].append(Push(force=tuple(float(v) for v in force), duration=float(dur), t=float(t0)))
    return out
