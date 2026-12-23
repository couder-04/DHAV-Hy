"""Three hardware behaviours the organisers describe but their evaluator does not simulate.

All three come from the organisers' own messages (dark/aerofreak_all.pdf, quoted with dates below), which makes them
exactly this rig's job: the bench reproduces their evaluator, and this file covers what their evaluator admits it
leaves out. None of the three is measured, so each is off under `--realism off` and on under `--realism eval`.

1. Joint-limit kp derating                                                            (2026-11-10, 2026-11-18)
   "Generally on real robots, the safety feature is: if the robot has reached a joint limit, it will derate the
   joint (reduce it's kp) until it goes back into normal working zone" and "if the joints are hitting their limits
   in hardware, they will be derated, I am not simulating this yet". The "normal working zone" is theirs too:
   dhav1w_constants.py sets soft_joint_pos_limit_factor = 0.9. A policy that parks a joint on its end stop is
   therefore driving a joint that has gone soft, which the bench never shows it.

2. Torque-duration derating                                                                       (2026-11-30)
   "I hope you guys are taking into account that an actuator cannot hold peak torque for long in your sim2real
   gap". The peak is the measured P50 plateau; the continuous rating is not published, so this uses the repo's own
   thermal assumption of 60 % (curves.yaml `derated`: "Legs at 60 % torque and 85 % speed (battery sag + thermal)
   ... 60 % matches MK8's LEG_STRENGTH lower bound"). The time constant is the one number nobody states: it is a
   flag, and the default is an assumption, not a measurement.

3. Self-collision                                                                                 (2026-11-10)
   "even if it falls once / self collides once, it'a s fail". Their leaderboard report for this policy lists
   self-contacts by body pair and peak force ("calf into hip on all four legs, up to 101 N"), so this records the
   same thing: a fall is already scored, a self-collision was not scored here at all.
"""
from __future__ import annotations

import numpy as np

SOFT_LIMIT_FACTOR = 0.9       # dhav1w_constants.py soft_joint_pos_limit_factor: the edge of the "normal working zone"
KP_FLOOR = 0.2                # ASSUMED: how far kp falls once a joint is outside that zone (they never say)
CONT_FRAC = 0.6               # curves.yaml `derated`: the team's continuous/thermal fraction of peak leg torque
THERMAL_TAU_S = 5.0           # ASSUMED: seconds of hard overload before the derate is fully in
GEAR = {"hip": 1.0, "thigh": 1.0, "calf": 2.0}


class JointLimitDerate:
    """Per-joint kp multiplier: 1.0 inside the soft limits, easing to `kp_floor` at the hard limit.

    Reducing kp near the stop is what the organisers describe, and it cuts both ways on purpose: the joint goes
    compliant rather than fighting its end stop, so a policy that relies on leaning against a limit loses the
    torque it was leaning with. Wheels are continuous and have no position limit, so they are never derated.
    """

    def __init__(self, names, lo, hi, soft_factor: float = SOFT_LIMIT_FACTOR, kp_floor: float = KP_FLOOR,
                 apply: bool = True):
        if not 0.0 < soft_factor <= 1.0:
            raise ValueError(f"soft factor must be in (0, 1]; got {soft_factor!r}")
        if not 0.0 <= kp_floor <= 1.0:
            raise ValueError(f"kp floor must be in [0, 1]; got {kp_floor!r}")
        # Monitoring is always on, derating is opt-in: knowing how close the policy drives its joints to their
        # stops is useful on every run, and it keeps the measurement independent of the intervention (a derate
        # that softens a joint at its limit could otherwise be what strands it there).
        self.apply = bool(apply)
        self.names = list(names)
        self.lo = np.asarray(lo, dtype=np.float64)
        self.hi = np.asarray(hi, dtype=np.float64)
        self.kp_floor = float(kp_floor)
        self.soft_factor = float(soft_factor)
        mid = 0.5 * (self.hi + self.lo)
        half = 0.5 * (self.hi - self.lo)
        self.soft_lo = mid - self.soft_factor * half
        self.soft_hi = mid + self.soft_factor * half
        # a limited joint is one with a real range; MuJoCo leaves the wheel hinges unlimited (lo == hi == 0)
        self.limited = np.isfinite(half) & (half > 1e-9)
        self.margin = np.where(self.limited, (1.0 - self.soft_factor) * half, 1.0)
        self.worst = 1.0
        self.steps_derated = 0
        self.steps_at_stop = 0
        self.joints_hit: set[str] = set()

    def scale(self, q) -> np.ndarray:
        """kp multiplier for each joint at position `q`. Records the excursion either way; returns ones when the
        derate is only being monitored."""
        q = np.asarray(q, dtype=np.float64)
        over = np.maximum(self.soft_lo - q, q - self.soft_hi)        # >0 only outside the normal working zone
        t = np.clip(over / np.maximum(self.margin, 1e-9), 0.0, 1.0)
        s = np.where(self.limited, 1.0 - t * (1.0 - self.kp_floor), 1.0)
        hit = self.limited & (t > 0.0)
        if hit.any():
            self.steps_derated += 1
            self.worst = min(self.worst, float(s[hit].min()))
            if (t[hit] >= 1.0 - 1e-9).any():
                self.steps_at_stop += 1
            for i in np.flatnonzero(hit):
                self.joints_hit.add(self.names[i] if i < len(self.names) else str(i))
        return s if self.apply else np.ones_like(s)

    def summary(self) -> dict:
        return {"applied": self.apply, "soft_limit_factor": self.soft_factor, "kp_floor": self.kp_floor,
                "steps_outside_soft_limit": self.steps_derated, "steps_at_hard_stop": self.steps_at_stop,
                "worst_kp_scale": round(self.worst, 3), "joints": sorted(self.joints_hit)}


class ThermalDerate:
    """Actuator wrapper: the peak torque decays toward a continuous rating the longer it is held.

    Wraps the same `limits`/`clip` interface as envelope.BrakeModel, so it composes with it and both the plain PD
    path and the s2r torque path pick it up (s2r asks the actuator for `lo, hi` and clips to them). The heat state
    is advanced by the driver with the torque it actually applied, so `limits()` stays a pure function of state.
    """

    def __init__(self, inner, cont_frac: float = CONT_FRAC, tau_s: float = THERMAL_TAU_S):
        if not 0.0 < cont_frac <= 1.0:
            raise ValueError(f"continuous fraction must be in (0, 1]; got {cont_frac!r}")
        if tau_s <= 0.0:
            raise ValueError(f"thermal time constant must be > 0; got {tau_s!r}")
        self._inner = inner
        self.cont_frac = float(cont_frac)
        self.tau_s = float(tau_s)
        names = list(getattr(inner, "names", []))
        n = len(names)
        self.names = names
        self.leg_mask = np.zeros(n, dtype=bool)
        for i, jn in enumerate(names):
            if any(f"_{key}_joint" in jn for key in GEAR):
                self.leg_mask[i] = True
        self.peak = np.asarray(inner.limits(np.zeros(n))[1], dtype=np.float64).copy()
        self.cont = np.where(self.leg_mask, self.peak * self.cont_frac, self.peak)
        self.heat = np.zeros(n, dtype=np.float64)
        self.max_heat = 0.0
        self.steps_derated = 0

    def _avail(self) -> np.ndarray:
        """Headroom left above the continuous rating, as a fraction of the peak."""
        avail = self.peak - self.heat * (self.peak - self.cont)
        return np.maximum(avail, self.cont)

    def step(self, tau, dt: float) -> None:
        """Advance the heat state with the torque actually applied over `dt` seconds."""
        tau = np.abs(np.asarray(tau, dtype=np.float64))
        cont = np.maximum(self.cont, 1e-9)
        # I^2 t: heating goes with torque squared, and the continuous rating is by definition the break-even point,
        # so a joint at its rating neither heats nor cools.
        rate = (np.square(tau / cont) - 1.0) / self.tau_s
        self.heat = np.clip(self.heat + np.where(self.leg_mask, rate, 0.0) * float(dt), 0.0, 1.0)
        if self.heat.any():
            self.max_heat = max(self.max_heat, float(self.heat.max()))
            if float(self.heat.max()) > 1e-3:
                self.steps_derated += 1

    def limits(self, dq):
        dq = np.asarray(dq, dtype=np.float64)
        lo, hi = self._inner.limits(dq)
        lo = np.asarray(lo, dtype=np.float64).copy()
        hi = np.asarray(hi, dtype=np.float64).copy()
        cap = self._avail()
        # a cap on magnitude, both directions: the winding does not care which way it is pushing
        np.minimum(hi, cap, out=hi, where=self.leg_mask)
        np.maximum(lo, -cap, out=lo, where=self.leg_mask)
        return lo, hi

    def clip(self, tau_desired, dq):
        lo, hi = self.limits(dq)
        return np.clip(np.asarray(tau_desired, dtype=np.float64), lo, hi), lo, hi

    def describe(self) -> str:
        legs = int(self.leg_mask.sum())
        return (f"[INFO] Torque-duration derate: peak -> {self.cont_frac * 100:.0f} % continuous over "
                f"{self.tau_s:g} s of hard overload ({legs} leg joints, I^2t); wheels unchanged.")

    def summary(self) -> dict:
        return {"cont_frac": self.cont_frac, "tau_s": self.tau_s,
                "max_heat": round(self.max_heat, 3), "steps_derated": self.steps_derated}

    def __getattr__(self, name):
        return getattr(self._inner, name)


class SelfCollisionMonitor:
    """Counts robot-on-robot contacts, because the organisers score one as a failed run.

    Any contact MuJoCo reports between two non-world bodies is a genuine self-collision: the model already excludes
    the parent-child pairs that are allowed to touch, so there is nothing to filter out here.
    """

    def __init__(self, model, mj):
        self._mj = mj
        self.body_of_geom = np.asarray(model.geom_bodyid, dtype=int).copy()
        self.names = [mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, int(b)) or f"body{b}"
                      for b in range(model.nbody)]
        self.contacts = 0
        self.steps = 0
        self.peak_force = 0.0
        self.pairs: dict[str, dict] = {}
        self.first_t: float | None = None

    def check(self, model, data, t: float) -> int:
        mj = self._mj
        n = int(data.ncon)
        if n == 0:
            return 0
        hits = 0
        buf = np.zeros(6, dtype=np.float64)
        for i in range(n):
            c = data.contact[i]
            b1, b2 = int(self.body_of_geom[c.geom1]), int(self.body_of_geom[c.geom2])
            if b1 == 0 or b2 == 0 or b1 == b2:
                continue
            mj.mj_contactForce(model, data, i, buf)
            f = float(abs(buf[0]))
            hits += 1
            self.contacts += 1
            self.peak_force = max(self.peak_force, f)
            if self.first_t is None:
                self.first_t = float(t)
            key = " / ".join(sorted((self.names[b1], self.names[b2])))
            rec = self.pairs.setdefault(key, {"steps": 0, "peak_n": 0.0})
            rec["steps"] += 1
            rec["peak_n"] = max(rec["peak_n"], f)
        if hits:
            self.steps += 1
        return hits

    def summary(self) -> dict:
        return {"self_collided": self.contacts > 0, "contacts": self.contacts, "steps": self.steps,
                "peak_force_n": round(self.peak_force, 1),
                "first_t": None if self.first_t is None else round(self.first_t, 3),
                "pairs": {k: {"steps": v["steps"], "peak_n": round(v["peak_n"], 1)}
                          for k, v in sorted(self.pairs.items(), key=lambda kv: -kv[1]["peak_n"])}}


def derate_from_model(model, mj, names, apply: bool = True) -> JointLimitDerate:
    """Build the kp derate from the loaded MuJoCo model, so the limits are the robot's own, not a copy of them."""
    lo = np.zeros(len(names), dtype=np.float64)
    hi = np.zeros(len(names), dtype=np.float64)
    for i, jn in enumerate(names):
        jid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, jn)
        if jid < 0 or not bool(model.jnt_limited[jid]):
            continue
        lo[i], hi[i] = (float(v) for v in model.jnt_range[jid])
    return JointLimitDerate(names, lo, hi, apply=apply)


def wrap_thermal(inner, enabled: bool, cont_frac: float = CONT_FRAC, tau_s: float = THERMAL_TAU_S):
    """Returns the envelope untouched when disabled, so `--realism off` keeps the old numbers exactly."""
    if not enabled:
        return inner
    return ThermalDerate(inner, cont_frac=cont_frac, tau_s=tau_s)
