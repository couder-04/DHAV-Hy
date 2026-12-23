"""Shared motor envelope (MK9): one torque-speed limit function for every consumer.

    from dyno import load_profile
    prof = load_profile("official")              # or "derated", "derated_all", "measured"
    lo, hi = prof.limits16(dq, xp=np)           # (16,) or (..., 16) joint velocities, policy joint order
    lo, hi = prof.group("thigh").limits(v)       # one group

Backend-neutral: `xp` is numpy, jax.numpy or torch. Only clip / minimum / maximum / where / abs / sign are used, so the
same code runs inside jit-compiled MJX training, the TorchScript-free CPU evaluator and the gait search.

DC groups reproduce mjlab's dc_motor_clip exactly (dyno/test_dyno.py checks it against the organiser's sim2sim code,
the gauntlet and MK8's env). Table groups are piecewise linear in |v| and mirror into the four quadrants:
    v >= 0:  hi =  drive(|v|), lo = -brake(|v|)
    v <  0:  hi =  brake(|v|), lo = -drive(|v|)
which is also exactly what the DC law does (it is odd-symmetric), so DC and table profiles are interchangeable.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
CURVES = HERE / "curves.yaml"
GROUPS = ("hip", "thigh", "knee", "wheel")
JOINT_GROUP16 = [g for _ in range(4) for g in GROUPS]          # FL, FR, RL, RR x (hip, thigh, calf, wheel)


def _ops(xp):
    if xp.__name__ == "torch":
        return dict(clip=lambda x, a, b: xp.clamp(x, a, b), minimum=xp.minimum, maximum=xp.maximum, where=xp.where,
                    abs=xp.abs, asarray=lambda x, like: xp.as_tensor(x, dtype=like.dtype, device=like.device))
    return dict(clip=xp.clip, minimum=xp.minimum, maximum=xp.maximum, where=xp.where, abs=xp.abs,
                asarray=lambda x, like: xp.asarray(x, dtype=like.dtype))


def _pwl(xp, x, pts, like):
    """Piecewise-linear f(x) through pts [(x0, y0), ...] (x0 = 0), flat outside; built from clipped ramps (any backend)."""
    o = _ops(xp)
    y = 0.0 * x + float(pts[0][1])
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        if x1 <= x0:
            raise ValueError(f"table speeds must increase: {pts}")
        y = y + (y1 - y0) / (x1 - x0) * o["clip"](x - x0, 0.0, x1 - x0)
    return y


@dataclass
class Curve:
    name: str
    model: str                       # "dc" or "table"
    stall: float = 0.0
    cap: float = 0.0
    no_load: float = 0.0
    drive: list = field(default_factory=list)
    brake: list = field(default_factory=list)

    # ------------------------------------------------------------------ evaluation
    def limits(self, v, xp=np):
        """(tau_min, tau_max) at joint velocity v (any shape)."""
        o = _ops(xp)
        if self.model == "dc":
            vc = self.no_load * (1.0 + self.cap / self.stall)
            v_c = o["clip"](v, -vc, vc)
            hi = o["minimum"](self.stall * (1.0 - v_c / self.no_load), 0.0 * v + self.cap)
            lo = o["maximum"](self.stall * (-1.0 - v_c / self.no_load), 0.0 * v - self.cap)
            return lo, hi
        a = o["abs"](v)
        d = o["minimum"](_pwl(xp, a, self.drive, v), 0.0 * v + self.cap)
        b = o["minimum"](_pwl(xp, a, self.brake, v), 0.0 * v + self.cap)
        pos = v >= 0.0
        return o["where"](pos, -b, -d), o["where"](pos, d, b)

    def available(self, v, tau, xp=np):
        """Torque magnitude the motor can give at v in the direction of tau (>= 1e-3 to divide by)."""
        lo, hi = self.limits(v, xp)
        o = _ops(xp)
        return o["where"](tau >= 0.0, o["maximum"](hi, 0.0 * v + 1e-3), o["maximum"](-lo, 0.0 * v + 1e-3))

    # ------------------------------------------------------------------ summaries
    def drive_at(self, s: float) -> float:
        return float(self.limits(np.array([s]))[1][0])

    def no_load_speed(self) -> float:
        """|v| where drive capacity reaches 0."""
        if self.model == "dc":
            return self.no_load
        s = np.linspace(0.0, 4.0 * max(p[0] for p in self.drive) + 1.0, 40001)
        hi = self.limits(s)[1]
        idx = np.nonzero(hi <= 0.0)[0]
        return float(s[idx[0]]) if len(idx) else float("inf")

    def free_spin(self, frictionloss: float, damping: float, extra: float = 0.0) -> float:
        """Speed where drive capacity equals passive losses frictionloss + damping v + extra (wheel top speed)."""
        s = np.linspace(0.0, 2.0 * self.no_load_speed(), 200001)
        net = self.limits(s)[1] - (frictionloss + damping * s + extra)
        idx = np.nonzero(net <= 0.0)[0]
        return float(s[idx[0]]) if len(idx) else float("inf")

    def scaled(self, torque: float = 1.0, speed: float = 1.0) -> "Curve":
        c = copy.deepcopy(self)
        if c.model == "dc":
            c.stall, c.cap, c.no_load = c.stall * torque, c.cap * torque, c.no_load * speed
        else:
            c.cap *= torque
            c.drive = [[p[0] * speed, p[1] * torque] for p in c.drive]
            c.brake = [[p[0] * speed, p[1] * torque] for p in c.brake]
        return c

    def as_table(self, n: int = 41) -> "Curve":
        """Sampled table copy of a DC curve (used by the tests to prove the two models agree)."""
        if self.model != "dc":
            return copy.deepcopy(self)
        s = np.linspace(0.0, 2.0 * self.no_load * (1.0 + self.cap / self.stall), n)
        lo, hi = self.limits(s)
        return Curve(self.name, "table", stall=self.stall, cap=self.cap, no_load=self.no_load,
                     drive=[[float(a), float(b)] for a, b in zip(s, hi)], brake=[[float(a), float(-b)] for a, b in zip(s, lo)])


def _curve(name: str, spec: dict) -> Curve:
    m = spec.get("model", "dc")
    if m == "dc":
        return Curve(name, "dc", stall=float(spec["stall"]), cap=float(spec.get("cap", spec["stall"])), no_load=float(spec["no_load"]))
    if m != "table":
        raise ValueError(f"{name}: unknown model {m}")
    drive = [[float(a), float(b)] for a, b in spec["drive"]]
    if drive[0][0] != 0.0:
        raise ValueError(f"{name}: drive table must start at speed 0")
    stall = drive[0][1]
    brake = [[float(a), float(b)] for a, b in spec["brake"]] if spec.get("brake") else [[a, 2.0 * stall - b] for a, b in drive]
    cap = float(spec.get("cap", max(stall, max(b for _, b in brake))))
    return Curve(name, "table", stall=stall, cap=cap, drive=drive, brake=brake)


@dataclass
class Profile:
    name: str
    groups: dict
    source: str = ""
    note: str = ""

    def group(self, g: str) -> Curve:
        return self.groups[g]

    def limits16(self, dq, xp=np):
        """(lo, hi) for (..., 16) joint velocities in the policy joint order."""
        los, his = [], []
        for i, g in enumerate(JOINT_GROUP16):
            lo, hi = self.groups[g].limits(dq[..., i], xp)
            los.append(lo)
            his.append(hi)
        st = (lambda a: xp.stack(a, dim=-1)) if xp.__name__ == "torch" else (lambda a: xp.stack(a, axis=-1))
        return st(los), st(his)

    def dc_arrays16(self):
        """(stall, cap, no_load) arrays in policy order for the fast fused path and deploy.yaml; DC profiles only."""
        if any(self.groups[g].model != "dc" for g in GROUPS):
            raise ValueError(f"profile {self.name} has table groups: use limits16")
        f = lambda k: np.array([getattr(self.groups[g], k) for g in JOINT_GROUP16], dtype=np.float32)
        return f("stall"), f("cap"), f("no_load")

    def describe(self) -> str:
        lines = [f"profile {self.name}: {self.source}"]
        for g in GROUPS:
            c = self.groups[g]
            if c.model == "dc":
                lines.append(f"   {g:6s} dc    stall {c.stall:6.2f}  cap {c.cap:6.2f}  no-load {c.no_load:7.3f} rad/s")
            else:
                lines.append(f"   {g:6s} table stall {c.stall:6.2f}  cap {c.cap:6.2f}  no-load {c.no_load_speed():7.3f} rad/s  ({len(c.drive)} pts)")
        return "\n".join(lines)


def load_profile(name: str = "official", path: str | Path | None = None) -> Profile:
    with open(path or CURVES) as f:
        doc = yaml.safe_load(f)["profiles"]
    if name not in doc:
        raise KeyError(f"profile {name!r} not in {path or CURVES}: {sorted(doc)}")
    spec = doc[name]
    if "base" in spec:
        base = load_profile(spec["base"], path)
        groups = {g: copy.deepcopy(c) for g, c in base.groups.items()}
    else:
        groups = {}
    for g, gs in (spec.get("groups") or {}).items():
        groups[g] = _curve(g, gs)
    for g, sc in (spec.get("scale") or {}).items():
        groups[g] = groups[g].scaled(float(sc.get("torque", 1.0)), float(sc.get("speed", 1.0)))
    missing = [g for g in GROUPS if g not in groups]
    if missing:
        raise ValueError(f"profile {name} lacks groups {missing}")
    return Profile(name, groups, spec.get("source", ""), spec.get("note", ""))


def profiles(path: str | Path | None = None) -> list[str]:
    with open(path or CURVES) as f:
        return list(yaml.safe_load(f)["profiles"])
