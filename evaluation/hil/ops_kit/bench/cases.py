#!/usr/bin/env python3
"""Scenario catalogue for the xTerra robust benchmark.

One list, three consumers:
  * bench/suite.py      runs every case through the organisers' MuJoCo sim2sim (dark/scripts)
  * isaac/isaac_play.py runs the same cases in Isaac Sim / PhysX (cross-simulator check)
  * rpi4/pi_live.py     offers them as buttons in the browser viewer

Groups
  om_*  : mirror of the organisers' hidden evaluation as it shows up in their reports
          (flat command sweep to vx 11, 15 and 25 deg ramps with standstill / +6 / +11 / -1,
          10 kg payload with CoM (+5, +5, +10) cm, 150 N push at 5 m/s, self-contact accounting)
  ps_*  : the problem statement's own operating conditions (250 N x 0.1 s lateral push,
          CoM +-7 cm x/y and +14 cm z, unknown friction, ~10 cm obstacles, yaw at speed)
  dash_*: the 100 m dash from a standing pose (the 60 % real test), several conditions
  rw_*  : extra real-world stress (low friction, cross slope, downhill, heavy + slope)

Fields of a case
  name, group, cmd (vx, vy, wz), duration s
  scene: "flat" | "ramp" | "uneven:<m>" | "stairs:<m>"
  ramp_deg (ramp only), spawn_yaw rad (pi = facing downhill on a ramp, pi/2 = across it)
  friction: floor friction (None = model default)
  payload: (kg, x, y, z) in the base frame, or None
  push: (force_N, dir_x, dir_y, start_s, dur_s) at the base CoM, or None
"""
from __future__ import annotations

import json
import math
import sys

FULL = "full"          # resolved to the policy's deploy.yaml lin_vel_x maximum ("full stick")


def C(name, group, vx, vy=0.0, wz=0.0, dur=12.0, scene="flat", ramp_deg=0.0, spawn_yaw=0.0,
      friction=None, payload=None, push=None, tags=()):
    return dict(name=name, group=group, cmd=[vx, vy, wz], duration=dur, scene=scene, ramp_deg=ramp_deg,
                spawn_yaw=spawn_yaw, friction=friction, payload=payload, push=push, tags=list(tags))


def build() -> list[dict]:
    cs: list[dict] = []
    # ---------------- organiser mirror ----------------
    for vx in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, -1.0):
        cs.append(C(f"om_flat_vx{vx:+.0f}", "om_flat", vx, dur=12.0, tags=("speed",)))
    for vy in (-0.5, 0.5):
        cs.append(C(f"om_flat_vy{vy:+.1f}", "om_flat", 0.0, vy=vy, dur=8.0))
    for wz in (-1.0, 1.0):
        cs.append(C(f"om_flat_wz{wz:+.0f}", "om_flat", 0.0, wz=wz, dur=8.0))
    # pushes: lateral at the CoM, 0.1-0.15 s, applied once the gait has settled
    cs.append(C("om_push150_vx5_L", "om_push", 5.0, dur=10.0, push=(150.0, 0.0, 1.0, 6.0, 0.15)))
    cs.append(C("om_push150_vx5_R", "om_push", 5.0, dur=10.0, push=(150.0, 0.0, -1.0, 6.0, 0.15)))
    # ramps: spawned ON the ramp facing uphill (the organiser falls happened 2-3 s after start)
    for deg in (15.0, 25.0):
        for vx in (0.0, 6.0, 11.0, -1.0):
            cs.append(C(f"om_ramp{deg:.0f}_vx{vx:+.0f}", "om_ramp", vx, dur=10.0, scene="ramp", ramp_deg=deg,
                        tags=("slope",)))
    # 10 kg payload, CoM (+5, +5, +10) cm, flat
    for vx in (0.0, 3.0, 4.0, 5.0, 6.0, 8.0, 9.0):
        cs.append(C(f"om_pay10_vx{vx:+.0f}", "om_payload", vx, dur=12.0, payload=(10.0, 0.05, 0.05, 0.10),
                    tags=("payload",)))

    # ---------------- problem statement conditions ----------------
    for side, d in (("L", 1.0), ("R", -1.0)):
        cs.append(C(f"ps_push250_stand_{side}", "ps_push", 0.0, dur=8.0, push=(250.0, 0.0, d, 4.0, 0.10)))
        cs.append(C(f"ps_push250_vx3_{side}", "ps_push", 3.0, dur=9.0, push=(250.0, 0.0, d, 5.0, 0.10)))
        cs.append(C(f"ps_push250_vx6_{side}", "ps_push", 6.0, dur=10.0, push=(250.0, 0.0, d, 6.0, 0.10)))
    for (px, py) in ((0.07, 0.07), (-0.07, -0.07), (0.07, -0.07), (-0.07, 0.07)):
        tag = f"{'p' if px > 0 else 'm'}{'p' if py > 0 else 'm'}"
        for vx in (0.0, 3.0, 6.0):
            cs.append(C(f"ps_pay10_com{tag}14_vx{vx:+.0f}", "ps_payload", vx, dur=12.0,
                        payload=(10.0, px, py, 0.14), tags=("payload",)))
    for h in (0.05, 0.10):
        for vx in (2.0, 4.0):
            cs.append(C(f"ps_uneven{int(h*100)}_vx{vx:+.0f}", "ps_terrain", vx, dur=8.0, scene=f"uneven:{h}"))
    for vx, wz in ((3.0, 0.5), (3.0, -0.5), (6.0, 0.5), (6.0, -0.5), (FULL, 0.3)):
        nm = "full" if vx == FULL else f"{vx:+.0f}"
        cs.append(C(f"ps_yaw_vx{nm}_wz{wz:+.1f}", "ps_yaw", vx, wz=wz, dur=12.0, tags=("control",)))
    for mu in (0.4, 0.6, 1.0):
        cs.append(C(f"ps_mu{mu:.1f}_vx6", "ps_friction", 6.0, dur=12.0, friction=mu))

    # ---------------- 100 m dash from standing ----------------
    cs.append(C("dash_full", "dash", FULL, dur=30.0, tags=("dash",)))
    cs.append(C("dash_vx11", "dash", 11.0, dur=30.0, tags=("dash",)))
    cs.append(C("dash_vx6", "dash", 6.0, dur=30.0, tags=("dash",)))          # the "safe first attempt"
    cs.append(C("dash_full_mu0.5", "dash", FULL, dur=30.0, friction=0.5, tags=("dash",)))
    cs.append(C("dash_full_pay10", "dash", FULL, dur=35.0, payload=(10.0, 0.05, 0.05, 0.10), tags=("dash",)))
    cs.append(C("dash_full_pay10_ps", "dash", FULL, dur=35.0, payload=(10.0, -0.07, 0.07, 0.14), tags=("dash",)))
    cs.append(C("dash_full_uneven5", "dash", FULL, dur=30.0, scene="uneven:0.05", tags=("dash",)))

    # ---------------- extra real-world stress ----------------
    cs.append(C("rw_ramp10_down_vx3", "rw", 3.0, dur=10.0, scene="ramp", ramp_deg=10.0, spawn_yaw=math.pi))
    cs.append(C("rw_ramp15_down_vx0", "rw", 0.0, dur=10.0, scene="ramp", ramp_deg=15.0, spawn_yaw=math.pi))
    cs.append(C("rw_cross8_vx6", "rw", 6.0, dur=10.0, scene="ramp", ramp_deg=8.0, spawn_yaw=math.pi / 2))
    cs.append(C("rw_cross15_vx0", "rw", 0.0, dur=10.0, scene="ramp", ramp_deg=15.0, spawn_yaw=math.pi / 2))
    cs.append(C("rw_ramp15_pay10_vx0", "rw", 0.0, dur=10.0, scene="ramp", ramp_deg=15.0,
                payload=(10.0, 0.05, 0.05, 0.10)))
    cs.append(C("rw_mu0.3_vxfull", "rw", FULL, dur=15.0, friction=0.3))
    cs.append(C("rw_stairs8_vx1", "rw", 1.0, dur=12.0, scene="stairs:0.08"))
    return cs


PRESETS = {
    # quick: one look at every failure family (~25 runs), good for the Pi or a first pass
    "quick": ["om_flat_vx+0", "om_flat_vx+3", "om_flat_vx+6", "om_flat_vx+8", "om_flat_vx+9", "om_flat_vx+11",
              "om_flat_vx-1", "om_push150_vx5_L", "om_ramp15_vx+0", "om_ramp25_vx+0", "om_ramp25_vx+6",
              "om_ramp25_vx+11", "om_pay10_vx+0", "om_pay10_vx+8", "om_pay10_vx+9", "ps_push250_stand_L",
              "ps_push250_vx6_R", "ps_pay10_commp14_vx+6", "ps_yaw_vx+6_wz+0.5", "ps_mu0.4_vx6",
              "dash_full", "dash_vx6", "dash_full_pay10"],
    "organiser": "group:om_",
    "ps": "group:ps_",
    "dash": "group:dash",
    "all": "*",
}


def select(cases: list[dict], spec: str) -> list[dict]:
    """spec: a preset name, 'group:<prefix>', or a comma list of case names / name prefixes."""
    sel = PRESETS.get(spec, spec)
    if sel == "*":
        return cases
    if isinstance(sel, list):
        byname = {c["name"]: c for c in cases}
        missing = [n for n in sel if n not in byname]
        if missing:
            raise SystemExit(f"unknown case(s) in preset: {missing}")
        return [byname[n] for n in sel]
    if sel.startswith("group:"):
        p = sel.split(":", 1)[1]
        return [c for c in cases if c["group"].startswith(p)]
    out = []
    for tok in sel.split(","):
        tok = tok.strip()
        hit = [c for c in cases if c["name"] == tok] or [c for c in cases if c["name"].startswith(tok)]
        if not hit:
            raise SystemExit(f"no case matches {tok!r}")
        out += [c for c in hit if c not in out]
    return out


if __name__ == "__main__":
    cs = build()
    if len(sys.argv) > 1 and sys.argv[1] == "--json":
        json.dump(cs, sys.stdout, indent=1)
    else:
        groups: dict[str, int] = {}
        for c in cs:
            groups[c["group"]] = groups.get(c["group"], 0) + 1
        print(f"{len(cs)} cases: " + ", ".join(f"{g} {n}" for g, n in groups.items()))
        for c in cs:
            print(f"  {c['name']:<28s} {c['scene']:<12s} cmd={c['cmd']} dur={c['duration']}")
