#!/usr/bin/env python3
"""RMA5 Stage-0 feasibility: leg reach, speed envelope, torque-speed law."""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from rma5.kinematics import DHAV_XML, default_leg_model, measure_geometry
from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import (
    EFFORT_HIP, EFFORT_KNEE, EFFORT_WHEEL, HIP_NO_LOAD_SPEED, KNEE_NO_LOAD_SPEED,
    WHEEL_NO_LOAD_SPEED,
)

W_CAP = 36.0
WHEEL_R = 0.086
G = 9.81
RESERVE = 0.85


def dc_limit(effort, sat, v_nl, dq):
    v = np.clip(dq, -v_nl * (1 + effort / sat), v_nl * (1 + effort / sat))
    hi = np.minimum(sat * (1 - v / v_nl), effort)
    lo = np.maximum(sat * (-1 - v / v_nl), -effort)
    return lo, hi


def workspace_at_height(leg, h, q_lo, q_hi):
    z = -(h - leg.wheel_radius)
    xs = []
    for x in np.linspace(-0.48, 0.48, 2401):
        q = leg.ik(float(x), float(z))
        if q is None:
            continue
        if q_lo[0] <= q[0] <= q_hi[0] and q_lo[1] <= q[1] <= q_hi[1]:
            xs.append(float(x))
    if not xs:
        return None
    return min(xs), max(xs), max(xs) - min(xs)


def max_speed_for(leg, h, D, f, q_lo, q_hi, qd_lim):
    w = workspace_at_height(leg, h, q_lo, q_hi)
    if w is None:
        return None
    xmin, xmax, smax = w
    z = -(h - leg.wheel_radius)
    v_lo = W_CAP * leg.wheel_radius
    v_hi = v_lo + f * smax / D
    best = v_lo
    for _ in range(22):
        v = 0.5 * (v_lo + v_hi)
        S = D * (v - W_CAP * leg.wheel_radius) / f
        t = np.linspace(0.0, D / f, 41)
        x = S / 2.0 - S * t / (D / f)
        qs = []
        ok = True
        for xx in x:
            q = leg.ik(float(xx), z)
            if q is None:
                ok = False
                break
            qs.append(q)
        if not ok:
            v_hi = v
            continue
        qs = np.asarray(qs)
        dt = (D / f) / (len(t) - 1)
        qd = np.abs(np.diff(qs, axis=0)) / dt
        if np.all(qd[:, 0] <= RESERVE * qd_lim[0]) and np.all(qd[:, 1] <= RESERVE * qd_lim[1]):
            best = v
            v_lo = v
        else:
            v_hi = v
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="analysis/feasibility.md")
    args = ap.parse_args()
    g = measure_geometry()
    leg = default_leg_model()
    q_lo = np.array([g["joints"]["FL_thigh_joint"]["range"][0],
                     g["joints"]["FL_calf_joint"]["range"][0]])
    q_hi = np.array([g["joints"]["FL_thigh_joint"]["range"][1],
                     g["joints"]["FL_calf_joint"]["range"][1]])
    qd_lim = np.array([HIP_NO_LOAD_SPEED, KNEE_NO_LOAD_SPEED])
    heights = np.linspace(0.34, 0.44, 11)
    Ds = np.linspace(0.35, 0.70, 8)
    fs = np.linspace(1.5, 4.5, 7)
    rows = []
    best = (0.0, None)
    for h in heights:
        w = workspace_at_height(leg, h, q_lo, q_hi)
        if w is None:
            continue
        hbest = (0.0, None)
        for D in Ds:
            for f in fs:
                v = max_speed_for(leg, float(h), float(D), float(f), q_lo, q_hi, qd_lim)
                if v is not None and v > hbest[0]:
                    hbest = (v, (float(D), float(f)))
                if v is not None and v > best[0]:
                    best = (v, (float(h), float(D), float(f)))
        rows.append({"height_m": float(h), "x_min": w[0], "x_max": w[1],
                     "S_max": w[2], "v_max": hbest[0], "D": hbest[1][0] if hbest[1] else None,
                     "f": hbest[1][1] if hbest[1] else None})
    tiers = {f">={v} m/s": any(r["v_max"] >= v for r in rows) for v in (4, 5, 6)}
    payloads = (0.0, 10.0, 12.0)
    payload_rows = []
    for payload in payloads:
        mass = float(g["total_mass"]) + payload
        fz = mass * G / 4.0
        # Crr nominal 0.015; required wheel torque is per wheel.
        wheel_tau_req = 0.015 * mass * G * leg.wheel_radius / 4.0
        wt = dc_limit(EFFORT_WHEEL, EFFORT_WHEEL, WHEEL_NO_LOAD_SPEED, W_CAP)
        margin = wt[1] - wheel_tau_req
        payload_rows.append((payload, mass, fz, wheel_tau_req, margin))
    wheel_tau = dc_limit(EFFORT_WHEEL, EFFORT_WHEEL, WHEEL_NO_LOAD_SPEED, W_CAP)
    lines = ["# RMA5 Stage-0 feasibility", ""]
    lines.append(f"Source MJCF: `{DHAV_XML}`")
    lines.append("")
    lines.append(f"Measured l1 = **{leg.l1:.6f} m**, l2(planar) = **{leg.l2:.6f} m**, "
                 f"l2(3D) = **{g['FL']['l2_3d']:.6f} m**, wheel radius = **{leg.wheel_radius:.6f} m**.")
    lines.append("")
    lines.append("## Leg reach vs height")
    lines.append("")
    lines.append("| h, hip→ground [m] | h, hip→wheel centre [m] | grid S_geom [m] | joint-limited S_max [m] | x_min [m] | x_max [m] | max v [m/s] | best D | best f [Hz] |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        hc = r['height_m'] - leg.wheel_radius
        d = abs(hc)
        sgeom = 2.0 * math.sqrt(max(0.0, (leg.l1 + leg.l2) ** 2 - d * d))
        lines.append(f"| {r['height_m']:.3f} | {hc:.4f} | {sgeom:.4f} | "
                     f"{r['S_max']:.4f} | {r['x_min']:.4f} | {r['x_max']:.4f} | "
                     f"{r['v_max']:.3f} | {r['D']:.2f} | {r['f']:.2f} |")
    lines.append("")
    lines.append(f"**Global best within the scan: {best[0]:.3f} m/s** at height/D/f = {best[1]}.")
    lines.append("")
    lines.append("## Speed tiers")
    lines.append("")
    for k, v in tiers.items():
        lines.append(f"- {k}: **{'PASS' if v else 'FAIL'}**")
    lines.append("")
    lines.append("## Payload speed tiers (P5)")
    lines.append("")
    lines.append("The stance-sweep envelope is kinematic, so payload does not change the "
                 "geometric/rate-limited max speed. The table also reports the static "
                 "wheel torque needed at nominal Crr = 0.015 and the remaining torque "
                 "margin at the 36 rad/s cap.")
    lines.append("")
    lines.append("| payload [kg] | total mass [kg] | Fz per leg [N] | wheel tau req [N·m] | margin at 36 rad/s [N·m] | >=4 | >=5 | >=6 |")
    lines.append("|---:|---:|---:|---:|---:|---|---|---|")
    for payload, mass, fz, req, margin in payload_rows:
        lines.append(f"| {payload:.1f} | {mass:.3f} | {fz:.3f} | {req:.4f} | {margin:.4f} | "
                     f"{'PASS' if tiers['>=4 m/s'] else 'FAIL'} | "
                     f"{'PASS' if tiers['>=5 m/s'] else 'FAIL'} | "
                     f"{'PASS' if tiers['>=6 m/s'] else 'FAIL'} |")
    lines.append("")
    lines.append("## DC-motor torque-speed law")
    lines.append("")
    lines.append(f"At wheel cap 36 rad/s, available wheel torque is "
                 f"**{wheel_tau[1]:.3f} N·m** (upper) and **{wheel_tau[0]:.3f} N·m** (lower), "
                 f"with 14 N·m saturation and 45 rad/s no-load intercept.")
    lines.append("")
    lines.append("Hip/thigh: 40 N·m, 19.0315 rad/s; knee: 80 N·m, 9.51575 rad/s; "
                 "wheel: 14 N·m, 45 rad/s. The envelope is asymmetric: at no-load speed "
                 "motoring torque is zero but braking torque remains available.")
    lines.append("")
    lines.append("## Method")
    lines.append("")
    lines.append("Height is **hip(thigh) joint to ground**: the wheel centre is at "
                 "`z = -(h - r)`. Thus at h = 0.44049 m the wheel centre is 0.35449 m below "
                 "the hip, the full l1+l2 = 0.471 m chain is not vertical, and the geometric "
                 "horizontal bound is `2*sqrt((l1+l2)^2 - (h-r)^2)`. Joint limits are applied: "
                 "`S_max` is the actual IK-reachable horizontal wheel-centre range with the "
                 "thigh/calf soft limits, so it is smaller than the geometric bound.")
    lines.append("")
    lines.append("`S = D*(v - w_cap*r)/f`; feasibility requires `S <= S_max` and "
                 "IK-derived thigh/calf joint rates `<= 0.85*no_load` during stance.")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
