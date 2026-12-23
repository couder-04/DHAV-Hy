#!/usr/bin/env python3
"""Show and measure internal collisions of a policy in MuJoCo.

    python scripts/show_collisions.py <policy> [--cmd 5.0] [--seconds 14] [--headless] [--json F]

Runs the unmodified sim2sim driver and watches every physics step at 2 kHz. In the
viewer the robot is drawn see-through with contact forces on, and each robot-robot
contact gets a red sphere pinned to the part that was hit, held for a moment so a 1 ms
strike is visible at speed. Every colliding pair is counted with its first time and
peak force, measured from the solver, not inferred from a pose.
"""
from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("policy")
ap.add_argument("--cmd", type=float, default=5.0)
ap.add_argument("--go-at", type=float, default=1.0)
ap.add_argument("--seconds", type=float, default=14.0)
ap.add_argument("--headless", action="store_true")
ap.add_argument("--json", default=None)
ap.add_argument("--payload", type=float, default=0.0)
ap.add_argument("--arm-at", type=float, default=None, help="armed crouch start: nudge from this time until --go-at")
a = ap.parse_args()

if not a.headless:
    os.environ.setdefault("PYGLFW_LIBRARY_VARIANT", "x11")
    os.environ.pop("WAYLAND_DISPLAY", None)
    os.environ.setdefault("DISPLAY", ":0")

import mujoco  # noqa: E402

HOLD_S = 0.4          # how long a marker stays on the part that was hit
MIN_FORCE = 1.0       # N, below this it is solver noise, not a strike
real_step = mujoco.mj_step
pairs: dict[str, dict] = {}
markers: list[tuple[float, int, np.ndarray, float]] = []
names: dict[int, str] = {}
state = {"view": None, "steps": 0, "dt": 0.0005, "last": "", "printed": False, "hit_steps": 0}
LEGS = ("FL", "FR", "RL", "RR")
geo = {"ids": None, "front": [], "rear": [], "lat": [], "ipsi": [], "wheel_gap": []}
f6 = np.zeros(6)
T_END = a.go_at + a.seconds
tq = {"run": np.zeros(12), "best": np.zeros(12), "over": 0, "n": 0, "ids": None}


def _motor():
    import yaml
    d = yaml.safe_load(open(Path(a.policy).parent / "deploy.yaml"))
    leg = [i for i in range(16) if i % 4 != 3]
    pick = lambda k: np.array(k)[leg]
    return (pick(d["actuator"]["saturation_effort"]), pick(d["actuator"]["velocity_limit"]), pick(d["effort_limit"]),
            [f"{l}_{j}_joint" for l in LEGS for j in ("hip", "thigh", "calf")])


def torque_step(m, d):
    """Leg torque / available torque (dc_motor_clip law, as xfarm's available_torque)."""
    if tq["ids"] is None:
        tq["sat"], tq["vnl"], tq["eff"], nm = _motor()
        tq["ids"] = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in nm]
    tau, w = d.qfrc_actuator[tq["ids"]], d.qvel[tq["ids"]]
    vc = np.clip(w, -tq["vnl"] * (1 + tq["eff"] / tq["sat"]), tq["vnl"] * (1 + tq["eff"] / tq["sat"]))
    hi = np.minimum(tq["sat"] * (1 - vc / tq["vnl"]), tq["eff"]); lo = np.maximum(tq["sat"] * (-1 - vc / tq["vnl"]), -tq["eff"])
    u = np.abs(tau) / np.maximum(np.maximum(np.where(tau >= 0, hi, -lo), 0.0), 1e-6)
    o = u > 0.8
    tq["run"] = np.where(o, tq["run"] + m.opt.timestep, 0.0)
    tq["best"] = np.maximum(tq["best"], tq["run"])
    tq["over"] += int(o.sum()); tq["n"] += 12


def cyl_gap(pa, Ra, pb, Rb, r, h, n=48):
    """Signed gap between two equal cylinders, from B's rim points to solid A and back.

    Written out because mj_geomDistance returns exactly 0.0 for two nearly parallel
    flat faces, which read as touching wheels at a 0.32 m track. Rims are where the
    closest points lie for wheels side by side, so this is exact to the sampling.
    """
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rim = np.stack([r * np.cos(t), r * np.sin(t), np.zeros(n)], 1)
    rim = np.concatenate([rim + [0, 0, h], rim - [0, 0, h]])
    best = 1e9
    for p0, R0, p1, R1 in ((pa, Ra, pb, Rb), (pb, Rb, pa, Ra)):
        q = (p1 + rim @ R1.T - p0) @ R0            # rim of 1 in the frame of 0
        ax = np.abs(q[:, 2]) - h
        ra = np.hypot(q[:, 0], q[:, 1]) - r
        out = np.hypot(np.maximum(ax, 0), np.maximum(ra, 0))
        best = min(best, float(np.min(np.where((ax > 0) | (ra > 0), out, np.maximum(ax, ra)))))
    return best


def summary():
    if state["printed"]:
        return
    state["printed"] = True
    total = sum(p["steps"] for p in pairs.values())
    if geo["front"]:
        tf, tr = np.array(geo["front"]), np.array(geo["rear"])
        print(f"\nTRACK WIDTH front {tf.mean():.3f}+-{tf.std():.3f} min {tf.min():.3f} | rear {tr.mean():.3f}+-{tr.std():.3f} "
              f"min {tr.min():.3f} m (nominal 0.396)", flush=True)
        print(f"IPSILATERAL hub distance min {min(geo['ipsi']):.3f} m (touch at 0.172)", flush=True)
        print(f"WHEEL-TO-WHEEL clearance min {min(geo['wheel_gap']):.3f} m", flush=True)
    print(f"\nINTERNAL COLLISIONS over {T_END:.1f} s: {len(pairs)} pairs, "
          f"{state['hit_steps'] * state['dt']:.2f} s in contact", flush=True)
    print(" time(s) first(s)  peak(N)  pair", flush=True)
    for k, p in sorted(pairs.items(), key=lambda kv: -kv[1]["peak"])[:16]:
        print(f"  {p['steps'] * state['dt']:5.2f}  {p['first']:6.2f}  {p['peak']:7.1f}  {k}", flush=True)
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        json.dump({"pairs": pairs, "contact_s": state["hit_steps"] * state["dt"], "total_steps": total,
                   "leg_sat80_max_run_s": float(tq["best"].max()), "leg_sat80_share": tq["over"] / max(tq["n"], 1),
                   "seconds": T_END, "cmd": a.cmd,
                   "track_front": [float(np.mean(geo["front"])), float(np.std(geo["front"])), float(np.min(geo["front"]))] if geo["front"] else None,
                   "track_rear": [float(np.mean(geo["rear"])), float(np.std(geo["rear"])), float(np.min(geo["rear"]))] if geo["rear"] else None,
                   "ipsi_min": float(min(geo["ipsi"])) if geo["ipsi"] else None,
                   "wheel_gap_min": float(min(geo["wheel_gap"])) if geo["wheel_gap"] else None}, open(a.json, "w"), indent=1)


def draw(m, d):
    v = state["view"]
    if v is None:
        return
    keep = [mk for mk in markers if mk[0] > d.time]
    markers[:] = keep[-40:]
    scn = v.user_scn
    with v.lock():
        scn.ngeom = 0
        for expire, body, local, force in markers:
            if scn.ngeom >= scn.maxgeom:
                break
            pos = d.xpos[body] + d.xmat[body].reshape(3, 3) @ local
            age = 1.0 - (expire - d.time) / HOLD_S
            size = 0.02 + 0.03 * min(force / 200.0, 1.0)
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [size, 0, 0], pos,
                                np.eye(3).flatten(), [1.0, 0.05, 0.05, 1.0 - 0.6 * age])
            scn.ngeom += 1
    try:
        v.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT, "internal collisions",
                     f"{state['hit_steps'] * state['dt']:.2f} s so far\n{state['last']}"))
    except Exception:
        pass


def step(m, d):
    real_step(m, d)
    state["dt"] = m.opt.timestep
    if not names:
        names.update({g: (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"g{g}") for g in range(m.ngeom)})
    hit = False
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if b1 == 0 or b2 == 0:
            continue
        mujoco.mj_contactForce(m, d, i, f6)
        force = abs(float(f6[0]))
        if force < MIN_FORCE:
            continue
        hit = True
        k = " | ".join(sorted((names[c.geom1], names[c.geom2])))
        p = pairs.setdefault(k, {"steps": 0, "first": float(d.time), "peak": 0.0})
        p["steps"] += 1
        p["peak"] = max(p["peak"], force)
        state["last"] = f"{k}  {force:.0f} N"
        if state["view"] is not None and state["steps"] % 8 == 0:
            local = d.xmat[b1].reshape(3, 3).T @ (c.pos - d.xpos[b1])
            markers.append((d.time + HOLD_S, int(b1), local.copy(), force))
    if d.time > a.go_at:
        torque_step(m, d)
    state["hit_steps"] += int(hit)
    state["steps"] += 1
    if state["steps"] % 40 == 0:
        draw(m, d)
        if d.time > a.go_at:
            if geo["ids"] is None:
                geo["ids"] = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_wheel") for l in LEGS]
                geo["base"] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
                geo["g"] = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{l}_wheel_collision") for l in LEGS]
            R = d.xmat[geo["base"]].reshape(3, 3)
            p = (d.xpos[geo["ids"]] - d.xpos[geo["base"]]) @ R
            geo["front"].append(float(p[0, 1] - p[1, 1]))
            geo["rear"].append(float(p[2, 1] - p[3, 1]))
            geo["ipsi"].append(float(min(np.linalg.norm(p[0] - p[2]), np.linalg.norm(p[1] - p[3]),
                                         np.linalg.norm(p[0] - p[3]), np.linalg.norm(p[1] - p[2]))))
            g = geo["g"]
            X, Mat = d.geom_xpos, d.geom_xmat
            r, h = m.geom_size[g[0], 0], m.geom_size[g[0], 1]
            geo["wheel_gap"].append(min(cyl_gap(X[x], Mat[x].reshape(3, 3), X[y], Mat[y].reshape(3, 3), r, h)
                                        for x, y in ((g[0], g[1]), (g[2], g[3]))))
    if d.time >= T_END - 0.02:
        summary()


mujoco.mj_step = step

if not a.headless:
    import mujoco.viewer as mv
    real_launch = mv.launch_passive

    def launch(m, d, **kw):
        v = real_launch(m, d, **kw)
        with v.lock():
            v.opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = True
            v.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
            v.opt.geomgroup[3] = 1             # the collision primitives themselves
        m.vis.map.force = 0.003
        state["view"] = v
        return v

    mv.launch_passive = launch

sys.path.insert(0, str(ROOT / "scripts"))
sys.argv = ["sim2sim", "--model", str(ROOT / "xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml"),
            "--policy", a.policy, "--cmd-vel", str(a.cmd), "0", "0", "--go-at", str(a.go_at),
            "--duration", str(T_END)]
if a.payload:
    sys.argv += ["--payload-kg", str(a.payload)]
if a.arm_at is not None:
    sys.argv += ["--arm-at", str(a.arm_at)]
if not a.headless:
    sys.argv += ["--viewer", "--track-cam"]
try:
    runpy.run_path(str(ROOT / "scripts/sim2sim_mujoco_dhav1w.py"), run_name="__main__")
finally:
    summary()
