#!/usr/bin/env python3
"""Watch a trained policy in MuJoCo with the ground truth drawn beside it.

    python scripts/show_results.py r2            # round 2 rotary best, heading fix, cmd 7
    python scripts/show_results.py r2_cmd5 | r2_kaggle | c3 | c3_armed     (round 2)
    python scripts/show_results.py r6 | c5 | c5_armed | r6_cmd2 | c5_cmd4 ... (round 3)
    python scripts/show_results.py --policy P.pt --cmd 5 [--run DIR] [--seconds 24] [--headless]
    python scripts/show_results.py --list

Everything drawn comes from the simulator state at 2 kHz, nothing is inferred:
  lane      centre line from the start, a gate every 10 m, the 100 m finish line (red)
  green     ghost replaying the RECORDED evaluation run (dash.csv / trace_*.csv) on the same
            clock: when the live robot sits on it, the reported result reproduces
  amber     ghost of the PHYSICAL REFERENCE: the command reached at the measured pitch
            limit 7.5 m/s^2, the best any start could do
  wheels    a ball under each wheel: green = loaded in its CPG stance, red = loaded in
            its CPG swing (off schedule), blue = CPG stance but not loaded
            (CPG phase read from inside the policy; white = loaded, policy has no CPG)
  red flash any robot-robot contact over 1 N
Text: live measured values (left box) beside the numbers we reported (right box).
A summary of measured against reported prints when the run ends.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import runpy
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
K = Path.home() / "kaggle_stage/out_r/results"
SW = ROOT / "analysis/launch/sweep"
PRESETS = {
    "r2":        dict(policy=SW / "r2_pi_export/final.pt", cmd=7.0, run=SW / "r2_eu/cmd_7", rec="dash.csv",
                      label="round 2 rotary r2 (k1000) + exact-heading fix, cmd 7"),
    "r2_cmd5":   dict(policy=SW / "r2_pi_export/final.pt", cmd=5.0, run=SW / "r2_eu/cmd_5", rec="dash.csv",
                      label="round 2 rotary r2 (k1000) + exact-heading fix, cmd 5"),
    "r2_kaggle": dict(policy=K / "rotary/final/export/final.pt", cmd=5.0, run=K / "rotary/final", rec="dash.csv",
                      label="round 2 rotary r2 as judged on Kaggle (gyro heading), cmd 5"),
    "c3":        dict(policy=K / "crouch/final/export/final.pt", cmd=5.0, run=K / "crouch/final", rec="dash.csv",
                      label="round 2 crouch c3 (k400), standing start, cmd 5"),
    "c3_armed":  dict(policy=K / "crouch/final/export/final.pt", cmd=5.0, run=K / "crouch/final",
                      rec="trace_armed.csv", arm=1.0, go=1.8, seconds=7.0, scenario="armed",
                      label="round 2 crouch c3, armed crouch start (stick nudge 0.15 m/s from t=1.0)"),
}
K3 = Path.home() / "kaggle_stage/out_r3/results"
K4 = Path.home() / "kaggle_stage/out_r4/results"
PRESETS.update({
    "r6":       dict(policy=K3 / "rotary/final/export/final.pt", cmd=7.0, run=K3 / "rotary/final", rec="dash.csv",
                     label="round 3 rotary r6 (k1100), 100 m dash at cmd 7"),
    "c5":       dict(policy=K3 / "crouch/final/export/final.pt", cmd=7.0, run=K3 / "crouch/final", rec="dash.csv",
                     label="round 3 crouch c5 (k1000), 100 m dash at cmd 7"),
    "c5_armed": dict(policy=K3 / "crouch/final/export/final.pt", cmd=7.0, run=K3 / "crouch/final",
                     rec="trace_armed.csv", arm=1.0, go=1.8, seconds=7.0, scenario="armed",
                     label="round 3 crouch c5, armed crouch start (stick nudge 0.15 m/s from t=1.0), cmd 7"),
    "r8":       dict(policy=K4 / "rotary/final/export/final.pt", cmd=7.0, run=K4 / "rotary/final", rec="dash.csv",
                     label="round 4 rotary r8 (k1000), 100 m dash at cmd 7"),
    "c7":       dict(policy=K4 / "crouch/final/export/final.pt", cmd=7.0, run=K4 / "crouch/final", rec="dash.csv",
                     label="round 4 crouch c7 (k1300), 100 m dash at cmd 7"),
    "c7_armed": dict(policy=K4 / "crouch/final/export/final.pt", cmd=7.0, run=K4 / "crouch/final",
                     rec="trace_armed.csv", arm=1.0, go=1.8, seconds=7.0, scenario="armed",
                     label="round 4 crouch c7, armed crouch start (stick nudge 0.15 m/s from t=1.0), cmd 7"),
})
for _c in (1, 2, 3, 4, 5, 6):             # low-speed tracking: one recorded 9 s run per command
    for _tag, _trk in (("r6", "rotary"), ("c5", "crouch")):
        PRESETS[f"{_tag}_cmd{_c}"] = dict(policy=K3 / f"{_trk}/final/export/final.pt", cmd=float(_c),
                                          run=K3 / f"{_trk}/final/sweep_{_c:.1f}", rec="trace_nominal.csv",
                                          seconds=9.0, label=f"round 3 {_tag} tracking cmd {_c} m/s")
A_PITCH = 7.5          # m/s^2, measured pitch-over limit unloaded (docs/launch_physics.md)
LEGS = ("FL", "FR", "RL", "RR")

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("preset", nargs="?", default=None)
ap.add_argument("--policy", default=None)
ap.add_argument("--cmd", type=float, default=None)
ap.add_argument("--run", default=None, help="evaluation dir with metrics.json and the recorded csv")
ap.add_argument("--rec", default=None, help="recorded csv inside --run (default dash.csv)")
ap.add_argument("--seconds", type=float, default=None)
ap.add_argument("--headless", action="store_true")
ap.add_argument("--scene", default="flat",
                help="flat | uneven | stairs (8 cm) | stairs:<cm> (02 04 06 10) | drop | path to an MJCF scene")
ap.add_argument("--list", action="store_true")
a = ap.parse_args()
if a.list or (a.preset is None and a.policy is None):
    for k, v in PRESETS.items():
        print(f"{k:10s} {v['label']}\n{'':10s} policy {v['policy']}  exists={Path(v['policy']).exists()}")
    sys.exit(0)
P = dict(PRESETS.get(a.preset, {})) if a.preset else {}
if a.preset and not P:
    sys.exit(f"unknown preset {a.preset}; use --list")
for k in ("policy", "cmd", "run", "rec", "seconds"):
    if getattr(a, k) is not None:
        P[k] = getattr(a, k)
P.setdefault("rec", "dash.csv")
P.setdefault("label", str(P["policy"]))
GO = float(P.get("go", 1.0))
CMD = float(P.get("cmd", 5.0))
SECONDS = float(P.get("seconds", 24.0))
T_END = GO + SECONDS
XMLS = ROOT / "xterra_loco/mjlab/assets/dhav1w/xmls"
_SC = {"flat": "scene_flat.xml", "uneven": "scene_uneven.xml", "stairs": "scene_stairs.xml", "drop": "scene_drop.xml"}
if a.scene in _SC:
    SCENE = XMLS / _SC[a.scene]
elif a.scene.startswith("stairs:"):
    SCENE = XMLS / f"scene_stairs_h{int(round(float(a.scene.split(':')[1]))):02d}.xml"
else:
    SCENE = Path(a.scene)
if not SCENE.exists():
    sys.exit(f"scene {a.scene!r} -> {SCENE} does not exist")
# A recorded run and its reported numbers belong to the flat scene they were made on.
if a.scene != "flat" and a.run is None:
    P.pop("run", None)
    P["label"] = f"{P['label']} [scene {a.scene}: no recorded run]"
else:
    P["label"] = P["label"] if a.scene == "flat" else f"{P['label']} [scene {a.scene}]"
RUN = Path(P["run"]) if P.get("run") else None

# ---- what we reported, read from the evaluation files ------------------------------
reported, rec = {}, None
if RUN and (RUN / "metrics.json").exists():
    m = json.load(open(RUN / "metrics.json"))
    sc = m.get(P.get("scenario", "nominal"), {})
    if sc:
        reported["time to 2.8 m/s"] = f"{sc['t_to'].get('2.8'):.2f} s" if sc["t_to"].get("2.8") is not None else "-"
        reported["distance at 1 s"] = f"{sc['x_1s']:.2f} m"
        reported["speed at end"] = f"{sc['v_end']:.2f} m/s"
        reported["speed at go"] = f"{sc['v_at_go']:.2f} m/s"
        reported["COM height at rest"] = f"{sc['z_rest']:.3f} m"
        reported["self-contact ticks"] = str(sc["self_contact_ticks"])
    d = m.get("dash")
    if d and P.get("scenario", "nominal") == "nominal" and abs(d["cmd"] - CMD) < 1e-6:
        reported["100 m (lane)"] = f"{d['t_100m_lane']:.2f} s" if d["t_100m_lane"] else "-"
        reported["lateral at end"] = f"{d['lateral_m']:.1f} m over {d['reached_m']:.0f} m"
        reported["avg speed (dash)"] = f"{d['avg_speed']:.2f} m/s"
if RUN and (RUN / P["rec"]).exists():
    rec = np.loadtxt(RUN / P["rec"], delimiter=",", skiprows=1)      # 50 Hz, cols: 13 COM x, 8 base y, 14 COM z

if not a.headless:
    os.environ.setdefault("PYGLFW_LIBRARY_VARIANT", "x11")
    os.environ.pop("WAYLAND_DISPLAY", None)
    os.environ.setdefault("DISPLAY", ":0")

import mujoco  # noqa: E402
import torch   # noqa: E402

sys.path.insert(0, str(ROOT))
from xterra_loco.mjlab.gait import cpg  # noqa: E402

# ---- capture the policy sim2sim runs, to read its CPG phase ---------------------------
pol = {}
_jit_load = torch.jit.load


def _load(*args, **kw):
    mod = _jit_load(*args, **kw)
    pol["m"] = mod                      # keep the LAST load: sim2sim probes with torch.load first
    return mod


torch.jit.load = _load

real_step = mujoco.mj_step
st = dict(view=None, n=0, ids=None, x0=None, y0=None, yaw0=None, hit_steps=0, peak=0.0, t100=None,
          gap_max=0.0, hist=collections.deque(maxlen=13), lat=0.0, track=(0.0, 0.0), last_hit="",
          wheel=np.zeros(4), sched=None, v=0.0, x=0.0, off=np.zeros(4), on=np.zeros(4), samples=0,
          t28=None, x1s=None, v_go=None, vx=0.0, vy=0.0, vmax=0.0, rim=0.0, splits=[], spd=[],
          fig_t=-1.0, fig_i=0, wdof=None, tilt=0.0, tilt_max=0.0, fell_at=None)
R_WHEEL = 0.086
FIGS = [mujoco.MjvFigure(), mujoco.MjvFigure()]     # double-buffered: the viewer draws one while we fill the other
SPEED_LINES = (("true (COM)", (0.2, 0.9, 1.0)), ("recorded", (0.1, 0.9, 0.3)),   # first line draws on top
               ("command", (0.65, 0.65, 0.65)), ("reference", (1.0, 0.65, 0.0)))
flashes: list[tuple[float, np.ndarray]] = []
f6 = np.zeros(6)


def ideal_x(t: float) -> float:
    """Distance of the physical reference: a = A_PITCH up to CMD, then CMD."""
    if t <= 0:
        return 0.0
    t1 = CMD / A_PITCH
    return 0.5 * A_PITCH * t * t if t < t1 else 0.5 * A_PITCH * t1 * t1 + CMD * (t - t1)


def rec_at(t: float):
    if rec is None or t > rec[-1, 0]:
        return None
    i = int(np.clip(np.searchsorted(rec[:, 0], t), 1, len(rec) - 1))
    w = (t - rec[i - 1, 0]) / max(rec[i, 0] - rec[i - 1, 0], 1e-9)
    r = rec[i - 1] + w * (rec[i] - rec[i - 1])
    return r[13], r[8], r[14], r[15]          # COM x, base y, COM z, COM vx


def setup(m, d):
    st["ids"] = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_wheel") for l in LEGS]
    st["base"] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    st["wdof"] = [int(m.jnt_dofadr[m.body_jntadr[b]]) for b in st["ids"]]


def measure(m, d):
    """Physics-step bookkeeping: robot-robot contacts and wheel loads."""
    hit = False
    load = np.zeros(4)
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if b1 == 0 or b2 == 0:
            other = b2 if b1 == 0 else b1
            if other in st["ids"]:
                mujoco.mj_contactForce(m, d, i, f6)
                load[st["ids"].index(other)] += abs(f6[0])
            continue
        mujoco.mj_contactForce(m, d, i, f6)
        if abs(f6[0]) > 1.0:
            hit = True
            st["peak"] = max(st["peak"], abs(f6[0]))
            st["last_hit"] = f"{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom1)} | {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom2)}"
            if st["n"] % 20 == 0:
                flashes.append((d.time + 0.4, c.pos.copy()))
    st["hit_steps"] += int(hit)
    st["wheel"] = load


def schedule():
    """CPG stance flags [4] from the policy's own phase, or None if it has no CPG."""
    p = pol.get("m")
    if p is None or not hasattr(p, "theta"):
        return None
    th = p.theta
    if th.numel() < 4:
        return None
    v = p.v_ref.reshape(-1)[:1]
    _f, beta, _g, _d, on = cpg.schedule(v, 1.0)
    phi = (th.reshape(-1)[:4] / (2 * math.pi)) % 1.0
    if float(on[0]) < 0.5:
        return np.ones(4, dtype=bool)
    return (phi < float(beta[0])).numpy()


def track(m, d):
    R = d.xmat[st["base"]].reshape(3, 3)
    p = (d.xpos[st["ids"]] - d.xpos[st["base"]]) @ R
    return float(p[0, 1] - p[1, 1]), float(p[2, 1] - p[3, 1])


def draw(m, d):
    v = st["view"]
    if v is None:
        return
    x0 = st["x0"] if st["x0"] is not None else float(d.subtree_com[st["base"]][0])
    y0 = st["y0"] if st["y0"] is not None else 0.0
    t = d.time - GO
    scn = v.user_scn
    if d.time >= T_END - 0.05:
        # Leave the scene empty before sim2sim closes the window (tidy; the exit-time
        # segfault is handled by os._exit at the bottom, not by this).
        with v.lock():
            scn.ngeom = 0
        try:
            v.clear_texts()
            v.clear_figures()
        except Exception:
            pass
        st["view"] = None
        return
    with v.lock():
        scn.ngeom = 0

        def add(kind, size, pos, rgba, mat=np.eye(3)):
            if scn.ngeom >= scn.maxgeom:
                return None
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(g, kind, np.asarray(size, float), np.asarray(pos, float), mat.flatten(), np.asarray(rgba, float))
            scn.ngeom += 1
            return g

        def line(p0, p1, rgba, w=3.0):
            g = add(mujoco.mjtGeom.mjGEOM_LINE, [0, 0, 0], [0, 0, 0], rgba)
            if g is not None:
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, w, np.asarray(p0, float), np.asarray(p1, float))

        line([x0 - 2, y0, 0.005], [x0 + 110, y0, 0.005], [1, 1, 1, 0.8], 2.0)
        for k in range(0, 101, 10):
            col = [0.9, 0.1, 0.1, 1] if k == 100 else [1, 1, 1, 0.6]
            line([x0 + k, y0 - 1.0, 0.005], [x0 + k, y0 + 1.0, 0.005], col, 6.0 if k == 100 else 2.0)
        if t > 0:
            add(mujoco.mjtGeom.mjGEOM_SPHERE, [0.10, 0, 0], [x0 + ideal_x(t), y0, 0.35], [1.0, 0.65, 0.0, 0.55])
        r = rec_at(d.time)
        if r is not None:
            add(mujoco.mjtGeom.mjGEOM_SPHERE, [0.13, 0, 0], [r[0], r[1], r[2]], [0.1, 0.9, 0.3, 0.45])
        sched = st["sched"]
        for i, b in enumerate(st["ids"]):
            loaded = st["wheel"][i] > 20.0
            if sched is None:
                rgba = [1, 1, 1, 0.9] if loaded else None
            elif loaded:
                rgba = [0.1, 0.85, 0.2, 0.95] if sched[i] else [1.0, 0.1, 0.1, 0.95]
            else:
                rgba = [0.2, 0.4, 1.0, 0.8] if sched[i] else None
            if rgba is not None:
                p = d.xpos[b].copy()
                p[2] = 0.03
                add(mujoco.mjtGeom.mjGEOM_SPHERE, [0.045, 0, 0], p, rgba)
        sp = math.hypot(st["vx"], st["vy"])
        if sp > 0.05:
            c = d.subtree_com[st["base"]]
            g = add(mujoco.mjtGeom.mjGEOM_ARROW, [0, 0, 0], [0, 0, 0], [0.2, 0.9, 1.0, 0.9])
            if g is not None:
                p0 = np.array([c[0], c[1], c[2] + 0.30])
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.02, p0,
                                     p0 + 0.12 * np.array([st["vx"], st["vy"], 0.0]))
        flashes[:] = [f for f in flashes if f[0] > d.time][-30:]
        for _, pos in flashes:
            add(mujoco.mjtGeom.mjGEOM_SPHERE, [0.05, 0, 0], pos, [1, 0, 0, 0.9])
    gap = ""
    if r is not None and st["x0"] is not None:
        gap = f"{st['x'] - (r[0] - x0):+.2f} m"
    live_k = ["t since go", "distance (COM, lane)", "speed (0.25 s mean) / cmd", "lateral (lane)",
              "heading", "track width F / R", "internal contact", "100 m (lane)", "ahead of recorded run",
              "wheels off CPG schedule", "time to 2.8 m/s", "wheel rim speed, legs add", "tilt now / max", "fell"]
    off = st["off"].sum() / max(st["on"].sum(), 1)
    live_v = [f"{max(t, 0):.2f} s", f"{st['x']:.2f} m", f"{st['v']:.2f} / {CMD:.1f} m/s",
              f"{st['lat']:+.2f} m", f"{st['yaw']:+.1f} deg", f"{st['track'][0]:.3f} / {st['track'][1]:.3f} m",
              f"{st['hit_steps'] * m.opt.timestep:.3f} s (peak {st['peak']:.0f} N)",
              f"{st['t100']:.2f} s" if st["t100"] else "-", gap or "-",
              f"{100 * off:.0f} % of loaded samples",
              f"{st['t28']:.2f} s" if st["t28"] is not None else "-",
              f"{st['rim']:.2f} m/s, +{st['vx'] - st['rim']:.2f} m/s",
              f"{st['tilt']:.0f} / {st['tilt_max']:.0f} deg",
              f"YES at {st['fell_at']:.2f} s" if st["fell_at"] is not None else "no"]
    texts = [(mujoco.mjtFontScale.mjFONTSCALE_250, mujoco.mjtGridPos.mjGRID_TOPLEFT,
              f"LIVE SPEED {st['vx']:5.2f} m/s", f"max {st['vmax']:.2f}  cmd {CMD:.1f}"),
             (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_LEFT,
              "\n" + "\n".join(live_v), "MEASURED NOW (ground truth)\n" + "\n".join(live_k))]
    if reported:
        texts.append((mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_TOPRIGHT,
                      f"REPORTED ({a.preset or 'custom'})\n" + "\n".join(reported), "\n" + "\n".join(reported.values())))
    sp_txt = " ".join(f"{b - a:.2f}" for a, b in zip([0.0] + st["splits"][:-1], st["splits"]))
    best = ""
    if len(st["splits"]) >= 2:
        segs = np.diff([0.0] + st["splits"])
        k = int(np.argmin(segs[1:])) + 1                               # skip the start segment
        best = f"fastest 10 m: {segs[k]:.2f} s = {10.0 / segs[k]:.2f} m/s average ({10 * k}-{10 * k + 10} m)"
    texts.append((mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                  "ghosts: green recorded run, amber physical reference   cyan arrow: true velocity\n"
                  "wheels: green on CPG schedule, red loaded in swing, blue stance but unloaded\n"
                  f"10 m splits (s): {sp_txt or '-'}\n{best}", ""))
    if d.time - st["fig_t"] >= 0.1 and st["spd"]:
        st["fig_t"] = d.time
        speed_figure(v)
    try:
        v.set_texts(texts)
    except Exception:
        pass


def speed_figure(v):
    """Live chart of ground-truth speed against command, recorded run, reference and rim speed."""
    vp = v.viewport
    if vp is None or vp.width < 200:
        return
    f = FIGS[st["fig_i"]]
    st["fig_i"] ^= 1
    mujoco.mjv_defaultFigure(f)
    f.title = "LIVE SPEED, ground truth (m/s)"
    f.xlabel = "s since go"
    f.flg_legend = 1
    f.flg_extend = 0
    f.figurergba[:] = [0.05, 0.05, 0.08, 0.75]
    a = np.array(st["spd"], dtype=float)
    tmax = max(5.0, float(a[-1, 0]) + 0.5)
    f.range[0] = [min(-0.5, float(a[0, 0])), tmax]
    f.range[1] = [0.0, max(CMD, st["vmax"]) + 0.5]
    f.gridsize = [6, 5]
    for i, (name, rgb) in enumerate(SPEED_LINES):
        y = a[:, i + 1]
        ok = np.isfinite(y)
        n = int(ok.sum())
        f.linename[i] = name
        f.linergb[i] = rgb
        f.linepnt[i] = n
        if n:
            f.linedata[i, 0:2 * n:2] = a[ok, 0]
            f.linedata[i, 1:2 * n:2] = y[ok]
    W, H = int(vp.width * 0.42), int(vp.height * 0.42)
    try:
        v.set_figures((mujoco.MjrRect(vp.left + vp.width - W - 10, vp.bottom + 10, W, H), f))
    except Exception:
        pass


def step(m, d):
    real_step(m, d)
    if st["ids"] is None:
        setup(m, d)
    st["n"] += 1
    measure(m, d)
    if st["n"] % 40:
        return
    com = d.subtree_com[st["base"]]
    R = d.xmat[st["base"]].reshape(3, 3)
    yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    if d.time >= GO - 1e-6 and st["x0"] is None:      # d.time accumulates 0.0005 steps: 1.0 can land at 0.9999999
        st["x0"], st["y0"], st["yaw0"] = float(com[0]), float(d.xpos[st["base"]][1]), yaw
    if st["x0"] is not None:
        # same definitions as scripts/launch_eval.py: instantaneous COM vx sampled at 50 Hz
        mujoco.mj_subtreeVel(m, d)
        vx = float(d.subtree_linvel[st["base"]][0])
        st["vx"], st["vy"] = vx, float(d.subtree_linvel[st["base"]][1])
        st["vmax"] = max(st["vmax"], vx)
        st["rim"] = float(np.mean(np.abs(d.qvel[st["wdof"]]))) * R_WHEEL
        if st["v_go"] is None:
            st["v_go"] = vx
        if st["t28"] is None and vx >= 2.8:
            st["t28"] = d.time - GO
        st["x"] = float(com[0]) - st["x0"]
        if st["x1s"] is None and d.time - GO >= 1.0 - 1e-6:
            st["x1s"] = st["x"]
        st["lat"] = float(d.xpos[st["base"]][1]) - st["y0"]
        if st["t100"] is None and st["x"] >= 100.0:
            st["t100"] = d.time - GO
        while len(st["splits"]) < 10 and st["x"] >= 10.0 * (len(st["splits"]) + 1):
            st["splits"].append(d.time - GO)
        r = rec_at(d.time)
        if st["n"] % 80 == 0 and len(st["spd"]) < 1000:      # 25 Hz history for the live chart
            tt = d.time - GO
            st["spd"].append((tt, vx, r[3] if r is not None else float("nan"), CMD,
                              min(A_PITCH * tt, CMD)))
        if r is not None:
            st["gap_max"] = max(st["gap_max"], abs(st["x"] - (r[0] - st["x0"])))
    st["yaw"] = yaw - (st["yaw0"] or 0.0)
    st["tilt"] = math.degrees(math.acos(max(-1.0, min(1.0, float(R[2, 2])))))
    if d.time >= GO - 1e-6:
        st["tilt_max"] = max(st["tilt_max"], st["tilt"])
        if st["fell_at"] is None and st["tilt"] > 60.0:          # the hardware cut-off is 70 deg
            st["fell_at"] = d.time - GO
    st["hist"].append((d.time, float(com[0])))
    if len(st["hist"]) > 1:
        (t0, x0), (t1, x1) = st["hist"][0], st["hist"][-1]
        st["v"] = (x1 - x0) / max(t1 - t0, 1e-6)
    st["track"] = track(m, d)
    st["sched"] = schedule()
    if st["sched"] is not None and d.time > GO + 2.0:
        loaded = st["wheel"] > 20.0
        st["on"] += loaded
        st["off"] += loaded & ~st["sched"]
    draw(m, d)


def summary():
    if st.get("done"):
        return
    st["done"] = True
    dt = 0.0005
    print("\n==== measured now vs reported:", P["label"])
    print(f"  100 m (lane)      measured {st['t100']:.2f} s" if st["t100"] else "  100 m (lane)      not reached",
          f"| reported {reported.get('100 m (lane)', '-')}")
    print(f"  lateral at end    measured {st['lat']:+.2f} m over {st['x']:.0f} m | reported {reported.get('lateral at end', '-')}")
    print(f"  time to 2.8 m/s   measured {st['t28'] if st['t28'] is None else round(st['t28'], 2)} s | reported {reported.get('time to 2.8 m/s', '-')}")
    print(f"  distance at 1 s   measured {st['x1s'] if st['x1s'] is None else round(st['x1s'], 2)} m | reported {reported.get('distance at 1 s', '-')}")
    print(f"  speed at go       measured {st['v_go'] if st['v_go'] is None else round(st['v_go'], 2)} m/s | reported {reported.get('speed at go', '-')}")
    if st["splits"]:
        segs = np.diff([0.0] + st["splits"])
        print(f"  top speed (COM)   {st['vmax']:.2f} m/s instantaneous; 10 m splits " + " ".join(f"{x:.2f}" for x in segs))
    else:
        print(f"  top speed (COM)   {st['vmax']:.2f} m/s instantaneous")
    print(f"  fell              {'yes at %.2f s after go' % st['fell_at'] if st['fell_at'] is not None else 'no'} (max tilt {st['tilt_max']:.0f} deg, fall = tilt > 60 deg)")
    print(f"  distance covered  {st['x']:.1f} m along the lane")
    print(f"  internal contact  {st['hit_steps'] * dt:.3f} s, peak {st['peak']:.0f} N {st['last_hit']}")
    if rec is not None:
        print(f"  largest gap to the recorded run {st['gap_max']:.2f} m (0 = the reported run reproduces)")
    if st["on"].sum():
        print("  load off CPG schedule per wheel FL FR RL RR:",
              " ".join(f"{100 * o / max(n, 1):.0f}%" for o, n in zip(st["off"], st["on"])))


mujoco.mj_step = step
if not a.headless:
    import mujoco.viewer as mv
    _launch = mv.launch_passive

    def launch(m, d, **kw):
        kw.setdefault("show_left_ui", False)      # the side panels took half the window; Tab shows them
        kw.setdefault("show_right_ui", False)
        v = _launch(m, d, **kw)
        with v.lock():
            v.opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = False
        st["view"] = v
        return v

    mv.launch_passive = launch

sys.path.insert(0, str(ROOT / "scripts"))
sys.argv = ["sim2sim", "--model", str(SCENE),
            "--policy", str(P["policy"]), "--cmd-vel", str(CMD), "0", "0", "--go-at", str(GO),
            "--duration", str(T_END)]
if P.get("arm") is not None:
    sys.argv += ["--arm-at", str(P["arm"])]
if not a.headless:
    sys.argv += ["--viewer", "--track-cam"]
print(f"showing {P['label']}\n  policy {P['policy']}\n  scene {SCENE.name}\n  recorded {RUN / P['rec'] if rec is not None else 'none'}", flush=True)
code = 0
try:
    runpy.run_path(str(ROOT / "scripts/sim2sim_mujoco_dhav1w.py"), run_name="__main__")
except SystemExit as e:
    code = e.code if isinstance(e.code, int) else 0
except BaseException:
    import traceback
    traceback.print_exc()
    code = 1
summary()
sys.stdout.flush()
sys.stderr.flush()
# The window is closed and every result printed by now. With the viewer used, normal
# interpreter teardown segfaulted (exit 139) on every run, after the results; the
# scene-clearing above did not stop it, so skip the teardown instead.
os._exit(code)
