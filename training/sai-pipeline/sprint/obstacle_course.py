#!/usr/bin/env python3
"""One course in the repo-like physics: flat, ramp up, deck, ramp down, flat, stairs up, landing, stairs down, flat.
Usage: obstacle_course.py --policy P --deploy D --out OUT.json [--video V.mp4] [--stick 1.0] [--rise 0.08] [--deg 15]"""
import argparse, json, math
import mujoco
import gauntlet as G

W = 20.0  # half width of the course, m


def course(spec, rise, deg, tread=1.0, n=5, x0=3.0, parts="both"):
    wb = spec.worldbody
    def box(name, cx, cz, hx, hz, rgba, pitch=0.0):
        g = wb.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, W, hz], pos=[cx, 0.0, cz], rgba=rgba)
        g.quat = [math.cos(pitch / 2), 0.0, math.sin(pitch / 2), 0.0]
        g.contype, g.conaffinity = 1, 1
    a = math.radians(deg)
    h = 0.6
    run = h / math.tan(a)
    L = h / math.sin(a)
    t = 0.05
    ramp, deck, step = [0.85, 0.55, 0.25, 1], [0.6, 0.6, 0.65, 1], [0.35, 0.5, 0.75, 1]
    x2 = x0
    x1 = x0
    if parts != "stairs":
        box("ramp_up", x0 + run / 2 + t * math.sin(a), h / 2 - t * math.cos(a), L / 2, t, ramp, -a)
        x1 = x0 + run
        box("deck", x1 + 1.5, h / 2, 1.5, h / 2, deck)
        x2 = x1 + 3.0
        box("ramp_down", x2 + run / 2 - t * math.sin(a), h / 2 - t * math.cos(a), L / 2, t, ramp, a)
    else:
        run = -2.5
    x3 = x2 + run + 2.5
    x4 = x5 = x3
    if parts != "ramp":
        for i in range(n):
            z = rise * (i + 1)
            box(f"up{i}", x3 + tread * i + tread / 2, z / 2, tread / 2, z / 2, step)
        x4 = x3 + tread * n
        z = rise * n
        box("landing", x4 + 1.5, z / 2, 1.5, z / 2, deck)
        x5 = x4 + 3.0
        for i in range(n):
            z = rise * (n - i - 1) + 0.0
            if z > 0:
                box(f"down{i}", x5 + tread * i + tread / 2, z / 2, tread / 2, z / 2, step)
    if parts == "ramp":
        return x3 + 3.0, dict(ramp_up=[x0, x1], deck=[x1, x2], ramp_down=[x2, x2 + run])
    return x5 + tread * n + 3.0, dict(ramp_up=[x0, x1], deck=[x1, x2], ramp_down=[x2, x2 + run], stairs_up=[x3, x4], landing=[x4, x5], stairs_down=[x5, x5 + tread * n])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True); ap.add_argument("--deploy", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--video", default=None); ap.add_argument("--stick", type=float, default=1.0)
    ap.add_argument("--rise", type=float, default=0.08); ap.add_argument("--deg", type=float, default=15.0)
    ap.add_argument("--runup", type=float, default=3.0); ap.add_argument("--parts", default="both"); ap.add_argument("--tread", type=float, default=1.0)
    a = ap.parse_args()
    marks = {}
    def build(sc):
        spec = mujoco.MjSpec.from_file(str(G.SCENE))
        end, m = course(spec, a.rise, a.deg, a.tread, 5, a.runup, a.parts)
        marks.update(m, end=end)
        return spec.compile()
    G.build_model = build
    trace = []
    orig = mujoco.mj_step
    ids = {}
    def step(m, d):
        orig(m, d)
        if not ids:
            ids.update({mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{l}_wheel_collision"): l for l in ("FL", "FR", "RL", "RR")})
        if d.time * 500 % 10 < 1:  # 50 Hz
            on = set()
            for c in range(d.ncon):
                for g in (d.contact[c].geom1, d.contact[c].geom2):
                    if g in ids:
                        on.add(ids[g])
            trace.append((float(d.time), float(d.qpos[0]), float(d.qvel[0]), len(on)))
    mujoco.mj_step = step
    spec = mujoco.MjSpec.from_file(str(G.SCENE)); end, _ = course(spec, a.rise, a.deg, a.tread, 5, a.runup, a.parts)
    sc = dict(name="course", kind="dash", dist=end, cmd=(a.stick, 0.0, 0.0), t_max=max(40.0, 3.0 * end / a.stick))
    if a.video:
        sc["video"] = a.video
    r = G.rollout((a.policy, a.deploy, sc))
    def seg(x0, x1):
        p = [t for t in trace if x0 <= t[1] < x1]
        if not p:
            return None
        return dict(t0=round(p[0][0], 2), mean_v=round((p[-1][1] - p[0][1]) / max(p[-1][0] - p[0][0], 1e-3), 2), min_v=round(min(t[2] for t in p), 2),
                    wheels=round(sum(t[3] for t in p) / len(p), 2), two_or_less=round(sum(t[3] <= 2 for t in p) / len(p), 2))
    r["approach"] = seg(a.runup - 15.0, a.runup)
    if "stairs_up" in marks:
        r["stairs"] = seg(*marks["stairs_up"])
        r["stairs_all"] = seg(marks["stairs_up"][0], marks["stairs_down"][1])
    r["course"] = marks; r["stick"] = a.stick; r["rise"] = a.rise; r["deg"] = a.deg; r["runup"] = a.runup; r["parts"] = a.parts
    json.dump(r, open(a.out, "w"), indent=1)
    print(json.dumps({k: r.get(k) for k in ("finished", "t_finish", "fell", "x_end", "y_end", "max_tilt", "self_contact_s", "stick", "rise", "deg", "approach", "stairs", "stairs_all")}), flush=True)
    print(json.dumps(marks), flush=True)


if __name__ == "__main__":
    main()
