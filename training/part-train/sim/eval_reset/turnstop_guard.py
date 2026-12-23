"""Yaw tracking, standstill strafe and stopping battery (organisers' physics).

    python runs/t18/turnstop.py <final.pt> <out.json>
Turn: reach vx (0 / 1 / 3 / 5) for 4 s, then hold wz for 6 s: achieved true yaw rate over the last 4 s, gain = achieved / cmd.
Strafe: vx 0, vy +-0.3 / +-0.5 for 8 s (as baseline.py).
Stop: run at v (3 / 6 m/s) for 10 s (0 / 10 kg), then command 0 for 4 s: peak deceleration (1 s smoothed), stop distance,
peak nose-down pitch, minimum height of the front calf collision geoms (centre minus radius), body-ground contacts
(any non-wheel geom touching the floor).
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from copykit import orgsim

POL = sys.argv[1]
_RT = {}


def _init(p):
    _RT["rt"] = orgsim.load_policy(p)


def _run(job):
    import mujoco
    rt = _RT["rt"]
    payload = (10.0, (0.0, 0.0, 0.07)) if job.get("payload") else None
    model = orgsim.build_model(payload, None)
    data = mujoco.MjData(model)
    idx = orgsim._mods()["E"].index_model(model)
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    front = [i for i in range(model.ngeom) if model.geom(i).name.startswith(("FL_calf", "FR_calf", "FL_thigh", "FR_thigh"))]
    body_geoms = {i for i in range(model.ngeom) if model.geom(i).name and "wheel" not in model.geom(i).name and i != floor}
    rec = dict(t=[], zf=[], hit=0)
    t_stop = job.get("t_stop")

    def on_step(m, d):
        if t_stop is not None and d.time >= t_stop - 0.5:
            rec["t"].append(d.time)
            rec["zf"].append(min(d.geom_xpos[g, 2] - m.geom_size[g, 0] for g in front))
            for c in d.contact[:d.ncon]:
                if (c.geom1 == floor and c.geom2 in body_geoms) or (c.geom2 == floor and c.geom1 in body_geoms):
                    rec["hit"] += 1
                    break
        return True

    log = orgsim.rollout(model, data, rt, idx, job["segs"], on_step=on_step)
    s = log.steps
    t = s["t"]; pos = s["base_pos"]; v = s["true_lin_vel_b"]; rpy = s["true_rpy"]; w = s["true_ang_vel_b"]
    out = dict(job=job["name"], fell=log.termination == "tilt")
    if job["kind"] == "turn":
        tail = t >= t[-1] - 4.0
        yaw = np.unwrap(rpy[:, 2])
        out["wz"] = float(np.polyfit(t[tail], yaw[tail], 1)[0]) if tail.sum() > 10 else None
        out["gain"] = out["wz"] / job["wz"] if out["wz"] is not None else None
        out["vx"] = float(v[tail, 0].mean())
    elif job["kind"] == "strafe":
        tail = t >= t[-1] - 5.0
        yaw = np.unwrap(rpy[:, 2])
        out["vy"] = float(v[tail, 1].mean()); out["yaw_rate"] = float(np.polyfit(t[tail], yaw[tail], 1)[0])
    else:
        a = t >= t_stop
        if a.sum() < 3:                      # scratch guard: the run ended before the stop command
            out["ended_before_stop"] = True; out["t_end"] = float(t[-1])
            return out
        vx = v[:, 0]
        dt = float(np.median(np.diff(t)))
        k = max(1, int(round(0.2 / dt)))
        vs = np.convolve(vx, np.ones(k) / k, mode="same")
        acc = np.gradient(vs, dt)
        out["v0"] = float(vx[(t > t_stop - 1) & (t < t_stop)].mean())
        out["peak_decel_g"] = float(-acc[a].min() / 9.81)
        stopped = np.where(a & (np.abs(vx) < 0.1))[0]
        out["t_stop_s"] = float(t[stopped[0]] - t_stop) if len(stopped) else None
        out["stop_dist"] = float(pos[stopped[0] if len(stopped) else -1, 0] - pos[np.where(a)[0][0], 0])
        out["min_pitch_deg"] = float(np.degrees(rpy[a, 1]).min())   # pitch sign: see max too
        out["max_pitch_deg"] = float(np.degrees(rpy[a, 1]).max())
        out["min_front_leg_z"] = float(min(rec["zf"])) if rec["zf"] else None
        out["body_ground_contact_steps"] = rec["hit"]
    return out


def jobs():
    J = []
    for vx in (0.0, 1.0, 3.0, 5.0):
        for wz in (0.1, -0.1, 0.3, -0.3, 0.6, -0.6, 1.0, -1.0):
            J.append(dict(name=f"turn_vx{vx}_wz{wz}", kind="turn", wz=wz, segs=[(0.5, 0, 0), (4.0, vx, 0), (6.0, vx, wz)]))
    for vy in (0.3, -0.3, 0.5, -0.5):
        J.append(dict(name=f"strafe_vy{vy}", kind="strafe", segs=[(0.3, 0, 0), (8.0, 0.0, 0.0, vy)]))
    for v in (3.0, 6.0):
        for pl in (False, True):
            J.append(dict(name=f"stop_v{v}_{'10kg' if pl else '0kg'}", kind="stop", payload=pl, t_stop=10.5,
                          segs=[(0.5, 0, 0), (10.0, v, 0), (4.0, 0.0, 0.0)]))
    return J


if __name__ == "__main__":
    J = jobs()
    with ProcessPoolExecutor(max_workers=12, initializer=_init, initargs=(POL,)) as ex:
        rows = list(ex.map(_run, J))
    json.dump(rows, open(sys.argv[2], "w"), indent=1)
    for r in rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
