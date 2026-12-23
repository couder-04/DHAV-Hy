#!/usr/bin/env python3
"""Does the policy follow sideways and turning commands? Prints measured against commanded, repo-like physics, last 5 s of 14 s."""
import argparse, json, math
import mujoco
import numpy as np
import gauntlet as G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True); ap.add_argument("--deploy", required=True); ap.add_argument("--name", default="")
    ap.add_argument("--vx", type=float, required=True); ap.add_argument("--vy", type=float, default=0.0); ap.add_argument("--wz", type=float, default=0.0)
    ap.add_argument("--video", default=None)
    a = ap.parse_args()
    tr = []
    orig = mujoco.mj_step
    def step(m, d):
        orig(m, d)
        if d.time * 500 % 10 < 1:
            w, x, y, z = d.qpos[3:7]
            yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            c, s = math.cos(yaw), math.sin(yaw)
            tr.append((d.time, c * d.qvel[0] + s * d.qvel[1], -s * d.qvel[0] + c * d.qvel[1], d.qvel[5], yaw))
    mujoco.mj_step = step
    sc = dict(name="steer", kind="track", cmd=(a.vx, a.vy, a.wz), t_max=14.0)
    if a.video:
        sc["video"] = a.video
    r = G.rollout((a.policy, a.deploy, sc))
    t = np.array(tr); tail = t[t[:, 0] >= t[-1, 0] - 5.0] if len(t) else t
    print(json.dumps(dict(name=a.name, cmd=[a.vx, a.vy, a.wz], fell=bool(r["fell"]), fell_t=(r["fell"] or {}).get("t"), vx=round(float(tail[:, 1].mean()), 2), vy=round(float(tail[:, 2].mean()), 2), wz=round(float(tail[:, 3].mean()), 2), tilt=r["max_tilt"], self_s=r["self_contact_s"])), flush=True)


if __name__ == "__main__":
    main()
