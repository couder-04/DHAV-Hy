"""Headless checks for the interactive tester (no GUI needed).

    python check.py --policy ../release/stageA/final.pt

1. arena compiles, the robot mass is the official 22.914 kg
2. flat-lane speed at vx = 1, 2, 3 m/s (compare with the official evaluator's vx_mean)
3. every lane: 8 s at 1.5 m/s does not crash the simulator (prints fell / distance)
4. a 250 N lateral push at 2 m/s, and the real-time factor of the simulation
"""

from __future__ import annotations

import argparse
import time

import mujoco
import numpy as np

from arena import LANES, SPAWN_X, build_arena
from controller import PolicyController


def rollout(arena, ctl, data, lane, cmd, seconds, push=None):
    ctl.spawn(data, SPAWN_X, LANES[lane])
    ctl.cmd = np.array(cmd, dtype=float)
    m = arena.model
    n = int(seconds / m.opt.timestep)
    vx, fell = [], False
    push_steps = 0
    for i in range(n):
        if i % ctl.decimation == 0:
            rot, _, lin = ctl.base_state(data)
            if data.time >= 2.5:
                vx.append(lin[0])
            if rot[2, 2] < np.cos(np.radians(70)):
                fell = True
                break
            ctl.policy_tick(data)
        if push is not None and abs(data.time - push[0]) < 1e-9 + m.opt.timestep / 2:
            push_steps = int(0.1 / m.opt.timestep)
        if push_steps > 0:
            rot = ctl.base_state(data)[0]
            data.xfrc_applied[ctl.base_id, :3] = rot @ np.array([0.0, push[1], 0.0])
            push_steps -= 1
        else:
            data.xfrc_applied[ctl.base_id, :3] = 0.0
        ctl.apply_torques(data)
        mujoco.mj_step(m, data)
    dist = data.qpos[0] - SPAWN_X
    return (float(np.mean(vx)) if vx else float("nan")), fell, float(dist)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="../release/stageA/final.pt")
    args = ap.parse_args()

    arena = build_arena()
    data = mujoco.MjData(arena.model)
    ctl = PolicyController(arena.model, args.policy)
    robot_mass = float(arena.model.body_subtreemass[ctl.base_id])
    print(f"[1] arena ok: robot mass {robot_mass:.3f} kg, dt {arena.model.opt.timestep}, decimation {ctl.decimation}")
    assert abs(robot_mass - 22.914) < 0.01

    print("[2] flat lane, 8 s, vx_mean over t >= 2.5 s (compare with official eval):")
    for v in (1.0, 2.0, 3.0):
        t0 = time.time()
        vm, fell, dist = rollout(arena, ctl, data, "flat", [v, 0, 0], 8.0)
        print(f"    cmd {v:.1f} -> vx_mean {vm:.3f}  fell {fell}  ({8.0 / (time.time() - t0):.2f}x real time)")

    print("[3] every lane, 8 s at 1.5 m/s:")
    for lane in LANES:
        vm, fell, dist = rollout(arena, ctl, data, lane, [1.5, 0, 0], 8.0)
        print(f"    {lane:6s} vx_mean {vm:.2f}  fell {fell}  distance {dist:.1f} m")

    vm, fell, dist = rollout(arena, ctl, data, "flat", [2.0, 0, 0], 8.0, push=(4.0, 250.0))
    print(f"[4] 250 N lateral push at t=4 s, 2 m/s: fell {fell}, vx_mean {vm:.2f}")


if __name__ == "__main__":
    main()
