"""Run drive_world.py's tracks headless with its driver model, logging stair-mode switches.
usage: world_probe.py POLICY TRACK VX SECONDS"""
import sys, numpy as np
pol, trk, vx, secs = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
src = open("scripts/drive_world.py").read().split("\nif a.test:")[0]
sys.argv = ["drive_world.py", "--policy", pol, "--js", "/nonexistent", "--test", "--track", str(trk)]
g = {"__name__": "dw", "__file__": "scripts/drive_world.py"}; exec(compile(src, "drive_world.py", "exec"), g)
orgsim, mujoco, S, TRACKS, FINISH = g["orgsim"], g["mujoco"], g["S"], g["TRACKS"], g["FINISH"]
model, data, rt, idx, QA, LO, HI = g["model"], g["data"], g["rt"], g["idx"], g["QA"], g["LO"], g["HI"]
every = g["every"]; key_cmd = g["key_cmd"]
if hasattr(rt.policy, "reset"): rt.policy.reset()
S["tele"] = trk; seen = {"sw": [], "maxcu": 0.0}; last = [0.0]
def on_step(mod, dat, n=[0]):
    n[0] += 1
    if n[0] % every: return True
    g["tick"](dat, None)
    q = dat.qpos[QA + 3:QA + 7]; yaw = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
    off = dat.qpos[QA + 1] - TRACKS[trk][1]
    wz = float(np.clip(-1.5 * (yaw + np.arctan2(off, 3.0)), LO[2], HI[2]))
    key_cmd[:] = (vx, 0, wz) if dat.time > 1.0 else 0
    x = dat.qpos[QA]; seen["x"] = x
    m = float(getattr(rt.policy, "smode", np.zeros(1))[0]) if hasattr(rt.policy, "smode") else 0.0
    if hasattr(rt.policy, "c_up"): seen["maxcu"] = max(seen["maxcu"], float(rt.policy.c_up[0]) if m < 0.5 else 0.0)
    if m != last[0]: seen["sw"].append(f"{'ON' if m > 0.5 else 'OFF'}@{dat.time:.1f}s x={x:.1f} z={dat.qpos[QA+2]:.2f}"); last[0] = m
    if S["fell"] and "fall" not in seen: seen["fall"] = f"t={dat.time:.1f} x={x:.1f}"; return False
    if x >= FINISH[trk] and "fin" not in seen: seen["fin"] = dat.time; return False
    return True
cmd_fn = g["cmd_fn"]
orgsim.rollout(model, data, rt, idx, [(secs, 0, 0)], cmd_fn=cmd_fn, on_step=on_step, log=False)
print(f"track {trk} {TRACKS[trk][0]:12s} vx={vx} end x={seen['x']:.1f}/{FINISH[trk]:.1f} finish={seen.get('fin','-')} "
      f"fall={seen.get('fall','no')} max pre-entry count={seen['maxcu']:.0f} switches: {' '.join(seen['sw'][:14])}"
      + (f" ...(+{len(seen['sw'])-14})" if len(seen['sw']) > 14 else ""), flush=True)
