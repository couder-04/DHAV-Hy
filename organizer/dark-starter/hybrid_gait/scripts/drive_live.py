"""Drive a policy live with the keyboard in the organisers' physics (copykit.orgsim), real time, MuJoCo viewer.

    python scripts/drive_live.py --policy candidates/F3v9_lat/final.pt

Click the viewer window first. Each key press changes the command by one step and it stays until you change it.
Only arrow / editing / punctuation keys are used, because the viewer uses letter keys for its own toggles.
    UP / DOWN      forward / back       vx  +- 0.5 m/s   (0 .. 7)
    LEFT / RIGHT   strafe left / right  vy  +- 0.25 m/s  (left = +vy)
    , / .          turn left / right    wz  +- 0.25 rad/s
    DELETE         zero sideways and turn only (keep vx)
    BACKSPACE      full stop (all zero)
    HOME           reset the robot to the start (policy state is kept, like the organisers' runs)
The command is limited to the policy's declared range from deploy.yaml (vy and wz +-0.5 for the current file).
"""
import argparse, sys, time, threading
import numpy as np, yaml
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--policy", required=True)
ap.add_argument("--minutes", type=float, default=30.0)
ap.add_argument("--test", action="store_true", help="no viewer: 4 s strafe smoke test, prints the result")
a = ap.parse_args()

from copykit import orgsim
import mujoco
tw = yaml.safe_load(open(Path(a.policy).parent / "deploy.yaml"))["twist_command"]
LO = np.array([tw["lin_vel_x"][0], tw["lin_vel_y"][0], tw["ang_vel_z"][0]], dtype=float)
HI = np.array([tw["lin_vel_x"][1], tw["lin_vel_y"][1], tw["ang_vel_z"][1]], dtype=float)
STEP = {265: (0, .5), 264: (0, -.5), 263: (1, .25), 262: (1, -.25), 44: (2, .25), 46: (2, -.25)}   # GLFW key codes

rt = orgsim.load_policy(a.policy)
m = orgsim._mods(); E = m["E"]
model = orgsim.build_model(); data = mujoco.MjData(model); idx = E.index_model(model)
cmd = np.zeros(3); flags = {"reset": False}

def show():
    print(f"cmd  vx {cmd[0]:+.2f} m/s   vy {cmd[1]:+.2f} m/s   wz {cmd[2]:+.2f} rad/s", flush=True)

def key_cb(k):
    if k in STEP:
        i, d = STEP[k]; cmd[i] += d
    elif k == 261: cmd[1] = cmd[2] = 0.0          # DELETE
    elif k == 259: cmd[:] = 0.0                   # BACKSPACE
    elif k == 268: flags["reset"] = True; return  # HOME
    else: return
    np.clip(cmd, LO, HI, out=cmd); cmd[np.abs(cmd) < 1e-9] = 0.0; show()

if a.test:
    cmd[:] = (0.0, 0.5, 0.0)
    log = orgsim.rollout(model, data, rt, idx, [(4.0, 0, 0)], cmd_fn=lambda t, p, y: (0, 0, 0) if t < 1 else tuple(cmd))
    v = np.asarray(log.steps["true_lin_vel_b"]); t = np.asarray(log.steps["t"])
    print("test strafe vy cmd 0.5 -> measured vy %.2f m/s" % v[t > 2.5, 1].mean()); sys.exit()

from mujoco import viewer as mjv
v = mjv.launch_passive(model, data, key_callback=key_cb)
v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING; v.cam.trackbodyid = idx.base_id; v.cam.distance = 3.0
print(__doc__); show()
sim_dt = model.opt.timestep; t0 = [time.perf_counter(), 0.0]; n = [0]

def on_step(mod, dat):
    n[0] += 1
    if flags["reset"]: return False
    if n[0] % max(1, int(0.02 / sim_dt)) == 0:          # 50 Hz display, paced to wall clock
        v.sync()
        lag = dat.time - (time.perf_counter() - t0[0]) - t0[1]
        if lag > 0: time.sleep(lag)
    return v.is_running()

while v.is_running():
    flags["reset"] = False; t0[0] = time.perf_counter(); t0[1] = 0.0
    orgsim.rollout(model, data, rt, idx, [(a.minutes * 60, 0, 0)], cmd_fn=lambda t, p, y: tuple(cmd),
                   on_step=on_step, log=False)
v.close()
