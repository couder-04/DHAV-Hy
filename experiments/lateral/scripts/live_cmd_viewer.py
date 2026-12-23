#!/usr/bin/env python3
"""Live MuJoCo viewer for a TorchScript DHAV-1W policy with keyboard velocity commands.

    python scripts/live_cmd_viewer.py [--policy autoloop/export_auto8_it1200_r0/final.pt]

Keys (click the viewer window first):
    UP / DOWN       forward / backward  vx +- 0.25 m/s
    LEFT / RIGHT    lateral vy +- 0.25 m/s   (LEFT = +vy, body frame)
    , / .           yaw rate wz +- 0.25 rad/s  ( , = +wz = turn left )
    BACKSPACE       zero all commands
"""
import argparse, sys, threading, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

ap = argparse.ArgumentParser()
ap.add_argument("--policy", default=str(ROOT / "autoloop/export_auto8_it1200_r0/final.pt"))
ap.add_argument("--step", type=float, default=0.25)
ap.add_argument("--minutes", type=float, default=60.0)
args = ap.parse_args()

import mujoco
from mujoco import viewer as mjv
import eval_policy_dhav1w as E
import sweep_robustness as SR

rt = E.build_runtime(args.policy, args.policy, None, False, cmd_pose=None,
                     actuator_args=SimpleNamespace(actuator_model="p50", actuator_report=False))
rt.spawn_yaw = 0.0
model = SR._make_model()
data = mujoco.MjData(model)
idx = E.index_model(model)

cmd = np.zeros(3, dtype=np.float32)   # rollout() uses this very array (np.asarray keeps it) -> live edits work
LIM = np.array([3.5, 1.0, 1.5], dtype=np.float32)   # keep inside the trained/declared range
S = args.step

def key_cb(k):
    if k == 265: cmd[0] += S
    elif k == 264: cmd[0] -= S
    elif k == 263: cmd[1] += S
    elif k == 262: cmd[1] -= S
    elif k == 44: cmd[2] += S
    elif k == 46: cmd[2] -= S
    elif k == 259: cmd[:] = 0
    else: return
    np.clip(cmd, -LIM, LIM, out=cmd)
    cmd[np.abs(cmd) < 1e-6] = 0.0
    print(f"cmd vx={cmd[0]:+.2f}  vy={cmd[1]:+.2f}  wz={cmd[2]:+.2f}", flush=True)

v = mjv.launch_passive(model, data, key_callback=key_cb)
E._setup_viewer_cam(v, model, idx.base_id)
print(__doc__)
E.rollout(model, data, rt, idx, cmd, args.minutes * 60.0, viewer=v)
v.close()
