#!/usr/bin/env python
"""Full stick then stick released, with a payload offset, through the organisers' eval code.
  stoptest.py <policy.pt> <payload kg> <payload x offset m> [go seconds] [stop seconds]"""
import os, sys, argparse
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fast_aux.paths import SIM_REPO as D, eval_module_name
sys.path.insert(0, str(D / 'scripts'))
import numpy as np
pol, kg, dx = str(Path(sys.argv[1]).resolve()), float(sys.argv[2]), float(sys.argv[3])
go = float(sys.argv[4]) if len(sys.argv) > 4 else 9.0; st = float(sys.argv[5]) if len(sys.argv) > 5 else 6.0
os.chdir(D)
import importlib, mujoco
E = importlib.import_module(eval_module_name())
from _actuator import add_actuator_args
p = argparse.ArgumentParser(); add_actuator_args(p)
rt = E.build_runtime('p', pol, None, False, None, height_min=E.HEIGHT_MIN, actuator_args=p.parse_args([])); rt.spawn_yaw = 0.0
sp = mujoco.MjSpec.from_file(str(next(D.glob('**/xmls/scene_flat.xml'))))
if kg:
    b = sp.body('base').add_body(name='load', pos=[dx, 0.0, 0.10]); g = b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[.1, .08, .05], contype=0, conaffinity=0); g.mass = kg
m = sp.compile(); d = mujoco.MjData(m); idx = E.index_model(m); pr = E.ContactProbe(m, E.drv.FOOT_GEOM_NAMES, None)
cmd = np.array([8., 0., 0.], dtype=np.float32); pol0 = rt.policy; n = [0]
class Wp:
    def __call__(self, o):
        n[0] += 1
        if n[0] > int(go / .02): cmd[0] = 0.0
        return pol0(o)
rt.policy = Wp()
log = E.rollout(m, d, rt, idx, cmd, go + st, probe=pr)
t = log['t']; v = log['vx']; x = log['px']; pit = np.degrees(np.arcsin(np.clip(log['gx'], -1, 1)))
i0 = np.searchsorted(t, go)
stop = np.where((t > go) & (np.abs(v) < 0.3))[0]
fell = (log['gz'] > -.5).any()
print(f"payload {kg} kg at x {dx:+.2f}: speed at release {v[i0]:.2f}, pitch at release {pit[i0]:.1f} deg, "
      f"{'stopped' if len(stop) else 'NOT STOPPED'} after {((t[stop[0]] - go) if len(stop) else float('nan')):.2f} s and {((x[stop[0]] - x[i0]) if len(stop) else x[-1] - x[i0]):.1f} m, max pitch after release {pit[i0:].max():.1f} deg, fell {fell}")
