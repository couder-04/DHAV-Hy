#!/usr/bin/env python
"""One rollout through the organisers' eval code, with a printed time series.
  evalts.py <policy.pt> <terrain token> <vx> [duration] [--every 0.25]"""
import os, sys, argparse
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fast_aux.paths import SIM_REPO as D, eval_module_name
sys.path.insert(0, str(D / 'scripts'))
import numpy as np
import torch
ap = argparse.ArgumentParser(); ap.add_argument('pol'); ap.add_argument('terrain'); ap.add_argument('vx', type=float); ap.add_argument('dur', type=float, nargs='?', default=8.0)
ap.add_argument('--every', type=float, default=0.25); ap.add_argument('--vy', type=float, default=0.); ap.add_argument('--wz', type=float, default=0.); ap.add_argument('--payload', type=float, default=0.)
ap.add_argument('--save', default=''); ap.add_argument('--bars', default='', help='x,depth,height;... full-width boxes added to the scene')
a = ap.parse_args()
pol = str(Path(a.pol).resolve()); os.chdir(D)
import importlib, mujoco
E = importlib.import_module(eval_module_name())
from _actuator import add_actuator_args
p = argparse.ArgumentParser(); add_actuator_args(p); aa = p.parse_args([])
rt = E.build_runtime('p', pol, None, False, None, height_min=E.HEIGHT_MIN, actuator_args=aa)
rt.spawn_yaw = float(-np.arctan2(a.vy, a.vx)) if (abs(a.vx) > 1e-9 or abs(a.vy) > 1e-9) else 0.0     # same auto-orientation as the eval script
path = E.scenebuild.resolve_scene(a.terrain)
m = E.load_model(str(path), a.payload, .10)
if a.bars:
    sp = mujoco.MjSpec.from_file(str(path))
    for i, b in enumerate(a.bars.split(';')):
        x, dp, h = (float(v) for v in b.split(','))
        g = sp.worldbody.add_geom(); g.name = f'bar{i}'; g.type = mujoco.mjtGeom.mjGEOM_BOX; g.size = [dp / 2, 3.0, h / 2]; g.pos = [x + dp / 2, 0, h / 2]
    m = sp.compile()
d = mujoco.MjData(m); idx = E.index_model(m); pr = E.ContactProbe(m, E.drv.FOOT_GEOM_NAMES, None)
if os.environ.get('DBG'):
    pol0 = rt.policy; L = []
    class Wp:
        def __call__(self, o):
            a = pol0(o); L.append((float(pol0.en[0]), float(pol0.ab), float(pol0.fm[0]), float(pol0.al[0]), float(pol0.vh[0]), float(pol0.cm), float(pol0.stall), float(pol0.flat), float(pol0.svh), float(pol0.vh), float(pol0.al), float(pol0.fm), float(getattr(pol0, 'ldf', torch.zeros(1))), float(getattr(pol0, 'lp', torch.zeros(1))), float(pol0.cpsi), float(np.arctan2(2*(d.qpos[3]*d.qpos[6]+d.qpos[4]*d.qpos[5]),1-2*(d.qpos[5]**2+d.qpos[6]**2))), float(d.qpos[1]), float(d.qpos[0])))
            return a
    rt.policy = Wp()
log = E.rollout(m, d, rt, idx, (a.vx, a.vy, a.wz), a.dur, probe=pr)
t = log['t']; st = max(1, int(a.every / .02))
for i in range(0, len(t), st):
    pit = np.degrees(np.arcsin(np.clip(log['gx'][i], -1, 1)))
    print(f"t {t[i]:5.2f} x {log['px'][i]:6.2f} y {log['py'][i]:5.2f} z {log['pz'][i]:5.2f} vx {log['vx'][i]:5.2f} wz {log['yaw'][i]:5.2f} pitch {pit:6.1f} gz {log['gz'][i]:5.2f}")
if os.environ.get('DBG'):
    for i in range(0, len(L), 12): print(i * .02, ['%.2f' % v for v in L[i]])
if a.save: np.savez(a.save, **{k: v for k, v in log.items() if isinstance(v, np.ndarray)})
s = E.summarize(log, (a.vx, a.vy, a.wz), idx.mass, idx.wheel_radius, rt.policy_dt, 2.5, 0.0)
print('summary vx_mean %.2f progress %.2f ascent %.2f alive %.2f fell %s' % (s['vx_mean'], s['progress_m'], s['ascent_m'], s['alive_frac'], s['fell']))
