#!/usr/bin/env python
"""Drive a policy through a scene with the organisers' eval harness (same rollout as eval.sh) and render a video.
  render_course.py <policy.pt> <scene.xml> <vx> <seconds> <out.mp4> [--label TEXT]
Prints progress, height gained and falls; writes an mp4 with a chase camera."""
import os, sys, argparse
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
os.environ.setdefault('MUJOCO_GL', 'egl')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fast_aux.paths import SIM_REPO as D, eval_module_name
sys.path.insert(0, str(D / 'scripts'))
import importlib
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('policy'); ap.add_argument('scene'); ap.add_argument('vx', type=float)
ap.add_argument('seconds', type=float); ap.add_argument('out'); ap.add_argument('--label', default='')
ap.add_argument('--slow-at', type=float, default=None, help='driver eases the stick to --slow-vx once past this x (m)')
ap.add_argument('--slow-vx', type=float, default=2.0)
a = ap.parse_args()
pol, scene, out = str(Path(a.policy).resolve()), str(Path(a.scene).resolve()), str(Path(a.out).resolve())
os.chdir(D)
E = importlib.import_module(eval_module_name())
import mujoco, imageio
from _actuator import add_actuator_args
p = argparse.ArgumentParser(); add_actuator_args(p)
rt = E.build_runtime('p', pol, None, False, None, height_min=E.HEIGHT_MIN, actuator_args=p.parse_args([])); rt.spawn_yaw = 0.0
m = E.load_model(scene, 0.0, 0.10)
d = mujoco.MjData(m); idx = E.index_model(m)
cmd = np.array([a.vx, 0.0, 0.0], dtype=np.float32)
frames_q = []
pol0 = rt.policy
class Rec:
    def __call__(self, o):
        frames_q.append(d.qpos.copy())
        if a.slow_at is not None and d.qpos[0] > a.slow_at:
            cmd[0] = a.slow_vx  # the driver's stick, not the policy
        return pol0(o)
rt.policy = Rec()
log = E.rollout(m, d, rt, idx, cmd, a.seconds)
t = log['t']; x = log['px']; fell = bool((log['gz'] > -0.5).any())
z = np.array([q[2] for q in frames_q])
print(f"course run: {len(frames_q)} control steps, x {x[0]:.2f} -> {x[-1]:.2f} m, base height {z[0]:.2f} -> {z[-1]:.2f} m "
      f"(gain {z[-1] - z[0]:.2f} m), max x {np.max(x):.2f} m, fell {fell}")
# progress over time, every 2 s
for k in range(0, len(t), 100):
    print(f"  t {t[k]:5.1f} s  x {x[k]:6.2f} m  height {z[min(k, len(z) - 1)]:.2f} m")
# render at 25 fps (every second 50 Hz control step) with a chase camera
r = mujoco.Renderer(m, width=640, height=360)
cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.distance, cam.elevation, cam.azimuth = 3.2, -18.0, 120.0
dd = mujoco.MjData(m); frames = []
look = None
for q in frames_q[::2]:
    dd.qpos[:] = q; mujoco.mj_forward(m, dd)
    target = dd.qpos[:3].copy()
    look = target if look is None else 0.85 * look + 0.15 * target
    cam.lookat[:] = look
    r.update_scene(dd, camera=cam); frames.append(r.render())
imageio.mimwrite(out, frames, fps=25)
print("wrote", out, len(frames), "frames")
