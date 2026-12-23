#!/usr/bin/env python3
"""Open-loop gait search in the RMA6 action term (zero residuals), one param set per env, local GPU."""
import argparse, itertools, sys
from pathlib import Path
import torch
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root))
import mjlab.tasks, xterra_loco.mjlab.tasks, rma6.task_action  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

ap = argparse.ArgumentParser()
ap.add_argument("--speeds", default="3.5,5.0"); ap.add_argument("--device", default="cuda:0")
ap.add_argument("--steps", type=int, default=300); ap.add_argument("--settle", type=int, default=150)
ap.add_argument("--top", type=int, default=8)
a = ap.parse_args(); dev = a.device
grid = list(itertools.product([2.5, 3.5, 4.5, 5.5], [0.35, 0.45, 0.55], [0.05, 0.10], [1.0, 1.5], [0, 1]))
N = len(grid)
cfg = load_env_cfg("xTerra-Mjlab-Velocity-RMA6-Action-Dhav1w", play=True); cfg.scene.num_envs = N
env = ManagerBasedRlEnv(cfg=cfg, device=dev, render_mode=None)
term = env.action_manager.get_term("RMA6"); robot = env.scene["robot"]; cmd = env.command_manager.get_term("twist")
T = lambda i: torch.tensor([g[i] for g in grid], device=dev, dtype=torch.float32)
term.ovr = {"f": T(0), "duty": T(1), "hsw": T(2), "dxs": T(3), "gallop": T(4), "gate": torch.ones(N, device=dev)}
names = list(robot.joint_names)
tmax = torch.tensor([80. if "calf" in n else 14. if "wheel" in n else 40. for n in names], device=dev)
wnl = torch.tensor([9.51575 if "calf" in n else 45. if "wheel" in n else 19.0315 for n in names], device=dev)
for v in [float(x) for x in a.speeds.split(",")]:
    env.reset(); act = torch.zeros(N, env.action_manager.total_action_dim, device=dev)
    fell = torch.zeros(N, dtype=torch.bool, device=dev); vx = torch.zeros(N, device=dev); vy = vx.clone(); over = vx.clone(); n = 0
    for t in range(a.steps):
        cmd.vel_command_b[:, 0] = v; cmd.vel_command_b[:, 1:] = 0.0; cmd.is_standing_env[:] = False
        env.step(act)
        if t > 20: fell |= env.episode_length_buf < 3
        if t >= a.settle:
            n += 1; vx += robot.data.root_link_lin_vel_b[:, 0]; vy += robot.data.root_link_lin_vel_b[:, 1].abs()
            tq = robot.data.qfrc_actuator[:, -16:].abs()
            av = tmax * (1 - robot.data.joint_vel.abs() / wnl).clamp(min=0) + 1e-6
            over += (tq > 0.8 * av).any(1).float()
    vx /= n; vy /= n; over /= n
    print(f"\n== cmd {v}: no-fall {int((~fell).sum())}/{N}; top by vx among no-fall (f,duty,hsw,dxs,gallop | vx |vy| tq>80%)")
    sc = torch.where(fell, torch.full_like(vx, -9.0), vx)
    for i in sc.argsort(descending=True)[: a.top].tolist():
        print(f"  {grid[i]} | {vx[i]:.2f} {vy[i]:.2f} {over[i]:.2f} {'FELL' if fell[i] else ''}")
