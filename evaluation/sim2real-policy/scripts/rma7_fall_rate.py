#!/usr/bin/env python3
"""True fall/termination rate (excludes time-outs) per command for an RMA7 checkpoint, local GPU."""
import argparse, sys
from pathlib import Path
import torch
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root))
import mjlab.tasks, xterra_loco.mjlab.tasks, rma6.task_rma7, rma6.task_rma8  # noqa
from dataclasses import asdict
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", required=True); ap.add_argument("--cmds", default=None); ap.add_argument("--speeds", default="1,2,3,4,5,6")
ap.add_argument("--task", default="xTerra-Mjlab-Velocity-RMA7-Dhav1w"); ap.add_argument("--steps", type=int, default=750)
ap.add_argument("--num-envs", type=int, default=64); ap.add_argument("--device", default="cuda:0")
a = ap.parse_args(); dev = a.device
cfg = load_env_cfg(a.task, play=True); cfg.scene.num_envs = a.num_envs
env = ManagerBasedRlEnv(cfg=cfg, device=dev, render_mode=None)
ac = load_rl_cfg(a.task); w = RslRlVecEnvWrapper(env, clip_actions=ac.clip_actions)
runner = load_runner_cls(a.task)(w, asdict(ac), device=dev)
runner.load(a.checkpoint, load_cfg={"actor": True}, strict=True, map_location=dev)
pol = runner.get_inference_policy(device=dev)
cmd = env.command_manager.get_term("twist")
print(f"{'cmd':>5}{'env-seconds':>12}{'falls':>7}{'timeouts':>9}{'falls/100s':>11}{'mean vx':>9}")
cl = [tuple(float(z) for z in c.split(",")) for c in a.cmds.split(";")] if a.cmds else [(float(s), 0.0, 0.0) for s in a.speeds.split(",")]
for v, vy_c, wz_c in cl:
    env.reset(); falls = tos = 0; vx = []
    for t in range(a.steps):
        cmd.vel_command_b[:, 0] = v; cmd.vel_command_b[:, 1] = vy_c; cmd.vel_command_b[:, 2] = wz_c; cmd.is_standing_env[:] = False
        with torch.no_grad(): act = pol(w.get_observations())
        _, _, done, info = w.step(act)
        to = info.get("time_outs", torch.zeros_like(done)).bool(); d = done.bool()
        falls += int((d & ~to).sum()); tos += int((d & to).sum())
        if t > 100: vx.append(env.scene["robot"].data.root_link_lin_vel_b[:, 0].mean().item())
    secs = a.steps * 0.02 * a.num_envs
    print(f"{v:>5.1f},{vy_c:>4.1f},{wz_c:>4.1f}{secs:>12.0f}{falls:>7d}{tos:>9d}{100*falls/secs:>11.2f}{sum(vx)/len(vx):>9.2f}")
