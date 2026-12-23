#!/usr/bin/env python3
"""RMA6 gait lab: zero-residual action term, pinned command, local GPU.
Reports mean vx, lateral/yaw drift, falls and torque>80%-of-available share per command."""
import argparse, sys
from pathlib import Path
import torch
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root))
import mjlab.tasks  # noqa: F401
import xterra_loco.mjlab.tasks  # noqa: F401
import rma6.task_action, rma6.task_rma7, rma6.task_rma8  # noqa: F401
import rma6.action_term as at
from mjlab.envs import ManagerBasedRlEnv
from dataclasses import asdict
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="xTerra-Mjlab-Velocity-RMA6-Action-Dhav1w")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num-envs", type=int, default=32)
    ap.add_argument("--settle", type=int, default=150)
    ap.add_argument("--measure", type=int, default=150)
    ap.add_argument("--speeds", default="1,2,3,4,5,6")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--wcap", type=float, default=None)
    a = ap.parse_args()
    if a.wcap is not None: at.W_CAP = a.wcap
    dev = a.device
    cfg = load_env_cfg(a.task, play=True); cfg.scene.num_envs = a.num_envs
    env = ManagerBasedRlEnv(cfg=cfg, device=dev, render_mode=None)
    policy = None
    if a.checkpoint:
        agent_cfg = load_rl_cfg(a.task); wenv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = load_runner_cls(a.task)(wenv, asdict(agent_cfg), device=dev)
        runner.load(a.checkpoint, load_cfg={"actor": True}, strict=True, map_location=dev)
        policy = runner.get_inference_policy(device=dev)
    robot = env.scene["robot"]; cmd = env.command_manager.get_term("twist")
    names = list(robot.joint_names)
    tmax = torch.tensor([80. if "calf" in n else 14. if "wheel" in n else 40. for n in names], device=dev)
    wnl = torch.tensor([9.51575 if "calf" in n else 45. if "wheel" in n else 19.0315 for n in names], device=dev)
    print(f"{'cmd':>5}{'vx':>7}{'|vy|':>7}{'wz':>7}{'fell':>6}{'tq>80%':>8}{'worst':>16}")
    for v in [float(x) for x in a.speeds.split(",")]:
        env.reset()
        act = torch.zeros(a.num_envs, env.action_manager.total_action_dim, device=dev)
        vxs, vys, wzs, over = [], [], [], []; fell = 0
        for t in range(a.settle + a.measure):
            cmd.vel_command_b[:, 0] = v; cmd.vel_command_b[:, 1:] = 0.0
            cmd.is_standing_env[:] = False
            if policy is not None:
                with torch.no_grad(): act = policy(wenv.get_observations())
                wenv.step(act)
            else:
                env.step(act)
            if t >= a.settle:
                young = env.episode_length_buf < 10; fell += int(young.sum()); ok = ~young
                vxs.append(robot.data.root_link_lin_vel_b[ok, 0]); vys.append(robot.data.root_link_lin_vel_b[ok, 1].abs())
                wzs.append(robot.data.root_link_ang_vel_b[ok, 2])
                tq = robot.data.qfrc_actuator[ok][:, -len(names):].abs()
                av = tmax * (1 - robot.data.joint_vel[ok].abs() / wnl).clamp(min=0) + 1e-6
                over.append((tq / (0.8 * av)).clamp(max=5.0))
        X = torch.cat(vxs); O = torch.cat(over)
        frac = (O > 1).float().mean(0); j = int(frac.argmax())
        print(f"{v:>5.1f}{X.mean():>7.2f}{torch.cat(vys).mean():>7.2f}{torch.cat(wzs).mean():>7.2f}"
              f"{fell:>6d}{(O>1).any(1).float().mean():>8.3f}{names[j]:>16}")
if __name__ == "__main__":
    main()
