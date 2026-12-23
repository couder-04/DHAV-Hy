#!/usr/bin/env python3
"""Gait analysis of an RMA7 checkpoint: wheel contact timing -> duty, flight fraction, leg phase lags, gait class."""
import argparse, sys
from pathlib import Path
import numpy as np, torch
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root))
import mjlab.tasks, xterra_loco.mjlab.tasks, rma6.task_rma7, rma6.task_rma8  # noqa
from dataclasses import asdict
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", required=True); ap.add_argument("--speeds", default="3,4,5,6")
ap.add_argument("--task", default="xTerra-Mjlab-Velocity-RMA7-Dhav1w"); ap.add_argument("--steps", type=int, default=500)
ap.add_argument("--device", default="cuda:0"); ap.add_argument("--num-envs", type=int, default=16)
a = ap.parse_args(); dev = a.device
cfg = load_env_cfg(a.task, play=True); cfg.scene.num_envs = a.num_envs
env = ManagerBasedRlEnv(cfg=cfg, device=dev, render_mode=None)
ac = load_rl_cfg(a.task); w = RslRlVecEnvWrapper(env, clip_actions=ac.clip_actions)
runner = load_runner_cls(a.task)(w, asdict(ac), device=dev)
runner.load(a.checkpoint, load_cfg={"actor": True}, strict=True, map_location=dev)
pol = runner.get_inference_policy(device=dev)
cmd = env.command_manager.get_term("twist"); robot = env.scene["robot"]; sens = env.scene["wheels_ground_contact"]
LEG = ["FL", "FR", "RL", "RR"]
def lagfrac(x, y, f):  # phase lag of y vs x as fraction of cycle (via cross-correlation at dominant period)
    T = max(2, int(round(50.0 / f))); best = (-9, 0)
    for L in range(T):
        c = np.corrcoef(x[: len(x) - T], np.roll(y, -L)[: len(x) - T])[0, 1] if x.std() > 0 and y.std() > 0 else 0
        if c > best[0]: best = (c, L)
    return best[1] / T
for v in [float(s) for s in a.speeds.split(",")]:
    env.reset(); rec = []; vxs = []
    for t in range(150 + a.steps):
        cmd.vel_command_b[:, 0] = v; cmd.vel_command_b[:, 1:] = 0.0; cmd.is_standing_env[:] = False
        with torch.no_grad(): act = pol(w.get_observations())
        w.step(act)
        if t >= 150:
            c = sens.data.found if hasattr(sens.data, "found") else (sens.data.force.norm(dim=-1) > 1.0)
            rec.append((c.reshape(a.num_envs, -1)[:, :4] > 0).float().cpu().numpy()); vxs.append(robot.data.root_link_lin_vel_b[:, 0].cpu().numpy())
    C = np.stack(rec, 1)  # env, time, leg
    good = [e for e in range(a.num_envs) if C[e].mean() > 0]
    duty = C.mean((0, 1)); nstance = C.sum(2); flight = (nstance == 0).mean(); two = (nstance == 2).mean(); three4 = (nstance >= 3).mean()
    def corr(i, j):
        r = [np.corrcoef(C[e, :, i], C[e, :, j])[0, 1] for e in good if C[e, :, i].std() > 0 and C[e, :, j].std() > 0]
        return float(np.mean(r)) if r else float("nan")
    fl = C[:, :, 0]; fs = []
    for e in good:
        if fl[e].std() > 0:
            sp = np.abs(np.fft.rfft(fl[e] - fl[e].mean())); fr = np.fft.rfftfreq(fl.shape[1], 0.02); fs.append(fr[1:][sp[1:].argmax()])
    f = float(np.median(fs)) if fs else 0.0
    lags = [np.mean([lagfrac(C[e, :, 0], C[e, :, j], f) for e in good if C[e, :, 0].std() > 0 and C[e, :, j].std() > 0] or [np.nan]) for j in range(4)] if f > 0.3 else [np.nan] * 4
    d, p = (corr(0, 3) + corr(1, 2)) / 2, (corr(0, 1) + corr(2, 3)) / 2
    kind = "trot-like (diagonals in phase)" if d > 0.5 and p < 0.2 else "bound/pronk-like (lateral pairs in phase)" if p > 0.5 else "pace/other"
    print(f"cmd {v}: vx={np.mean(vxs):.2f} gait_freq={f:.2f}Hz duty(FL,FR,RL,RR)={np.round(duty,2)} flight={flight:.2f} 2-stance={two:.2f} 3+stance={three4:.2f}")
    print(f"        corr diag(FL-RR,FR-RL)={d:.2f} lateral(FL-FR,RL-RR)={p:.2f} front-rear(FL-RL)={corr(0,2):.2f}; lag/cycle vs FL={np.round(lags,2)} -> {kind}")
