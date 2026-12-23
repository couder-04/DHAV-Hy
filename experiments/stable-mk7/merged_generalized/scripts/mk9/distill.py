"""MK9 sprint seed: distil the teammate's superspeed sprint network into the MK9 architecture (DAgger), inside MK9's MJX env.

Why: RL from the rolling MK8 policy does not discover the gallop (sprint probes 1-4, results/MK9_TRAINING_NOTES.md), but
the teacher's gallop does run in this physics (analysis/mjx_replay.py: 4.72 / 7.92 m/s vs 4.75 / 8.76 in the evaluator).
The distilled student is the warm start for MK9's sprint RL stages, which then reshape it for hardware (stance >= 60 ms,
landing force, hip near 0, torque headroom) under the MK9 randomisation.

DAgger: each iteration runs T steps on all envs; each env is driven by the teacher with probability beta (1 -> 0 over
BETA_ITERS iterations), else by the student (plus small exploration noise). The teacher labels EVERY visited state; the
student (mirror-averaged MK9 policy incl. hardware descriptor; yaw / stepping feed-forwards included) regresses on the
teacher's actions; the estimator keeps training on its supervised heads.

    MK9_CFG=../cfg/distill.json python distill.py --warm_start <MK8/MK9 checkpoint> --out ../logs/distill1 --iters 60
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import constants as C
from env import MjxEnv
from model import ActorCritic, export_policy, load_weights
from train import write_deploy

HERE = Path(__file__).resolve().parent
TEACHER = HERE.parents[1] / "hybrid_gait-main" / "superspeed" / "policies" / "sprint" / "final.pt"
TERM = (3, 3, 3, 16, 16, 16, 3)
W_ACT = torch.tensor([1.0, 1.0, 1.0, 0.05] * 4)            # wheel actions are large (velocity targets / 5): down-weighted


def teacher_input(obs: torch.Tensor) -> torch.Tensor:
    f = obs.reshape(obs.shape[0], C.HISTORY_LEN, C.ONE_STEP_OBS)[:, -6:, :]
    out, s = [], 0
    for d in TERM:
        out.append(f[:, :, s:s + d].reshape(obs.shape[0], -1))
        s += d
    return torch.cat(out, dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warm_start", required=True)
    ap.add_argument("--teacher", default=str(TEACHER))
    ap.add_argument("--out", required=True)
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--beta_iters", type=int, default=25)
    ap.add_argument("--buffer", type=int, default=400_000)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", type=float, default=0.10)
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_deploy(out)
    (out / "config.json").write_text(json.dumps({"args": vars(a), "overrides": C.OVERRIDES}, indent=1, default=str))
    env = MjxEnv(a.envs, device="cuda", seed=a.seed)
    ac = ActorCritic().to(dev)
    print("warm start:", load_weights(ac, torch.load(a.warm_start, map_location="cpu", weights_only=False)["model"]), flush=True)
    teacher = torch.jit.load(a.teacher, map_location=dev).eval()
    ac.est_grad = True                                        # v2: imitation also trains the encoder (the latent must carry gait phase)
    opt = torch.optim.Adam(list(ac.actor.parameters()) + list(ac.estimator.encoder.parameters()) + list(ac.estimator.z_head.parameters()), lr=a.lr)
    est_opt = torch.optim.Adam([p for n, p in ac.estimator.named_parameters() if not n.startswith(("encoder.", "z_head."))], lr=1e-4)
    w = W_ACT.to(dev)
    buf = {k: None for k in ("obs", "st", "act", "vel", "env")}
    n_buf = 0
    obs, _, aux = env.reset()
    t0 = time.time()
    log = open(out / "distill.csv", "w")
    log.write("iter,beta,loss,student_share,sprint_vx,sprint_cmd,fall,flight\n")
    for it in range(1, a.iters + 1):
        beta = max(0.0, 1.0 - (it - 1) / max(a.beta_iters, 1))
        rows = {k: [] for k in buf}
        n_term = n_done = 0.0
        sp = [0.0, 0.0, 0.0, 0.0]
        stud_steps = 0.0
        with torch.no_grad():
            for _ in range(a.steps):
                o = obs.float()
                st = aux["step_state"].float()
                a_t = teacher(teacher_input(o))
                a_s = ac.mean_action(o, st)
                use_t = (torch.rand(a.envs, device=dev) < beta).float().unsqueeze(1)
                act = use_t * a_t + (1.0 - use_t) * (a_s + a.noise * torch.randn_like(a_s))
                stud_steps += (1.0 - use_t).mean().item()
                rows["obs"].append(o.half())                          # fp16 storage: 1M samples fit next to the MJX env
                rows["st"].append(st)
                rows["act"].append(a_t)
                rows["vel"].append(aux["vel"].float())
                rows["env"].append(aux["env"].float())
                obs, _, aux, rew, term, trunc, met = env.step(act)
                n_term += term.float().sum().item()
                n_done += (term | trunc).float().sum().item()
                sel = (met["sprint_g"].float() > 0.5).float()
                sp[0] += (sel * met["vx"].float()).sum().item()
                sp[1] += (sel * met["cmd_vx"].float()).sum().item()
                sp[2] += sel.sum().item()
                sp[3] += (sel * met["flight"].float()).sum().item()
        for k in rows:
            x = torch.cat(rows[k], 0)
            buf[k] = x if buf[k] is None else torch.cat([buf[k], x], 0)[-a.buffer:]
        n_buf = buf["obs"].shape[0]
        losses = []
        for _ in range(a.epochs):
            perm = torch.randperm(n_buf, device=dev)
            for i in range(0, n_buf - a.batch + 1, a.batch):
                idx = perm[i:i + a.batch]
                ob = buf["obs"][idx].float()
                pred = ac.mean_action(ob, buf["st"][idx])
                loss = ((pred - buf["act"][idx]).square() * w).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
                opt.step()
                pe = ac.estimator.aux_predictions(ob)
                el = F.mse_loss(pe["vel"], buf["vel"][idx]) + 0.5 * F.mse_loss(pe["env"], buf["env"][idx])
                est_opt.zero_grad()
                el.backward()
                est_opt.step()
                losses.append(loss.item())
        row = (it, beta, float(np.mean(losses)), stud_steps / a.steps, sp[0] / max(sp[2], 1), sp[1] / max(sp[2], 1),
               n_term / max(n_done, 1), sp[3] / max(sp[2], 1))
        log.write(",".join(f"{x:.4f}" if isinstance(x, float) else str(x) for x in row) + "\n")
        log.flush()
        print(f"it {it:3d} | beta {beta:.2f} loss {row[2]:.4f} | student {row[3]:.2f} | sprint vx {row[4]:.2f}/{row[5]:.2f} "
              f"flight {row[7]:.2f} fall {row[6]:.3f} | buffer {n_buf} | {(time.time() - t0) / 60:.1f} min", flush=True)
        if it % 20 == 0 or it == a.iters:
            torch.save({"model": ac.state_dict(), "iteration": it}, out / f"model_{it}.pt")
    ac.est_grad = False
    torch.save({"model": ac.state_dict(), "iteration": a.iters}, out / "model_last.pt")
    export_policy(ac, out / "policy_last.pt")
    print("finished distillation ->", out, flush=True)


if __name__ == "__main__":
    main()
