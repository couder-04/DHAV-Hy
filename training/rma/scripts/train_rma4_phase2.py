#!/usr/bin/env python3
"""Phase 2 of RMA: train the history adaptation module phi(history)->z.

Phase 1 (base policy pi + privileged encoder mu) is frozen.  We roll out the
same mjlab training environment with actions from pi(current, phi(history)) and
supervise phi with MSE against z_target = mu(e_t) from the simulator's
privileged environment vector.  This is the paper's on-policy Phase-2 loop.

    python scripts/train_rma2_phase2.py \
      --phase1 logs/.../model_3000.pt \
      --iters 3000 --num-envs 512 \
      --out submission_rma4
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F

import xterra_loco.mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg

from xterra_loco.mjlab.rl.rma2_model import (
    RMA2AdaptationModule,
    RMAPrivilegedMLPModel,
)


def _build_actor(ckpt_path: str, obs, device: str):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    actor = RMAPrivilegedMLPModel(
        obs,
        {"actor": ["actor"], "critic": ["critic"]},
        "actor",
        16,
        hidden_dims=(512, 256, 128),
        activation="elu",
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": 1.0,
            "std_type": "scalar",
            "std_range": (1e-6, 4.0),
        },
    ).to(device)
    actor.load_state_dict(ck["actor_state_dict"], strict=True)
    actor.eval()
    for p in actor.parameters():
        p.requires_grad_(False)
    return ck, actor


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase1", required=True)
    ap.add_argument("--task", default="xTerra-Mjlab-Velocity-RMA4-Dhav1w")
    ap.add_argument("--num-envs", type=int, default=512)
    ap.add_argument("--steps-per-iter", type=int, default=48)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="submission_rma4")
    ap.add_argument("--save-interval", type=int, default=250)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg = load_env_cfg(args.task)
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    env = RslRlVecEnvWrapper(env, clip_actions=100.0)
    obs = env.get_observations()

    ck, actor = _build_actor(args.phase1, obs, args.device)
    history_size = actor.history_len
    latent_dim = actor.latent_dim
    env_dim = actor.e_dim
    phi = RMA2AdaptationModule(history_size, latent_dim).to(args.device)
    opt = torch.optim.Adam(phi.parameters(), lr=args.lr)
    print(
        f"[phase2] history={history_size} latent={latent_dim} e_dim={env_dim} "
        f"envs={args.num_envs} iters={args.iters}"
    )

    actor_sd = {k: v.detach().cpu() for k, v in ck["actor_state_dict"].items()}

    def save(iteration: int) -> None:
        payload = {
            "actor_state_dict": actor_sd,
            "phi_state_dict": {k: v.detach().cpu() for k, v in phi.state_dict().items()},
            "iter": int(iteration),
            "rma2": True,
            "history_size": int(history_size),
            "num_one_step_obs": 60,
            "latent_dim": int(latent_dim),
            "env_dim": int(env_dim),
            "infos": {},
        }
        torch.save(payload, out / "final.pt")
        src_params = Path(args.phase1).parent / "params"
        if src_params.exists():
            for name in ("deploy.yaml", "agent.yaml", "env.yaml"):
                p = src_params / name
                if p.exists():
                    shutil.copy2(p, out / name)
        print(f"[phase2] saved {out/'final.pt'} at iter {iteration}")

    for it in range(args.iters):
        hist_buf = []
        z_buf = []
        for _ in range(args.steps_per_iter):
            with torch.no_grad():
                hist = obs["actor"]
                e = obs["env_params"]
                z_target = actor.mu_forward(e)
                z_hat = phi(hist)
                actions = actor.policy_with_z(
                    hist, z_hat, stochastic_output=False
                ).detach()
                hist_buf.append(hist.detach())
                z_buf.append(z_target.detach())
            obs, _rew, _done, _extras = env.step(actions)

        H = torch.stack(hist_buf, dim=0).reshape(-1, history_size * 60)
        Z = torch.stack(z_buf, dim=0).reshape(-1, latent_dim)
        n = H.shape[0]
        perm = torch.randperm(n, device=args.device)
        total = 0.0
        nb = 0
        for _epoch in range(args.epochs):
            for start in range(0, n, args.batch_size):
                idx = perm[start : start + args.batch_size]
                loss = F.mse_loss(phi(H[idx]), Z[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(phi.parameters(), 1.0)
                opt.step()
                total += float(loss.item())
                nb += 1
        if (it + 1) % 10 == 0 or it == 0:
            print(
                f"[phase2] iter {it+1}/{args.iters} "
                f"mse={total/max(nb,1):.6f} "
                f"samples={n} z_range=({Z.min().item():.3f},{Z.max().item():.3f})",
                flush=True,
            )
        if (it + 1) % args.save_interval == 0:
            save(it + 1)

    save(args.iters)
    env.close()


if __name__ == "__main__":
    main()
