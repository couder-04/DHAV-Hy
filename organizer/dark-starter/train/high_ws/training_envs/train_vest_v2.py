#!/usr/bin/env python3
"""Collect diverse MuJoCo rollouts and train V2_VEST (480-d -> true body vx).

Matches the exact SpeedMLP architecture and 480-d feature layout ([obs_360, ema1_60, ema2_60])
used by Stage2FastPolicy / OnlineVestEMA, saved as TorchScript at ./workspace/v2_general/out/V2_VEST/vest_v2.pt.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

CURR_IDX_LIST = [
    15,
    16,
    17,
    33,
    34,
    35,
    51,
    52,
    53,
    *range(134, 150),
    *range(230, 246),
    *range(326, 342),
    357,
    358,
    359,
]
ALPHA1 = 0.07407407407407407
ALPHA2 = 0.0196078431372549

POLICIES = {
    "low": "./workspace/v2_general/out/V2_LOW/exports/iter_900/final.pt",
    "mid": "./workspace/v2_general/out/V2_MID/exports/iter_999/final.pt",
    "high": "./workspace/v2_general/out/V2_HIGH_R2/exports/iter_500/final.pt",
    "stage2": "./workspace/v2_general/out/V2_STAGE2_MANUAL/final.pt",
}


class SpeedMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("x_mu", torch.zeros(1, 480, dtype=torch.float32))
        self.register_buffer("x_sd", torch.ones(1, 480, dtype=torch.float32))
        self.net = nn.Sequential(
            nn.Linear(480, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

    def forward(self, feat: Tensor) -> Tensor:
        z = (feat - self.x_mu) / self.x_sd
        return self.net(z).squeeze(-1)


class VestV2Export(nn.Module):
    def __init__(self, vest_net: SpeedMLP) -> None:
        super().__init__()
        self.vest_net = vest_net

    def forward(self, feat: Tensor) -> Tensor:
        return self.vest_net(feat)


def _compute_vest_feats(obs_seq: list[np.ndarray]) -> np.ndarray:
    """Build (T, 480) features using exact OnlineVestEMA / Stage2FastPolicy recurrence."""
    T = len(obs_seq)
    feats = np.empty((T, 480), dtype=np.float32)
    idx = np.asarray(CURR_IDX_LIST, dtype=np.int64)
    ema1 = None
    ema2 = None
    for t in range(T):
        x = obs_seq[t]
        curr = x[idx]
        if ema1 is None or np.max(np.abs(x[326:342])) < 1e-6:
            ema1 = curr.copy()
            ema2 = curr.copy()
        else:
            ema1 = (1.0 - ALPHA1) * ema1 + ALPHA1 * curr
            ema2 = (1.0 - ALPHA2) * ema2 + ALPHA2 * curr
        feats[t, :360] = x
        feats[t, 360:420] = ema1
        feats[t, 420:480] = ema2
    return feats


def _make_rough_ground(seed: int, amp: float = 0.035, mu: float = 0.75) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    ny, nx = 40, 250
    raw = rng.normal(0.0, 1.0, size=(ny, nx))
    # Smooth 2D box filter so bumps are physical 2-5 cm undulations
    kernel = np.array([1.0, 2.0, 3.0, 2.0, 1.0])
    kernel /= kernel.sum()
    H = np.apply_along_axis(lambda r: np.convolve(r, kernel, mode="same"), 1, raw)
    H = np.apply_along_axis(lambda c: np.convolve(c, kernel, mode="same"), 0, H)
    H = H - H.min()
    if H.max() > 1e-6:
        H = H * (amp / H.max())
    xs = np.linspace(-4.0, 120.0, nx)
    ramp = np.clip((xs - 2.0) / 3.0, 0.0, 1.0)[None, :]
    H = H * ramp
    return {"hfields": [(-4.0, 120.0, -4.0, 4.0, H, mu)]}


def _run_one_episode(job: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    import sys

    for p in ("./workspace/v2_general", "./workspace/v2_general/sim", "./workspace/v2_general/bench"):
        if p not in sys.path:
            sys.path.insert(0, p)
    from copykit import orgsim
    import s2r
    import s2r_rollout
    import eval_matrix as EM

    torch.set_num_threads(1)
    pol_key = job["pol_key"]
    prof = job["profile"]
    seed = job["seed"]
    wvm = job["wvm"]
    terrain = job["terrain"]
    payload_kg = job["payload_kg"]
    segs = job["segs"]
    pushes = job["pushes"]
    steer = job["steer"]
    dash = job["dash"]

    ground = None
    if terrain == "rough":
        ground = _make_rough_ground(seed, amp=job.get("rough_amp", 0.035), mu=job.get("mu", 0.75))
    elif terrain == "slip":
        ground = {
            "patches": [
                (8.0, 28.0, -4.0, 4.0, 0.22),
                (35.0, 60.0, -4.0, 4.0, 0.16),
                (70.0, 95.0, -4.0, 4.0, 0.30),
            ]
        }
    payload = (payload_kg, (0.0, 0.0, 0.07)) if payload_kg > 0 else None

    with tempfile.TemporaryDirectory() as td:
        if pol_key == "mid_high":
            mid_p = EM.prepare_wheel_vel_dir(POLICIES["mid"], wvm, os.path.join(td, "mid"))
            high_p = EM.prepare_wheel_vel_dir(POLICIES["high"], wvm, os.path.join(td, "high"))
            rt = orgsim.load_policy(str(EM.prepare_wheel_vel_dir(POLICIES["stage2"], wvm, os.path.join(td, "st2"))))
            mid_net = torch.jit.load(str(mid_p), map_location="cpu").eval()
            high_net = torch.jit.load(str(high_p), map_location="cpu").eval()
            obs_log: list[np.ndarray] = []
            step_ctr = [0]
            fade_steps = int(job.get("fade_steps", 20))
            switch_step = int(job.get("switch_step", 140))

            class MidHighWrap:
                def reset(self):
                    step_ctr[0] = 0
                    if hasattr(mid_net, "reset"):
                        mid_net.reset()
                    if hasattr(high_net, "reset"):
                        high_net.reset()

                def __call__(self, x: Tensor) -> Tensor:
                    obs_log.append(x.squeeze(0).detach().cpu().numpy().copy())
                    t = step_ctr[0]
                    step_ctr[0] += 1
                    x_mid = x.clone()
                    x_mid[:, 0:18:3].clamp_(1.8, 7.5)
                    if t < switch_step:
                        return mid_net(x_mid)
                    elif t < switch_step + fade_steps:
                        alpha = float(t - switch_step + 1) / float(fade_steps)
                        u = alpha * alpha * (3.0 - 2.0 * alpha)
                        return (1.0 - u) * mid_net(x_mid) + u * high_net(x)
                    else:
                        return high_net(x)

            rt.policy = MidHighWrap()
        else:
            p_wvm = EM.prepare_wheel_vel_dir(POLICIES[pol_key], wvm, td)
            rt = orgsim.load_policy(str(p_wvm))
            orig_pol = rt.policy
            obs_log = []

            class WrapPol:
                def reset(self):
                    if hasattr(orig_pol, "reset"):
                        orig_pol.reset()

                def __call__(self, x: Tensor) -> Tensor:
                    obs_log.append(x.squeeze(0).detach().cpu().numpy().copy())
                    return orig_pol(x)

            rt.policy = WrapPol()

        model = orgsim.build_model(payload=payload, ground=ground)
        data = orgsim._mods()["mujoco"].MjData(model)
        idx = orgsim._mods()["E"].index_model(model)
        rt.policy.reset()
        s2 = s2r.S2R(prof, seed)

        def drv(y: float, yaw: float) -> float:
            lim = 0.3 if pol_key == "high" else 0.5
            return float(np.clip(-1.5 * (yaw + np.arctan2(y, 3.0)), -lim, lim))

        L = s2r_rollout.rollout(
            model,
            data,
            rt,
            idx,
            segs,
            pushes=pushes,
            driver=drv if steer else None,
            dash=dash,
            lane_half=4.0,
            stop_s=5.0,
            s2r=s2,
        )

    vx_true = np.array([v[0] for v in L.steps["true_lin_vel_b"]], dtype=np.float32)
    n = min(len(obs_log), len(vx_true))
    feats = _compute_vest_feats(obs_log[:n])
    targets = vx_true[:n]
    meta = {
        "pol": pol_key,
        "profile": prof,
        "wvm": wvm,
        "terrain": terrain,
        "n": n,
        "term": L.termination,
        "max_vx": float(targets.max()) if n > 0 else 0.0,
    }
    return feats, targets, meta


def _build_collection_jobs(n_jobs: int = 80, seed_base: int = 100) -> list[dict[str, Any]]:
    rng = random.Random(seed_base)
    profiles = ["off", "standard", "standard", "nominal", "nominal", "hard", "hard"]
    wvms = [33.0, 35.0]
    jobs: list[dict[str, Any]] = []

    for i in range(n_jobs):
        seed = seed_base + i
        prof = profiles[i % len(profiles)]
        wvm = wvms[i % len(wvms)]
        r_ter = rng.random()
        terrain = "flat" if r_ter < 0.60 else ("rough" if r_ter < 0.85 else "slip")
        rough_amp = rng.uniform(0.02, 0.045)
        mu = rng.uniform(0.60, 0.90)
        payload_kg = 10.0 if rng.random() < 0.20 else 0.0
        pushes = []
        if rng.random() < 0.25:
            t_p = rng.uniform(4.0, 12.0)
            fy = rng.choice([-1.0, 1.0]) * rng.uniform(180.0, 260.0)
            pushes = [(t_p, (0.0, fy, 0.0), rng.uniform(0.10, 0.20))]

        # Policy distribution: low(16), mid(20), high(18), stage2(18), mid_high(8)
        m = i % 10
        if m in (0, 1):
            pol_key = "low"
            steer = rng.random() < 0.5
            dash = False
            segs = [
                (1.5, 0.0, 0.0),
                (5.0, rng.uniform(1.0, 3.0), rng.uniform(-0.8, 0.8) if not steer else 0.0),
                (4.0, rng.uniform(-1.5, 0.5), 0.0),
                (5.0, rng.uniform(1.5, 3.0), rng.uniform(-1.2, 1.2) if not steer else 0.0),
                (3.0, 0.0, 0.0),
            ]
        elif m in (2, 3, 4):
            pol_key = "mid"
            steer = True
            dash = False
            v1 = rng.uniform(3.5, 7.5)
            v2 = rng.uniform(2.0, 5.5)
            v3 = rng.uniform(5.0, 7.5)
            segs = [(1.5, 0.0, 0.0), (8.0, v1, 0.0), (5.0, v2, 0.0), (8.0, v3, 0.0), (4.0, 0.0, 0.0)]
        elif m in (5, 6):
            pol_key = "high"
            steer = True
            dash = rng.random() < 0.5
            if dash:
                segs = [(1.0, 0.0, 0.0), (20.0, rng.uniform(8.5, 11.5), 0.0)]
            else:
                segs = [
                    (1.0, 0.0, 0.0),
                    (10.0, rng.uniform(6.5, 11.5), 0.0),
                    (5.0, rng.uniform(5.5, 8.0), 0.0),
                    (7.0, rng.uniform(9.0, 11.5), 0.0),
                ]
        elif m in (7, 8):
            pol_key = "stage2"
            steer = True
            dash = rng.random() < 0.5
            if dash:
                segs = [(rng.uniform(1.0, 4.0), 0.0, 0.0), (24.0, 11.0, 0.0)]
            else:
                segs = [
                    (2.0, 0.0, 0.0),
                    (8.0, rng.uniform(4.5, 11.0), 0.0),
                    (5.0, rng.uniform(1.5, 3.5), 0.0),
                    (8.0, rng.uniform(6.0, 11.0), 0.0),
                    (4.0, 0.0, 0.0),
                ]
        else:
            pol_key = "mid_high"
            steer = True
            dash = True
            segs = [(1.5, 0.0, 0.0), (22.0, 11.0, 0.0)]

        jobs.append(
            {
                "pol_key": pol_key,
                "profile": prof,
                "seed": seed,
                "wvm": wvm,
                "terrain": terrain,
                "rough_amp": rough_amp,
                "mu": mu,
                "payload_kg": payload_kg,
                "segs": segs,
                "pushes": pushes,
                "steer": steer,
                "dash": dash,
                "switch_step": rng.randint(120, 180),
                "fade_steps": rng.randint(15, 30),
            }
        )
    return jobs


def _eval_one_heldout(job: dict[str, Any]) -> dict[str, Any]:
    feats, targets, meta = _run_one_episode(job)
    m_v = torch.jit.load(job["vest_pt"], map_location="cpu").eval()
    net = m_v.vest_net if hasattr(m_v, "vest_net") else m_v.inner.inner.vest.backbone
    with torch.no_grad():
        preds = net(torch.from_numpy(feats)).numpy()
    err = np.abs(preds - targets)
    act = targets > 0.5
    return {
        "pol": job["pol_key"],
        "profile": job["profile"],
        "seed": job["seed"],
        "wvm": job["wvm"],
        "n": int(len(targets)),
        "mae_all": float(np.mean(err)),
        "mae_act": float(np.mean(err[act])) if act.any() else float(np.mean(err)),
        "mae_mid": float(np.mean(err[(targets >= 2.5) & (targets <= 6.0)]))
        if ((targets >= 2.5) & (targets <= 6.0)).any()
        else None,
        "max_vx": float(targets.max()),
        "max_pred": float(preds.max()),
    }


def evaluate_heldout(vest_pt: str, workers: int = 16) -> list[dict[str, Any]]:
    jobs = []
    for pol_key in ("stage2", "mid", "high"):
        for prof in ("off", "standard", "nominal", "hard"):
            for seed in (0, 1, 2):
                segs = [(4.0, 0.0, 0.0), (26.0, 11.0 if pol_key != "mid" else 7.5, 0.0)]
                jobs.append(
                    {
                        "pol_key": pol_key,
                        "profile": prof,
                        "seed": seed,
                        "wvm": 33.0,
                        "terrain": "flat",
                        "payload_kg": 0.0,
                        "segs": segs,
                        "pushes": [],
                        "steer": True,
                        "dash": True,
                        "vest_pt": vest_pt,
                    }
                )
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=min(workers, len(jobs))) as pool:
        res = pool.map(_eval_one_heldout, jobs)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=80)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--out_dir", type=Path, default=Path("./workspace/v2_general/out/V2_VEST"))
    ap.add_argument("--data_cache", type=Path, default=None)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    cache_path = args.data_cache or (args.out_dir / "rollouts_cache.npz")
    if cache_path.is_file():
        print(f"[vest_v2] loading cached rollouts from {cache_path}", flush=True)
        z = np.load(cache_path)
        X = z["X"]
        y = z["y"]
    else:
        jobs = _build_collection_jobs(n_jobs=args.episodes, seed_base=100)
        print(f"[vest_v2] collecting {len(jobs)} rollouts on {args.workers} CPU workers...", flush=True)
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=args.workers) as pool:
            results = pool.map(_run_one_episode, jobs)
        Xs, ys, metas = [], [], []
        for f, t, m in results:
            if len(t) > 10 and np.isfinite(f).all() and np.isfinite(t).all():
                Xs.append(f)
                ys.append(t)
                metas.append(m)
        X = np.concatenate(Xs, axis=0).astype(np.float32)
        y = np.concatenate(ys, axis=0).astype(np.float32)
        np.savez_compressed(cache_path, X=X, y=y)
        print(
            f"[vest_v2] collected {len(metas)}/{len(jobs)} episodes, {len(y)} samples "
            f"(vx range [{y.min():.2f}, {y.max():.2f}] m/s) in {time.time() - t0:.1f}s",
            flush=True,
        )

    # 95/5 random split (held-out MuJoCo test is separate!)
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(y))
    n_val = max(2048, int(0.05 * len(y)))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_va, y_va = X[val_idx], y[val_idx]

    x_mu = X_tr.mean(axis=0, keepdims=True)
    x_sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-3)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[vest_v2] training on {device} | train={len(y_tr)} val={len(y_va)} epochs={args.epochs}", flush=True)

    model = SpeedMLP().to(device)
    with torch.no_grad():
        model.x_mu.copy_(torch.from_numpy(x_mu).to(device))
        model.x_sd.copy_(torch.from_numpy(x_sd).to(device))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    huber = nn.HuberLoss(delta=0.5)
    mse = nn.MSELoss()

    X_tr_t = torch.from_numpy(X_tr).to(device)
    y_tr_t = torch.from_numpy(y_tr).to(device)
    X_va_t = torch.from_numpy(X_va).to(device)
    y_va_t = torch.from_numpy(y_va).to(device)

    best_val = 1e9
    best_sd = None
    t_tr = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        p = torch.randperm(len(y_tr_t), device=device)
        tr_loss = 0.0
        nb = 0
        for i0 in range(0, len(y_tr_t), args.batch_size):
            b = p[i0 : i0 + args.batch_size]
            pred = model(X_tr_t[b])
            yt = y_tr_t[b]
            loss = 0.5 * huber(pred, yt) + 0.5 * mse(pred, yt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += float(loss.item())
            nb += 1
        sched.step()

        model.eval()
        with torch.no_grad():
            va_pred = model(X_va_t)
            va_mae = float(torch.mean(torch.abs(va_pred - y_va_t)).item())
            va_rmse = float(torch.sqrt(torch.mean((va_pred - y_va_t) ** 2)).item())
        if va_mae < best_val:
            best_val = va_mae
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep % 10 == 0 or ep == 1 or ep == args.epochs:
            print(
                f"  epoch {ep:3d}/{args.epochs} | tr_loss={tr_loss / max(1, nb):.4f} "
                f"| val_mae={va_mae:.4f} val_rmse={va_rmse:.4f} (best={best_val:.4f})",
                flush=True,
            )

    model.load_state_dict(best_sd)
    model_cpu = model.cpu().eval()
    for param in model_cpu.parameters():
        param.requires_grad_(False)

    export_wrap = VestV2Export(model_cpu).eval()
    bad_std = [
        n for n, _ in list(export_wrap.named_parameters()) + list(export_wrap.named_buffers()) if "std" in n.lower()
    ]
    assert not bad_std, f"Prohibited std tensors: {bad_std}"

    vest_pt = args.out_dir / "vest_v2.pt"
    scripted = torch.jit.script(export_wrap)
    scripted.save(str(vest_pt))
    torch.save(best_sd, str(args.out_dir / "vest_v2_weights.pt"))
    print(f"[vest_v2] saved {vest_pt} ({vest_pt.stat().st_size} B) in {time.time() - t_tr:.1f}s", flush=True)

    # Held-out dash100_steer evaluation (seeds 0,1,2 @ w=33.0)
    print("[vest_v2] evaluating held-out dash100_steer @ w=33.0 (seeds 0,1,2)...", flush=True)
    res_new = evaluate_heldout(str(vest_pt), workers=args.workers)
    res_old = evaluate_heldout("./workspace/v2_general/warm/gear_composite_final.pt", workers=args.workers)

    summary: dict[str, Any] = {"new": {}, "old": {}}
    for tag, rows in (("old", res_old), ("new", res_new)):
        print(f"\n=== Held-out dash100_steer @ w=33.0 ({tag}) ===", flush=True)
        for pol in ("stage2", "mid", "high"):
            for prof in ("off", "standard", "nominal", "hard"):
                sub = [r for r in rows if r["pol"] == pol and r["profile"] == prof]
                ma = float(np.mean([r["mae_all"] for r in sub]))
                mact = float(np.mean([r["mae_act"] for r in sub]))
                mids = [r["mae_mid"] for r in sub if r["mae_mid"] is not None]
                mmid = float(np.mean(mids)) if mids else float("nan")
                mvx = float(np.mean([r["max_vx"] for r in sub]))
                mpr = float(np.mean([r["max_pred"] for r in sub]))
                summary[tag][f"{pol}/{prof}"] = {
                    "mae_all": round(ma, 4),
                    "mae_act": round(mact, 4),
                    "mae_mid": round(mmid, 4) if np.isfinite(mmid) else None,
                    "max_vx": round(mvx, 2),
                    "max_pred": round(mpr, 2),
                }
                print(
                    f"  {pol:6s} {prof:8s} | mae_all={ma:.3f} mae_act={mact:.3f} "
                    f"mae_mid={mmid:.3f} | max_vx={mvx:.2f} max_pred={mpr:.2f}",
                    flush=True,
                )

    (args.out_dir / "vest_v2_eval.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[vest_v2] DONE in {time.time() - t0:.1f}s -> {vest_pt}", flush=True)


if __name__ == "__main__":
    main()
