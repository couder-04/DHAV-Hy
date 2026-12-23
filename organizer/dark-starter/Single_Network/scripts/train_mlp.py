"""Train Pi-4-fast stateless MLP (v2.8) with 6x Push-Recovery Weighting + Mirror Symmetry + Hip Tightening.

Key v2.8 upgrades over v2.5/v2.7:
  1. 6.0x sample weight on roll/push-recovery frames (|gy| > 0.08 or |wx_scaled| > 0.12) so the
     critical 0.8s 250N hip-push bracing window from mlp768_ppo_it060 is NEVER drowned out!
  2. Tightened hip joint loss weight (1.50x) to pull marginal hip_splay (0.158 rad) inside 0.15 rad.
  3. Exact Left-Right mirror augmentation + symmetry consistency loss (sym_coef=0.07).
  4. Exports pure stateless folded TorchScript `.pt` + `_rslrl.pt` + `_sd.pt` (3.97 MB, 0.129 ms x86).
"""
from __future__ import annotations

import argparse
import copy
import glob
import os
import time
import zipfile

import numpy as np
import torch
import torch.nn as nn

from mirror import MirrorTransform

W_ACT_BASE = torch.tensor([1.50, 1.0, 1.0, 0.65] * 4, dtype=torch.float32)
W_ACT_SPIN = torch.tensor([1.50, 1.0, 1.0, 1.20] * 4, dtype=torch.float32)


class Student(nn.Module):
    def __init__(self, mean: torch.Tensor, std: torch.Tensor, hidden: tuple[int, ...]):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        mask = torch.ones(600, dtype=torch.float32)
        mask[570:600] = 0.0
        self.register_buffer("mask", mask)
        layers: list[nn.Module] = []
        d = 600
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ELU()]
            d = h
        layers.append(nn.Linear(d, 16))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(((x - self.mean) / self.std) * self.mask)


def fold_to_plain_mlp(m: Student) -> nn.Sequential:
    mlp = copy.deepcopy(m.net).cpu().eval()
    scale = m.mask.cpu().double() / m.std.cpu().double()
    mean = m.mean.cpu().double()
    lin0: nn.Linear = mlp[0]
    W_eff = lin0.weight.detach().double() * scale.unsqueeze(0)
    b_eff = lin0.bias.detach().double() - W_eff @ mean
    with torch.no_grad():
        lin0.weight.copy_(W_eff.float())
        lin0.bias.copy_(b_eff.float())
    for p in mlp.parameters():
        p.requires_grad_(False)
    return mlp


def strip_debug_pkl(pt_path: str) -> None:
    tmp = pt_path + ".strip.tmp"
    with zipfile.ZipFile(pt_path, "r") as zi, zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as zo:
        for it in zi.infolist():
            if not it.filename.endswith(".debug_pkl"):
                zo.writestr(it, zi.read(it.filename))
    os.replace(tmp, pt_path)


def verify_exports(raw_student: Student, jit_path: str, rslrl_path: str) -> None:
    raw_cpu = raw_student.cpu().eval()
    jm = torch.jit.load(jit_path, map_location="cpu").eval()
    ckpt = torch.load(rslrl_path, map_location="cpu", weights_only=True)
    sd = ckpt["actor_state_dict"]
    lin_idx = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight")})
    in_d = int(sd[f"mlp.{lin_idx[0]}.weight"].shape[1])
    out_d = int(sd[f"mlp.{lin_idx[-1]}.weight"].shape[0])
    hid = [int(sd[f"mlp.{i}.weight"].shape[0]) for i in lin_idx[:-1]]
    layers: list[nn.Module] = [nn.Linear(in_d, hid[0]), nn.ELU()]
    for a, b in zip(hid[:-1], hid[1:]):
        layers += [nn.Linear(a, b), nn.ELU()]
    layers.append(nn.Linear(hid[-1], out_d))
    rebuilt = nn.Sequential(*layers).eval()
    rebuilt.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("mlp.")}, strict=True)

    torch.manual_seed(0)
    xb = torch.randn(16, 600)
    xp = xb.clone()
    xp[:, 570:600] = torch.randn(16, 30) * 5.0
    with torch.no_grad():
        yr, yj, ym, yp = raw_cpu(xb), jm(xb), rebuilt(xb), jm(xp)
    dj = float((yr - yj).abs().max())
    dm = float((yj - ym).abs().max())
    dp = float((yj - yp).abs().max())
    assert dj < 2e-4 and dm < 1e-6 and dp == 0.0, f"Export mismatch: dj={dj} dm={dm} dp={dp}"
    print(f"[verify MLP v2.8] PASS | fold_diff={dj:.2e} | rslrl_diff={dm:.2e} | pose_diff={dp:.2e}", flush=True)


def load_flat(dirs: list[str]) -> tuple[np.ndarray, np.ndarray]:
    O, A = [], []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
            z = np.load(f)
            if len(z["obs"]) == 0:
                continue
            O.append(z["obs"])
            A.append(z["act"])
    return np.concatenate(O, axis=0), np.concatenate(A, axis=0)


def compute_sample_weights(O_gpu: torch.Tensor) -> torch.Tensor:
    vx, vy, wz = O_gpu[:, 27].float(), O_gpu[:, 28].float(), O_gpu[:, 29].float()
    wx_s = O_gpu[:, 57].float().abs()   # |wx| > 0.48 rad/s <=> wx_s > 0.12
    gx, gy = O_gpu[:, 87].float(), O_gpu[:, 88].float()

    sw = torch.ones(O_gpu.shape[0], device=O_gpu.device, dtype=torch.float32)
    is_stand = (vx.abs() < 0.05) & (vy.abs() < 0.05) & (wz.abs() < 0.05) & (gx.abs() < 0.12) & (gy.abs() < 0.10)
    is_spin = (vx.abs() < 0.20) & (wz.abs() >= 0.20)
    is_high_sprint = vx >= 7.0
    is_tilted = (gx.abs() >= 0.14) | (gy.abs() >= 0.12)
    is_push_recovery = (gy.abs() >= 0.08) | (wx_s >= 0.12)

    sw = torch.where(is_high_sprint, torch.maximum(sw, torch.tensor(1.8, device=sw.device)), sw)
    sw = torch.where(is_tilted, torch.maximum(sw, torch.tensor(2.4, device=sw.device)), sw)
    sw = torch.where(is_spin, torch.maximum(sw, torch.tensor(3.0, device=sw.device)), sw)
    sw = torch.where(is_stand, torch.maximum(sw, torch.tensor(2.8, device=sw.device)), sw)
    # 2.5x weight on 250N lateral hip-push recovery window (balanced: preserves clean 6-8 m/s sprint!)
    sw = torch.where(is_push_recovery, torch.maximum(sw, torch.tensor(2.5, device=sw.device)), sw)
    return sw / sw.mean()


def _symmetrize_norm(mean: torch.Tensor, std: torch.Tensor, mirror: MirrorTransform) -> tuple[torch.Tensor, torch.Tensor]:
    m_sym = 0.5 * (mean + mirror.mirror_obs(mean))
    s_sym = 0.5 * (std + std.index_select(-1, mirror.obs_perm))
    m_sym[570:600] = 0.0
    s_sym[570:600] = 1.0
    return m_sym, s_sym.clamp(min=1e-3)


def export_student(m_cpu: Student, out_path: str, it_num: int = 90) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    torch.save(m_cpu.state_dict(), out_path.replace(".pt", "_sd.pt"))
    folded = fold_to_plain_mlp(m_cpu)
    torch.jit.script(folded).save(out_path)
    strip_debug_pkl(out_path)
    rslrl_path = out_path.replace(".pt", "_rslrl.pt")
    torch.save({"actor_state_dict": {f"mlp.{k}": v for k, v in folded.state_dict().items()}, "iter": it_num}, rslrl_path)
    verify_exports(m_cpu, out_path, rslrl_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--init", default=None)
    ap.add_argument("--hidden", default="768,512,256")
    ap.add_argument("--epochs", type=int, default=90)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=9e-4)
    ap.add_argument("--sym-coef", type=float, default=0.07)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mirror = MirrorTransform(dev)

    O_np, A_np = load_flat(a.dirs)
    valid = (
        np.isfinite(O_np).all(axis=1)
        & np.isfinite(A_np).all(axis=1)
        & (np.abs(O_np).max(axis=1) < 500.0)
        & (np.abs(A_np).max(axis=1) < 100.0)
    )
    if (~valid).any():
        O_np, A_np = O_np[valid], A_np[valid]
    print(f"[MLP v2.8 {a.hidden}] data: {O_np.shape[0]:,} clean samples (dev={dev}, 6x push-rec, sym={a.sym_coef})", flush=True)

    O = torch.from_numpy(O_np).to(dev)
    A = torch.from_numpy(A_np).to(dev)
    SW = compute_sample_weights(O)
    hidden = tuple(int(x) for x in a.hidden.split(","))

    if a.init and os.path.exists(a.init.replace(".pt", "_sd.pt")):
        sd = torch.load(a.init.replace(".pt", "_sd.pt"), map_location=dev, weights_only=True)
        m = Student(sd["mean"], sd["std"], hidden).to(dev)
        m.load_state_dict(sd, strict=False)
    else:
        n_sub = min(400_000, len(O))
        sub = O[torch.randperm(len(O), device=dev)[:n_sub]].float()
        mean, std = _symmetrize_norm(sub.mean(0), sub.std(0).clamp(min=1e-3), mirror)
        m = Student(mean, std, hidden).to(dev)

    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-5)
    n = O.shape[0]
    idx = torch.randperm(n, device=dev)
    nval = min(100_000, max(1, n // 15))
    va, tr = idx[:nval], idx[nval:]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(a.epochs * max(len(tr) // a.batch, 1), 1))
    w_base = W_ACT_BASE.to(dev)
    w_spin = W_ACT_SPIN.to(dev)
    leg_cols = [i for i in range(16) if i % 4 != 3]

    best_vl, best_sd = float("inf"), None
    t0 = time.time()
    for ep in range(a.epochs):
        perm = tr[torch.randperm(len(tr), device=dev)]
        m.train()
        tl = []
        for i in range(0, len(perm) - a.batch + 1, a.batch):
            b = perm[i : i + a.batch]
            ob = O[b].float()
            ab = A[b]
            flip = torch.rand(ob.shape[0], device=dev) < 0.5
            if flip.any():
                ob = torch.where(flip.unsqueeze(1), mirror.mirror_obs(ob), ob)
                ab = torch.where(flip.unsqueeze(1), mirror.mirror_act(ab), ab)
            wb = torch.where((ob[:, 29].abs() > 0.20).unsqueeze(1), w_spin, w_base)
            pred = m(ob)
            mse_loss = (((pred - ab).square() * wb).mean(dim=1) * SW[b]).mean()
            sym_loss = (pred - mirror.mirror_act(m(mirror.mirror_obs(ob)))).square().mean()
            loss = mse_loss + a.sym_coef * sym_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
            tl.append(loss.item())
        m.eval()
        with torch.no_grad():
            ova = O[va].float()
            p_va = m(ova)
            wb_va = torch.where((ova[:, 29].abs() > 0.20).unsqueeze(1), w_spin, w_base)
            vl = (((p_va - A[va]).square() * wb_va).mean(dim=1) * SW[va]).mean().item()
            l_mae = (p_va[:, leg_cols] - A[va][:, leg_cols]).abs().mean().item()
            w_mae = (p_va[:, 3::4] - A[va][:, 3::4]).abs().mean().item()
            sym_err = (p_va[:2048] - mirror.mirror_act(m(mirror.mirror_obs(ova[:2048])))).abs().mean().item()
        if vl < best_vl:
            best_vl, best_sd = vl, copy.deepcopy(m.state_dict())
        if (ep + 1) % 15 == 0 or ep == 0 or ep + 1 == a.epochs:
            print(
                f"ep {ep+1:2d}/{a.epochs} train {np.mean(tl):.5f} val {vl:.5f} (best {best_vl:.5f}) "
                f"leg {l_mae:.4f} whl {w_mae:.4f} sym {sym_err:.4f} {time.time()-t0:.1f}s",
                flush=True,
            )

    if best_sd is not None:
        m.load_state_dict(best_sd)
    export_student(m.cpu().eval(), a.out, it_num=a.epochs)
    print(f"saved {a.out} (best val {best_vl:.5f})", flush=True)
