#!/usr/bin/env python3
"""Stage 1 exporter for B3s2 (F3v7) clamp & B_MAX ablations (no training).

Reproduces dark/hybrid_gait/candidates/F3v7/final.pt bit-for-bit at default
(cmd_cap=6.5, b_max=3.5) and exports clean TorchScript variants with lifted
cmd_cap (7.0, 7.5) and/or CPG B_MAX (5.0).
"""
import argparse
import importlib.util
import os
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Optional, Union

import torch
import torch.nn as nn
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
F3V7_DIR = REPO_ROOT / "dark/hybrid_gait/candidates/F3v7"
B3S2_WEIGHTS = REPO_ROOT / "dark/submission/final_weights.pt"
CPG_SRC = (
    REPO_ROOT
    / "GPU_Runner/release-src/train-t18-bt-20261116-124936/experiments/t18-bt/code/tpkg/mjlab/gait/cpg.py"
)

ONE_STEP = 60
GAIT_DIM = 10
LAST_ACTION_OFFSET_FRAMES = 3 + 3 + 3 + 16 + 16


def _load_cpg(b_max: float):
    prev = os.environ.get("DARK_B_MAX")
    os.environ["DARK_B_MAX"] = str(b_max)
    try:
        spec = importlib.util.spec_from_file_location("cpg", CPG_SRC)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["cpg"] = mod
        spec.loader.exec_module(mod)
        assert abs(float(mod.B_MAX) - float(b_max)) < 1e-9, f"B_MAX mismatch: {mod.B_MAX} != {b_max}"
        return mod
    finally:
        if prev is None:
            os.environ.pop("DARK_B_MAX", None)
        else:
            os.environ["DARK_B_MAX"] = prev


def _build_actor(ckpt_path: Path) -> nn.Sequential:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("actor_state_dict", ckpt)
    prefix = "mlp" if "mlp.0.weight" in sd else "actor"
    # 0 (420->512), ELU, 2 (512->256), ELU, 4 (256->128), ELU, 6 (128->16)
    layers: list[nn.Module] = []
    idx = 0
    while f"{prefix}.{idx}.weight" in sd:
        w = sd[f"{prefix}.{idx}.weight"]
        b = sd[f"{prefix}.{idx}.bias"]
        lin = nn.Linear(w.shape[1], w.shape[0])
        with torch.no_grad():
            lin.weight.copy_(w)
            lin.bias.copy_(b)
        layers.append(lin)
        idx += 2
        if f"{prefix}.{idx}.weight" in sd:
            layers.append(nn.ELU())
    seq = nn.Sequential(*layers)
    seq.eval()
    for p in seq.parameters():
        p.requires_grad_(False)
    return seq


def _strip_debug(src: Path, dst: Path) -> None:
    with zipfile.ZipFile(src) as zi, zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as zo:
        for it in zi.infolist():
            if it.filename.endswith(".debug_pkl"):
                continue
            zo.writestr(it, zi.read(it.filename))


def make_gait_policy(actor: nn.Module, cpg, cmd_cap: float = 6.5) -> nn.Module:
    class GaitPolicy(nn.Module):
        theta: torch.Tensor
        r: torch.Tensor
        dr: torch.Tensor
        v_ref: torch.Tensor
        lat_ref: torch.Tensor
        latch: torch.Tensor
        psi: torch.Tensor
        psi_i: torch.Tensor
        wz_hist: torch.Tensor
        ff_hist: torch.Tensor
        gait_hist: torch.Tensor

        def __init__(self, actor_mod: nn.Module, cap: float):
            super().__init__()
            self.actor = actor_mod
            self.history = 6
            self.delta = 0.14
            self.clearance = 0.06
            self.press = 0.01
            self.freq_scale = 1.25
            self.zdrop = 0.0
            self.stroke = 1.0
            self.coupling = 10.0
            self.accel = 4.0
            self.scale = 0.25
            self.wheel_scale = 5.0
            self.wheel_kd = 0.5
            self.tau_stance = 3.0
            self.accel_launch = 12.0
            self.v_release = 3.2
            self.tau_launch_f = 3.7
            self.tau_launch_r = 6.7
            self.wheel_law = 0.0
            self.rotary = 2.0
            self.yaw_k = 1.0
            self.cmd_lo = 5.0
            self.cmd_k = 1.5
            self.cmd_cap = float(cap)
            self.wz_max = 0.5
            self.vy_max = 0.5
            self.vx_min = -0.5
            self.yaw_i = 0.25
            self.hip_adduct = 0.2
            self.hip_abduct = 0.5
            self.hip_scale = 0.125
            self.lat_sign = 1.0
            self.lat_step = 0.0
            self.dt = 0.02
            self.action_start = LAST_ACTION_OFFSET_FRAMES * self.history

            self.theta = torch.zeros(0, 4)
            self.r = torch.zeros(0)
            self.dr = torch.zeros(0)
            self.v_ref = torch.zeros(0)
            self.lat_ref = torch.zeros(0)
            self.latch = torch.zeros(0)
            self.psi = torch.zeros(0)
            self.psi_i = torch.zeros(0)
            self.wz_hist = torch.zeros(0, self.history)
            self.ff_hist = torch.zeros(0, self.history, 16)
            self.gait_hist = torch.zeros(0, self.history, GAIT_DIM)

        @torch.jit.export
        def reset(self) -> None:
            self.theta = torch.zeros(0, 4)

        def _gate(self) -> torch.Tensor:
            return cpg.launch_gate(self.latch, self.v_ref, self.v_release)

        def _init_state(self, b: int, dev: torch.device) -> None:
            psi = cpg.phase_bias(torch.zeros(b, device=dev), self.delta, self.rotary) * 6.283185307179586
            self.theta = psi
            self.r = torch.zeros(b, device=dev)
            self.dr = torch.zeros(b, device=dev)
            self.v_ref = torch.zeros(b, device=dev)
            self.lat_ref = torch.zeros(b, device=dev)
            self.latch = torch.zeros(b, device=dev)
            self.psi = torch.zeros(b, device=dev)
            self.psi_i = torch.zeros(b, device=dev)
            self.wz_hist = torch.zeros(b, self.history, device=dev)
            self.ff_hist = torch.zeros(b, self.history, 16, device=dev)
            now = cpg.gait_obs(self.theta, self.v_ref, self.freq_scale, self._gate(), None).unsqueeze(1)
            self.gait_hist = now.repeat(1, self.history, 1)

        def _ff(self) -> torch.Tensor:
            off = (
                cpg.leg_offsets(
                    self.theta,
                    self.r,
                    self.v_ref,
                    self.clearance,
                    self.press,
                    self.freq_scale,
                    self.zdrop,
                    self.stroke,
                )
                / self.scale
            )
            out = torch.zeros(off.shape[0], 16, device=off.device)
            out[:, torch.tensor([1, 5, 9, 13], device=off.device)] = off[:, :, 0]
            out[:, torch.tensor([2, 6, 10, 14], device=off.device)] = off[:, :, 1]
            w = cpg.wheel_targets(
                self.theta,
                self.v_ref,
                self.wheel_kd,
                self.tau_stance,
                self.freq_scale,
                self._gate(),
                self.tau_launch_f,
                self.tau_launch_r,
                self.wheel_law,
            )
            out[:, torch.tensor([3, 7, 11, 15], device=off.device)] = w / self.wheel_scale
            if self.lat_step > 0.0:
                hip = cpg.hip_offsets(self.theta, self.r, self.v_ref, self.lat_ref, self.freq_scale, self.lat_step * self.lat_sign)
                out[:, torch.tensor([0, 4, 8, 12], device=off.device)] = hip / self.hip_scale
            return out

        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            b = obs.shape[0]
            if self.theta.shape[0] != b:
                self._init_state(b, obs.device)
            x = obs.clone()
            start = self.action_start
            x[:, start : start + 16 * self.history] -= self.ff_hist.reshape(b, -1)
            h = self.history
            vidx = torch.arange(0, 3 * h, 3, device=obs.device)
            vxs = obs[:, vidx]
            x[:, vidx] = torch.where(vxs > self.cmd_lo, torch.clamp(self.cmd_lo + (vxs - self.cmd_lo) * self.cmd_k, max=self.cmd_cap), vxs)
            x[:, vidx] = torch.clamp(x[:, vidx], min=self.vx_min)
            if self.yaw_k > 0.0:
                gyro = 3 * h + 3 * (h - 1)
                grav = 6 * h + 3 * (h - 1)
                rate = cpg.heading_rate(
                    obs[:, gyro + 1] / 0.25,
                    obs[:, gyro + 2] / 0.25,
                    obs[:, grav + 1],
                    obs[:, grav + 2],
                )
                self.psi, self.psi_i, wz = cpg.yaw_hold(
                    self.psi,
                    self.psi_i,
                    rate,
                    obs[:, 3 * (h - 1) + 2],
                    self.v_ref,
                    self.dt,
                    self.yaw_k,
                    self.yaw_i,
                )
                self.wz_hist = torch.cat((self.wz_hist[:, 1:], wz.unsqueeze(1)), dim=1)
                x[:, torch.arange(2, 3 * h, 3, device=obs.device)] = self.wz_hist
            widx = torch.arange(2, 3 * h, 3, device=obs.device)
            yidx = torch.arange(1, 3 * h, 3, device=obs.device)
            x[:, widx] = torch.clamp(x[:, widx], min=-self.wz_max, max=self.wz_max)
            x[:, yidx] = torch.clamp(x[:, yidx], min=-self.vy_max, max=self.vy_max)
            full = torch.cat((x, self.gait_hist.reshape(b, -1)), dim=1)
            ff = self._ff()
            raw = self.actor(full)
            out = raw + ff
            if self.hip_adduct > 0.0:
                lo, hi = cpg.hip_limits(self.hip_adduct, self.hip_abduct, obs.device)
                hips = torch.tensor([0, 4, 8, 12], device=obs.device)
                out[:, hips] = torch.max(torch.min(out[:, hips], hi / self.hip_scale), lo / self.hip_scale)
            self.ff_hist = torch.cat((self.ff_hist[:, 1:], (out - raw).unsqueeze(1)), dim=1)
            v_cmd = obs[:, 3 * (self.history - 1)]
            v_cmd = torch.where(v_cmd > self.cmd_lo, torch.clamp(self.cmd_lo + (v_cmd - self.cmd_lo) * self.cmd_k, max=self.cmd_cap), v_cmd)
            v_cmd = torch.clamp(v_cmd, min=self.vx_min)
            on_lat: Optional[torch.Tensor] = None
            if self.lat_step > 0.0:
                vy_cmd = torch.clamp(obs[:, 3 * (self.history - 1) + 1], min=-self.vy_max, max=self.vy_max)
                self.lat_ref = cpg.lat_update(self.lat_ref, vy_cmd, self.dt, self.accel)
                on_lat = cpg.lat_on(self.lat_ref, self.lat_step)
            self.theta, self.r, self.dr, self.v_ref, self.latch = cpg.advance(
                self.theta,
                self.r,
                self.dr,
                self.v_ref,
                v_cmd,
                self.dt,
                self.delta,
                self.coupling,
                self.accel,
                self.freq_scale,
                self.latch,
                self.accel_launch,
                self.v_release,
                self.rotary,
                5,
                on_lat,
            )
            now = cpg.gait_obs(self.theta, self.v_ref, self.freq_scale, self._gate(), on_lat).unsqueeze(1)
            self.gait_hist = torch.cat((self.gait_hist[:, 1:], now), dim=1)
            return out

    return GaitPolicy(actor, cmd_cap).eval()


def export_one(out_dir: Path, cmd_cap: float, b_max: float, vx_max: float | None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    cpg = _load_cpg(b_max)
    actor = _build_actor(B3S2_WEIGHTS)
    mod = make_gait_policy(actor, cpg, cmd_cap=cmd_cap)
    ts = torch.jit.script(mod)
    raw_pt = out_dir / "_raw.pt"
    ts.save(str(raw_pt))
    _strip_debug(raw_pt, out_dir / "final.pt")
    raw_pt.unlink()

    dep = yaml.safe_load((F3V7_DIR / "deploy.yaml").read_text(encoding="utf-8"))
    dep["twist_command"]["lin_vel_x"] = [-0.5, float(vx_max if vx_max is not None else max(7.0, cmd_cap))]
    if vx_max is not None:
        dep["vx_max"] = float(vx_max)
    dep["gait"] = {
        **dep.get("gait", {}),
        "accel": 4.0,
        "accel_launch": 12.0,
        "v_release": 3.2,
        "cmd_cap": float(cmd_cap),
        "b_max": float(b_max),
    }
    (out_dir / "deploy.yaml").write_text(yaml.safe_dump(dep, sort_keys=False), encoding="utf-8")
    shutil.copy2(F3V7_DIR / "agent.yaml", out_dir / "agent.yaml")
    return out_dir


def verify_against_f3v7(test_pt: Path) -> float:
    ref = torch.jit.load(str(F3V7_DIR / "final.pt"), map_location="cpu").eval()
    got = torch.jit.load(str(test_pt), map_location="cpu").eval()
    ref.reset()
    got.reset()
    g = torch.Generator().manual_seed(42)
    max_diff = 0.0
    with torch.no_grad():
        for step in range(2000):
            obs = torch.randn(4, 360, generator=g)
            # Exercise low, mid, and above-cap forward commands (-1 .. 9 m/s)
            obs[:, 0:18:3] = torch.tensor([[-0.8], [2.5], [6.0], [8.5]])
            y_ref = ref(obs)
            y_got = got(obs)
            diff = float((y_ref - y_got).abs().max().item())
            if diff > max_diff:
                max_diff = diff
    return max_diff


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, required=True)
    args = ap.parse_args()

    root = args.out_root
    # 0. Sanity-export cap=6.5, b_max=3.5 and verify bit-identity with F3v7/final.pt
    f3_re = export_one(root / "_verify_f3v7", cmd_cap=6.5, b_max=3.5, vx_max=None)
    max_diff = verify_against_f3v7(f3_re / "final.pt")
    print(f"[verify] Re-exported (cap=6.5, b_max=3.5) vs F3v7/final.pt over 2000x4 steps: max|diff| = {max_diff:.3e}")
    if max_diff > 1e-6:
        raise RuntimeError(f"Equivalence check failed: max_diff={max_diff}")

    # 1. Exact original F3v7 as shipped (vx_max unset -> envsuite fallback 5.0)
    orig_dir = root / "F3v7_shipped"
    orig_dir.mkdir(parents=True, exist_ok=True)
    for f in ("final.pt", "deploy.yaml", "agent.yaml"):
        shutil.copy2(F3V7_DIR / f, orig_dir / f)

    # 2. Original F3v7 (cap=6.5, b_max=3.5) with vx_max=7.0 so envsuite dash/turn actually command 7.0 m/s
    f3_vx7 = root / "F3v7_cap65"
    f3_vx7.mkdir(parents=True, exist_ok=True)
    shutil.copy2(F3V7_DIR / "final.pt", f3_vx7 / "final.pt")
    shutil.copy2(F3V7_DIR / "agent.yaml", f3_vx7 / "agent.yaml")
    dep65 = yaml.safe_load((F3V7_DIR / "deploy.yaml").read_text(encoding="utf-8"))
    dep65["vx_max"] = 7.0
    (f3_vx7 / "deploy.yaml").write_text(yaml.safe_dump(dep65, sort_keys=False), encoding="utf-8")

    # 3. Lifted clamp variants (all with vx_max=7.0 so every variant receives the identical 7.0 m/s stick in dash/turn;
    #    at raw cmd=7.0, remap_forward(7.0, 5.0, 1.5, cap) = min(8.0, cap) -> 6.5, 7.0, 7.5 m/s internally!)
    export_one(root / "B3s2_cap70", cmd_cap=7.0, b_max=3.5, vx_max=7.0)
    export_one(root / "B3s2_cap75", cmd_cap=7.5, b_max=3.5, vx_max=7.0)
    export_one(root / "B3s2_cap75_bmax50", cmd_cap=7.5, b_max=5.0, vx_max=7.0)
    print(f"[done] Exported Stage 1 variants under {root}")


if __name__ == "__main__":
    main()
