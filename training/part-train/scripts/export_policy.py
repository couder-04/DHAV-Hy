#!/usr/bin/env python3
"""Self-contained TorchScript policy exporter for part_train (Round-C & Stage-3).

Example (reproduce submission/final.pt from raw checkpoint):
    python scripts/export_policy.py \
        --ckpt checkpoints/t18_C_fields0_model_499.pt \
        --agent-yaml training/logs_round_c/t18-rc-b1/params/t18_C_fields0/agent.yaml \
        --out-dir /tmp/repro_c_field_s0 \
        --round-c
"""
import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CPG_SRC = REPO_ROOT / "training/code/tpkg/mjlab/gait/cpg.py"
BASE_DEPLOY = REPO_ROOT / "submission/deploy.yaml"
BASE_AGENT = REPO_ROOT / "submission/agent.yaml"
GUARD_TEST = REPO_ROOT / "tests/test_module_guards.py"

ONE_STEP = 60
GAIT_DIM = 10
LAST_ACTION_OFFSET_FRAMES = 3 + 3 + 3 + 16 + 16


def load_cpg(b_max: float, mod_name: str):
    prev = os.environ.get("DARK_B_MAX")
    os.environ["DARK_B_MAX"] = str(b_max)
    try:
        spec = importlib.util.spec_from_file_location(mod_name, CPG_SRC)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        assert abs(float(mod.B_MAX) - float(b_max)) < 1e-9
        return mod
    finally:
        if prev is None:
            os.environ.pop("DARK_B_MAX", None)
        else:
            os.environ["DARK_B_MAX"] = prev


def build_actor_and_weights(ckpt_path: Path) -> Tuple[nn.Sequential, Dict[str, torch.Tensor]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("actor_state_dict", ckpt)
    prefix = "mlp" if "mlp.0.weight" in sd else "actor"
    layers: List[nn.Module] = []
    actor_weights: Dict[str, torch.Tensor] = {}
    idx = 0
    while f"{prefix}.{idx}.weight" in sd:
        w = sd[f"{prefix}.{idx}.weight"].detach().cpu().clone()
        b = sd[f"{prefix}.{idx}.bias"].detach().cpu().clone()
        lin = nn.Linear(w.shape[1], w.shape[0])
        with torch.no_grad():
            lin.weight.copy_(w)
            lin.bias.copy_(b)
        layers.append(lin)
        actor_weights[f"actor.{idx}.weight"] = w
        actor_weights[f"actor.{idx}.bias"] = b
        idx += 2
        if f"{prefix}.{idx}.weight" in sd:
            layers.append(nn.ELU())
    seq = nn.Sequential(*layers).eval()
    for p in seq.parameters():
        p.requires_grad_(False)
    return seq, actor_weights


def strip_debug(src: Path, dst: Path) -> None:
    with zipfile.ZipFile(src) as zi, zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as zo:
        for it in zi.infolist():
            if it.filename.endswith(".debug_pkl"):
                continue
            zo.writestr(it, zi.read(it.filename))


def make_gait_policy(
    actor: nn.Module,
    cpg,
    cmd_cap: float = 8.0,
    b_max: float = 5.0,
    wheel_lead: float = 1.2,
    accel: float = 2.5,
    accel_launch: float = 7.0,
    v_release: float = 2.5,
    cmd_lo: float = 0.0,
    cmd_k: float = 1.0,
) -> nn.Module:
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

        def __init__(self, actor_mod: nn.Module, cap: float, bmax_val: float):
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
            self.accel = float(accel)
            self.scale = 0.25
            self.wheel_scale = 5.0
            self.wheel_kd = 0.5
            self.tau_stance = 3.0
            self.accel_launch = float(accel_launch)
            self.v_release = float(v_release)
            self.tau_launch_f = 3.7
            self.tau_launch_r = 6.7
            self.wheel_law = 0.0
            self.rotary = 2.0
            self.yaw_k = 1.0
            self.yaw_i = 0.25
            self.cmd_lo = float(cmd_lo)
            self.cmd_k = float(cmd_k)
            self.cmd_cap = float(cap)
            self.b_max = float(bmax_val)
            self.wheel_lead = float(wheel_lead)
            self.wheel_r = 0.086
            self.jvel_latest_offset = (3 + 3 + 3 + 16) * self.history + 16 * (self.history - 1)
            self.wz_max = 0.5
            self.vy_max = 0.5
            self.vx_min = -0.5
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
            now = cpg.gait_obs(self.theta, self.v_ref, self.freq_scale, self._gate(), None, self.b_max).unsqueeze(1)
            self.gait_hist = now.repeat(1, self.history, 1)

        def _ff(self) -> torch.Tensor:
            off = (
                cpg.leg_offsets(
                    self.theta, self.r, self.v_ref, self.clearance, self.press,
                    self.freq_scale, self.zdrop, self.stroke, self.b_max,
                ) / self.scale
            )
            out = torch.zeros(off.shape[0], 16, device=off.device)
            out[:, torch.tensor([1, 5, 9, 13], device=off.device)] = off[:, :, 0]
            out[:, torch.tensor([2, 6, 10, 14], device=off.device)] = off[:, :, 1]
            w = cpg.wheel_targets(
                self.theta, self.v_ref, self.wheel_kd, self.tau_stance,
                self.freq_scale, self._gate(), self.tau_launch_f, self.tau_launch_r,
                self.wheel_law, self.b_max,
            )
            out[:, torch.tensor([3, 7, 11, 15], device=off.device)] = w / self.wheel_scale
            if self.lat_step > 0.0:
                hip = cpg.hip_offsets(
                    self.theta, self.r, self.v_ref, self.lat_ref,
                    self.freq_scale, self.lat_step * self.lat_sign, self.b_max,
                )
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
            x[:, vidx] = torch.where(
                vxs > self.cmd_lo,
                torch.clamp(self.cmd_lo + (vxs - self.cmd_lo) * self.cmd_k, max=self.cmd_cap),
                vxs,
            )
            x[:, vidx] = torch.clamp(x[:, vidx], min=self.vx_min)
            if self.yaw_k > 0.0:
                gyro = 3 * h + 3 * (h - 1)
                grav = 6 * h + 3 * (h - 1)
                rate = cpg.heading_rate(
                    obs[:, gyro + 1] / 0.25, obs[:, gyro + 2] / 0.25,
                    obs[:, grav + 1], obs[:, grav + 2],
                )
                self.psi, self.psi_i, wz = cpg.yaw_hold(
                    self.psi, self.psi_i, rate, obs[:, 3 * (h - 1) + 2],
                    self.v_ref, self.dt, self.yaw_k, self.yaw_i,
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
            v_cmd = torch.where(
                v_cmd > self.cmd_lo,
                torch.clamp(self.cmd_lo + (v_cmd - self.cmd_lo) * self.cmd_k, max=self.cmd_cap),
                v_cmd,
            )
            v_cmd = torch.clamp(v_cmd, min=self.vx_min)
            on_lat: Optional[torch.Tensor] = None
            if self.lat_step > 0.0:
                vy_cmd = torch.clamp(obs[:, 3 * (self.history - 1) + 1], min=-self.vy_max, max=self.vy_max)
                self.lat_ref = cpg.lat_update(self.lat_ref, vy_cmd, self.dt, self.accel)
                on_lat = cpg.lat_on(self.lat_ref, self.lat_step)
            v_wheel: Optional[torch.Tensor] = None
            if self.wheel_lead > 0.0:
                wvel_idx = torch.tensor([3, 7, 11, 15], device=obs.device) + self.jvel_latest_offset
                v_wheel = (obs[:, wvel_idx] / 0.05).mean(dim=1) * self.wheel_r
            self.theta, self.r, self.dr, self.v_ref, self.latch = cpg.advance(
                self.theta, self.r, self.dr, self.v_ref, v_cmd, self.dt,
                self.delta, self.coupling, self.accel, self.freq_scale,
                self.latch, self.accel_launch, self.v_release, self.rotary,
                5, on_lat, self.b_max, v_wheel, self.wheel_lead,
            )
            now = cpg.gait_obs(self.theta, self.v_ref, self.freq_scale, self._gate(), on_lat, self.b_max).unsqueeze(1)
            self.gait_hist = torch.cat((self.gait_hist[:, 1:], now), dim=1)
            return out

    return GaitPolicy(actor, cmd_cap, b_max).eval()


def main() -> None:
    ap = argparse.ArgumentParser(description="Export a raw rsl_rl checkpoint into TorchScript final.pt + deploy.yaml.")
    ap.add_argument("--ckpt", type=Path, default=REPO_ROOT / "checkpoints/t18_C_fields0_model_499.pt")
    ap.add_argument("--agent-yaml", type=Path, default=BASE_AGENT)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cmd-cap", type=float, default=8.0)
    ap.add_argument("--b-max", type=float, default=5.0)
    ap.add_argument("--vx-max", type=float, default=8.0)
    ap.add_argument("--round-c", action="store_true", help="Use Round-C closed-loop wheel_lead=1.2 & 1:1 forward command")
    args = ap.parse_args()

    kw = (
        dict(wheel_lead=1.2, accel=2.5, accel_launch=7.0, v_release=2.5, cmd_lo=0.0, cmd_k=1.0)
        if args.round_c
        else dict(wheel_lead=0.0, accel=4.0, accel_launch=12.0, v_release=3.2, cmd_lo=5.0, cmd_k=1.5)
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cpg = load_cpg(args.b_max, f"cpg_exp_{str(args.b_max).replace('.', '_')}")
    actor, actor_weights = build_actor_and_weights(args.ckpt)
    mod = make_gait_policy(actor, cpg, cmd_cap=args.cmd_cap, b_max=args.b_max, **kw)
    ts = torch.jit.script(mod)
    raw_pt = args.out_dir / "_raw.pt"
    ts.save(str(raw_pt))
    final_pt = args.out_dir / "final.pt"
    strip_debug(raw_pt, final_pt)
    raw_pt.unlink()
    torch.save(actor_weights, args.out_dir / "final_weights.pt")

    dep = yaml.safe_load(BASE_DEPLOY.read_text(encoding="utf-8"))
    dep["twist_command"]["lin_vel_x"] = [-0.5, float(args.vx_max)]
    dep["vx_max"] = float(args.vx_max)
    dep["commands"] = {"vx_max": float(args.vx_max)}
    dep["gait"] = {
        **dep.get("gait", {}),
        "accel": float(kw["accel"]),
        "accel_launch": float(kw["accel_launch"]),
        "v_release": float(kw["v_release"]),
        "cmd_cap": float(args.cmd_cap),
        "b_max": float(args.b_max),
        "wheel_lead": float(kw["wheel_lead"]),
    }
    (args.out_dir / "deploy.yaml").write_text(yaml.safe_dump(dep, sort_keys=False), encoding="utf-8")
    shutil.copy2(args.agent_yaml, args.out_dir / "agent.yaml")

    loaded = torch.jit.load(str(final_pt), map_location="cpu").eval()
    with torch.no_grad():
        y = loaded(torch.zeros(2, ONE_STEP * 6))
    assert y.shape == (2, 16) and torch.isfinite(y).all()
    if GUARD_TEST.exists():
        subprocess.run([sys.executable, str(GUARD_TEST), str(final_pt), str(args.cmd_cap)], check=True)
    print(f"[OK] Exported & verified {final_pt} (360 -> 16, 0 .debug_pkl)")


if __name__ == "__main__":
    main()
