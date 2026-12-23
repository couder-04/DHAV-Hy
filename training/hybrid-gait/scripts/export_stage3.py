#!/usr/bin/env python3
"""Stage 3 exporter & separate HPC CPU-eval bundle builder for the 6 Stage 3 arms.

Reads finished checkpoints from the 3 Rudra training jobs (or explicit directory),
exports each of the 18 runs (6 arms x 3 seeds: A0, A1, A2a, A2b, A3, A123) into
`hybrid_gait/runs/stage3_speed_fixes/candidates/<arm>_s<seed>/` with:
  - `final.pt`         : clean TorchScript policy (360 obs -> 16 actions @ 50 Hz)
  - `final_weights.pt` : actor-only state_dict (`actor.{0,2,4,6}.{weight,bias}`)
  - `deploy.yaml`      : contract config (`commands.vx_max: 8.0`, `policy_dt: 0.02`)
  - `agent.yaml`       : training agent config

Also stages three separate CPU-only HPC eval bundles (`gpus: 0`) under
`GPU_Runner/release-src/eval-t18-sf-b{1,2,3}` and `GPU_Runner/jobs/eval-t18-sf-b{1,2,3}.yaml`.
"""
import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Optional, Union

import torch
import torch.nn as nn
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
F3V7_DIR = REPO_ROOT / "dark/hybrid_gait/candidates/F3v7"
SPEED_FIXES_DIR = REPO_ROOT / "xfarm/experiments/t18-speed-fixes"
CPG_SRC = SPEED_FIXES_DIR / "code/tpkg/mjlab/gait/cpg.py"
ARMS_DIR = SPEED_FIXES_DIR / "arms"
GUARD_TEST = REPO_ROOT / "hybrid_gait/tests/test_module_guards.py"

ONE_STEP = 60
GAIT_DIM = 10
LAST_ACTION_OFFSET_FRAMES = 3 + 3 + 3 + 16 + 16

BATCHES = {
    "b1": ["A0", "A1"],
    "b2": ["A2a", "A2b"],
    "b3": ["A3", "A123"],
}
SEEDS = [0, 1, 2]


def load_cpg(b_max: float, mod_name: str):
    prev = os.environ.get("DARK_B_MAX")
    os.environ["DARK_B_MAX"] = str(b_max)
    try:
        spec = importlib.util.spec_from_file_location(mod_name, CPG_SRC)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        assert abs(float(mod.B_MAX) - float(b_max)) < 1e-9, f"B_MAX mismatch: {mod.B_MAX} != {b_max}"
        return mod
    finally:
        if prev is None:
            os.environ.pop("DARK_B_MAX", None)
        else:
            os.environ["DARK_B_MAX"] = prev


def build_actor_and_weights(ckpt_path: Path) -> tuple[nn.Sequential, dict[str, torch.Tensor]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("actor_state_dict", ckpt)
    prefix = "mlp" if "mlp.0.weight" in sd else "actor"
    layers: list[nn.Module] = []
    actor_weights: dict[str, torch.Tensor] = {}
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
    b_max: float = 3.5,
    wheel_lead: float = 0.0,
    accel: float = 4.0,
    accel_launch: float = 12.0,
    v_release: float = 3.2,
    cmd_lo: float = 5.0,
    cmd_k: float = 1.5,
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
                    self.theta,
                    self.r,
                    self.v_ref,
                    self.clearance,
                    self.press,
                    self.freq_scale,
                    self.zdrop,
                    self.stroke,
                    self.b_max,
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
                self.b_max,
            )
            out[:, torch.tensor([3, 7, 11, 15], device=off.device)] = w / self.wheel_scale
            if self.lat_step > 0.0:
                hip = cpg.hip_offsets(
                    self.theta,
                    self.r,
                    self.v_ref,
                    self.lat_ref,
                    self.freq_scale,
                    self.lat_step * self.lat_sign,
                    self.b_max,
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
                self.b_max,
                v_wheel,
                self.wheel_lead,
            )
            now = cpg.gait_obs(self.theta, self.v_ref, self.freq_scale, self._gate(), on_lat, self.b_max).unsqueeze(1)
            self.gait_hist = torch.cat((self.gait_hist[:, 1:], now), dim=1)
            return out

    return GaitPolicy(actor, cmd_cap, b_max).eval()


def export_checkpoint(
    ckpt_path: Path,
    out_dir: Path,
    cmd_cap: float,
    b_max: float,
    vx_max: float,
    agent_yaml: Path | None = None,
    wheel_lead: float = 0.0,
    accel: float = 4.0,
    accel_launch: float = 12.0,
    v_release: float = 3.2,
    cmd_lo: float = 5.0,
    cmd_k: float = 1.5,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    mod_name = f"cpg_bmax_{str(b_max).replace('.', '_')}"
    cpg = load_cpg(b_max, mod_name)
    actor, actor_weights = build_actor_and_weights(ckpt_path)
    mod = make_gait_policy(
        actor,
        cpg,
        cmd_cap=cmd_cap,
        b_max=b_max,
        wheel_lead=wheel_lead,
        accel=accel,
        accel_launch=accel_launch,
        v_release=v_release,
        cmd_lo=cmd_lo,
        cmd_k=cmd_k,
    )
    ts = torch.jit.script(mod)
    raw_pt = out_dir / "_raw.pt"
    ts.save(str(raw_pt))
    strip_debug(raw_pt, out_dir / "final.pt")
    raw_pt.unlink()
    torch.save(actor_weights, out_dir / "final_weights.pt")

    dep = yaml.safe_load((F3V7_DIR / "deploy.yaml").read_text(encoding="utf-8"))
    dep["twist_command"]["lin_vel_x"] = [-0.5, float(vx_max)]
    dep["vx_max"] = float(vx_max)
    dep["commands"] = {"vx_max": float(vx_max)}
    dep["gait"] = {
        **dep.get("gait", {}),
        "accel": float(accel),
        "accel_launch": float(accel_launch),
        "v_release": float(v_release),
        "cmd_cap": float(cmd_cap),
        "b_max": float(b_max),
        "wheel_lead": float(wheel_lead),
    }
    (out_dir / "deploy.yaml").write_text(yaml.safe_dump(dep, sort_keys=False), encoding="utf-8")
    src_agent = agent_yaml if agent_yaml is not None and agent_yaml.is_file() else (F3V7_DIR / "agent.yaml")
    shutil.copy2(src_agent, out_dir / "agent.yaml")

    # Verify export contract (360-dim obs -> 16-dim action) + module guards
    loaded = torch.jit.load(str(out_dir / "final.pt"), map_location="cpu").eval()
    loaded.reset()
    with torch.no_grad():
        y = loaded(torch.zeros(2, 360))
    assert y.shape == (2, 16), f"Unexpected output shape {y.shape}"
    # Guard saturation occurs at raw stick v_sat where cmd_lo + cmd_k * (v_sat - cmd_lo) == cmd_cap
    v_sat = cmd_lo + max(0.0, cmd_cap - cmd_lo) / cmd_k
    r = subprocess.run(
        [sys.executable, str(GUARD_TEST), str(out_dir / "final.pt"), f"{v_sat:.6f}"],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"Guard check failed for {out_dir}:\n{r.stdout}\n{r.stderr}")
    return out_dir


def find_latest_ckpt(search_roots: list[Path], arm: str, seed: int) -> tuple[Path, Path | None]:
    tag = f"t18_{arm}s{seed}"
    matches: list[tuple[int, Path]] = []
    agent_yaml: Path | None = None
    for root in search_roots:
        for p in root.rglob(f"{tag}_model_*.pt"):
            m = re.search(r"_model_(\d+)\.pt$", p.name)
            if m:
                matches.append((int(m.group(1)), p))
        for ay in root.rglob(f"params/{tag}/agent.yaml"):
            agent_yaml = ay
    if not matches:
        raise FileNotFoundError(f"No checkpoint found for {tag} under {search_roots}")
    matches.sort(key=lambda x: x[0])
    return matches[-1][1], agent_yaml


EVAL_JOB_PY = '''#!/usr/bin/env python3
"""Separate CPU-only envsuite v1.2.2 evaluation job (23 scenarios x 3 seeds)."""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch

torch.set_num_threads(1)

from envsuite.api import evaluate

HERE = Path.cwd()
OUT = Path(os.environ["XTERRA_OUT"]) / "eval_v122"
ASSETS_DIR = Path(os.environ["DHAV_ASSETS_DIR"])


def main() -> None:
    cand_root = HERE / "candidates"
    names = sorted(p.name for p in cand_root.iterdir() if (p / "final.pt").is_file())
    workers = int(os.environ.get("STAGE3_EVAL_WORKERS", "32"))
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"[eval-job] Evaluating {len(names)} policies: {names} (workers={workers})", flush=True)
    for name in names:
        pol = cand_root / name / "final.pt"
        dep = cand_root / name / "deploy.yaml"
        dst = OUT / name
        t0 = time.monotonic()
        print(f"=== [start] {name} ===", flush=True)
        res = evaluate(
            str(pol),
            deploy=str(dep),
            out_dir=str(dst),
            suite="v1.2.2",
            episodes=3,
            seed=0,
            workers=workers,
            video=False,
            step_logs=False,
            plots="none",
            assets_dir=str(ASSETS_DIR),
            quiet=False,
        )
        dt = time.monotonic() - t0
        agg = res["aggregate"]
        sel = res["selection"]
        print(
            f"=== [done] {name} in {dt:.1f}s | scenarios={len(res['scenarios'])} "
            f"gate={sel['gate']['pass']} score={agg['score']} falls={agg['falls']} "
            f"robust={sel['robust_speed_mps']} top={sel['nominal_top_speed_mps']} "
            f"mrs={sel['max_reliable_speed_mps']} dash={sel['dash']} ===",
            flush=True,
        )


if __name__ == "__main__":
    main()
'''


def stage_eval_bundles(
    cand_root: Path,
    gpu_runner_root: Path,
    server_map: dict[str, str] | None = None,
    batches_map: dict[str, list[str]] | None = None,
    tag_prefix: str = "eval-t18-sf",
    goal_prefix: str = "Stage 3",
) -> list[Path]:
    cards_written: list[Path] = []
    bmap = batches_map or BATCHES
    for bkey, arms in bmap.items():
        bname = f"{tag_prefix}-{bkey}"
        rel_code = f"release-src/{bname}"
        src_dir = gpu_runner_root / rel_code
        if src_dir.exists():
            shutil.rmtree(src_dir)
        (src_dir / "candidates").mkdir(parents=True, exist_ok=True)
        for arm in arms:
            for seed in SEEDS:
                cname = f"{arm}_s{seed}"
                shutil.copytree(cand_root / cname, src_dir / "candidates" / cname)
        (src_dir / "eval_job.py").write_text(EVAL_JOB_PY, encoding="utf-8")

        srv = (server_map or {}).get(bkey, "rudra")
        card = {
            "goal": f"{goal_prefix} separate v1.2.2 eval {bkey} ({'+'.join(arms)}, seeds 0..2)",
            "submitter": "team",
            "code": rel_code,
            "command": "python eval_job.py",
            "est_hours": 0.35,
            "gpus": 0,
            "cpus": 32,
            "server": srv,
        }
        card_path = gpu_runner_root / "jobs" / f"{bname}.yaml"
        card_path.write_text(yaml.safe_dump(card, sort_keys=False), encoding="utf-8")
        cards_written.append(card_path)
    return cards_written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-ckpt", type=Path, help="Optional single checkpoint to smoke-test export into --out-root")
    ap.add_argument(
        "--results-dirs",
        type=Path,
        nargs="*",
        default=[
            REPO_ROOT / "GPU_Runner/results/xterra_5016",
            REPO_ROOT / "GPU_Runner/results/xterra_5017",
            REPO_ROOT / "GPU_Runner/results/xterra_5018",
        ],
    )
    ap.add_argument(
        "--out-root",
        type=Path,
        default=REPO_ROOT / "hybrid_gait/runs/stage3_speed_fixes",
    )
    ap.add_argument("--cmd-cap", type=float, default=8.0)
    ap.add_argument("--vx-max", type=float, default=8.0)
    ap.add_argument("--round-c", action="store_true", help="Export Round-C arms (C_full, C_nostairs, C_field) with wheel_lead=1.2 and 1:1 cmd")
    ap.add_argument("--stage-eval-jobs", action="store_true")
    args = ap.parse_args()

    rc_kw = (
        dict(wheel_lead=1.2, accel=2.5, accel_launch=7.0, v_release=2.5, cmd_lo=0.0, cmd_k=1.0)
        if args.round_c
        else dict()
    )

    if args.smoke_ckpt is not None:
        smoke_dir = args.out_root / "_smoke"
        export_checkpoint(args.smoke_ckpt, smoke_dir, cmd_cap=args.cmd_cap, b_max=5.0, vx_max=args.vx_max, **rc_kw)
        print(f"[smoke] Exported & verified {smoke_dir / 'final.pt'} (cmd_cap={args.cmd_cap}, b_max=5.0, vx_max={args.vx_max}, round_c={args.round_c})")
        return

    batches = {"b1": ["C_full"], "b2": ["C_nostairs"], "b3": ["C_field"]} if args.round_c else BATCHES
    cand_root = args.out_root / "candidates"
    manifest: dict[str, dict] = {}
    for bkey, arms in batches.items():
        for arm in arms:
            arm_cfg = json.loads((ARMS_DIR / f"{arm}.json").read_text(encoding="utf-8"))
            b_max = float(arm_cfg.get("DARK_B_MAX", "3.5"))
            w_lead = float(arm_cfg.get("DARK_CPG_WHEEL_LEAD", "0.0")) if args.round_c else 0.0
            run_kw = {**rc_kw, "wheel_lead": w_lead} if args.round_c else {}
            for seed in SEEDS:
                ckpt_path, agent_yaml = find_latest_ckpt(args.results_dirs, arm, seed)
                cname = f"{arm}_s{seed}"
                out_dir = cand_root / cname
                export_checkpoint(
                    ckpt_path=ckpt_path,
                    out_dir=out_dir,
                    cmd_cap=args.cmd_cap,
                    b_max=b_max,
                    vx_max=args.vx_max,
                    agent_yaml=agent_yaml,
                    **run_kw,
                )
                manifest[cname] = {
                    "arm": arm,
                    "seed": seed,
                    "ckpt": str(ckpt_path),
                    "cmd_cap": args.cmd_cap,
                    "b_max": b_max,
                    "vx_max": args.vx_max,
                }
                print(f"[exported] {cname} <- {ckpt_path.name} (cap={args.cmd_cap}, b_max={b_max}, vx_max={args.vx_max})")

    (args.out_root / "export_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if args.stage_eval_jobs:
        # Put b1 & b2 on rudra CPU (564 free cores) and b3 on a100 CPU (155 free cores) for max parallelism
        cards = stage_eval_bundles(
            cand_root,
            REPO_ROOT / "GPU_Runner",
            server_map={"b1": "rudra", "b2": "rudra", "b3": "a100"},
            batches_map=batches,
            tag_prefix="eval-t18-rc" if args.round_c else "eval-t18-sf",
            goal_prefix="Round-C" if args.round_c else "Stage 3",
        )
        for c in cards:
            print(f"[staged-eval-card] {c}")


if __name__ == "__main__":
    main()
