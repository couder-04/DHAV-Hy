#!/usr/bin/env python3
"""Export a CPG-gait checkpoint to a contract TorchScript policy.

    python scripts/export_gait.py <run>/model_N.pt [--out DIR]

The module keeps the 60-per-frame term-major input and 16-action output. It adds
CPG state (phases, amplitude, speed reference) and steps it once per call, so it
is STATEFUL: `reset()` restarts it, deploy.yaml declares this under `stateful`.
"""

import argparse, importlib.util, shutil, sys
from pathlib import Path

import torch
import torch.nn as nn
import yaml

ROOT = Path(__file__).resolve().parent.parent
_s = importlib.util.spec_from_file_location("cpg", ROOT / "xterra_loco/mjlab/gait/cpg.py")
cpg = importlib.util.module_from_spec(_s); sys.modules["cpg"] = cpg; _s.loader.exec_module(cpg)
_s = importlib.util.spec_from_file_location("export_final", ROOT / "scripts/export_final.py")
ef = importlib.util.module_from_spec(_s); _s.loader.exec_module(ef)

ONE_STEP = 60
GAIT_DIM = 10
# Term-major widths: cmd 3, ang 3, grav 3, q 16, dq 16, act 16, pose 3.
LAST_ACTION_OFFSET_FRAMES = 3 + 3 + 3 + 16 + 16


class GaitPolicy(nn.Module):
    theta: torch.Tensor
    r: torch.Tensor
    dr: torch.Tensor
    v_ref: torch.Tensor
    latch: torch.Tensor
    psi: torch.Tensor
    psi_i: torch.Tensor
    wz_hist: torch.Tensor
    ff_hist: torch.Tensor
    gait_hist: torch.Tensor

    def __init__(self, actor: nn.Module, history: int, delta: float, clearance: float,
                 press: float, freq_scale: float, coupling: float, accel: float,
                 wheel_kd: float = 0.5, tau_stance: float = 3.0,
                 accel_launch: float = 0.0, v_release: float = 2.5,
                 tau_launch_f: float = 0.0, tau_launch_r: float = 0.0, wheel_law: float = 1.0,
                 rotary: float = 0.0, yaw_k: float = 0.0, yaw_i: float = 0.0, hip_adduct: float = 0.0, hip_abduct: float = 0.5,
                 scale: float = 0.25, wheel_scale: float = 5.0, dt: float = 0.02):
        super().__init__()
        self.actor = actor
        self.history = history
        self.delta = delta
        self.clearance = clearance
        self.press = press
        self.freq_scale = freq_scale
        self.coupling = coupling
        self.accel = accel
        self.scale = scale
        self.wheel_scale = wheel_scale
        self.wheel_kd = wheel_kd
        self.tau_stance = tau_stance
        self.accel_launch = accel_launch
        self.v_release = v_release
        self.tau_launch_f = tau_launch_f
        self.tau_launch_r = tau_launch_r
        self.wheel_law = wheel_law
        self.rotary = rotary
        self.yaw_k = yaw_k
        self.yaw_i = yaw_i
        self.hip_adduct = hip_adduct
        self.hip_abduct = hip_abduct
        self.hip_scale = 0.125
        self.dt = dt
        self.action_start = LAST_ACTION_OFFSET_FRAMES * history
        self.theta = torch.zeros(0, 4)
        self.r = torch.zeros(0)
        self.dr = torch.zeros(0)
        self.v_ref = torch.zeros(0)
        self.latch = torch.zeros(0)
        self.psi = torch.zeros(0)
        self.psi_i = torch.zeros(0)
        self.wz_hist = torch.zeros(0, history)
        self.ff_hist = torch.zeros(0, history, 16)
        self.gait_hist = torch.zeros(0, history, GAIT_DIM)

    @torch.jit.export
    def reset(self) -> None:
        self.theta = torch.zeros(0, 4)

    def _init_state(self, b: int, dev: torch.device) -> None:
        psi = cpg.phase_bias(torch.zeros(b, device=dev), self.delta, self.rotary) * 6.283185307179586
        self.theta = psi
        self.r = torch.zeros(b, device=dev)
        self.dr = torch.zeros(b, device=dev)
        self.v_ref = torch.zeros(b, device=dev)
        self.latch = torch.zeros(b, device=dev)
        self.psi = torch.zeros(b, device=dev)
        self.psi_i = torch.zeros(b, device=dev)
        self.wz_hist = torch.zeros(b, self.history, device=dev)
        self.ff_hist = torch.zeros(b, self.history, 16, device=dev)
        now = cpg.gait_obs(self.theta, self.v_ref, self.freq_scale, self._gate()).unsqueeze(1)
        self.gait_hist = now.repeat(1, self.history, 1)

    def _gate(self) -> torch.Tensor:
        return cpg.launch_gate(self.latch, self.v_ref, self.v_release)

    def _ff(self) -> torch.Tensor:
        off = cpg.leg_offsets(self.theta, self.r, self.v_ref, self.clearance, self.press,
                              self.freq_scale) / self.scale    # [B,4,2]
        out = torch.zeros(off.shape[0], 16, device=off.device)
        out[:, torch.tensor([1, 5, 9, 13], device=off.device)] = off[:, :, 0]
        out[:, torch.tensor([2, 6, 10, 14], device=off.device)] = off[:, :, 1]
        w = cpg.wheel_targets(self.theta, self.v_ref, self.wheel_kd, self.tau_stance, self.freq_scale,
                              self._gate(), self.tau_launch_f, self.tau_launch_r, self.wheel_law)
        out[:, torch.tensor([3, 7, 11, 15], device=off.device)] = w / self.wheel_scale
        return out

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        b = obs.shape[0]
        if self.theta.shape[0] != b:
            self._init_state(b, obs.device)
        # The evaluator feeds back our full output as "last action"; the network
        # was trained seeing only its own residual, so remove the feed-forward.
        x = obs.clone()
        start = self.action_start
        x[:, start:start + 16 * self.history] -= self.ff_hist.reshape(b, -1)
        h = self.history
        if self.yaw_k > 0.0:
            gyro = 3 * h + 3 * (h - 1)                            # newest frame; base_ang_vel is scaled 0.25
            grav = 6 * h + 3 * (h - 1)
            rate = cpg.heading_rate(obs[:, gyro + 1] / 0.25, obs[:, gyro + 2] / 0.25,
                                    obs[:, grav + 1], obs[:, grav + 2])
            self.psi, self.psi_i, wz = cpg.yaw_hold(self.psi, self.psi_i, rate, obs[:, 3 * (h - 1) + 2],
                                                    self.v_ref, self.dt, self.yaw_k, self.yaw_i)
            self.wz_hist = torch.cat((self.wz_hist[:, 1:], wz.unsqueeze(1)), dim=1)
            x[:, torch.arange(2, 3 * h, 3, device=obs.device)] = self.wz_hist
        full = torch.cat((x, self.gait_hist.reshape(b, -1)), dim=1)
        ff = self._ff()
        raw = self.actor(full)
        out = raw + ff
        if self.hip_adduct > 0.0:
            lo, hi = cpg.hip_limits(self.hip_adduct, self.hip_abduct, obs.device)
            hips = torch.tensor([0, 4, 8, 12], device=obs.device)
            out[:, hips] = torch.max(torch.min(out[:, hips], hi / self.hip_scale), lo / self.hip_scale)
        # What was added to the network's own output, clip included: the evaluator feeds the
        # whole action back as "last action" and the network only ever saw its own.
        self.ff_hist = torch.cat((self.ff_hist[:, 1:], (out - raw).unsqueeze(1)), dim=1)
        v_cmd = obs[:, 3 * (self.history - 1)]      # newest frame of the 3-wide command term
        self.theta, self.r, self.dr, self.v_ref, self.latch = cpg.advance(
            self.theta, self.r, self.dr, self.v_ref, v_cmd, self.dt, self.delta,
            self.coupling, self.accel, self.freq_scale, self.latch, self.accel_launch, self.v_release,
            self.rotary)
        now = cpg.gait_obs(self.theta, self.v_ref, self.freq_scale, self._gate()).unsqueeze(1)
        self.gait_hist = torch.cat((self.gait_hist[:, 1:], now), dim=1)
        return out


def gait_params(run_dir: Path) -> dict:
    env = yaml.safe_load(open(run_dir / "params" / "env.yaml").read().replace("!!python", "#"))
    g = env["commands"]["gait"]
    keys = ("delta", "clearance", "press", "freq_scale", "coupling", "accel", "wheel_kd", "tau_stance",
            "accel_launch", "v_release", "tau_launch_f", "tau_launch_r", "wheel_law",
            "rotary", "yaw_k", "yaw_i", "hip_adduct", "hip_abduct")
    out = {k: float(g[k]) for k in keys if k in g}
    # Runs from before the wheel law had no wheel feed-forward at all. Never add one
    # to a policy that was not trained with it.
    out.setdefault("wheel_law", 1.0 if "tau_stance" in g else 0.0)
    return out


def build(ckpt_path: Path, yaw_i: float | None = None):
    run_dir = ckpt_path.parent
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    actor, _ = ef.build_stock_actor(ckpt, ef._activation(run_dir))
    actor.eval()
    d = yaml.safe_load(open(run_dir / "params" / "deploy.yaml"))
    history = int(d["history_size"])
    g = gait_params(run_dir)
    if yaw_i is not None:
        g["yaw_i"] = yaw_i
    return GaitPolicy(actor, history, **g).eval(), d, run_dir


def export(ckpt_path: Path, out: Path | None = None, yaw_i: float | None = None) -> Path:
    model, d, run_dir = build(ckpt_path, yaw_i)
    out = out or run_dir / "export" / ckpt_path.stem
    out.mkdir(parents=True, exist_ok=True)
    ts = torch.jit.script(model)
    ts.save(str(out / "final.pt"))
    d["observations"] = [o for o in d["observations"] if o["name"] != "gait"]
    d["num_one_step_obs"] = ONE_STEP
    d["stateful"] = {"reason": "CPG phase, amplitude, speed reference, launch latch; advances once per call"}
    d["gait"] = gait_params(run_dir)
    if yaw_i is not None:
        d["gait"]["yaw_i"] = yaw_i
    yaml.safe_dump(d, open(out / "deploy.yaml", "w"), sort_keys=False)
    shutil.copy(run_dir / "params" / "agent.yaml", out / "agent.yaml")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--yaw-i", type=float, default=None, help="heading integral, overriding the run's value")
    a = ap.parse_args()
    print(export(a.ckpt, a.out, a.yaw_i))
