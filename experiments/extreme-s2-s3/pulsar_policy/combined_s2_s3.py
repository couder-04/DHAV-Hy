"""Package the tested command path with independent, causal S2 diagnostics."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import Tensor, nn
from torch.nn import functional as F

from .s2_estimator import PhysicsResidualS2, S2_GAUSS_NAMES


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class RecurrentMember(nn.Module):
    """Claude's five-head Student-t GRU, using its original fitted scalers."""

    def __init__(self, path: Path) -> None:
        super().__init__()
        checkpoint = torch.load(path, weights_only=False, map_location="cpu")
        if checkpoint["arm"] != "gru_crop_jdrop_t" or checkpoint["in_dim"] != 60:
            raise ValueError(f"Incompatible S2 checkpoint {path}")
        self.input = nn.Linear(60, 48)
        self.body = nn.GRU(48, 64, num_layers=2, batch_first=True)
        self.head = nn.Linear(64, 10)
        for name in ("xm", "xs", "ym", "ys"):
            self.register_buffer(name, torch.from_numpy(np.asarray(checkpoint[name], dtype=np.float32)))
        self.load_state_dict({
            **{k: v for k, v in checkpoint["state"].items() if k.split(".", 1)[0] in ("input", "body", "head")},
            **{k: self.get_buffer(k) for k in ("xm", "xs", "ym", "ys")},
        })

    def forward(self, frames: Tensor) -> tuple[Tensor, Tensor]:
        hidden, _ = self.body(F.silu(self.input((frames - self.xm) / self.xs)))
        mu, log_scale = self.head(hidden[:, -1]).chunk(2, dim=-1)
        return self.ym + self.ys * mu, self.ys * log_scale.clamp(-2.5, 2.0).exp()


class CombinedS2S3(nn.Module):
    """The command path runs independently of the learned diagnostics."""

    __constants__ = ["has_recovery"]

    def __init__(self, command_policy, observer_members, physics, grip_offset: float,
                 history_size: int, command_range: Tensor, limit_commands: bool) -> None:
        super().__init__()
        self.command_policy = command_policy
        self.has_recovery = hasattr(command_policy, "recovery_weight")
        self.observer_members = nn.ModuleList(observer_members)
        self.physics = physics
        self.grip_offset = grip_offset
        self.history_size = history_size
        self.limit_commands = limit_commands
        self.torque_index = S2_GAUSS_NAMES.index("torque_headroom")
        self.register_buffer("command_range", command_range)
        self.register_buffer("grip_grid", torch.linspace(0.0, 1.4, 281))

    def _limited_input(self, obs: Tensor) -> Tensor:
        if not self.limit_commands:
            return obs
        if obs.ndim != 2 or obs.shape[1] != self.history_size * 60:
            raise ValueError("Unexpected locomotion observation shape")
        commands = obs[:, :3 * self.history_size].reshape(-1, self.history_size, 3)
        bounded = commands.clamp(min=self.command_range[:, 0], max=self.command_range[:, 1])
        # Preserve invalid inputs so the active policy's finite check still rejects them.
        bounded = torch.where(torch.isfinite(commands), bounded, commands)
        return torch.cat((bounded.flatten(1), obs[:, 3 * self.history_size:]), dim=1)

    def forward(self, obs: Tensor) -> Tensor:
        valid = torch.isfinite(obs).all(dim=1, keepdim=True)
        safe_obs = torch.where(valid, obs, torch.zeros_like(obs))
        action = self.command_policy(self._limited_input(safe_obs))
        return torch.where(valid & torch.isfinite(action).all(dim=1, keepdim=True),
                           action, torch.zeros_like(action))

    @torch.jit.export
    def recovery_weight(self, obs: Tensor) -> Tensor:
        if self.has_recovery:
            return self.command_policy.recovery_weight(self._limited_input(obs))
        return obs.new_zeros((obs.shape[0], 1))

    @torch.jit.export
    def diagnose(self, frames: Tensor) -> dict[str, Tensor]:
        """Evaluate the latest tick of a contiguous 50 Hz episode prefix (B,T,60)."""
        if frames.ndim != 3 or frames.shape[1] == 0 or frames.shape[2] != 60:
            raise ValueError("Diagnostics expect a nonempty (batch, ticks, 60) episode prefix")
        if not torch.isfinite(frames).all():
            raise ValueError("Diagnostics require a finite episode prefix")
        means: list[Tensor] = []
        scales: list[Tensor] = []
        for member in self.observer_members:
            mu, scale = member(frames)
            means.append(mu)
            scales.append(scale)
        means_by_member = torch.stack(means)
        scales_by_member = torch.stack(scales)
        z = ((self.grip_grid - means_by_member[:, :, 2:3])
             / scales_by_member[:, :, 2:3].clamp_min(1e-6))
        r = 1.0 + z.square() / 4.0
        cdf = (0.5 + 0.375 * (z / r.sqrt()) * (1.0 - z.square() / (12.0 * r))).mean(0)
        hi = (cdf < 0.1).sum(1).clamp(1, self.grip_grid.numel() - 1)
        lo = hi - 1
        f0 = cdf.gather(1, lo.unsqueeze(1)).squeeze(1)
        f1 = cdf.gather(1, hi.unsqueeze(1)).squeeze(1)
        q10 = self.grip_grid[lo] + ((0.1 - f0) / (f1 - f0).clamp_min(1e-9)) * (
            self.grip_grid[hi] - self.grip_grid[lo]
        )
        state = self.physics.zero_state(frames.shape[0], frames.device)
        estimate, state = self.physics.step(frames[:, 0], state)
        for i in range(1, frames.shape[1]):
            estimate, state = self.physics.step(frames[:, i], state)
        return {
            "claude_mean": means_by_member.mean(0),
            "claude_grip_lower": q10 - self.grip_offset,
            "claude_member_spread": means_by_member.std(dim=0, unbiased=False),
            "agy_torque_headroom_mean": estimate["mu"][:, self.torque_index],
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active", required=True, type=Path)
    parser.add_argument("--claude", required=True, type=Path, nargs=3)
    parser.add_argument("--agy", required=True, type=Path)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--limit-declared-commands", action="store_true")
    args = parser.parse_args()
    calibration = json.loads(args.calibration.read_text())
    active = torch.jit.load(str(args.active / "final.pt"), map_location="cpu").eval()
    deploy = yaml.safe_load((args.active / "deploy.yaml").read_text())
    limits = deploy["twist_command"]
    ranges = torch.tensor([limits[key] for key in ("lin_vel_x", "lin_vel_y", "ang_vel_z")])
    if ranges.shape != (3, 2) or not torch.isfinite(ranges).all() or not torch.all(ranges[:, 0] < ranges[:, 1]):
        raise ValueError("Expected finite ordered limits for all three commands")
    physics = PhysicsResidualS2(hidden_dim=96)
    physics.load_state_dict(torch.load(args.agy, map_location="cpu", weights_only=True))
    model = CombinedS2S3(active, [RecurrentMember(p) for p in args.claude],
                        physics.eval(), float(calibration["ensemble"]["conformal_offset"]),
                        int(deploy["history_size"]), ranges, args.limit_declared_commands)
    args.out.mkdir(parents=True, exist_ok=True)
    model_path = args.out / "final.pt"
    torch.jit.script(model.eval()).save(str(model_path))
    shutil.copyfile(args.active / "deploy.yaml", args.out / "deploy.yaml")
    shutil.copyfile(args.calibration, args.out / "claude-calibration.json")
    files = [args.active / "final.pt", args.active / "deploy.yaml", args.agy, args.calibration, *args.claude]
    (args.out / "BUILD.json").write_text(json.dumps({
        "sources": {p.name + f":{i}": sha256(p) for i, p in enumerate(files)},
        "exports": {p.name: sha256(p) for p in (model_path, args.out / "deploy.yaml")},
        "status": "simulation_candidate",
        "command_bounds_applied": ranges.tolist() if args.limit_declared_commands else None,
        "recovery_residual": model.has_recovery,
        "diagnostics_order": ["vx", "vy", "grip", "payload", "motor_strength"],
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
