"""Replace the streaming S2 grip distribution with Sai's calibrated GRU ensemble."""

import argparse
from pathlib import Path

import torch
from torch import Tensor, nn

from deep.s1.frame_layout import FRAME_SIZE
from deep.s2.belief_vector import belief_column

GRIP_HEAD = 2


class GripMember(nn.Module):
    """A deploy member with persistent state for the one-tick inference path."""

    def __init__(self, member: nn.Module) -> None:
        super().__init__()
        self.input = member.input
        self.body = member.body
        self.head = member.head
        self.grip_head = GRIP_HEAD
        for name in ("xm", "xs", "ym", "ys"):
            self.register_buffer(name, getattr(member, name).detach())
        self.register_buffer("hidden", self.xm.new_empty((0, 0, 0)), persistent=False)

    def _transform(self, frames: Tensor) -> Tensor:
        return torch.nn.functional.silu(self.input((frames - self.xm) / self.xs))

    def _read_grip(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        mu, log_scale = self.head(hidden).chunk(2, dim=-1)
        mean = self.ym + self.ys * mu
        scale = self.ys * log_scale.clamp(-2.5, 2.0).exp()
        return mean[..., self.grip_head], scale[..., self.grip_head]

    def forward(self, frames: Tensor) -> tuple[Tensor, Tensor]:
        """Advance the recurrent state by one frame per robot."""
        previous = self.hidden if self.hidden.shape[1] == frames.shape[0] else None
        output, self.hidden = self.body.forward__0(self._transform(frames[:, None]), previous)
        return self._read_grip(output[:, 0])

    def sequence(self, frames: Tensor) -> tuple[Tensor, Tensor]:
        """Predict grip at every tick without changing the streaming state."""
        output, _ = self.body.forward__0(self._transform(frames), None)
        return self._read_grip(output)

    def reset_envs(self, mask: Tensor) -> None:
        """Clear recurrent state for the selected robots."""
        if self.hidden.numel() > 0:
            self.hidden = self.hidden.masked_fill(mask[None, :, None], 0.0)


class GripEnsemble(nn.Module):
    """Run the three exported members and reproduce the calibrated mixture q10."""

    def __init__(self, sai: nn.Module) -> None:
        super().__init__()
        # The 1 Dec grip-fusion exports name the ensemble ``members``; older ones
        # ``observer_members`` (same three GRUs, grip at column GRIP_HEAD).
        ensemble = sai.observer_members if hasattr(sai, "observer_members") else sai.members
        self.members = nn.ModuleList(GripMember(member) for member in ensemble.children())
        self.register_buffer("grid", sai.grip_grid.detach().reshape(-1))
        self.offset = float(sai.grip_offset)

    def _combine(self, means: Tensor, scales: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        mean = means.mean(0)
        # Student-t(df=4) has variance 2*scale². Add the between-member variance.
        variance = means.var(0, unbiased=False) + 2.0 * scales.square().mean(0)
        z = (self.grid - means.unsqueeze(-1)) / scales.unsqueeze(-1).clamp_min(1e-6)
        r = 1.0 + z.square() / 4.0
        cdf = (0.5 + 0.375 * (z / r.sqrt()) * (1.0 - z.square() / (12.0 * r))).mean(0)
        high = (cdf < 0.1).sum(dim=-1).clamp(1, self.grid.numel() - 1)
        low = high - 1
        low_cdf = cdf.gather(-1, low.unsqueeze(-1)).squeeze(-1)
        high_cdf = cdf.gather(-1, high.unsqueeze(-1)).squeeze(-1)
        fraction = (0.1 - low_cdf) / (high_cdf - low_cdf).clamp_min(1e-9)
        lower = self.grid[low] + fraction * (self.grid[high] - self.grid[low])
        return mean, variance.sqrt(), lower - self.offset

    def forward(self, frames: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return the mean, standard deviation, and calibrated q10 for one tick."""
        means, scales = [], []
        for member in self.members:
            mean, scale = member(frames)
            means.append(mean)
            scales.append(scale)
        return self._combine(torch.stack(means), torch.stack(scales))

    @torch.jit.ignore
    def sequence(self, frames: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Evaluate every prefix from reset for an offline report."""
        means, scales = zip(*(member.sequence(frames) for member in self.members), strict=True)
        return self._combine(torch.stack(means), torch.stack(scales))

    def reset_envs(self, mask: Tensor) -> None:
        """Apply the same robot-reset mask to every ensemble member."""
        for member in self.members:
            member.reset_envs(mask)


class CombinedS2(nn.Module):
    """One tick in, 113 belief columns out. The grip q10 has a separate accessor."""

    def __init__(self, ours: nn.Module, grip: GripEnsemble, *, use_combined: bool = True) -> None:
        super().__init__()
        self.ours = ours
        self.grip = grip
        self.use_combined = use_combined
        self.frame_size = FRAME_SIZE
        self.grip_p = belief_column("grip", "p")
        self.grip_mu = belief_column("grip", "mu")
        self.grip_sigma = belief_column("grip", "sigma")
        self.register_buffer("lower", torch.empty(0), persistent=False)

    @torch.jit.export
    def reset_envs(self, mask: Tensor) -> None:
        """Reset both streaming networks for the selected robots."""
        self.ours.reset_envs(mask)
        self.grip.reset_envs(mask)
        if self.lower.numel() > 0:
            self.lower = self.lower.masked_fill(mask, float("nan"))

    @torch.jit.export
    def grip_lower(self) -> Tensor:
        """Return Sai's calibrated q10 for the last tick in combined mode."""
        return self.lower

    def forward(self, frames: Tensor) -> Tensor:
        """Return the original S2 layout with the grip distribution selected at export."""
        belief = self.ours(frames)
        if not self.use_combined:
            return belief
        if frames.ndim != 2 or frames.shape[1] != self.frame_size:
            raise ValueError("combined S2 requires (batch, 60) S1 frames")
        mean, sigma, self.lower = self.grip(frames)
        result = belief.clone()
        # The continuous ensemble has no point mass at the original training spike.
        result[:, self.grip_p] = 0
        result[:, self.grip_mu] = mean
        result[:, self.grip_sigma] = sigma
        return result


def load_grip(repo: Path) -> GripEnsemble:
    """Extract the observer and calibration from Sai's existing CPU deploy artifact."""
    sai = torch.jit.load(str(repo / "policy" / "final.pt"), map_location="cpu").eval()
    return GripEnsemble(sai).eval().requires_grad_(False)


def main() -> None:
    """Write the selected streaming belief module as TorchScript."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ours", type=Path, required=True, help="streaming S2 TorchScript")
    parser.add_argument("--sai-repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ours-only", action="store_true")
    args = parser.parse_args()
    ours = torch.jit.load(str(args.ours), map_location="cpu").eval()
    for parameter in ours.parameters():
        parameter.requires_grad_(False)
    model = CombinedS2(ours, load_grip(args.sai_repo), use_combined=not args.ours_only).eval()
    torch.jit.script(model).save(str(args.output))


if __name__ == "__main__":
    main()

