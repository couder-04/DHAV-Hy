"""Exact left-right equivariant S2 belief wrapper eliminating static L/R bias."""

import io
from pathlib import Path

import torch
from torch import Tensor, nn

from deep.s4.mirror_table import belief_entries, build_table, frame_entries


def _clone_scripted_module(module: nn.Module) -> nn.Module:
    buf = io.BytesIO()
    torch.jit.save(module, buf)
    buf.seek(0)
    cloned = torch.jit.load(buf, map_location="cpu").eval()
    for parameter in cloned.parameters():
        parameter.requires_grad_(False)
    return cloned


class SymmetrizedBelief(nn.Module):
    """Wrap a streaming S2 network with ``0.5 * (S2(x) + mirror_out(S2(mirror_in(x))))``.

    Guarantees exact L/R equivariance (zero ``side_slope.mu`` and ``vy.mu`` on symmetric flat
    ground) while exposing the ``StreamingBelief`` ``reset_envs`` and ``spike_values`` interface.
    """

    frame_perm: Tensor
    frame_signs: Tensor
    belief_perm: Tensor
    belief_signs: Tensor
    spike_values: Tensor

    def __init__(self, net_orig: nn.Module, net_mir: nn.Module) -> None:
        super().__init__()
        self.net_orig = net_orig.eval()
        self.net_mir = net_mir.eval()
        frame_table = build_table(frame_entries())
        belief_table = build_table(belief_entries())
        self.register_buffer("frame_perm", torch.tensor(frame_table.permutation, dtype=torch.long))
        self.register_buffer("frame_signs", torch.tensor(frame_table.signs, dtype=torch.float32))
        self.register_buffer(
            "belief_perm", torch.tensor(belief_table.permutation, dtype=torch.long)
        )
        self.register_buffer("belief_signs", torch.tensor(belief_table.signs, dtype=torch.float32))
        spike_values = getattr(
            net_orig, "spike_values", torch.zeros(12, dtype=torch.float32)
        ).detach()
        self.register_buffer("spike_values", spike_values.clone())
        self.n_channels = int(getattr(net_orig, "n_channels", 60))

    @classmethod
    def from_path(cls, checkpoint_path: Path) -> "SymmetrizedBelief":
        """Load two independent TorchScript S2 copies from ``checkpoint_path``."""
        net_orig = torch.jit.load(str(checkpoint_path), map_location="cpu").eval()
        net_mir = torch.jit.load(str(checkpoint_path), map_location="cpu").eval()
        for module in (net_orig, net_mir):
            for parameter in module.parameters():
                parameter.requires_grad_(False)
        return cls(net_orig, net_mir)

    @classmethod
    def from_module(cls, network: nn.Module) -> "SymmetrizedBelief":
        """Clone one scripted S2 network into an independent symmetrized pair."""
        return cls(_clone_scripted_module(network), _clone_scripted_module(network))

    @torch.jit.export
    def reset_envs(self, env_mask: Tensor) -> None:
        """Reset streaming state for masked environments in both S2 branches."""
        self.net_orig.reset_envs(env_mask)
        self.net_mir.reset_envs(env_mask)

    @torch.jit.export
    def reset(self) -> None:
        """Reset batch-1 streaming state for export calls."""
        mask = torch.ones(1, dtype=torch.bool, device=self.frame_perm.device)
        self.net_orig.reset_envs(mask)
        self.net_mir.reset_envs(mask)

    def forward(self, channels: Tensor) -> Tensor:
        """Return equivariant float32 ``(batch, 113)`` belief for ``(batch, 60)`` channels."""
        orig_belief = self.net_orig(channels).float()
        mirrored_in = channels.index_select(1, self.frame_perm) * self.frame_signs
        mir_belief = self.net_mir(mirrored_in).float()
        unmirrored = mir_belief.index_select(1, self.belief_perm) * self.belief_signs
        return 0.5 * (orig_belief + unmirrored)
