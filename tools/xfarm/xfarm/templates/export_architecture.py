"""Rebuild the exported actor as a plain torch module (no rsl_rl / mjlab needed).

    from architecture import load_actor
    actor = load_actor(".")            # reads architecture.json + actor_weights.npz
    actions = actor(obs)               # (N, obs_dim) -> (N, act_dim)

``policy.pt`` (TorchScript) is the reference; this file exists so the network can
be inspected, re-exported or ported without the training stack.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

ACT = {"elu": nn.ELU, "relu": nn.ReLU, "tanh": nn.Tanh, "leaky_relu": nn.LeakyReLU, "silu": nn.SiLU,
       "sigmoid": nn.Sigmoid, "softsign": nn.Softsign, "mish": nn.Mish, "identity": nn.Identity}


class Actor(nn.Module):
    def __init__(self, arch: dict):
        super().__init__()
        self.empirical = arch["normalizer"]["type"] == "empirical"
        self.eps = float(arch["normalizer"].get("eps", 1e-2))
        self.register_buffer("obs_mean", torch.zeros(arch["obs_dim"]))
        self.register_buffer("obs_std", torch.ones(arch["obs_dim"]))
        layers: list[nn.Module] = []
        for i, la in enumerate(arch["layers"]):
            layers.append(nn.Linear(la["in"], la["out"]))
            if i < len(arch["layers"]) - 1:
                layers.append(ACT[arch["activation"]]())
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.empirical:
            x = (x - self.obs_mean) / (self.obs_std + self.eps)
        return self.mlp(x)


def load_actor(folder: str | Path = ".") -> Actor:
    folder = Path(folder)
    arch = json.loads((folder / "architecture.json").read_text(encoding="utf-8"))
    w = np.load(folder / "actor_weights.npz")
    actor = Actor(arch)
    lin = [m for m in actor.mlp if isinstance(m, nn.Linear)]
    with torch.no_grad():
        for i, m in enumerate(lin):
            m.weight.copy_(torch.from_numpy(w[f"W{i}"]))
            m.bias.copy_(torch.from_numpy(w[f"b{i}"]))
        if actor.empirical:
            actor.obs_mean.copy_(torch.from_numpy(w["obs_mean"]))
            actor.obs_std.copy_(torch.from_numpy(w["obs_std"]))
    return actor.eval()


if __name__ == "__main__":
    a = load_actor(Path(__file__).parent)
    ref = torch.jit.load(str(Path(__file__).parent / "policy.pt"), map_location="cpu")
    x = torch.randn(16, a.mlp[0].in_features)
    with torch.no_grad():
        print("max |architecture.py - policy.pt| =", float((a(x) - ref(x)).abs().max()))
