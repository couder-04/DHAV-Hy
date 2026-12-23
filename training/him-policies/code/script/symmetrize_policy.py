"""Wrap an exported policy so it is exactly left-right symmetric.

    a = 0.5 * (pi(o) + M_a(pi(M_o(o))))

``M_o`` mirrors the term-major observation history (FL<->FR, RL<->RR, hip
abduction sign flipped; lateral and yaw components of the command, gyro,
gravity and pose command negated) and ``M_a`` mirrors the action the same way.
A policy wrapped like this cannot drift sideways or turn on a straight command
through a left-right bias, whatever its training did. Mirror maps as in
Aux-PPO's equivariant deploy policy (same observation and action contract).

Usage:
    python script/symmetrize_policy.py <model.jit.pt> [--out <model.sym.jit.pt>] [--history 6]

The output is a TorchScript file with the same 360 -> 16 signature; copy the
run's ``params/deploy.yaml`` next to it (the script does that when it exists).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
import torch.nn as nn

TERM_DIMS = (3, 3, 3, 16, 16, 16, 3)  # command, gyro, gravity, joint pos, joint vel, action, pose cmd
# Joints per leg: hip, thigh, calf, wheel; legs FL, FR, RL, RR.
PERM_16 = [4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11]
SIGN_16 = [-1.0, 1.0, 1.0, 1.0] * 4
TERM_SIGNS = {
    0: [1.0, -1.0, -1.0],   # command vx, vy, wz
    1: [-1.0, 1.0, -1.0],   # gyro wx, wy, wz
    2: [1.0, -1.0, 1.0],    # projected gravity
    6: [1.0, 1.0, -1.0],    # pose command height, pitch, roll
}


class SymmetricPolicy(nn.Module):
    def __init__(self, policy: nn.Module, history: int) -> None:
        super().__init__()
        self.policy = policy
        perm, sign = [], []
        start = 0
        for k, d in enumerate(TERM_DIMS):
            for f in range(history):
                base = start + f * d
                if d == 16:
                    perm += [base + PERM_16[j] for j in range(16)]
                    sign += SIGN_16
                else:
                    perm += [base + j for j in range(d)]
                    sign += TERM_SIGNS.get(k, [1.0] * d)
            start += d * history
        self.register_buffer("obs_perm", torch.tensor(perm, dtype=torch.long))
        self.register_buffer("obs_sign", torch.tensor(sign, dtype=torch.float32))
        self.register_buffer("act_perm", torch.tensor(PERM_16, dtype=torch.long))
        self.register_buffer("act_sign", torch.tensor(SIGN_16, dtype=torch.float32))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        a1 = self.policy(obs)
        a2 = self.policy(obs.index_select(-1, self.obs_perm) * self.obs_sign)
        return 0.5 * (a1 + a2.index_select(-1, self.act_perm) * self.act_sign)

    @torch.jit.export
    def reset(self) -> None:
        pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy")
    ap.add_argument("--out", default="")
    ap.add_argument("--history", type=int, default=6)
    args = ap.parse_args()
    src = Path(args.policy)
    out = Path(args.out) if args.out else src.with_name(src.name.replace(".jit.pt", ".sym.jit.pt"))
    inner = torch.jit.load(str(src), map_location="cpu").eval()
    sym = torch.jit.script(SymmetricPolicy(inner, args.history).eval())

    # Check: mirroring the input mirrors the output (exact equivariance).
    n = sum(TERM_DIMS) * args.history
    x = torch.randn(64, n)
    m = SymmetricPolicy(inner, args.history)
    with torch.no_grad():
        mirrored_in = sym(x.index_select(-1, m.obs_perm) * m.obs_sign)
        mirrored_out = sym(x).index_select(-1, m.act_perm) * m.act_sign
    assert torch.allclose(mirrored_in, mirrored_out, atol=1e-5), "wrapper is not equivariant"
    sym.save(str(out))
    deploy = src.parent / "params" / "deploy.yaml"
    if deploy.is_file() and out.parent != src.parent:
        (out.parent / "params").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(deploy, out.parent / "params" / "deploy.yaml")
    print(f"[sym] {src} -> {out} (equivariance check passed)")


if __name__ == "__main__":
    main()
