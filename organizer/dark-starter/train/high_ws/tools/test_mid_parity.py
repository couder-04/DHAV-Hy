"""Parity: actor MLP rebuilt from warm checkpoint vs final.pt mid_net (deterministic mean)."""

import sys
from pathlib import Path

import torch
import torch.nn as nn

WS = Path(__file__).resolve().parents[2]
FINAL = WS / "policy" / "final.pt"
CKPT = WS / "warm" / "mid_v3_from_final.pt"
TOL = 1e-5
torch.manual_seed(0)

try:
    from rsl_rl.modules.mlp import MLP as RslMLP

    def build(in_dim, out_dim):
        return RslMLP(in_dim, out_dim, (512, 256, 128), "elu")

    builder = "rsl_rl.modules.mlp.MLP"
except Exception as e:  # rsl_rl not importable (e.g. local box)

    def build(in_dim, out_dim):
        return nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, out_dim),
        )

    builder = f"nn.Sequential mirror (rsl_rl unavailable: {type(e).__name__})"

ck = torch.load(str(CKPT), map_location="cpu", weights_only=False)
asd = ck["actor_state_dict"]
actor = build(360, 16)
mlp_sd = {k[len("mlp.") :]: v for k, v in asd.items() if k.startswith("mlp.")}
actor.load_state_dict(mlp_sd, strict=True)
actor.eval()
std = asd["distribution.std_param"]
print(f"[parity] builder: {builder}")
print(f"[parity] std_param shape={tuple(std.shape)} min={float(std.min()):.6f} max={float(std.max()):.6f}")

ref = torch.jit.load(str(FINAL), map_location="cpu").eval().mid_net

with torch.no_grad():
    x = torch.randn(2000, 360) * 0.5
    a = actor(x)
    b = ref(x)
    d_a = float((a - b).abs().max())
    # (b) batch vs single-row consistency (actor and reference)
    singles_a = torch.cat([actor(x[i : i + 1]) for i in range(x.shape[0])])
    singles_b = torch.cat([ref(x[i : i + 1]) for i in range(x.shape[0])])
    d_batch_single_a = float((a - singles_a).abs().max())
    d_batch_single_b = float((b - singles_b).abs().max())

print(f"[parity] (a) 2000 obs ~N(0,0.5): max|actor - final.mid_net| = {d_a:.3e}")
print(f"[parity] (b) batch vs single-row: actor {d_batch_single_a:.3e}, final.mid_net {d_batch_single_b:.3e}")
ok = d_a < TOL and d_batch_single_a < TOL and d_batch_single_b < TOL
print(f"[parity] tolerance {TOL:g}: {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
