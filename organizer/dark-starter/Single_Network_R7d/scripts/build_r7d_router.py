"""Wrap a stripped 768-512-256 ELU MLP with the R7d zero-fall command-shaping guard and export identity-stripped final.pt + final_weights.pt."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn


class CommandShapedPolicyR7d(nn.Module):
    def __init__(
        self,
        base: torch.jit.ScriptModule,
        vmax_clean: float = 7.2,
        std_lo: float = 0.024,
        std_hi: float = 0.032,
        roll_lo: float = 0.105,
        roll_hi: float = 0.145,
        roll_cap_vx: float = 4.8,
        decay: float = 0.996,
        dn_cap_vx: float = 2.5,
        steep_lo: float = 0.34,
    ) -> None:
        super().__init__()
        self.base = base
        self.vmax_clean = float(vmax_clean)
        self.std_lo = float(std_lo)
        self.std_hi = float(std_hi)
        self.roll_lo = float(roll_lo)
        self.roll_hi = float(roll_hi)
        self.roll_cap_vx = float(roll_cap_vx)
        self.decay = float(decay)
        self.dn_cap_vx = float(dn_cap_vx)
        self.steep_lo = float(steep_lo)
        self.register_buffer("wob_ema", torch.zeros(1, 1))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        b = obs.shape[0]
        cmd_h = obs[:, 0:30].reshape(b, 10, 3)
        g_h = obs[:, 60:90].reshape(b, 10, 3)
        newest_la = obs[:, 554:570]
        fresh = newest_la.abs().sum(dim=1, keepdim=True) == 0.0
        vx_raw = cmd_h[:, -1, 0:1]

        gy_std = torch.std(g_h[:, :, 1], dim=1, unbiased=False, keepdim=True)
        gy_abs_max = torch.max(torch.abs(g_h[:, :, 1]), dim=1, keepdim=True).values
        g_std = torch.clamp((gy_std - self.std_lo) / max(self.std_hi - self.std_lo, 1e-4), 0.0, 1.0)
        g_roll = torch.clamp((gy_abs_max - self.roll_lo) / max(self.roll_hi - self.roll_lo, 1e-4), 0.0, 1.0)
        in_sprint = (vx_raw > 5.2).float()
        inst = in_sprint * torch.maximum(g_std, g_roll)

        reset_hold = fresh | (vx_raw < 2.5)
        prev = torch.where(reset_hold, torch.zeros_like(inst), self.wob_ema[:b])
        wob_score = torch.maximum(inst, self.decay * prev)
        self.wob_ema = wob_score.detach()

        vx_cap = self.vmax_clean - wob_score * (self.vmax_clean - self.roll_cap_vx)

        gx_abs = torch.abs(torch.mean(g_h[:, :, 0], dim=1, keepdim=True))
        g_mod = torch.clamp((gx_abs - 0.12) / 0.08, 0.0, 1.0)
        g_steep = torch.clamp((gx_abs - self.steep_lo) / 0.07, 0.0, 1.0)
        slope_cap = self.vmax_clean - g_mod * (self.vmax_clean - self.dn_cap_vx) - g_steep * (self.dn_cap_vx - 1.2)
        vx_cap = torch.minimum(vx_cap, slope_cap)

        vx_h_capped = torch.where(
            cmd_h[:, :, 0:1] > 0.0,
            torch.minimum(cmd_h[:, :, 0:1], vx_cap.unsqueeze(1)),
            cmd_h[:, :, 0:1],
        )
        cmd_new = torch.cat([vx_h_capped, cmd_h[:, :, 1:3]], dim=2).reshape(b, 30)
        obs_new = torch.cat([cmd_new, obs[:, 30:]], dim=1)
        return self.base(obs_new)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("base_pt", help="Stripped 768-512-256 base TorchScript MLP")
    ap.add_argument("out_pt", help="Output R7d TorchScript policy (.pt)")
    ap.add_argument("out_weights", help="Output state_dict (.pt)")
    args = ap.parse_args()

    base = torch.jit.load(args.base_pt, map_location="cpu").eval()
    mod = CommandShapedPolicyR7d(base).eval()
    scripted = torch.jit.script(mod)
    Path(args.out_pt).parent.mkdir(parents=True, exist_ok=True)
    scripted._save_for_lite_interpreter(args.out_pt) if False else scripted.save(args.out_pt, _extra_files={})
    torch.save(scripted.state_dict(), args.out_weights)
    print(f"Exported R7d -> {args.out_pt} ({Path(args.out_pt).stat().st_size} bytes)")


if __name__ == "__main__":
    main()
