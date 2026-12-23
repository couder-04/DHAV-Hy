#!/usr/bin/env python3
"""Build a two-gear TorchScript policy with proprioceptive roughness gating.

Usage:
    python3 sf28/deploy2/build_gear_rough.py LOW_DIR HIGH_DIR OUT_DIR \\
        [--v_up 8 --v_dn 7 --n_up 3 --fade 10 --r_on 1.1 --r_off 0.7 --t_smooth 1.0] [--no_rough]
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gear_rough import GearRough, load_with_reset


def _load_deploy_params(deploy_path: Path) -> dict:
    """Read policy_dt and base_ang_vel scale from deploy.yaml if present."""
    params = {"dt": 0.02, "gyro_scale": 0.25}
    if not deploy_path.is_file():
        return params
    cfg = yaml.safe_load(deploy_path.read_text()) or {}
    if "policy_dt" in cfg:
        params["dt"] = float(cfg["policy_dt"])
    for term in cfg.get("observations", []):
        if term.get("name") == "base_ang_vel" and "scale" in term:
            params["gyro_scale"] = float(term["scale"])
    return params


def main() -> None:
    ap = argparse.ArgumentParser(description="Build roughness-gated two-gear TorchScript policy.")
    ap.add_argument("low", help="Low/mid gear policy directory (containing final.pt and deploy.yaml)")
    ap.add_argument("high", help="High/sprint gear policy directory (containing final.pt)")
    ap.add_argument("out", help="Output directory")
    ap.add_argument("--v_up", type=float, default=8.0)
    ap.add_argument("--v_dn", type=float, default=7.0)
    ap.add_argument("--n_up", type=int, default=3)
    ap.add_argument("--fade", type=int, default=10)
    ap.add_argument("--r_on", type=float, default=1.1)
    ap.add_argument("--r_off", type=float, default=0.7)
    ap.add_argument("--t_smooth", type=float, default=1.0)
    ap.add_argument("--gy_n", type=float, default=0.21)
    ap.add_argument("--wx_n", type=float, default=4.4)
    ap.add_argument("--wy_n", type=float, default=2.6)
    ap.add_argument("--gx_n", type=float, default=0.20)
    ap.add_argument("--tau_r", type=float, default=1.0)
    ap.add_argument("--no_rough", "--no-rough", action="store_true", dest="no_rough")
    args = ap.parse_args()

    low_dir = Path(args.low)
    high_dir = Path(args.high)
    out_dir = Path(args.out)

    params = _load_deploy_params(low_dir / "deploy.yaml")
    low = load_with_reset(str(low_dir / "final.pt"))
    high = load_with_reset(str(high_dir / "final.pt"))

    m = torch.jit.script(
        GearRough(
            low=low,
            high=high,
            v_up=args.v_up,
            v_dn=args.v_dn,
            n_up=args.n_up,
            fade=args.fade,
            r_on=args.r_on,
            r_off=args.r_off,
            t_smooth=args.t_smooth,
            gy_n=args.gy_n,
            wx_n=args.wx_n,
            wy_n=args.wy_n,
            gx_n=args.gx_n,
            tau_r=args.tau_r,
            dt=params["dt"],
            gyro_scale=params["gyro_scale"],
            rough_enable=not args.no_rough,
        )
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_pt = out_dir / "final.pt"
    m.save(str(out_pt))
    for fname in ("deploy.yaml", "agent.yaml"):
        src = low_dir / fname
        if src.is_file():
            shutil.copy2(str(src), str(out_dir / fname))

    # Quick low-gear parity check (below v_dn, output equals low)
    ref = torch.jit.load(str(low_dir / "final.pt"), map_location="cpu")
    m.reset()
    torch.manual_seed(0)
    d = 0.0
    hist = torch.zeros(6, 16)
    for i in range(100):
        o = torch.randn(1, 360) * 0.3
        o[0, 15] = min(5.0, args.v_dn - 1.0)
        o[0, 246:342] = hist.reshape(-1) if i > 0 else 0.0
        y = m(o.clone())
        r = ref(o.clone())
        d = max(d, float((y - r).abs().max()))
        hist = torch.cat((hist[1:], y.reshape(1, 16)), 0)
    print(
        f"[ok] {out_dir}: rough={not args.no_rough} r_on={args.r_on} r_off={args.r_off} "
        f"t_smooth={args.t_smooth} low-gear parity {d:.2e}"
    )


if __name__ == "__main__":
    main()
