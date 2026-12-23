#!/usr/bin/env python3
"""Wrap an exported TorchScript policy with YawKit3 v2 and copy its deploy.yaml."""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from yawkit3_v3 import wrap_policy


def _load_deploy_params(deploy_path: Path) -> dict:
    params = {"wz_max": 0.5, "dt": 0.02, "gyro_scale": 0.25, "jvel_scale": 0.05}
    if not deploy_path.is_file():
        return params
    cfg = yaml.safe_load(deploy_path.read_text()) or {}
    tw = cfg.get("twist_command", {})
    if "ang_vel_z" in tw and len(tw["ang_vel_z"]) == 2:
        lo, hi = float(tw["ang_vel_z"][0]), float(tw["ang_vel_z"][1])
        params["wz_max"] = max(abs(lo), abs(hi))
    if "policy_dt" in cfg:
        params["dt"] = float(cfg["policy_dt"])
    for term in cfg.get("observations", []):
        name = term.get("name")
        if name == "base_ang_vel" and "scale" in term:
            params["gyro_scale"] = float(term["scale"])
        elif name == "joint_vel_rel" and "scale" in term:
            params["jvel_scale"] = float(term["scale"])
    return params


def main() -> None:
    ap = argparse.ArgumentParser(description="Wrap a TorchScript policy with YawKit3 v2.")
    ap.add_argument("in_pt")
    ap.add_argument("out_pt")
    ap.add_argument("--no-spin", action="store_true")
    ap.add_argument("--no-hold", action="store_true")
    ap.add_argument("--no-bias", action="store_true")
    ap.add_argument("--no-gyro-cal", action="store_true")
    ap.add_argument("--no-tilt-cal", action="store_true")
    ap.add_argument("--kp", type=float, default=2.0)
    ap.add_argument("--ki", type=float, default=0.5)
    ap.add_argument("--bias-hold-s", type=float, default=1.0)
    ap.add_argument("--tilt-max-deg", type=float, default=5.0)
    ap.add_argument("--tilt-cal-max-gxy", type=float, default=0.08)
    ap.add_argument("--low-vx-wz-cap", type=float, default=0.14)
    ap.add_argument("--low-vx-thresh", type=float, default=2.6)
    ap.add_argument("--hold-slew", type=float, default=1e9)
    ap.add_argument("--hold-tau", type=float, default=0.0)
    ap.add_argument("--psi-max", type=float, default=1e9)
    ap.add_argument("--psi-leak", type=float, default=0.0)
    ap.add_argument("--hold-v-ref", type=float, default=0.0)
    ap.add_argument("--hold-kd", type=float, default=0.0)
    ap.add_argument("--hold-max", type=float, default=0.6)
    ap.add_argument("--deadband", type=float, default=0.02)
    ap.add_argument("--debug-steps", type=int, default=0)
    ap.add_argument("--still-all-joints", action="store_true")
    ap.add_argument("--still-gyro-max", type=float, default=0.3)
    ap.add_argument("--bias-alpha", type=float, default=0.0)
    ap.add_argument("--bias-skip-s", type=float, default=1.0)
    ap.add_argument("--no-integrate-always", action="store_true")
    args = ap.parse_args()

    in_path = Path(args.in_pt)
    out_path = Path(args.out_pt)
    deploy_in = in_path.parent / "deploy.yaml"
    params = _load_deploy_params(deploy_in)

    inner = torch.jit.load(str(in_path), map_location="cpu")
    inner.eval()

    wrapped = wrap_policy(
        inner,
        spin_enable=not args.no_spin,
        bias_enable=not args.no_bias,
        hold_enable=not args.no_hold,
        gyro_cal_enable=not args.no_gyro_cal,
        tilt_cal_enable=not args.no_tilt_cal,
        wz_max=params["wz_max"],
        kp=args.kp,
        ki=args.ki,
        dt=params["dt"],
        bias_hold_s=args.bias_hold_s,
        tilt_max_deg=args.tilt_max_deg,
        tilt_cal_max_gxy=args.tilt_cal_max_gxy,
        low_vx_wz_cap=args.low_vx_wz_cap,
        low_vx_thresh=args.low_vx_thresh,
        hold_slew=args.hold_slew, hold_tau=args.hold_tau, psi_max=args.psi_max, psi_leak=args.psi_leak,
        hold_v_ref=args.hold_v_ref, hold_kd=args.hold_kd, hold_max=args.hold_max, wz_deadband=args.deadband,
        integrate_always=not args.no_integrate_always, bias_skip_s=args.bias_skip_s, bias_alpha=args.bias_alpha,
        debug_steps=args.debug_steps, still_legs_only=not args.still_all_joints, still_gyro_max=args.still_gyro_max,
        gyro_scale=params["gyro_scale"],
        jvel_scale=params["jvel_scale"],
    )
    scripted = torch.jit.script(wrapped)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    scripted.save(str(out_path))

    for fname in ("deploy.yaml", "agent.yaml"):
        src = in_path.parent / fname
        dst = out_path.parent / fname
        if src.is_file() and src.resolve() != dst.resolve():
            shutil.copy2(str(src), str(dst))

    print(
        f"saved {out_path} (v2: tilt_cal_max_gxy={args.tilt_cal_max_gxy}, "
        f"low_vx_wz_cap={args.low_vx_wz_cap}, low_vx_thresh={args.low_vx_thresh})"
    )


if __name__ == "__main__":
    main()
