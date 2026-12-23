#!/usr/bin/env python3
"""Wrap an exported TorchScript policy with YawKit3 and copy its deploy.yaml.

Usage:
    python3 sf28/hold/build_yaw3.py IN.pt OUT.pt [--no-spin] [--no-hold] [--no-bias] [--no-gyro-cal] [--no-tilt-cal] [--kp KP] [--ki KI]
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from yawkit3 import wrap_policy


def _load_deploy_params(deploy_path: Path) -> dict:
    """Read wz_max, policy_dt, gyro_scale, and jvel_scale from deploy.yaml if present."""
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
    ap = argparse.ArgumentParser(description="Wrap a TorchScript policy with YawKit3.")
    ap.add_argument("in_pt", help="Input TorchScript .pt policy path")
    ap.add_argument("out_pt", help="Output TorchScript .pt policy path")
    ap.add_argument("--no-spin", action="store_true", help="Disable SpinGain")
    ap.add_argument("--no-hold", action="store_true", help="Disable heading hold PI")
    ap.add_argument("--no-bias", action="store_true", help="Disable standstill gyro-bias estimator")
    ap.add_argument("--no-gyro-cal", action="store_true", help="Disable gyro bias subtraction from inner obs")
    ap.add_argument("--no-tilt-cal", action="store_true", help="Disable standstill IMU tilt calibration")
    ap.add_argument("--kp", type=float, default=2.0, help="Heading hold proportional gain")
    ap.add_argument("--ki", type=float, default=0.5, help="Heading hold integral gain")
    ap.add_argument("--bias-hold-s", type=float, default=1.0, help="Standstill calibration window in seconds")
    ap.add_argument("--tilt-max-deg", type=float, default=5.0, help="Max roll/pitch tilt calibration clamp in degrees")
    ap.add_argument("--hold-slew", type=float, default=1e9, help="Max change of the hold command per second")
    ap.add_argument("--hold-tau", type=float, default=0.0, help="Low-pass time constant of the hold command (s)")
    ap.add_argument("--psi-max", type=float, default=1e9, help="Clamp of the integrated heading error (rad)")
    ap.add_argument("--psi-leak", type=float, default=0.0, help="Leak rate of psi and its integral (1/s)")
    ap.add_argument("--hold-v-ref", type=float, default=0.0, help="Gain schedule: gains scaled by min(1, v_ref_param / speed)")
    ap.add_argument("--hold-kd", type=float, default=0.0, help="Yaw-rate damping gain")
    ap.add_argument("--hold-max", type=float, default=0.6, help="Clamp of the hold command (rad/s)")
    ap.add_argument("--deadband", type=float, default=0.02, help="Hold engages only when |wz command| is below this")
    ap.add_argument("--debug-steps", type=int, default=0, help="Record internal state into a buffer (debug builds only)")
    ap.add_argument("--still-all-joints", action="store_true", help="Stillness test over all joints incl. wheels (v2 behaviour)")
    ap.add_argument("--still-gyro-max", type=float, default=0.3, help="Stillness test: max |gyro| (rad/s)")
    ap.add_argument("--bias-alpha", type=float, default=0.0, help="Gyro-bias tracking rate per step after the first window (v2: 0.02; 0 = freeze)")
    ap.add_argument("--bias-skip-s", type=float, default=1.0, help="Standstill settling time skipped before the calibration window (s)")
    ap.add_argument("--no-integrate-always", action="store_true", help="Integrate heading only while the hold is engaged (v2 behaviour)")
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
        hold_slew=args.hold_slew, hold_tau=args.hold_tau, psi_max=args.psi_max, psi_leak=args.psi_leak,
        hold_v_ref=args.hold_v_ref, hold_kd=args.hold_kd, hold_max=args.hold_max, wz_deadband=args.deadband,
        integrate_always=not args.no_integrate_always, bias_skip_s=args.bias_skip_s, bias_alpha=args.bias_alpha, debug_steps=args.debug_steps, still_legs_only=not args.still_all_joints, still_gyro_max=args.still_gyro_max,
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
        f"saved {out_path} (spin={not args.no_spin}, bias={not args.no_bias}, "
        f"hold={not args.no_hold}, gyro_cal={not args.no_gyro_cal}, tilt_cal={not args.no_tilt_cal}, "
        f"wz_max={params['wz_max']}, kp={args.kp}, ki={args.ki}, dt={params['dt']})"
    )


if __name__ == "__main__":
    main()
