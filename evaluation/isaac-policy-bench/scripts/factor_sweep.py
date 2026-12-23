#!/usr/bin/env python3
"""One-factor-at-a-time sweep of the `nominal` profile's knobs: ideal everything, ONE knob set to an exact value, scenario
factor_probe (vx = 2, 5, 9 m/s, 10 s each after a 3 s stand). Finds which knob makes the robot fall and at what value.

  python scripts/factor_sweep.py --backend mujoco --policy assets/policies/new/final.pt --tag new_dry --env amateur_pitch_dry
Works for both backends (isaac must run on the instance with /isaac-sim/python.sh). Writes results/factor/<tag>/ ."""
import argparse, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

# key: (levels, nominal range used by the policy authors as text)
# NEUTRAL = the ideal value of the knob; NOMINAL_DELTA = the largest distance from NEUTRAL that the nominal profile draws.
# Margin of a policy for a knob = (smallest distance from NEUTRAL at which it falls) / NOMINAL_DELTA.
FACTORS = {
    "action_delay_ms": ([5, 10, 20, 30, 40, 60, 80, 120], "0-20"),
    "action_jitter_ms": ([2, 5, 10, 20], "2"),
    "obs_delay_ms": ([5, 10, 20, 30, 50, 80], "0-10"),
    "frame_dropout": ([0.01, 0.05, 0.1, 0.2, 0.4], "0.01"),
    "gyro_noise_std": ([0.01, 0.03, 0.1, 0.3, 1.0], "0.01"),
    "gyro_bias": ([0.02, 0.05, 0.1, 0.2, 0.5], "+-0.02"),
    "gyro_walk": ([2e-5, 2e-4, 2e-3, 2e-2], "2e-5"),
    "tilt_deg": ([2, 4, 6, 10, 15], "+-2"),
    "joint_pos_noise": ([0.001, 0.003, 0.01, 0.03], "0.001"),
    "joint_pos_quant": ([0.0005, 0.002, 0.005, 0.02], "0.0005"),
    "joint_vel_noise": ([0.05, 0.2, 0.5, 1.0, 2.0], "0.05"),
    "strength": ([1.05, 0.85, 0.7, 0.55, 0.4], "0.85-1.05"),
    "kp_scale": ([1.1, 1.25, 1.5, 0.9, 0.8, 0.65, 0.5], "0.9-1.1"),
    "kd_scale": ([1.1, 1.5, 2.0, 0.9, 0.7, 0.5, 0.25], "0.9-1.1"),
    "battery_sag": ([0.05, 0.1, 0.2, 0.3, 0.5], "0-0.10"),
    "leg_damping": ([0.1, 0.3, 0.6, 1.0, 2.0], "0-0.30"),
    "leg_friction": ([0.1, 0.3, 0.6, 1.0, 2.0], "0-0.30"),
    "wheel_damping": ([0.02, 0.05, 0.1, 0.2, 0.5], "0-0.05"),
    "wheel_friction": ([0.05, 0.1, 0.3, 0.6, 1.0], "0-0.10"),
    "ground_friction_scale": ([1.1, 0.85, 0.7, 0.55, 0.4, 0.3], "0.85-1.10"),
    "rolling_scale": ([0.5, 1.5, 2, 3, 5, 8], "0.5-1.5"),
    "mass_err_kg": ([-1.5, 1.5, -3, 3, -5, 5, -8, 8], "+-1.5"),
    "com_x_m": ([-0.02, 0.02, -0.04, 0.04, -0.06, 0.06, -0.1, 0.1], "+-0.02"),
    "com_y_m": ([-0.02, 0.02, -0.04, 0.04, -0.06, 0.06, -0.1, 0.1], "+-0.02"),
    "com_z_m": ([-0.02, 0.02, -0.04, 0.04, -0.06, 0.06, -0.1, 0.1], "+-0.02"),
    "backlash_rad": ([0.002, 0.005, 0.01, 0.02], "0-0.005"),
    "joint_compliance": ([0.0002, 0.0005, 0.001, 0.002], "0-0.0005"),
}

NEUTRAL = {k: (1.0 if k in ['ground_friction_scale', 'kd_scale', 'kp_scale', 'rolling_scale', 'strength'] else 0.0) for k in FACTORS}
NOMINAL_DELTA = {'action_delay_ms': 20, 'action_jitter_ms': 2, 'obs_delay_ms': 10, 'frame_dropout': 0.01, 'gyro_noise_std': 0.01, 'gyro_bias': 0.02, 'gyro_walk': 2e-05, 'tilt_deg': 2, 'joint_pos_noise': 0.001, 'joint_pos_quant': 0.0005, 'joint_vel_noise': 0.05, 'strength': 0.15, 'kp_scale': 0.1, 'kd_scale': 0.1, 'battery_sag': 0.1, 'leg_damping': 0.3, 'leg_friction': 0.3, 'wheel_damping': 0.05, 'wheel_friction': 0.1, 'ground_friction_scale': 0.15, 'rolling_scale': 0.5, 'mass_err_kg': 1.5, 'com_x_m': 0.02, 'com_y_m': 0.02, 'com_z_m': 0.02, 'backlash_rad': 0.005, 'joint_compliance': 0.0005}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="mujoco", choices=("mujoco", "isaac"))
    ap.add_argument("--policy", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--env", default=None, help="environment preset (omit = flat reference)")
    ap.add_argument("--seeds", type=int, default=1); ap.add_argument("--keys", default=None, help="comma-separated subset of factors")
    ap.add_argument("--scenarios", default="factor_probe"); ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--extra", default="", help="extra args for run_policy.py")
    a = ap.parse_args()
    keys = a.keys.split(",") if a.keys else list(FACTORS)
    profs = ["ideal"] + [f"one:{k}={v}" for k in keys for v in FACTORS[k][0]]
    out = ROOT / "results" / "factor" / a.tag
    cmd = [a.python, str(ROOT / "scripts/run_policy.py"), "--backend", a.backend, "--policy", a.policy, "--scenarios", a.scenarios,
           "--profiles", "|".join(profs), "--seeds", str(a.seeds), "--no-steplogs", "--out", str(out)]
    if a.env: cmd += ["--env", a.env]
    cmd += a.extra.split()
    print(len(profs), "profiles;", " ".join(cmd[:8]), "...", flush=True)
    sys.exit(subprocess.call(cmd))

if __name__ == "__main__":
    main()
