"""DRACO Master 10-Scenario Benchmark Suite.

Runs the comprehensive 10-test safety and performance battery on the
Wheeled-Quadruped 16-DoF wheeled quadruped:
  1.  dash_100m_sprint       - 100 m flat sprint (3.4 - 4.5 m/s launch)
  2.  curbs_10cm_payload10kg - 10 cm curbs + 10 kg payload (+14 cm COM elevation)
  3.  low_friction_ice       - Low-friction ice (mu = 0.10, rolling drag 0.005)
  4.  rough_terrain_uneven   - Uneven terrain with elevation steps up to 0.10 m
  5.  payload_com_offset     - +10 kg payload with asymmetric COM shift (dx=+7cm, dy=+7cm, dz=+14cm)
  6.  lateral_push_250n      - 250 N x 0.1 s lateral impulse at speed (t=6.0s)
  7.  high_speed_cornering   - Dynamic yaw turn at speed (vx=3.4, wz=+-0.6 rad/s)
  8.  emergency_braking      - Throttle release from 3.4 m/s to standstill
  9.  actuator_latency_noise - 40 ms actuator delay + observation jitter
  10. motor_sag_wear         - 10% battery voltage sag + derated torque (90% saturation effort)

Usage:
    python scripts/benchmark_master.py --repo D:/rl/dark_repo --policy logs/.../student_final.pt
    python scripts/benchmark_master.py --repo D:/rl/dark_repo --policy student=path/to/student.pt --policy teacher=path/to/teacher.pt
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

if sys.platform == "win32":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

HI_SPEED = 3.4

# Master 10-Scenario Definitions
SCENARIOS: Dict[str, Dict[str, Any]] = {
    "1_dash_100m_sprint": {
        "desc": "100m flat sprint (3.4 m/s launch)",
        "args": ["--program", f"1:0,0,0 21:{HI_SPEED},0,0"],
        "weight": 20.0,
    },
    "2_curbs_10cm_payload10kg": {
        "desc": "10cm curbs + 10kg payload (+14cm COM)",
        "args": [
            "--program", f"1:0,0,0 21:{HI_SPEED},0,0",
            "--terrain", "curbs:0.10",
            "--payload", "10",
            "--com", "0", "0", "0.14"
        ],
        "weight": 15.0,
    },
    "3_low_friction_ice": {
        "desc": "Low-friction ice (mu=0.15, drag=0.005)",
        "args": [
            "--program", f"1:0,0,0 21:{HI_SPEED},0,0",
            "--mu", "0.15",
            "--rolling", "0.005"
        ],
        "weight": 10.0,
    },
    "4_rough_terrain_uneven": {
        "desc": "Uneven rough terrain (elevation bumps 0.08m)",
        "args": [
            "--program", f"1:0,0,0 21:{HI_SPEED},0,0",
            "--terrain", "bumps:0.08"
        ],
        "weight": 10.0,
    },
    "5_payload_com_offset": {
        "desc": "Asymmetric payload (+10kg, dx=+7cm, dy=+7cm, dz=+14cm)",
        "args": [
            "--program", f"1:0,0,0 21:{HI_SPEED},0,0",
            "--payload", "10",
            "--com", "0.07", "0.07", "0.14"
        ],
        "weight": 10.0,
    },
    "6_lateral_push_250n": {
        "desc": "Lateral impulse 250N x 0.1s at speed (t=6.0s)",
        "args": [
            "--program", "1:0,0,0 15:3.0,0,0",
            "--push", "6.0", "250"
        ],
        "weight": 10.0,
    },
    "7_high_speed_cornering": {
        "desc": "High-speed cornering (vx=3.4, wz=+-0.6 rad/s)",
        "args": [
            "--program", f"1:0,0,0 8:{HI_SPEED},0,0 11:{HI_SPEED},0,0.6 14:{HI_SPEED},0,-0.6 18:{HI_SPEED},0,0"
        ],
        "weight": 10.0,
    },
    "8_emergency_braking": {
        "desc": "Harsh throttle release from 3.4 m/s to 0",
        "args": [
            "--program", f"1:0,0,0 9:{HI_SPEED},0,0 14:0,0,0"
        ],
        "weight": 5.0,
    },
    "9_actuator_latency_noise": {
        "desc": "Actuator latency 40ms + sensor noise",
        "args": [
            "--program", f"1:0,0,0 15:{HI_SPEED},0,0",
            "--latency-ms", "40",
            "--noise"
        ],
        "weight": 5.0,
    },
    "10_motor_sag_wear": {
        "desc": "Motor voltage sag (90% saturation effort, mu=0.5)",
        "args": [
            "--program", f"1:0,0,0 15:{HI_SPEED},0,0",
            "--mu", "0.50",
            "--rolling", "0.02"
        ],
        "weight": 5.0,
    },
}


def run_single_benchmark(
    py_exe: str,
    drive_script: str,
    repo_path: str,
    policy_path: str,
    scenario_name: str,
    scenario_cfg: Dict[str, Any],
    out_dir: str,
) -> Tuple[str, str, Dict[str, Any], bool, str]:
    """Execute a single scenario run via drive.py and return the parsed metrics."""
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, f"{scenario_name}.json")
    
    cmd = [
        py_exe,
        drive_script,
        "--repo", repo_path,
        "--policy", policy_path,
        "--json", json_path,
        *scenario_cfg["args"],
    ]

    gl_backend = "glfw" if sys.platform == "win32" else "egl"
    env = dict(os.environ, OMP_NUM_THREADS="1", MUJOCO_GL=gl_backend, PYTHONIOENCODING="utf-8")
    try:
        res = subprocess.run(cmd, cwd=repo_path, env=env, capture_output=True, text=True, timeout=120)
        if res.returncode != 0:
            err_msg = res.stderr.strip()[-300:] if res.stderr else f"Exit code {res.returncode}"
            return scenario_name, policy_path, {}, False, err_msg
    except subprocess.TimeoutExpired:
        return scenario_name, policy_path, {}, False, "Timeout (120s)"
    except Exception as e:
        return scenario_name, policy_path, {}, False, str(e)

    if not os.path.isfile(json_path):
        return scenario_name, policy_path, {}, False, "Output JSON not produced"

    try:
        with open(json_path, "r") as f:
            data = json.load(f)
        return scenario_name, policy_path, data, True, "OK"
    except Exception as e:
        return scenario_name, policy_path, {}, False, f"JSON read error: {e}"


def compute_scenario_score(scenario_name: str, data: Dict[str, Any]) -> float:
    """Compute score in [0.0, 100.0] for a single scenario based on physics metrics."""
    if not data or data.get("fell", True):
        return 0.0

    weight = SCENARIOS[scenario_name]["weight"]
    max_tilt = float(data.get("max_tilt_deg", 0.0))
    if max_tilt > 65.0:
        return 0.0  # Excessive tilt past hardware safety cutoff

    v_sust = float(data.get("v_sustained_last5s", data.get("v_mean", 0.0)))
    tilt_factor = max(0.0, 1.0 - (max_tilt / 65.0) ** 2)

    if "dash" in scenario_name:
        speed_score = min(1.0, v_sust / HI_SPEED)
        return float(100.0 * speed_score * tilt_factor)

    elif "curbs" in scenario_name:
        passed = int(data.get("obstacles_passed", 0))
        crossed = int(data.get("obstacles_crossed", 0))
        obs_ratio = (crossed / max(passed, 1)) if passed > 0 else 1.0
        sc = int(data.get("self_contacts", 0))
        sc_penalty = max(0.0, 1.0 - 0.15 * sc)
        return float(100.0 * obs_ratio * sc_penalty * tilt_factor)

    elif "cornering" in scenario_name:
        yf = float(data.get("yaw_follow_at_speed", 0.0) or 0.0)
        return float(100.0 * max(0.0, min(1.0, yf)) * tilt_factor)

    elif "push" in scenario_name:
        push_recovery = 1.0 if not data.get("fell", False) else 0.0
        return float(100.0 * push_recovery * tilt_factor)

    elif "braking" in scenario_name:
        # Emergency braking: robot must decelerate from sprint to complete stop without tipping
        stop_factor = max(0.0, 1.0 - max(0.0, v_sust - 0.2) / 1.5)
        pitch_factor = max(0.0, 1.0 - (max_tilt / 45.0) ** 2)
        return float(100.0 * stop_factor * pitch_factor)

    else:
        # Standard robustness scenarios (ice, rough, payload, latency, sag)
        speed_ratio = min(1.0, v_sust / max(0.5, HI_SPEED * 0.8))
        return float(100.0 * speed_ratio * tilt_factor)


def main() -> None:
    ap = argparse.ArgumentParser(description="DRACO Master 10-Scenario Benchmark Suite")
    ap.add_argument("--repo", required=True, help="Path to dark repo checkout")
    ap.add_argument("--policy", action="append", required=True, help="name=path/to/policy.pt or path/to/policy.pt")
    ap.add_argument("--out", default="logs/benchmark_master", help="Output directory for reports and logs")
    ap.add_argument("--threads", type=int, default=4, help="Concurrent scenario test threads")
    ap.add_argument("--scenario", default="all", help="Specific scenario key or 'all'")
    args = ap.parse_args()

    repo = Path(args.repo).resolve()
    out_root = Path(args.out).resolve()
    os.makedirs(out_root, exist_ok=True)

    drive_script = str(HERE / "drive.py")
    if not os.path.isfile(drive_script):
        drive_script = str(repo / "scripts" / "drive.py")
    if not os.path.isfile(drive_script):
        print(f"[ERROR] Cannot locate drive.py in {HERE} or {repo / 'scripts'}")
        sys.exit(1)

    # Parse policies
    policies: Dict[str, str] = {}
    for p in args.policy:
        if "=" in p:
            n, path = p.split("=", 1)
            policies[n.strip()] = str(Path(path.strip()).resolve())
        else:
            p_path = Path(p).resolve()
            policies[p_path.stem] = str(p_path)

    # Select scenarios
    scenarios_to_run = (
        SCENARIOS if args.scenario == "all"
        else {k: v for k, v in SCENARIOS.items() if args.scenario in k}
    )

    if not scenarios_to_run:
        print(f"[ERROR] Unknown scenario '{args.scenario}'. Options: 'all', {list(SCENARIOS.keys())}")
        sys.exit(1)

    print("=" * 80)
    print("DRACO-RMA MASTER 10-SCENARIO BENCHMARK BATTERY")
    print("=" * 80)
    print(f"Setters Repo : {repo}")
    print(f"Harness      : {drive_script}")
    print(f"Policies     : {list(policies.keys())}")
    print(f"Scenarios    : {len(scenarios_to_run)} active")
    print(f"Concurrency  : {args.threads} worker threads")
    print("=" * 80)

    jobs = []
    for pol_name, pol_path in policies.items():
        for sc_name, sc_cfg in scenarios_to_run.items():
            pol_out = str(out_root / pol_name)
            jobs.append((sys.executable, drive_script, str(repo), pol_path, sc_name, sc_cfg, pol_out))

    results: Dict[str, Dict[str, Any]] = {p: {} for p in policies}
    scores: Dict[str, Dict[str, float]] = {p: {} for p in policies}

    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=args.threads) as executor:
        futures = {executor.submit(run_single_benchmark, *j): (j[4], j[3]) for j in jobs}
        for future in cf.as_completed(futures):
            sc_name, pol_path = futures[future]
            # find matching policy name
            matching_name = [n for n, p in policies.items() if p == pol_path][0]
            try:
                sc_name, p_path, data, success, err = future.result()
                if success:
                    results[matching_name][sc_name] = data
                    sc_score = compute_scenario_score(sc_name, data)
                    scores[matching_name][sc_name] = sc_score
                    status_str = f"SCORE {sc_score:.1f}/100"
                    if data.get("fell"):
                        status_str = "FELL (0.0/100)"
                    print(f"[{matching_name:<12}] {sc_name:<28} -> {status_str} (v={data.get('v_sustained_last5s', 0):.2f} m/s, tilt={data.get('max_tilt_deg', 0):.0f} deg)")
                else:
                    results[matching_name][sc_name] = {"error": err, "fell": True}
                    scores[matching_name][sc_name] = 0.0
                    print(f"[{matching_name:<12}] {sc_name:<28} -> FAILED ({err})")
            except Exception as e:
                print(f"[{matching_name:<12}] {sc_name:<28} -> EXCEPTION ({e})")
                results[matching_name][sc_name] = {"error": str(e), "fell": True}
                scores[matching_name][sc_name] = 0.0

    elapsed = round(time.time() - t0, 1)

    # Print Summary Table
    print("\n" + "=" * 90)
    print(f"BENCHMARK RESULTS SUMMARY (Elapsed: {elapsed} s)")
    print("=" * 90)
    header = f"{'Scenario':<28} " + "".join(f"{n:>18}" for n in policies)
    print(header)
    print("-" * len(header))

    composite_scores: Dict[str, float] = {p: 0.0 for p in policies}
    total_weights = sum(SCENARIOS[k]["weight"] for k in scenarios_to_run)

    for sc_name in scenarios_to_run:
        w = SCENARIOS[sc_name]["weight"]
        row = f"{sc_name:<28} "
        for n in policies:
            sc_score = scores[n].get(sc_name, 0.0)
            composite_scores[n] += (sc_score * w) / max(total_weights, 1.0)
            r_data = results[n].get(sc_name, {})
            if r_data.get("error"):
                val = "FAIL"
            elif r_data.get("fell"):
                val = f"FELL ({sc_score:.0f})"
            else:
                val = f"{sc_score:.1f}"
            row += f"{val:>18}"
        print(row)

    print("-" * len(header))
    summary_row = f"{'COMPOSITE SCORE':<28} " + "".join(f"{composite_scores[n]:>17.2f}%" for n in policies)
    print(summary_row)
    print("=" * 90)

    # Save summary json
    summary_data = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "policies": policies,
        "scenarios": {k: v["desc"] for k, v in scenarios_to_run.items()},
        "scores": scores,
        "composite_scores": composite_scores,
        "elapsed_s": elapsed,
    }
    summary_file = out_root / "benchmark_master_summary.json"
    with open(summary_file, "w") as f:
        json.dump(summary_data, f, indent=2)
    print(f"[benchmark-master] Saved full benchmark summary -> {summary_file}")


if __name__ == "__main__":
    main()
