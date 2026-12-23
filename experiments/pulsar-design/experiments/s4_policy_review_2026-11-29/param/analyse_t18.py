"""Why did the t18 runs fail the team gate? (design session, 29 Nov 2026)

Reads the team suite (eval_v122) per-trial details of every evaluated t18 run and the training progress logs.
Writes t18_trials.csv (one row per trial) and prints the analysis tables to stdout (saved as analyse_t18.txt).
Read-only on copied files; no simulation.
"""

import csv
import glob
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

COPY_ROOT = Path(sys.argv[1])  # scratchpad/param_runs/iuac
OUT_DIR = Path(__file__).parent
JOINT_NAMES = [f"{leg}_{part}" for leg in ("FL", "FR", "RL", "RR") for part in ("hip", "thigh", "calf", "wheel")]
EVAL_JOBS = ["pulsar_5019", "pulsar_5020", "pulsar_5028", "pulsar_5029"]
TRAIN_JOBS = ["pulsar_5016", "pulsar_5017", "pulsar_5018", "pulsar_5025", "pulsar_5026", "pulsar_5027"]


def trial_rows() -> list[dict]:
    rows = []
    for job in EVAL_JOBS:
        for detail_path in sorted(glob.glob(str(COPY_ROOT / job / "out/eval_v122/*/details/*.json"))):
            run_name = Path(detail_path).parents[1].name
            detail = json.load(open(detail_path))
            torque_limits = detail["sim"]["torque_limit_nm"]
            speed_limits = detail["sim"]["velocity_limit_rads"]
            for trial in detail.get("trials", []):
                segments = trial.get("segments", [])
                unfinished = [seg for seg in segments if not seg.get("finished", True)]
                fail_segment = unfinished[0] if unfinished else None
                max_torque = trial.get("max_abs_torque_nm") or [math.nan] * 16
                max_speed = trial.get("max_abs_joint_speed_rads") or [math.nan] * 16
                rows.append(
                    dict(
                        run=run_name,
                        arm=run_name.rsplit("_s", 1)[0],
                        seed=run_name.rsplit("_s", 1)[1],
                        scenario=detail["env_id"],
                        trial=trial["trial"],
                        termination=trial["termination_reason"],
                        is_fall=bool(trial["fell"]),
                        length_s=trial["episode_length_s"],
                        scheduled_s=trial.get("scheduled_length_s"),
                        total_mass_kg=trial.get("total_mass_kg"),
                        progress_speed_mps=trial.get("progress_speed_mps"),
                        max_forward_speed_mps=trial.get("max_forward_speed_mps"),
                        max_roll_deg=trial.get("max_abs_roll_deg"),
                        max_pitch_deg=trial.get("max_abs_pitch_deg"),
                        min_height_m=trial.get("min_height_above_ground_m"),
                        joint_limit_frac=trial.get("joint_limit_violation_frac"),
                        joint_limit_joints=";".join(sorted(trial.get("joint_limit_violations_by_joint", {}))),
                        torque_saturation_frac=trial.get("torque_saturation_frac"),
                        speed_over_limit_ratio=trial.get("max_speed_over_limit_ratio"),
                        overspeed_frac=trial.get("overspeed_frac"),
                        leg_collision_frac=trial.get("leg_collision_frac"),
                        self_collision_steps=trial.get("self_collision_steps"),
                        fail_segment=fail_segment["label"] if fail_segment else "",
                        fail_command_vx=fail_segment["cmd"][0] if fail_segment else "",
                        fail_command_vy=fail_segment["cmd"][1] if fail_segment else "",
                        fail_command_wz=fail_segment["cmd"][2] if fail_segment else "",
                        **{f"torque_ratio_{n}": max_torque[i] / torque_limits[i] for i, n in enumerate(JOINT_NAMES)},
                        **{f"speed_ratio_{n}": max_speed[i] / speed_limits[i] for i, n in enumerate(JOINT_NAMES)},
                    )
                )
    return rows


def effect(rows: list[dict], key: str) -> str:
    """Mean for falls vs non-falls and the point-biserial correlation r with the fall flag."""
    pairs = [(float(r[key]), 1.0 if r["is_fall"] else 0.0) for r in rows if r[key] not in (None, "")]
    pairs = [(x, y) for x, y in pairs if not math.isnan(x)]
    fall_values = [x for x, y in pairs if y == 1.0]
    safe_values = [x for x, y in pairs if y == 0.0]
    if len(fall_values) < 3 or len(safe_values) < 3:
        return f"{key:28s} too few"
    x_values = [x for x, _ in pairs]
    y_values = [y for _, y in pairs]
    x_mean, y_mean = statistics.mean(x_values), statistics.mean(y_values)
    covariance = sum((x - x_mean) * (y - y_mean) for x, y in pairs)
    spread = math.sqrt(sum((x - x_mean) ** 2 for x in x_values) * sum((y - y_mean) ** 2 for y in y_values))
    correlation = covariance / spread if spread else math.nan
    return (f"{key:28s} falls {statistics.mean(fall_values):8.3f} (n {len(fall_values):3d})  "
            f"no-fall {statistics.mean(safe_values):8.3f} (n {len(safe_values):4d})  r {correlation:+.2f}")


def training_summary() -> dict:
    summary = {}
    for job in TRAIN_JOBS:
        for log_path in glob.glob(str(COPY_ROOT / job / "out/runs/*/*/progress/*.txt")):
            text = open(log_path, errors="ignore").read()
            name = Path(log_path).stem.replace("t18_", "")
            name = re.sub(r"s(\d)$", r"_s\1", name)
            values = defaultdict(list)
            for key, value in re.findall(r"^([a-z_/ ]+): (-?[\d.]+)$", text, flags=re.M):
                values[key.strip()].append(float(value))
            last = {key: statistics.mean(series[-50:]) for key, series in values.items() if series}
            summary[name] = dict(iterations=len(values.get("mean reward", [])), **last)
    return summary


def print_tables(rows: list[dict]) -> None:
    runs = sorted({r["run"] for r in rows})
    print(f"trials {len(rows)}, runs {len(runs)}, falls {sum(r['is_fall'] for r in rows)}")
    print("\n== Falls per scenario (falls / trials over all runs), worst first ==")
    by_scenario = defaultdict(list)
    for r in rows:
        by_scenario[r["scenario"]].append(r["is_fall"])
    for scenario, flags in sorted(by_scenario.items(), key=lambda item: -sum(item[1]) / len(item[1])):
        print(f"{scenario:24s} {sum(flags):4d} / {len(flags):4d}  ({100 * sum(flags) / len(flags):5.1f} %)")
    print("\n== Termination reasons ==")
    print(Counter(r["termination"] for r in rows).most_common())
    print("\n== Falls per arm (mean over seeds of falls / trials) ==")
    by_arm = defaultdict(list)
    for r in rows:
        by_arm[r["arm"]].append(r["is_fall"])
    for arm, flags in sorted(by_arm.items()):
        print(f"{arm:12s} {sum(flags):4d} / {len(flags):4d}  ({100 * sum(flags) / len(flags):5.1f} %)")
    print("\n== What differs between fallen and survived trials ==")
    for key in ["max_pitch_deg", "max_roll_deg", "min_height_m", "joint_limit_frac", "torque_saturation_frac",
                "speed_over_limit_ratio", "overspeed_frac", "leg_collision_frac", "max_forward_speed_mps",
                "total_mass_kg", "torque_ratio_FL_calf", "torque_ratio_RL_calf", "torque_ratio_FL_thigh",
                "speed_ratio_FL_calf", "speed_ratio_FL_wheel", "speed_ratio_RL_wheel"]:
        print(effect(rows, key))
    print("\n== Command at the moment of the fall (unfinished segment) ==")
    fall_segments = Counter((r["scenario"], r["fail_segment"], r["fail_command_vx"], r["fail_command_vy"],
                             r["fail_command_wz"]) for r in rows if r["is_fall"])
    for (scenario, label, vx, vy, wz), count in fall_segments.most_common(25):
        print(f"{count:3d}  {scenario:22s} {label:18s} cmd vx {vx} vy {vy} wz {wz}")
    print("\n== Joint-limit hits: which joints (share of trials touching each joint's limit) ==")
    joint_counter = Counter(j for r in rows for j in r["joint_limit_joints"].split(";") if j)
    for joint, count in joint_counter.most_common():
        print(f"{joint:16s} {count:5d} / {len(rows)}")
    print("\n== Standing dash: progress speed per run (does the policy start from standing?) ==")
    for r in rows:
        if r["scenario"].startswith("dash_standing"):
            print(f"{r['run']:16s} {r['scenario']:22s} {r['trial']:18s} {r['termination']:9s} "
                  f"progress {r['progress_speed_mps']:.2f} m/s  max vx {r['max_forward_speed_mps']:.2f}")


def print_training_vs_eval(rows: list[dict], training: dict) -> None:
    print("\n== Training end (mean of last 50 iterations) vs evaluation falls ==")
    falls_per_run = Counter(r["run"] for r in rows if r["is_fall"])
    trials_per_run = Counter(r["run"] for r in rows)
    print(f"{'run':16s} {'its':>4s} {'reward':>7s} {'ep_len':>7s} {'err_vxy':>8s} {'err_yaw':>8s} {'falls':>9s}")
    for run in sorted(trials_per_run):
        stats = training.get(run, {})
        print(f"{run:16s} {stats.get('iterations', 0):4d} {stats.get('mean reward', math.nan):7.2f} "
              f"{stats.get('mean episode length', math.nan):7.0f} {stats.get('twist/error_vel_xy', math.nan):8.3f} "
              f"{stats.get('twist/error_vel_yaw', math.nan):8.3f} {falls_per_run[run]:4d}/{trials_per_run[run]:<4d}")


def main() -> None:
    rows = trial_rows()
    with open(OUT_DIR / "t18_trials.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print_tables(rows)
    print_training_vs_eval(rows, training_summary())


if __name__ == "__main__":
    main()
