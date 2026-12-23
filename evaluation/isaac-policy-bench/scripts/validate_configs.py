#!/usr/bin/env python3
"""Config validation and YAML consistency checks against deploy.yaml. Pure Python, runs on the laptop.

    python scripts/validate_configs.py        # exit 0 = all consistent
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import ground, scenarios  # noqa: E402

errors: list[str] = []
checks = 0


def check(cond, msg):
    global checks
    checks += 1
    if not cond:
        errors.append(msg)


def main() -> int:
    dep = yaml.safe_load((ROOT / "assets/deploy.yaml").read_text())
    robot = yaml.safe_load((ROOT / "configs/robot.yaml").read_text())
    run = yaml.safe_load((ROOT / "configs/run.yaml").read_text())
    field = yaml.safe_load((ROOT / "configs/field.yaml").read_text())

    # robot.yaml is generated from deploy.yaml: compare every shared number
    j = robot["joints"]
    check(j["names"] == dep["joint_names"], "joint names differ from deploy.yaml")
    check(j["names"] == dep["action_joint_order"], "action joint order differs from joint names")
    check(np.allclose(j["default_pos"], dep["default_joint_pos"]), "default_pos differs from deploy.yaml")
    src = robot["gains_source"]
    conf = robot["gain_conflicts_deploy_vs_constants"]
    for k_r, k_d in (("kp", "stiffness"), ("kd", "damping"), ("effort", "effort_limit")):
        if src == "deploy":
            check(np.allclose(j[k_r], dep[k_d]), f"{k_r} differs from deploy.yaml {k_d}")
        else:                                      # constants win: they may differ from deploy.yaml only where listed
            check(np.allclose(j[k_r], dep[k_d]) or k_r in conf, f"{k_r} differs from deploy.yaml but is not listed as a conflict")
    check(np.allclose(j["saturation"], dep["actuator"]["saturation_effort"]), "saturation differs")
    check(np.allclose(j["velocity_limit"], dep["actuator"]["velocity_limit"]), "velocity limits differ")
    if conf:
        print("NOTE gains taken from", src, "; they differ from deploy.yaml in:", sorted(conf))
    t = robot["timing"]
    check(t["policy_dt"] == dep["policy_dt"] and t["decimation"] == dep["decimation"] and t["sim_dt"] == dep["sim_dt"],
          "timing differs from deploy.yaml")
    check(abs(t["policy_dt"] - t["sim_dt"] * t["decimation"]) < 1e-12, "policy_dt != sim_dt * decimation")
    o = robot["observation"]
    check(sum(o["dims"][n] for n in o["order"]) == dep["num_one_step_obs"] == 60, "one-step obs is not 60")
    check(o["history_size"] * 60 == 360, "history does not give 360")
    check(o["history_layout"] == "term_major_oldest_first", "history layout is not term-major oldest-first")
    check(o["scales"]["base_ang_vel"] == 0.25 and o["scales"]["joint_vel_rel"] == 0.05, "obs scales differ")
    check(robot["action"]["scale"] == [0.125, 0.25, 0.25, 5.0] * 4, "action scales differ from deploy.yaml")
    check(robot["action"]["wheel_target_clip"] == [-45.0, 45.0], "wheel clip differs")
    wi = [i for i, k in enumerate(j["kind"]) if k == "wheel"]
    check(wi == [3, 7, 11, 15], "wheel slots are not 3, 7, 11, 15")
    check(all(j["kp"][i] == 0.0 for i in wi), "wheel kp must be 0")

    # run.yaml vs robot.yaml
    p = run["physics"]
    check(p["dt"] == t["sim_dt"] and p["decimation"] == t["decimation"], "run.yaml physics differs from deploy.yaml timing")
    check(set(run["profiles"]) <= {"ideal", "nominal"}, "profiles must be ideal/nominal")
    check((ROOT / run["policy"]["path"]).exists(), "policy file missing")
    check((ROOT / run["policy"]["deploy"]).read_bytes() == (ROOT / "assets/deploy.yaml").read_bytes(),
          "run.yaml deploy differs from assets/deploy.yaml")

    # field.yaml: every material valid, presets exist, sweeps contain the requested values
    mats = {}
    for n, d in field["materials"].items():
        try:
            mats[n] = ground.material_from_dict(n, dict(d))
        except Exception as e:  # noqa: BLE001
            check(False, f"material {n}: {e}")
    check(set(field["presets"]) <= set(mats), "a preset names a missing material")
    check(field["sweeps"]["mu"] == [0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0], "mu sweep is not the agreed list")
    sw = field["sweeps"]["rolling_resistance"]
    check([d["coeff"] for d in sw] == [0.0, 0.02, 0.05, 0.1, 0.2], "rolling-resistance sweep is not the agreed unitless list")
    for d_ in sw:
        check(abs(d_["m"] - d_["coeff"] * ground.WHEEL_RADIUS_M) < 1e-4, f"sweep entry {d_}: m != coeff x 0.086")
    check(set(field["rolling_presets"]) == {"training_conditions", "bench_assumption"}, "rolling presets missing")
    check(mats["training_conditions"].rolling_resistance_m == 0.0 and mats["bench_assumption"].rolling_resistance_m == 0.01,
          "rolling presets must be 0 m (training) and 0.01 m (bench)")
    check(mats["baseline"].rolling_resistance_m == mats["training_conditions"].rolling_resistance_m, "baseline != training_conditions")
    check(mats["baseline"].static_friction == 0.6, "baseline friction must be 0.6 (the policy's training value)")
    d = field["dash_track"]
    check(d["length_m"] == 100.0, "dash track must be 100 m")
    half = field["geometry"]["length_m"] / 2
    check(d["x_start_m"] >= -half and d["x_start_m"] + d["length_m"] <= half, "dash track does not fit on the pitch")
    check(abs(d["y_center_m"]) + d["lane_width_m"] / 2 < field["geometry"]["width_m"] / 2, "dash track outside pitch width")

    # scenarios expand and every command is inside the policy's trained envelope
    eps = scenarios.expand(run, field)
    check(len(eps) > 0, "no episodes")
    rng = robot["commands"]["twist_range"]
    for e in eps:
        for a, b, c in e["timeline"]["cmds"]:
            ok = rng["lin_vel_x"][0] <= c[0] <= rng["lin_vel_x"][1] and rng["lin_vel_y"][0] <= c[1] <= rng["lin_vel_y"][1] \
                and rng["ang_vel_z"][0] <= c[2] <= rng["ang_vel_z"][1]
            check(ok, f"{e['scenario']}/{e['label']}: command {c} outside the deploy envelope {rng}")
        check(e["material"] in mats, f"{e['scenario']}/{e['label']}: unknown material {e['material']}")
        check(e["timeline"]["cmds"][0][1] - e["timeline"]["cmds"][0][0] >= run["standstill_s"] - 1e-9,
              f"{e['scenario']}/{e['label']}: initial standstill shorter than {run['standstill_s']} s")
    print(f"{checks} checks, {len(eps)} episodes expanded from {len(run['scenarios'])} scenarios")
    for m in errors:
        print("ERROR:", m)
    print("PASS" if not errors else f"FAIL ({len(errors)} errors)")
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
