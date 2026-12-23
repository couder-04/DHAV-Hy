#!/usr/bin/env python3
"""Generate configs/robot.yaml from assets/deploy.yaml and the MJCF (nothing is hand-typed).

    python scripts/gen_robot_yaml.py            # writes configs/robot.yaml
    python scripts/gen_robot_yaml.py --check    # exit 1 if configs/robot.yaml is out of date

Joint limits, joint damping/friction/armature and masses come from compiling assets/xmls/dhav1w.xml with MuJoCo.
Gains, scales, clips, default pose, timing and observation spec come from assets/deploy.yaml.
The leg actuator curve (P50) is a constant defined in core/actuator.py, taken from the owner's note.
"""
from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

import numpy as np
import yaml

yaml.SafeDumper.ignore_aliases = lambda self, data: True   # no &id anchors in the output

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import actuator  # noqa: E402


def read_constants(path: Path) -> dict:
    """Top-level numeric assignments of dhav1w_constants.py, evaluated without importing mjlab."""
    tree = ast.parse(path.read_text())
    env: dict = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                env[node.targets[0].id] = eval(compile(ast.Expression(node.value), "c", "eval"), {"__builtins__": {}}, dict(env))
            except Exception:  # noqa: BLE001  (assignments that need mjlab/mujoco are not needed)
                pass
    return env


def constants_gains(k: dict, kinds: list) -> dict:
    """Per-joint kp/kd/effort/velocity limit from dhav1w_constants.py (same joint classes as the actuator configs)."""
    pick = {"hip": ("STIFFNESS_HIP", "DAMPING_HIP", "EFFORT_HIP", "HIP_NO_LOAD_SPEED"),
            "thigh": ("STIFFNESS_HIP", "DAMPING_HIP", "EFFORT_HIP", "HIP_NO_LOAD_SPEED"),
            "calf": ("STIFFNESS_KNEE", "DAMPING_KNEE", "EFFORT_KNEE", "KNEE_NO_LOAD_SPEED"),
            "wheel": (None, "WHEEL_DAMPING", "EFFORT_WHEEL", "WHEEL_NO_LOAD_SPEED")}
    out = {"kp": [], "kd": [], "effort": [], "velocity_limit": [], "saturation": []}
    for kind in kinds:
        kp, kd, ef, vl = pick[kind]
        out["kp"].append(float(k[kp]) if kp else 0.0)
        out["kd"].append(float(k[kd]))
        out["effort"].append(float(k[ef]))
        out["saturation"].append(float(k["WHEEL_SATURATION_EFFORT"] if kind == "wheel" else k[ef]))
        out["velocity_limit"].append(float(k[vl]))
    return out


def build(deploy_path: Path, xml_path: Path, constants_path: Path, gains_from: str = "deploy", sim_dt: float | None = None) -> dict:
    import mujoco

    d = yaml.safe_load(deploy_path.read_text())
    names = list(d["joint_names"])
    assert names == list(d["action_joint_order"]), "observation and action joint order differ"
    kind = [n.split("_")[1] for n in names]                       # FL_hip_joint -> hip
    assert set(kind) == {"hip", "thigh", "calf", "wheel"}

    # per-joint action scale and clip from the `actions` block
    scale = np.zeros(16)
    kinds = ["x"] * 16
    wheel_clip = None
    for grp in d["actions"].values():
        for jn, s in zip(grp["joint_names"], grp["scale"]):
            i = names.index(jn)
            scale[i] = s
            kinds[i] = grp["kind"]
            if grp["kind"] == "velocity" and "clip" in grp:
                lo, hi = grp["clip"][jn]
                wheel_clip = (lo, hi) if wheel_clip is None else (min(wheel_clip[0], lo), max(wheel_clip[1], hi))
    assert all(k in ("position", "velocity") for k in kinds)
    for i, k in enumerate(kinds):
        assert (k == "velocity") == (kind[i] == "wheel"), "action kind must be velocity exactly on wheels"

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    jr, damp, fl, arm = {}, {}, {}, {}
    for n in names:
        j = model.joint(n)
        jr[n] = [float(x) for x in j.range] if j.limited[0] else None
        damp[n], fl[n], arm[n] = float(j.damping[0]), float(j.frictionloss[0]), float(j.armature[0])
    wheel_geom = model.geom("FL_wheel_collision")
    total_mass = float(sum(model.body_mass))
    body_mass = {model.body(i).name: round(float(model.body_mass[i]), 8) for i in range(1, model.nbody)}

    # the training-constants file is optional: gains always come from the policy's deploy.yaml; the file only lists conflicts for information
    cg = constants_gains(read_constants(constants_path), kind) if Path(constants_path).exists() else None
    dg = {"kp": [float(x) for x in d["stiffness"]], "kd": [float(x) for x in d["damping"]],
          "effort": [float(x) for x in d["effort_limit"]], "velocity_limit": [float(x) for x in d["actuator"]["velocity_limit"]],
          "saturation": [float(x) for x in d["actuator"]["saturation_effort"]]}
    chosen = cg if (gains_from == "constants" and cg is not None) else dg
    conflicts = {q: {"deploy": dg[q], "constants": cg[q]} for q in dg if cg is not None and not np.allclose(dg[q], cg[q])}

    obs_names = [o["name"] for o in d["observations"]]
    order = ["velocity_commands", "base_ang_vel", "projected_gravity", "joint_pos_rel", "joint_vel_rel",
             "last_action", "pose_commands"]
    assert obs_names == order, f"observation order in deploy.yaml is {obs_names}"
    scales = {"base_ang_vel": 0.25, "joint_vel_rel": 0.05}
    for o in d["observations"]:
        if "scale" in o:
            scales[o["name"]] = float(o["scale"])
    clip = float(d["observations"][0]["clip"][1])
    amps = {"base_ang_vel": 0.2, "projected_gravity": 0.05, "joint_pos_rel": 0.01, "joint_vel_rel": 0.5}     # the official fallbacks
    for o_ in d["observations"]:
        if o_["name"] in amps and "n_max" in (o_.get("noise") or {}):
            amps[o_["name"]] = float(o_["noise"]["n_max"])

    timing = {"policy_dt": d["policy_dt"], "sim_dt": d["sim_dt"], "decimation": d["decimation"]}
    if sim_dt is not None and abs(sim_dt - d["sim_dt"]) > 1e-12:       # physics finer (or coarser) than the policy was trained at; the policy rate is kept
        dec = d["policy_dt"] / sim_dt
        assert abs(dec - round(dec)) < 1e-9, "policy_dt must be a whole number of physics steps"
        timing = {"policy_dt": d["policy_dt"], "sim_dt": sim_dt, "decimation": int(round(dec)),
                  "trained_sim_dt": d["sim_dt"], "trained_decimation": d["decimation"], "sim_dt_overridden": True}
    return {
        "generated_from": {"deploy": str(deploy_path.name), "mjcf": str(xml_path.name), "constants": str(constants_path.name)},
        "gains_source": gains_from,
        "gain_conflicts_deploy_vs_constants": conflicts,
        "timing": timing,
        "observation": {
            "order": order,
            "dims": {"velocity_commands": 3, "base_ang_vel": 3, "projected_gravity": 3, "joint_pos_rel": 16,
                     "joint_vel_rel": 16, "last_action": 16, "pose_commands": 3},
            "history_size": d["history_size"], "history_layout": d["history_layout"],
            "backfill_first_frame": d["history_backfill_first_frame"],
            "scales": scales, "clip": clip, "deploy_noise": amps,
            "wheel_columns_zeroed_in": "joint_pos_rel",
        },
        "joints": {
            "names": names, "kind": kind,
            "default_pos": [float(x) for x in d["default_joint_pos"]],
            "kp": chosen["kp"], "kd": chosen["kd"], "effort": chosen["effort"],
            "saturation": chosen["saturation"], "velocity_limit": chosen["velocity_limit"],
            "deploy_kd": dg["kd"],
            "position_limits": jr, "mjcf_damping": damp, "mjcf_frictionloss": fl, "mjcf_armature": arm,
        },
        "action": {"scale": [float(x) for x in scale], "kind": kinds, "raw_clip": float(d["raw_action_clip"]),
                   "wheel_target_clip": list(wheel_clip)},
        "actuator_curve": {
            "hip_thigh": "min(38.71, 53.34 - 0.9759 w - 0.04997 w^2) for 0<=w<=24.3, zero above",
            "calf": "2 * hip_thigh(2 w)", "braking": "mirror of motoring (|tau| <= T(|w|))",
            "wheel": "linear DC: sat*(1-|w|/v_nl), sat 14, v_nl 45",
            "plateau": actuator.P50_PLATEAU, "zero_speed": actuator.P50_W_ZERO,
            "source": "assets/P50_torque_speed_curve.jpeg and owner note",
        },
        "commands": {"twist_range": {"lin_vel_x": d["twist_command"]["lin_vel_x"],
                                     "lin_vel_y": d["twist_command"]["lin_vel_y"],
                                     "ang_vel_z": d["twist_command"]["ang_vel_z"]},
                     "pose_command_value": [0.0, 0.0, 0.0], "nominal_height": d["pose_command"]["nominal_height"]},
        "body_mass_mjcf": body_mass,          # training model masses; the URDF's are lower (see convert_robot.py)
        "body": {"init_pos_z": d["init_pos_z"], "total_mass_kg_mjcf": total_mass, "wheel_radius": 0.086,
                 "wheel_half_width": 0.027, "mjcf_wheel_friction": [float(x) for x in wheel_geom.friction],
                 "training_wheel_friction": 0.6,
                 "imu_site_pos": [float(x) for x in model.site("imu").pos]},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--deploy", default=None, help="deploy.yaml of the policy (default assets/deploy.yaml)")
    ap.add_argument("--sim-dt", type=float, default=None, help="physics step to use instead of deploy.yaml's (policy rate is kept)")
    ap.add_argument("--out", default=None, help="output path (default configs/robot.yaml)")
    ap.add_argument("--gains-from", choices=("deploy",), default="deploy",
                    help="kp/kd/effort/velocity limits come from the policy's deploy.yaml ONLY (decision 2026-12-03); the training constants are not used")
    a = ap.parse_args()
    out = Path(a.out) if a.out else ROOT / "configs" / "robot.yaml"
    doc = build(Path(a.deploy) if a.deploy else ROOT / "assets" / "deploy.yaml", ROOT / "assets" / "xmls" / "dhav1w.xml",
                ROOT / "assets" / "dhav1w_constants.py", a.gains_from, a.sim_dt)
    text = "# GENERATED by scripts/gen_robot_yaml.py from assets/deploy.yaml and the MJCF. Do not edit by hand.\n" \
           + yaml.safe_dump(doc, sort_keys=False, default_flow_style=None, width=110)
    if a.check:
        ok = out.exists() and out.read_text() == text
        print("robot.yaml up to date" if ok else "robot.yaml is OUT OF DATE: run scripts/gen_robot_yaml.py")
        return 0 if ok else 1
    out.write_text(text)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
