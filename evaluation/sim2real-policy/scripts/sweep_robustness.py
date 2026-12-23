#!/usr/bin/env python3
"""Robustness sweeps for DHAV-1W policies on flat ground.

Scenarios:
  * payload mass and payload CoM x/y offset,
  * wheel/ground friction,
  * lateral force impulse (force magnitude and duration).

Reuses the eval harness's policy loader, observation/action contract, rollout
and metrics so the numbers are comparable with `eval_policy_dhav1w.py`.

    python scripts/sweep_robustness.py \
      --policy submission/final.pt --policy submission_rma/final.pt \
      --out analysis/robustness_sweep.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import mujoco

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

import eval_policy_dhav1w as E  # noqa: E402
import sim2sim_mujoco_dhav1w as drv  # noqa: E402
import _scene_builder as sb  # noqa: E402
from _scene_load import load_model  # noqa: E402
from _contacts import ContactProbe  # noqa: E402

NOMINAL_HEIGHT = 0.44049


def _make_model(payload_kg=0.0, com_x=0.0, com_y=0.0, com_z=0.10,
                friction=None):
    model = load_model(str(sb.resolve_scene("flat")), payload_kg, com_z)
    if payload_kg:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "eval_payload")
        if bid < 0:
            raise RuntimeError("payload body missing")
        model.body_pos[bid] = [float(com_x), float(com_y), float(com_z)]
    if friction is not None:
        mu = float(friction)
        # Sliding friction only: components 1/2 are torsional/rolling friction
        # and must NOT be overwritten (a large rolling friction locks the wheels).
        for name in list(drv.FOOT_GEOM_NAMES) + ["floor"]:
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if gid >= 0:
                model.geom_friction[gid, 0] = mu
    return model


def _rollout(rt, model, cmd, duration, transient, push_force=None,
             push_start_s=2.0, push_dur_s=0.1):
    data = mujoco.MjData(model)
    idx = E.index_model(model)
    probe = ContactProbe(model, drv.FOOT_GEOM_NAMES, None)
    log = E.rollout(
        model, data, rt, idx, cmd, duration, probe=probe, spawn_dz=0.0,
        push_force=push_force, push_start_s=push_start_s,
        push_dur_s=push_dur_s,
    )
    s = E.summarize(
        log, cmd, idx.mass, idx.wheel_radius, rt.policy_dt, transient,
        spawn_yaw=0.0,
        cmd_pose=(rt.cmd_pose if rt.has_pose_cmd else None),
        nominal_height=NOMINAL_HEIGHT,
    )
    t = log["t"]
    ss = t >= transient
    if ss.sum() < 3:
        ss = np.ones_like(t, dtype=bool)
    gx, gy, gz = log["gx"][ss], log["gy"][ss], log["gz"][ss]
    pitch = np.arcsin(np.clip(gx, -1.0, 1.0))
    roll = np.arctan2(-gy, -gz)
    s.update(
        {
            "height_min": float(log["pz"][ss].min()),
            "height_max": float(log["pz"][ss].max()),
            "lateral_drift_m": float(abs(log["py"][-1] - log["py"][0])),
            "forward_drift_m": float(abs(log["px"][-1] - log["px"][0])),
            "yaw_rate_mean": float(log["yaw"][ss].mean()),
            "max_abs_roll": float(np.max(np.abs(roll))),
            "max_abs_pitch": float(np.max(np.abs(pitch))),
            "mass_kg": float(idx.mass),
        }
    )
    return s


def _scenarios():
    """(scenario, kwargs, cmd_vx, push_force, push_dur)."""
    rows = []
    # Payload mass.
    for cmd in (1.0,):
        for kg in (0, 5, 10, 15, 20):
            rows.append(("payload", dict(payload_kg=kg), cmd, None, 0.0))
    for cmd in (1.5,):
        for kg in (10, 15, 20):
            rows.append(("payload", dict(payload_kg=kg), cmd, None, 0.0))
    # Payload CoM x/y offset, 10 kg.
    for x, y in ((0, 0), (-0.07, 0), (0.07, 0), (0, -0.07), (0, 0.07),
                 (0.07, 0.07), (-0.07, -0.07)):
        rows.append(("com_offset", dict(payload_kg=10, com_x=x, com_y=y),
                     1.0, None, 0.0))
    # Friction.
    for mu in (0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2):
        rows.append(("friction", dict(friction=mu), 1.0, None, 0.0))
    for mu in (0.2, 0.6, 1.0):
        rows.append(("friction", dict(friction=mu), 1.5, None, 0.0))
    # Lateral force impulse at t=2 s.
    for f in (50, 100, 150, 200, 250, 300):
        rows.append(("push_force", dict(), 1.0, (0.0, float(f), 0.0), 0.1))
    for f in (150, 250):
        rows.append(("push_force", dict(), 1.5, (0.0, float(f), 0.0), 0.1))
    # Impulse duration at 250 N.
    for dur in (0.05, 0.1, 0.2):
        rows.append(("push_duration", dict(), 1.0,
                     (0.0, 250.0, 0.0), float(dur)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", action="append", required=True,
                    help="Checkpoint path; repeat for baseline + RMA.")
    ap.add_argument("--out", default="analysis/robustness_sweep.csv")
    ap.add_argument("--duration", type=float, default=6.0)
    ap.add_argument("--transient", type=float, default=2.0)
    ap.add_argument("--only", action="append", default=None,
                    help="Run only these scenario names (payload, com_offset, "
                         "friction, push_force, push_duration).")
    args = ap.parse_args()

    actuator_args = SimpleNamespace(actuator_model="p50", actuator_report=False)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "policy", "scenario", "payload_kg", "com_x", "com_y", "friction",
        "push_force_n", "push_dur_s", "cmd_vx", "vx_mean", "vx_err_rms",
        "speed_mean", "height_mean", "height_min", "alive_frac", "fell",
        "progress_m", "lateral_drift_m", "yaw_rate_mean", "max_abs_roll",
        "max_abs_pitch", "wheel_slip_mean", "cot", "power_mean", "mass_kg",
    ]

    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for policy in args.policy:
            label = str(Path(policy).parent / Path(policy).stem)
            rt = E.build_runtime(
                label, policy, None, False, cmd_pose=None,
                actuator_args=actuator_args,
            )
            rt.spawn_yaw = 0.0
            for (scenario, kw, cmd, push, dur) in _scenarios():
                if args.only and scenario not in args.only:
                    continue
                model = _make_model(**kw)
                s = _rollout(
                    rt, model, (float(cmd), 0.0, 0.0),
                    args.duration, args.transient,
                    push_force=push, push_dur_s=dur,
                )
                row = {
                    "policy": label,
                    "scenario": scenario,
                    "payload_kg": kw.get("payload_kg", 0.0),
                    "com_x": kw.get("com_x", 0.0),
                    "com_y": kw.get("com_y", 0.0),
                    "friction": kw.get("friction", ""),
                    "push_force_n": "" if push is None else push[1],
                    "push_dur_s": dur,
                    "cmd_vx": cmd,
                }
                for k in cols:
                    if k in row:
                        continue
                    v = s.get(k, "")
                    if isinstance(v, (np.floating, np.integer)):
                        v = float(v)
                    row[k] = v
                w.writerow(row)
                print(
                    f"{label:12s} {scenario:14s} cmd={cmd:4.1f} "
                    f"payload={row['payload_kg']:>4} com=({row['com_x']:+.2f},"
                    f"{row['com_y']:+.2f}) mu={row['friction']} "
                    f"push={row['push_force_n']}N/{dur}s -> "
                    f"vx={s.get('vx_mean', 0):+.2f} h={s.get('height_mean', 0):.3f} "
                    f"lat={s.get('lateral_drift_m', 0):.2f} "
                    f"alive={s.get('alive_frac', 0):.2f} fell={s.get('fell')} "
                    f"cot={s.get('cot')}",
                    flush=True,
                )
    print(f"[sweep] wrote {out}")


if __name__ == "__main__":
    main()
