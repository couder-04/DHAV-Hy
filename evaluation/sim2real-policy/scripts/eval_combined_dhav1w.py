#!/usr/bin/env python3
"""Combined-command evaluation: forward + lateral + yaw simultaneously.

The stock eval battery sweeps one axis at a time.  This script runs the
combinations that matter for high-speed controllability, e.g. 2.0 m/s forward
with 0.5-1.0 rad/s yaw, and writes a CSV.

    python scripts/eval_combined_dhav1w.py \
      --policy submission_rma2/final.pt --out analysis/rma2_combined.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

import eval_policy_dhav1w as E  # noqa: E402
import sim2sim_mujoco_dhav1w as drv  # noqa: E402
import _scene_builder as sb  # noqa: E402
from _scene_load import load_model  # noqa: E402
from _contacts import ContactProbe  # noqa: E402

CASES = [
    (1.0, 0.0, 0.5), (1.0, 0.0, -0.5),
    (2.0, 0.0, 0.5), (2.0, 0.0, -0.5),
    (2.5, 0.0, 0.5), (2.5, 0.0, -0.5),
    (1.0, 0.5, 0.0), (2.0, 0.5, 0.0), (1.0, -0.5, 0.0), (2.0, -0.5, 0.0),
    (1.0, 0.5, 0.5), (2.0, 0.5, 0.5),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--out", default="analysis/rma2_combined.csv")
    ap.add_argument("--duration", type=float, default=8.0)
    ap.add_argument("--transient", type=float, default=2.5)
    args = ap.parse_args()

    actuator_args = SimpleNamespace(actuator_model="p50", actuator_report=False)
    rt = E.build_runtime(
        Path(args.policy).stem, args.policy, None, False, cmd_pose=None,
        actuator_args=actuator_args,
    )
    rt.spawn_yaw = 0.0
    model = load_model(str(sb.resolve_scene("flat")), 0.0, 0.10)
    data = mujoco.MjData(model)
    idx = E.index_model(model)
    probe = ContactProbe(model, drv.FOOT_GEOM_NAMES, None)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for vx, vy, wz in CASES:
        log = E.rollout(model, data, rt, idx, (vx, vy, wz), args.duration,
                        probe=probe, spawn_dz=0.0)
        s = E.summarize(
            log, (vx, vy, wz), idx.mass, idx.wheel_radius, rt.policy_dt,
            args.transient, spawn_yaw=0.0,
            cmd_pose=(rt.cmd_pose if rt.has_pose_cmd else None),
            nominal_height=0.44049,
        )
        row = dict(vx_cmd=vx, vy_cmd=vy, wz_cmd=wz, **s)
        rows.append(row)
        print(
            f"cmd=({vx:+.1f},{vy:+.1f},{wz:+.1f}) -> "
            f"vx={s.get('vx_mean',0):+.2f} vy={s.get('vy_mean',0):+.2f} "
            f"wz={s.get('yaw_mean',0):+.2f} | "
            f"err={s.get('vx_err_rms',0):.2f}/{s.get('vy_err_rms',0):.2f}/"
            f"{s.get('yaw_err_rms',0):.2f} h={s.get('height_mean',0):.3f} "
            f"fell={s.get('fell')} cot={s.get('cot')}",
            flush=True,
        )
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"[combined] wrote {out}")


if __name__ == "__main__":
    main()
