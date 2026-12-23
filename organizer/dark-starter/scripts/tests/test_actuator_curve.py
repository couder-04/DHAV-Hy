"""Leg torque limits must follow the organiser's measured P50 curve, mirrored.

Organiser, 2026-11-21:
    tau(w) = min(38.71, 53.34 - 0.9759 w - 0.04997 w^2),  0 <= w <= 24.3 rad/s
    "for knee just multiply the torques by two and divide speed by 2"
Organiser, 2026-11-29:
    "torque speed curve will be used in the evaluation
     for the braking you can just flip the motoring curve"

So the leg envelope is symmetric in all four quadrants, |tau| <= tau_p50(|w|).
Wheels keep the DC law: the curve is leg-only and no wheel motor model exists.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _actuator import ActuatorModel  # noqa: E402

JOINTS = [
    f"{leg}_{kind}_joint"
    for leg in ("FL", "FR", "RL", "RR")
    for kind in ("hip", "thigh", "calf", "wheel")
]
EFFORT = np.array([40.0, 40.0, 80.0, 14.0] * 4)
HIP = [i for i, n in enumerate(JOINTS) if "_hip_" in n or "_thigh_" in n]
KNEE = [i for i, n in enumerate(JOINTS) if "_calf_" in n]
WHEEL = [i for i, n in enumerate(JOINTS) if "_wheel_" in n]


def _model(model="p50", deploy_cfg=None):
    args = argparse.Namespace(actuator_model=model, actuator_report=False)
    return ActuatorModel(JOINTS, EFFORT, deploy_cfg, args)


def _limits_at(speed, model="p50", deploy_cfg=None):
    m = _model(model, deploy_cfg)
    return m.limits(np.full(len(JOINTS), float(speed)))


def test_hip_matches_organiser_curve():
    # tau(20) = 53.34 - 0.9759*20 - 0.04997*400 = 13.834
    _, hi = _limits_at(20.0)
    np.testing.assert_allclose(hi[HIP], 13.834, atol=1e-3)
    # inside the plateau
    _, hi = _limits_at(5.0)
    np.testing.assert_allclose(hi[HIP], 38.71)
    # at the zero-torque root the motor can do nothing
    _, hi = _limits_at(24.3349)
    np.testing.assert_allclose(hi[HIP], 0.0, atol=1e-3)


def test_knee_is_torque_x2_speed_half():
    # tau_knee(w) = 2 * tau_hip(2w);  at w=10 -> 2*tau_hip(20) = 27.668
    _, hi = _limits_at(10.0)
    np.testing.assert_allclose(hi[KNEE], 27.668, atol=1e-3)
    _, hi = _limits_at(2.0)
    np.testing.assert_allclose(hi[KNEE], 77.42)


def test_braking_is_the_flipped_motoring_curve():
    """The bug: the linear DC law allowed full braking torque at high speed."""
    for speed in (-22.0, -7.5, 0.0, 3.0, 18.0, 23.0):
        lo, hi = _limits_at(speed)
        legs = HIP + KNEE
        np.testing.assert_allclose(-lo[legs], hi[legs])
    # concretely: braking at 20 rad/s is 13.834 N.m, NOT the 40 N.m plateau
    lo, _ = _limits_at(20.0)
    np.testing.assert_allclose(-lo[HIP], 13.834, atol=1e-3)


def test_leg_limit_never_exceeds_the_locked_effort_limit():
    for speed in (0.0, 5.0, 12.0, 25.0):
        lo, hi = _limits_at(speed)
        assert np.all(hi <= EFFORT + 1e-9)
        assert np.all(lo >= -EFFORT - 1e-9)


def test_wheels_keep_the_dc_law():
    # 14 N.m stall, 45 rad/s pinned to the command clip -> asymmetric, unchanged.
    lo, hi = _limits_at(22.5)
    np.testing.assert_allclose(hi[WHEEL], 7.0, atol=1e-6)
    np.testing.assert_allclose(lo[WHEEL], -14.0, atol=1e-6)


def test_checkpoint_descriptor_carries_the_curve():
    """A deploy.yaml written by mjlab_writer declares the curve per joint."""
    cfg = {"actuator": {
        "kind": ["mirrored_p50" if "_wheel_" not in n else "dc_motor" for n in JOINTS],
        "saturation_effort": [38.71, 38.71, 77.42, 14.0] * 4,
        "velocity_limit": [24.3349, 24.3349, 12.1674, 45.0] * 4,
        "gear_mult": [1.0, 1.0, 2.0, None] * 4,
    }}
    m = _model(deploy_cfg=cfg)
    assert [m.source[i] for i in HIP] == ["p50/deploy.yaml"] * 8
    _, hi = _limits_at(20.0, deploy_cfg=cfg)
    np.testing.assert_allclose(hi[HIP], 13.834, atol=1e-3)
    _, hi = _limits_at(10.0, deploy_cfg=cfg)
    np.testing.assert_allclose(hi[KNEE], 27.668, atol=1e-3)


def test_legacy_modes_still_reproduce_old_runs():
    _, hi = _limits_at(20.0, model="dcmotor")
    assert np.all(hi[HIP] < 0.0)  # past the 19.0315 no-load speed
    _, hi = _limits_at(20.0, model="ideal")
    np.testing.assert_allclose(hi[HIP], 40.0)


def run():
    results = []
    for name, check in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                check()
                results.append((name, "pass", ""))
            except Exception:
                results.append((name, "FAIL", traceback.format_exc()))
    return results


if __name__ == "__main__":
    out = run()
    for name, status, note in out:
        print(f"[{status}] {name}" + (f"\n{note}" if note else ""))
    raise SystemExit(int(any(s != "pass" for _, s, _ in out)))
