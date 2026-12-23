"""Check the measured leg limits on the braking side, flat plateau and mirrored (task 8)."""

import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

from deep.data.collection.actuators import (
    ACTUATOR_MODEL_VERSIONS,
    HIP_THIGH_INDICES,
    KNEE_INDICES,
    LEG_PLATEAU_NM,
    measured_limits,
)
from deep.data.collection.config import CollectionConfig

UNIT_SCALE = np.ones(16)


def _limits_at(joint_speed_rad_s: float, *, is_braking_mirrored: bool):
    """Return (lower_nm, upper_nm), each shaped (16,), with every joint at one speed."""
    return measured_limits(
        np.full(16, joint_speed_rad_s),
        UNIT_SCALE,
        UNIT_SCALE,
        is_braking_mirrored=is_braking_mirrored,
    )


def test_mirrored_braking_matches_brief_numbers(output_dir):
    # Positive speed: braking torque is negative, so the lower limit is the braking one.
    lower_nm, _ = _limits_at(20.0, is_braking_mirrored=True)
    np.testing.assert_allclose(-lower_nm[HIP_THIGH_INDICES], 13.834, atol=1e-3)
    lower_nm, _ = _limits_at(5.0, is_braking_mirrored=True)
    np.testing.assert_allclose(-lower_nm[HIP_THIGH_INDICES], LEG_PLATEAU_NM)
    lower_nm, _ = _limits_at(10.0, is_braking_mirrored=True)
    np.testing.assert_allclose(-lower_nm[KNEE_INDICES], 27.668, atol=1e-3)


def test_mirrored_limits_are_symmetric(output_dir):
    for speed_rad_s in (-22.0, -7.5, 0.0, 3.0, 18.0):
        lower_nm, upper_nm = _limits_at(speed_rad_s, is_braking_mirrored=True)
        legs = HIP_THIGH_INDICES + KNEE_INDICES
        np.testing.assert_allclose(-lower_nm[legs], upper_nm[legs])


def test_plateau_braking_unchanged(output_dir):
    lower_nm, upper_nm = _limits_at(20.0, is_braking_mirrored=False)
    np.testing.assert_allclose(-lower_nm[HIP_THIGH_INDICES], LEG_PLATEAU_NM)
    np.testing.assert_allclose(upper_nm[HIP_THIGH_INDICES], 13.834, atol=1e-3)


def test_actuator_version_saved(output_dir):
    for model_name, version in ACTUATOR_MODEL_VERSIONS.items():
        config = CollectionConfig(
            scripts_dir="organisers",
            driver_dirs=("driver",),
            output_dir=output_dir,
            duration_s=12.0,
            command_mode="B",
            hold="exp4",
            episode_timeout_s=60.0,
            actuator_model=model_name,
        )
        settings = config.to_dict()
        assert settings["actuator"] == model_name
        assert settings.get("actuator_version", 1) == version
    mirrored_settings = CollectionConfig(
        scripts_dir="organisers",
        driver_dirs=("driver",),
        output_dir=output_dir,
        duration_s=12.0,
        command_mode="B",
        hold="exp4",
        episode_timeout_s=60.0,
        actuator_model="measured_mirrored",
    ).to_dict()
    assert "actuator_version" in mirrored_settings


def run(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for name, check in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                check(output_dir)
                results.append((name, "pass", ""))
            except Exception:
                results.append((name, "FAIL", traceback.format_exc()))
    return results


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(
        prefix="actuator-", dir=sys.argv[1] if len(sys.argv) > 1 else None
    ) as scratch:
        results = run(Path(scratch))
    for name, status, note in results:
        print(f"[{status}] {name}" + (f"\n{note}" if note else ""))
    raise SystemExit(int(any(status != "pass" for _, status, _ in results)))
