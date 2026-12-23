"""Same metre value, same slowing: analytic == MuJoCo contact rolling friction (condim 6) == explicit axle drag
torque on a condim-3 wheel (the method used in Isaac Sim). Also checks the stored reference used on the instance."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import ground, wheel_test  # noqa: E402

MASS = 5.73


@pytest.mark.parametrize("rr_m", [0.00172, 0.0043, 0.0086, 0.01, 0.0172])
def test_explicit_drag_matches_mujoco_rolling_friction(rr_m):
    I = wheel_test.axle_inertia(MASS)
    an = wheel_test.analytic_decel(rr_m, MASS * wheel_test.G, MASS, I)
    mj = wheel_test.run("mujoco", rr_m)["decel"]
    ex = wheel_test.run("explicit", rr_m)["decel"]
    assert mj == pytest.approx(an, rel=0.03)
    assert ex == pytest.approx(an, rel=0.03)
    assert ex == pytest.approx(mj, rel=0.03)


def test_zero_rolling_does_not_slow_the_wheel():
    assert abs(wheel_test.run("explicit", 0.0)["decel"]) < 5e-3
    assert abs(wheel_test.run("mujoco", 0.0)["decel"]) < 5e-3


def test_unit_conversion_gives_the_same_physics():
    """0.01 m and its unitless coefficient 0.1163 describe the same wheel drag: coeff x r == metres."""
    coeff = ground.rr_to_coeff(0.01)
    assert coeff == pytest.approx(0.1163, abs=1e-4)
    d_m = wheel_test.run("explicit", 0.01)["decel"]
    d_c = wheel_test.run("explicit", ground.rr_to_metres(coeff))["decel"]
    assert d_m == pytest.approx(d_c, rel=1e-6)


def test_reference_file_is_current():
    ref = json.loads((ROOT / "configs/rolling_reference.json").read_text())
    I = wheel_test.axle_inertia(ref["mass_kg"])
    for row in ref["rows"]:
        assert row["analytic"] == pytest.approx(wheel_test.analytic_decel(row["rr_m"], ref["load_n"], ref["mass_kg"], I), abs=1e-9)
