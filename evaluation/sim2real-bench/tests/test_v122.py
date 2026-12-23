"""Suite v1.2.2: the v1.2.1 scenarios; the wheel motor curve keeps the deploy
no-load speed (45 rad/s) and the 40 rad/s hardware wheel speed only caps the
velocity targets and the overspeed check."""

from dataclasses import replace

import numpy as np

import envsuite
from envsuite.contract import WHEEL_MASK, Contract
from envsuite.sim import apply_hw_limits, available_torque, hw_speed_limit, stress_motor
from envsuite.suites import HW_VELOCITY_RADS, get_profile

# Wheel joint losses of the starter robot model: free spin balances at 40 rad/s
# with the 45 rad/s no-load curve, 14 (1 - 40/45) = 0.2 + 0.0339 * 40.
WHEEL_FRICTION_NM = 0.2
WHEEL_DAMPING = 0.0339


def test_profile_only_wheel_rule_changes():
    p, old = get_profile("v1.2.2"), get_profile("v1.2.1")
    assert envsuite.SUITE_VERSION == "v1.2.3" and get_profile("v1.2.2") is p
    for alias in ("1.2.2", "v1_2_2", "V1.2.2"):
        assert envsuite.normalise_suite(alias) == "v1.2.2"
    assert p.wheel_no_load_from_deploy and not old.wheel_no_load_from_deploy
    assert replace(p, version=old.version, manifest_file=old.manifest_file,
                   wheel_no_load_from_deploy=False) == old
    assert p.physics_dict() == {**old.physics_dict(), "wheel_no_load_from_deploy": True}
    for s in ("v1", "v1.1", "v1.2", "v1.2.1"):
        assert not get_profile(s).wheel_no_load_from_deploy


def test_wheel_no_load_speed_kept():
    c = Contract()
    new, old = apply_hw_limits(c, get_profile("v1.2.2")), apply_hw_limits(c, get_profile("v1.2.1"))
    w = WHEEL_MASK
    assert np.allclose(new.velocity_limit[w], 45.0)            # deploy no-load speed
    assert np.allclose(old.velocity_limit[w], HW_VELOCITY_RADS[3])
    assert np.array_equal(new.velocity_limit[~w], old.velocity_limit[~w])   # legs unchanged
    for h in (new, old):                                       # targets still capped at 40
        assert np.all(h.target_hi[w] <= HW_VELOCITY_RADS[3]) and np.all(h.target_lo[w] >= -HW_VELOCITY_RADS[3])
        assert np.array_equal(h.effort_limit, old.effort_limit)
    # overspeed check / logged limit: the hardware wheel speed in both suites
    assert np.allclose(hw_speed_limit(new, get_profile("v1.2.2"))[w], HW_VELOCITY_RADS[3])
    assert np.array_equal(hw_speed_limit(new, get_profile("v1.2.2")), hw_speed_limit(old, get_profile("v1.2.1")))


def _free_spin_speed(suite: str) -> float:
    """Wheel speed where available drive torque equals friction + damping."""
    h = apply_hw_limits(Contract(), get_profile(suite))
    motor = stress_motor(h, None, get_profile(suite))
    w = np.linspace(30.0, 45.0, 15001)
    j = int(np.flatnonzero(WHEEL_MASK)[0])
    dq = np.zeros((w.size, 16))
    dq[:, j] = w
    avail = np.array([available_torque(motor, np.ones(16), q)[j] for q in dq])
    loss = WHEEL_FRICTION_NM + WHEEL_DAMPING * w
    return float(w[np.argmin(np.abs(avail - loss))])


def test_free_spin_matches_robot_model():
    assert abs(_free_spin_speed("v1.2.2") - 40.0) < 0.05      # = the hardware wheel speed
    assert abs(_free_spin_speed("v1.2.1") - 35.9) < 0.1       # the old, too-low ceiling


def test_torque_left_at_3_mps():
    j = int(np.flatnonzero(WHEEL_MASK)[0])
    dq = np.zeros(16)
    dq[j] = 3.0 / 0.086                                         # 3 m/s on the 0.086 m wheel
    left = {s: float(available_torque(stress_motor(apply_hw_limits(Contract(), get_profile(s)), None,
                                                   get_profile(s)),
                                      np.ones(16), dq)[j]) for s in ("v1.2.2", "v1.2.1")}
    assert abs(left["v1.2.2"] - 3.14) < 0.02 and abs(left["v1.2.1"] - 1.79) < 0.02
