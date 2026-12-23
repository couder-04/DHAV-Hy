"""Suite v1.2.3: the v1.2.2 scenarios on the measured plant (P50 legs, 14 N.m / 34 rad/s wheel)."""

from dataclasses import replace

import numpy as np
import pytest

import envsuite
from envsuite.contract import WHEEL_MASK, Contract, DCMotor
from envsuite.plant import (P50_ZERO_RAD_S, WHEEL_NO_LOAD, MeasuredPlant, motor_for, p50_leg_limit,
                            speed_limit)
from envsuite.scenarios import Stress
from envsuite.sim import apply_hw_limits, available_torque, hw_speed_limit, stress_motor
from envsuite.suites import get_profile

# Joint order is the robot's: hip, thigh, calf, wheel, repeated four times.
HIP, THIGH, CALF, WHEEL = 0, 1, 2, 3
BIG = np.full(16, 1.0e6)


def _contract_with_wheel_vnl(v: float) -> Contract:
    c = Contract()
    return replace(c, velocity_limit=np.where(WHEEL_MASK, v, np.abs(c.velocity_limit)))


def test_profile_only_the_plant_changes():
    p, old = get_profile("v1.2.3"), get_profile("v1.2.2")
    assert envsuite.SUITE_VERSION == "v1.2.3" and get_profile() is p
    for alias in ("1.2.3", "v1_2_3", "V1.2.3"):
        assert envsuite.normalise_suite(alias) == "v1.2.3"
    assert p.plant == "p50" and old.plant == "legacy"
    assert replace(p, version=old.version, manifest_file=old.manifest_file, plant="legacy") == old
    assert p.physics_dict() == {**old.physics_dict(), "plant": "p50"}
    for s in ("v1", "v1.1", "v1.2", "v1.2.1", "v1.2.2"):
        assert get_profile(s).plant == "legacy" and "plant" not in get_profile(s).physics_dict()


def test_p50_hip_plateau_and_calf_double():
    plant = MeasuredPlant.zeros()
    lim = plant.leg_limit(np.zeros(16))
    assert lim[HIP] == pytest.approx(38.71) and lim[THIGH] == pytest.approx(38.71)
    assert lim[CALF] == pytest.approx(77.42)
    assert lim[WHEEL] == pytest.approx(14.0)


def test_p50_curve_points():
    """The published curve: flat to 9.94 rad/s, 16.76 N.m at 19 rad/s, zero at 24.33 (calf: half the speed)."""
    dq = np.zeros(16)
    dq[HIP], dq[CALF] = 9.9, 4.95
    lim = p50_leg_limit(dq)
    assert lim[HIP] == pytest.approx(38.71) and lim[CALF] == pytest.approx(77.42)
    dq[HIP], dq[CALF] = 19.0, 9.5
    lim = p50_leg_limit(dq)
    assert lim[HIP] == pytest.approx(53.34 - 0.9759 * 19.0 - 0.04997 * 19.0 ** 2) == pytest.approx(16.76, abs=0.01)
    assert lim[CALF] == pytest.approx(2.0 * lim[HIP])
    dq[HIP], dq[CALF] = P50_ZERO_RAD_S, P50_ZERO_RAD_S / 2.0
    lim = p50_leg_limit(dq)
    assert abs(lim[HIP]) < 1e-9 and abs(lim[CALF]) < 1e-9
    assert P50_ZERO_RAD_S == pytest.approx(24.33, abs=0.01)


def test_p50_is_symmetric():
    plant = MeasuredPlant.zeros()
    dq = np.zeros(16)
    dq[HIP] = 15.0
    for sign in (1.0, -1.0):                         # driving and braking, both directions of motion
        hi = plant.clip(BIG, sign * dq)[HIP]
        lo = plant.clip(-BIG, sign * dq)[HIP]
        assert hi == pytest.approx(-lo) == pytest.approx(53.34 - 0.9759 * 15.0 - 0.04997 * 225.0)


def test_wheel_no_load_is_34_and_stall_is_14():
    plant = MeasuredPlant.zeros()
    dq = np.zeros(16)
    assert plant.clip(BIG, dq)[WHEEL] == pytest.approx(14.0)
    assert plant.clip(-BIG, dq)[WHEEL] == pytest.approx(-14.0)
    dq[WHEEL] = 17.0
    assert plant.clip(BIG, dq)[WHEEL] == pytest.approx(7.0)
    assert plant.clip(-BIG, dq)[WHEEL] == pytest.approx(-14.0)        # braking keeps the full stall torque
    dq[WHEEL] = 34.0
    assert abs(plant.clip(BIG, dq)[WHEEL]) < 1e-9
    dq[WHEEL] = 40.0                                                   # past no-load the motor only brakes
    assert plant.clip(BIG, dq)[WHEEL] < 0.0


def test_voltage_and_kt_scale_torque_not_the_wheel_no_load():
    weak = MeasuredPlant(voltage=0.9, kt=0.8)
    dq = np.zeros(16)
    assert weak.clip(BIG, dq)[WHEEL] == pytest.approx(14.0 * 0.72)
    assert weak.clip(BIG, dq)[HIP] == pytest.approx(38.71 * 0.72)
    dq[WHEEL] = 34.0
    assert abs(weak.clip(BIG, dq)[WHEEL]) < 1e-9                       # still zero at 34, not at 34 * 0.9 / 0.8
    dq[WHEEL] = 17.0
    assert weak.clip(BIG, dq)[WHEEL] == pytest.approx(7.0 * 0.72)
    with pytest.raises(ValueError):
        MeasuredPlant(voltage=0.0)


def test_motor_for_default_is_the_measured_plant_whatever_deploy_says():
    c = _contract_with_wheel_vnl(45.0)
    motor = motor_for(c)
    assert isinstance(motor, MeasuredPlant) and motor.wheel_vnl == WHEEL_NO_LOAD == 34.0
    assert np.allclose(motor.v_nl[WHEEL_MASK], 34.0)
    assert motor_for(c, "p50", wheel_vnl=33.0).wheel_vnl == 33.0
    with pytest.raises(ValueError):
        motor_for(c, "ideal")


def test_legacy_keeps_the_linear_dc_motor():
    c = _contract_with_wheel_vnl(45.0)
    motor = motor_for(c, "legacy")
    assert isinstance(motor, DCMotor) and not isinstance(motor, MeasuredPlant)
    assert np.allclose(motor.v_nl[WHEEL_MASK], 45.0)
    dq = np.zeros(16)
    dq[WHEEL] = 40.0
    assert motor.clip(BIG, dq)[WHEEL] == pytest.approx(14.0 * (1.0 - 40.0 / 45.0))
    low = motor_for(c, "legacy", voltage=0.8)
    assert np.allclose(low.v_nl, motor.v_nl * 0.8) and np.allclose(low.sat, motor.sat * 0.8)


def test_stress_motor_follows_the_profile():
    c = Contract()
    new = stress_motor(apply_hw_limits(c, get_profile("v1.2.3")), None, get_profile("v1.2.3"))
    old = stress_motor(apply_hw_limits(c, get_profile("v1.2.2")), None, get_profile("v1.2.2"))
    assert isinstance(new, MeasuredPlant) and type(old) is DCMotor
    assert isinstance(stress_motor(c, None), MeasuredPlant)                    # no profile: the measured robot
    assert type(stress_motor(c, None, plant="legacy")) is DCMotor
    assert type(stress_motor(c, None, get_profile("v1.2.3"), plant="legacy")) is DCMotor
    sag = stress_motor(c, Stress(voltage=0.85, kt=0.9), get_profile("v1.2.3"))
    assert sag.scale == pytest.approx(0.765) and sag.wheel_vnl == 34.0
    assert stress_motor(c, None, get_profile("v1.2.3"), wheel_vnl=35.0).wheel_vnl == 35.0


def test_deploy_wheel_no_load_does_not_reach_the_default_plant():
    """v1.2.2 put deploy.yaml's 45 rad/s back into the wheel curve; under the measured plant it must not."""
    p = get_profile("v1.2.3")
    h = apply_hw_limits(_contract_with_wheel_vnl(45.0), p)
    assert np.allclose(h.velocity_limit[WHEEL_MASK], 45.0)                     # the contract still says 45
    motor = stress_motor(h, None, p)
    dq = np.zeros(16)
    dq[WHEEL] = 34.0
    assert abs(available_torque(motor, np.ones(16), dq)[WHEEL]) < 1e-9
    dq[WHEEL] = 3.0 / 0.086                                                    # 3 m/s on the 0.086 m wheel
    assert available_torque(motor, np.ones(16), dq)[WHEEL] == 0.0             # the real wheel cannot reach it
    dq[WHEEL] = 2.5 / 0.086
    assert available_torque(motor, np.ones(16), dq)[WHEEL] == pytest.approx(14.0 * (1 - 2.5 / 0.086 / 34.0))


def test_available_torque_matches_clip_in_all_quadrants():
    motor = MeasuredPlant.zeros()
    rng = np.random.default_rng(0)
    for _ in range(50):
        dq = rng.uniform(-40.0, 40.0, 16)
        up = available_torque(motor, np.ones(16), dq)
        dn = available_torque(motor, -np.ones(16), dq)
        assert np.allclose(up, np.maximum(motor.clip(BIG, dq), 0.0))
        assert np.allclose(dn, np.maximum(-motor.clip(-BIG, dq), 0.0))


def test_speed_limit_is_the_plant_zero_torque_speed():
    p = get_profile("v1.2.3")
    lim = hw_speed_limit(apply_hw_limits(Contract(), p), p)
    assert np.allclose(lim, speed_limit("p50"))
    assert lim[HIP] == pytest.approx(24.33, abs=0.01) and lim[CALF] == pytest.approx(12.17, abs=0.01)
    assert lim[WHEEL] == 34.0
    old = get_profile("v1.2.2")
    assert hw_speed_limit(apply_hw_limits(Contract(), old), old)[WHEEL] == 40.0
