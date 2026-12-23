"""The measured motors of a sim2real run (s2r_plant.py): pytest sim2real_bench/test_s2r_plant.py"""
import types

import numpy as np
import pytest

import s2r_plant as P

HIP, CALF, WHEEL = 0, 2, 3


def test_legs_follow_the_p50_curve_with_the_calf_gear():
    lo, hi = P.limits(np.zeros(16))
    assert hi[HIP] == pytest.approx(38.71) and lo[HIP] == pytest.approx(-38.71)
    assert hi[CALF] == pytest.approx(77.42)
    dq = np.zeros(16); dq[HIP] = 24.33; dq[CALF] = 12.17
    _, hi = P.limits(dq)
    assert hi[HIP] == pytest.approx(0.0, abs=0.05) and hi[CALF] == pytest.approx(0.0, abs=0.1)


def test_wheel_is_the_dc_law_at_34_rad_s_absolute():
    dq = np.zeros(16)
    lo, hi = P.limits(dq)
    assert (hi[WHEEL], lo[WHEEL]) == (pytest.approx(14.0), pytest.approx(-14.0))
    dq[WHEEL] = 17.0
    lo, hi = P.limits(dq)
    assert hi[WHEEL] == pytest.approx(7.0) and lo[WHEEL] == pytest.approx(-14.0)
    dq[WHEEL] = 34.0
    _, hi = P.limits(dq)
    assert hi[WHEEL] == pytest.approx(0.0, abs=1e-9)
    dq[WHEEL] = 40.0
    _, hi = P.limits(dq)
    assert hi[WHEEL] < 0.0                 # above no-load the motor brakes


def test_measured_actuator_keeps_orgsim_interface_and_attributes():
    base = types.SimpleNamespace(clip=lambda tau, dq: (tau, -1e9, 1e9), wheel_mask=np.array([3, 7, 11, 15]))
    act = P.MeasuredActuator(base)
    tau, lo, hi = act.clip(np.full(16, 100.0), np.zeros(16))
    assert tau[HIP] == pytest.approx(38.71) and tau[WHEEL] == pytest.approx(14.0)
    assert act.wheel_mask is base.wheel_mask
    rt = types.SimpleNamespace(actuator=base)
    assert P.actuator_for(rt, "legacy") is base
    assert isinstance(P.actuator_for(rt), P.MeasuredActuator)
    with pytest.raises(ValueError):
        P.actuator_for(rt, "ideal")
