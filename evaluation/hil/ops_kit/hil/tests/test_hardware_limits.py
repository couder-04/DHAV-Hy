import numpy as np
import pytest

LEGS = ("hip", "thigh", "calf")
NAMES = [f"{leg}_{j}_joint" for leg in ("FL", "FR", "RL", "RR") for j in LEGS] + \
        [f"{leg}_wheel_joint" for leg in ("FL", "FR", "RL", "RR")]
# dhav1w.xml joint ranges; the wheel hinges carry no range at all
RANGE = {"hip": (-0.8378, 0.8378), "thigh": (-1.7169, 2.5758), "calf": (-2.80, -0.86)}
PLATEAU = np.array([38.71, 38.71, 77.42] * 4 + [14.0] * 4)


def _limits():
    lo = np.zeros(16)
    hi = np.zeros(16)
    for i, n in enumerate(NAMES):
        for key, (a, b) in RANGE.items():
            if f"_{key}_joint" in n:
                lo[i], hi[i] = a, b
    return lo, hi


def _stance():
    """deploy.yaml default_joint_pos. Zeros are not a legal pose: a calf only lives in -2.80..-0.86."""
    q = np.zeros(16)
    for i, n in enumerate(NAMES):
        if "_thigh_joint" in n:
            q[i] = 0.65
        elif "_calf_joint" in n:
            q[i] = -1.44
    return q


class FakeActuator:
    """Flat plateau in both directions, so any narrowing the wrapper does is visible."""

    def __init__(self):
        self.names = list(NAMES)

    def limits(self, dq):
        n = len(self.names)
        return -PLATEAU.copy(), PLATEAU.copy()

    def clip(self, tau, dq):
        lo, hi = self.limits(dq)
        return np.clip(tau, lo, hi), lo, hi


# ----------------------------------------------------------------------------- joint-limit kp derate
def test_kp_is_untouched_inside_the_normal_working_zone():
    import hardware_limits as H

    lo, hi = _limits()
    jl = H.JointLimitDerate(NAMES, lo, hi)
    assert np.allclose(jl.scale(_stance()), 1.0)
    assert jl.steps_derated == 0 and jl.joints_hit == set()
    assert jl.summary()["steps_at_hard_stop"] == 0


def test_kp_falls_to_the_floor_at_the_hard_limit():
    import hardware_limits as H

    lo, hi = _limits()
    jl = H.JointLimitDerate(NAMES, lo, hi)
    q = _stance()
    q[0] = 0.8378                                  # FL hip, hard against its stop
    s = jl.scale(q)
    assert s[0] == pytest.approx(H.KP_FLOOR)
    assert np.allclose(np.delete(s, 0), 1.0)       # only the offending joint goes soft
    assert jl.joints_hit == {"FL_hip_joint"}


def test_the_derate_ramps_rather_than_switching():
    import hardware_limits as H

    lo, hi = _limits()
    jl = H.JointLimitDerate(NAMES, lo, hi)
    q = _stance()
    soft_hi = 0.9 * 0.8378
    q[0] = 0.5 * (soft_hi + 0.8378)                # halfway through the outer 10 %
    s = jl.scale(q)
    assert 0.5 * (1.0 + H.KP_FLOOR) == pytest.approx(s[0], abs=0.02)


def test_wheels_are_never_derated():
    import hardware_limits as H

    lo, hi = _limits()
    jl = H.JointLimitDerate(NAMES, lo, hi)
    q = _stance()
    q[12:] = 500.0                                 # wheels spin forever; position is meaningless
    s = jl.scale(q)
    assert np.allclose(s[12:], 1.0)
    assert all("wheel" not in n for n in jl.joints_hit)


# ----------------------------------------------------------------------------- torque-duration derate
def test_peak_is_available_before_anything_is_held():
    import hardware_limits as H

    th = H.ThermalDerate(FakeActuator())
    assert th.limits(np.zeros(16))[1][0] == pytest.approx(38.71)


def test_holding_peak_torque_derates_toward_the_continuous_rating():
    import hardware_limits as H

    th = H.ThermalDerate(FakeActuator(), tau_s=5.0)
    tau = PLATEAU.copy()
    for _ in range(4000):                          # 20 s at 5 ms
        th.step(tau, 0.005)
    hi = th.limits(np.zeros(16))[1]
    assert hi[0] == pytest.approx(0.6 * 38.71, abs=0.01)     # fully derated: the 60 % continuous rating
    assert hi[2] == pytest.approx(0.6 * 77.42, abs=0.01)     # knee derates on its own larger plateau
    assert hi[12] == pytest.approx(14.0)                     # wheels untouched: no published thermal model


def test_a_joint_at_its_continuous_rating_never_derates():
    import hardware_limits as H

    th = H.ThermalDerate(FakeActuator())
    tau = 0.6 * PLATEAU
    for _ in range(4000):
        th.step(tau, 0.005)
    assert th.max_heat == pytest.approx(0.0)
    assert th.limits(np.zeros(16))[1][0] == pytest.approx(38.71)


def test_a_cooled_joint_gets_its_peak_back():
    import hardware_limits as H

    th = H.ThermalDerate(FakeActuator(), tau_s=5.0)
    for _ in range(2000):
        th.step(PLATEAU, 0.005)
    hot = th.limits(np.zeros(16))[1][0]
    for _ in range(8000):
        th.step(np.zeros(16), 0.005)               # idle: below the rating, so it cools
    assert th.limits(np.zeros(16))[1][0] > hot
    assert th.limits(np.zeros(16))[1][0] == pytest.approx(38.71)


def test_the_derate_caps_both_directions():
    import hardware_limits as H

    th = H.ThermalDerate(FakeActuator(), tau_s=5.0)
    for _ in range(4000):
        th.step(PLATEAU, 0.005)
    lo, hi = th.limits(np.zeros(16))
    assert lo[0] == pytest.approx(-0.6 * 38.71, abs=0.01)
    assert hi[0] == pytest.approx(0.6 * 38.71, abs=0.01)


def test_disabled_leaves_the_envelope_identical():
    import hardware_limits as H

    inner = FakeActuator()
    assert H.wrap_thermal(inner, False) is inner
    assert isinstance(H.wrap_thermal(inner, True), H.ThermalDerate)


def test_it_composes_with_the_brake_model():
    import envelope
    import hardware_limits as H

    stacked = H.ThermalDerate(envelope.BrakeModel(FakeActuator(), "brk60"), tau_s=5.0)
    assert stacked.limits(np.zeros(16))[1][0] == pytest.approx(38.71)
    for _ in range(4000):
        stacked.step(PLATEAU, 0.005)
    # the thermal cap and the braking cap are both in force; neither one erases the other
    lo, hi = stacked.limits(np.full(16, 5.0))
    assert hi[0] == pytest.approx(0.6 * 38.71, abs=0.01)
    assert abs(lo[0]) <= 0.6 * 38.71 + 0.01


def test_bad_parameters_are_refused():
    import hardware_limits as H

    with pytest.raises(ValueError):
        H.ThermalDerate(FakeActuator(), cont_frac=0.0)
    with pytest.raises(ValueError):
        H.ThermalDerate(FakeActuator(), tau_s=0.0)
    with pytest.raises(ValueError):
        H.JointLimitDerate(NAMES, *_limits(), kp_floor=1.5)


def test_monitoring_records_the_excursion_without_changing_kp():
    """The measurement has to stay independent of the intervention: a derate that softens a joint on its stop can
    be what keeps it there, so a monitor-only run is what says whether the policy got there by itself."""
    import hardware_limits as H

    lo, hi = _limits()
    jl = H.JointLimitDerate(NAMES, lo, hi, apply=False)
    q = _stance()
    q[0] = 0.8378
    assert np.allclose(jl.scale(q), 1.0)                 # kp untouched
    s = jl.summary()
    assert s["applied"] is False and s["steps_at_hard_stop"] == 1
    assert s["joints"] == ["FL_hip_joint"] and s["worst_kp_scale"] == pytest.approx(H.KP_FLOOR)


def test_being_outside_the_soft_limit_is_not_the_same_as_being_on_the_stop():
    import hardware_limits as H

    lo, hi = _limits()
    jl = H.JointLimitDerate(NAMES, lo, hi)
    q = _stance()
    q[0] = 0.5 * (0.9 * 0.8378 + 0.8378)                 # outside the soft limit, short of the hard one
    jl.scale(q)
    s = jl.summary()
    assert s["steps_outside_soft_limit"] == 1 and s["steps_at_hard_stop"] == 0
