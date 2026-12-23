import numpy as np
import pytest

NAMES = [f"{leg}_{j}_joint" for leg in ("FL", "FR", "RL", "RR") for j in ("hip", "thigh", "calf", "wheel")]
PLATEAU = np.array([38.71, 38.71, 77.42, 14.0] * 4)


class FakeActuator:
    """Stands in for the copykit's MeasuredLegActuatorWrapper: symmetric limits that droop with speed."""

    def __init__(self):
        self.names = list(NAMES)
        self.extra = "passed through"

    def limits(self, dq):
        w = np.abs(np.asarray(dq, dtype=np.float64))
        lim = np.maximum(0.0, PLATEAU * (1.0 - w / 24.0))
        return -lim, lim

    def clip(self, tau, dq):
        lo, hi = self.limits(dq)
        return np.clip(np.asarray(tau, dtype=np.float64), lo, hi), lo, hi


def test_mirror_flips_wheel_drive_onto_braking():
    """Organiser realism: --brake-model mirror wraps WheelMirrorBrake (mirrored drive curve on braking),
    not a no-op identity. Expectation tracks that product rule, not a weakened assertion."""
    import envelope

    inner = FakeActuator()
    act = envelope.wrap_brake_model(inner, "mirror")
    assert isinstance(act, envelope.WheelMirrorBrake)
    assert act._inner is inner


def test_plateau_holds_braking_flat_while_drive_still_droops():
    import envelope

    inner = FakeActuator()
    act = envelope.wrap_brake_model(inner, "plateau")

    dq = np.zeros(16)
    dq[1] = 12.0                                  # FL_thigh driving forward at half its no-load speed
    lo, hi = act.limits(dq)
    drive, brake = hi[1], -lo[1]

    assert drive == pytest.approx(38.71 * 0.5, abs=0.01)   # drive side untouched
    assert brake == pytest.approx(38.71, abs=0.01)         # braking back at the plateau
    assert brake > drive


def test_brk60_caps_braking_at_60_percent_above_the_ramp():
    import envelope

    act = envelope.wrap_brake_model(FakeActuator(), "brk60")

    dq = np.zeros(16)
    dq[1] = 12.0
    lo, _ = act.limits(dq)
    assert -lo[1] == pytest.approx(0.6 * 38.71, abs=0.01)

    dq[1] = 0.0                                   # at a standstill the plateau is still available
    lo, _ = act.limits(dq)
    assert -lo[1] == pytest.approx(38.71, abs=0.01)


def test_the_brake_model_is_a_cap_not_a_floor():
    """curves.yaml org_p50_brk60 holds braking flat at 23.23 Nm at every speed past the ramp, so it must derate
    even where the mirrored drive curve would still allow more. Replacing, not combining."""
    import envelope

    act = envelope.wrap_brake_model(FakeActuator(), "brk60")

    dq = np.zeros(16)
    dq[1] = 5.0                                   # mirrored braking here would be 30.65 Nm, well above 60 %
    lo, _ = act.limits(dq)
    assert -lo[1] == pytest.approx(0.6 * 38.71, abs=0.01)


def test_braking_follows_the_sign_of_the_motion():
    import envelope

    act = envelope.wrap_brake_model(FakeActuator(), "plateau")

    fwd, rev = np.zeros(16), np.zeros(16)
    fwd[2], rev[2] = 6.0, -6.0                    # FL_calf
    lo_f, hi_f = act.limits(fwd)
    lo_r, hi_r = act.limits(rev)

    # moving forward: braking is the negative side. Moving back: braking is the positive side.
    assert -lo_f[2] == pytest.approx(77.42, abs=0.01) and hi_f[2] < 77.0
    assert hi_r[2] == pytest.approx(77.42, abs=0.01) and -lo_r[2] < 77.0


def test_wheels_keep_their_own_law_and_everything_else_passes_through():
    import envelope

    inner = FakeActuator()
    act = envelope.wrap_brake_model(inner, "brk60")

    dq = np.zeros(16)
    dq[3] = 30.0                                  # FL_wheel
    lo, hi = act.limits(dq)
    lo_i, hi_i = inner.limits(dq)

    assert lo[3] == pytest.approx(lo_i[3]) and hi[3] == pytest.approx(hi_i[3])
    assert act.extra == "passed through"
    assert "brk60" in act.describe()


def test_clip_respects_the_replaced_braking_limit():
    import envelope

    act = envelope.wrap_brake_model(FakeActuator(), "plateau")
    dq = np.zeros(16)
    dq[1] = 12.0

    tau = np.zeros(16)
    tau[1] = -38.0                                # a big braking demand the mirrored curve would have cut to -19.4
    applied, lo, hi = act.clip(tau, dq)
    assert applied[1] == pytest.approx(-38.0, abs=0.01)

    tau[1] = 38.0                                 # the same demand on the drive side is still cut
    applied, _, _ = act.clip(tau, dq)
    assert applied[1] == pytest.approx(38.71 * 0.5, abs=0.01)


def test_an_unknown_model_is_refused():
    import envelope

    with pytest.raises(ValueError):
        envelope.wrap_brake_model(FakeActuator(), "optimistic")


def test_against_the_runtime_the_bench_actually_loads():
    """The drive side is already the organisers' measured P50 (orgsim.load_policy wraps it by default), so pin the
    real numbers and check the braking swap lands on the real object rather than only on a stub."""
    import s2r_hil

    s2r_hil.setup_env()
    from copykit import orgsim

    import envelope

    rt = orgsim.load_policy(str(s2r_hil.XT / "dark" / "submission" / "final.pt"))
    inner = rt.actuator
    assert type(inner).__name__ == "MeasuredLegActuatorWrapper"

    dq = np.zeros(16)
    _, hi = inner.limits(dq)
    assert hi[1] == pytest.approx(38.71, abs=0.01)         # thigh plateau
    assert hi[2] == pytest.approx(77.42, abs=0.01)         # knee, 2x torque at half speed
    assert hi[3] == pytest.approx(14.0, abs=0.01)          # wheel: deploy.yaml's 14 Nm, not imp.txt's 40

    dq[1] = 19.0
    drive = inner.limits(dq)[1][1]
    assert drive == pytest.approx(16.76, abs=0.05)         # measured droop, well under the DC law's ~0 Nm here

    # the rig's default braking is the mirrored drive curve: the most pessimistic of the three assumptions
    assert -inner.limits(dq)[0][1] == pytest.approx(drive, abs=0.05)

    summary = envelope.apply(rt, "brk60")
    assert summary["brake_model"] == "brk60" and summary["leg_joints"] == 12
    assert -rt.actuator.limits(dq)[0][1] == pytest.approx(0.6 * 38.71, abs=0.05)
    assert rt.actuator.limits(dq)[1][1] == pytest.approx(drive, abs=0.05)      # drive side untouched

    assert envelope.apply(rt, "mirror")["brake_model"] == "mirror"


def test_official_drive_uses_the_dhav1w_parallelogram():
    import envelope

    rt = type("RT", (), {})()
    rt.actuator = FakeActuator()
    summary = envelope.apply_drive(rt, "official")
    assert summary["drive_model"] == "official"
    # at standstill the official hip stalls at 40 Nm, not the P50 38.71
    assert rt.actuator.limits(np.zeros(16))[1][0] == pytest.approx(40.0, abs=0.05)
    # at no-load speed drive torque collapses toward 0, brake stays large
    dq = np.zeros(16); dq[0] = 19.0315
    lo, hi = rt.actuator.limits(dq)
    assert hi[0] == pytest.approx(0.0, abs=0.5)
    assert abs(lo[0]) > 30.0


def test_derated_wheel_cuts_free_spin():
    import envelope

    rt = type("RT", (), {})()
    rt.actuator = FakeActuator()
    envelope.apply_wheel(rt, "derated")
    # FakeActuator names are hip/thigh/calf/wheel per leg, so wheels sit at 3,7,11,15
    w = next(i for i, n in enumerate(rt.actuator.names) if "wheel" in n)
    assert rt.actuator.limits(np.zeros(16))[1][w] == pytest.approx(14.0 * 0.6, abs=0.05)


def _wheel_rt():
    rt = type("RT", (), {})()
    rt.actuator = FakeActuator()
    return rt


def test_official_wheel_is_absolute_34_not_the_45_placeholder():
    """The measured wheel motor: 14 N.m stall, 34 rad/s no-load, the DC parallelogram the official bench clips
    with. FakeActuator's wheel would still give 14 * (1 - 34/24) < 0 clipped to 0 for another reason, so the
    mid-speed point is the one that tells the two laws apart."""
    import envelope

    rt = _wheel_rt()
    out = envelope.apply_wheel(rt, "official")
    assert out == {"wheel_model": "official", "wheel_vnl": 34.0, "wheel_stall": 14.0}
    w = 3
    dq = np.zeros(16)
    assert rt.actuator.limits(dq)[1][w] == pytest.approx(14.0)
    dq[w] = 17.0                                   # half the no-load speed: half the stall torque is left
    lo, hi = rt.actuator.limits(dq)
    assert hi[w] == pytest.approx(7.0, abs=1e-9)
    assert lo[w] == pytest.approx(-14.0, abs=1e-9)  # braking is not speed-limited by the DC law
    dq[w] = 34.0                                   # at no-load there is no drive torque left
    assert rt.actuator.limits(dq)[1][w] == pytest.approx(0.0, abs=1e-9)
    dq[w] = 40.0                                   # the 45 rad/s placeholder would still push here: 14*(1-40/45)
    assert rt.actuator.limits(dq)[1][w] < 0.0
    # legs are untouched
    dq = np.zeros(16); dq[1] = 12.0
    assert rt.actuator.limits(dq)[1][1] == pytest.approx(38.71 * 0.5, abs=0.01)


def test_wheel_no_load_is_a_factor_inside_the_measured_range_only():
    import envelope

    rt = _wheel_rt()
    assert envelope.apply_wheel(rt, "official", 33.0)["wheel_vnl"] == 33.0
    dq = np.zeros(16); dq[3] = 33.0
    assert rt.actuator.limits(dq)[1][3] == pytest.approx(0.0, abs=1e-9)
    for bad in (45.0, 32.9, 35.1):
        with pytest.raises(ValueError, match="measured 33-35"):
            envelope.apply_wheel(_wheel_rt(), "official", bad)


def test_derated_wheel_scales_the_real_no_load():
    import envelope

    rt = _wheel_rt()
    out = envelope.apply_wheel(rt, "derated")
    assert out["wheel_vnl"] == pytest.approx(34.0 * 0.85) and out["wheel_stall"] == pytest.approx(14.0 * 0.6)
    dq = np.zeros(16); dq[3] = 28.9
    assert rt.actuator.limits(dq)[1][3] == pytest.approx(0.0, abs=1e-6)


def test_legacy_wheel_keeps_the_actuator_placeholder():
    import envelope

    rt = _wheel_rt()
    inner = rt.actuator
    out = envelope.apply_wheel(rt, "legacy")
    assert out["wheel_model"] == "legacy" and out["wheel_vnl"] == 45.0
    assert rt.actuator is inner                    # nothing stacked: the runtime's own wheel law
    assert envelope.plant_name("p50", "legacy") == "legacy"
    assert envelope.plant_name("p50", "official") == envelope.plant_name("p50", "derated") == "p50"
    assert envelope.plant_name("official", "official") == "legacy"


def test_reapplying_the_wheel_does_not_stack():
    import envelope

    rt = _wheel_rt()
    inner = rt.actuator
    for model in ("official", "derated", "official"):
        envelope.apply_wheel(rt, model)
    assert rt.actuator._inner is inner
    envelope.apply_wheel(rt, "legacy")
    assert rt.actuator is inner


def test_supply_scales_torque_but_not_the_wheel_no_load():
    import envelope

    rt = _wheel_rt()
    envelope.apply_wheel(rt, "official")
    out = envelope.apply_supply(rt, 0.9, 0.8)
    assert out["torque_scale"] == pytest.approx(0.72)
    dq = np.zeros(16)
    lo, hi = rt.actuator.limits(dq)
    assert hi[3] == pytest.approx(14.0 * 0.72) and hi[1] == pytest.approx(38.71 * 0.72, abs=0.01)
    dq[3] = 34.0                                   # zero-torque speed did not move with the voltage
    assert rt.actuator.limits(dq)[1][3] == pytest.approx(0.0, abs=1e-9)
    dq[3] = 17.0
    assert rt.actuator.limits(dq)[1][3] == pytest.approx(7.0 * 0.72)
    # 1.0 x 1.0 removes the wrapper again
    envelope.apply_supply(rt, 1.0, 1.0)
    assert type(rt.actuator).__name__ == "WheelNoLoad"


def test_the_real_runtime_wheel_is_34_after_the_hil_stack():
    """orgsim's runtime reads 45 rad/s from deploy.yaml; the HIL stack must not let that reach a scored run."""
    import s2r_hil

    s2r_hil.setup_env()
    from copykit import orgsim

    import envelope

    rt = orgsim.load_policy(str(s2r_hil.XT / "dark" / "submission" / "final.pt"))
    names = list(rt.actuator.names)
    w = next(i for i, n in enumerate(names) if "_wheel_joint" in n)
    dq = np.zeros(len(names)); dq[w] = 40.0
    assert rt.actuator.limits(dq)[1][w] > 1.0      # the placeholder: 14 * (1 - 40/45) = 1.56 N.m of drive left
    envelope.apply_drive(rt, "p50")
    out = envelope.apply_wheel(rt, "official")
    envelope.apply(rt, "mirror")
    assert out["wheel_vnl"] == 34.0
    assert rt.actuator.limits(dq)[1][w] < 0.0      # the measured motor cannot drive at 40 rad/s
    dq[w] = 17.0
    assert rt.actuator.limits(dq)[1][w] == pytest.approx(7.0, abs=1e-6)
    dq = np.zeros(len(names))
    _, hi = rt.actuator.limits(dq)
    assert hi[1] == pytest.approx(38.71, abs=0.01) and hi[2] == pytest.approx(77.42, abs=0.01)


def test_unknown_drive_model_is_refused():
    import envelope
    with pytest.raises(ValueError):
        envelope.apply_drive(type("RT", (), {"actuator": FakeActuator()})(), "magic")
