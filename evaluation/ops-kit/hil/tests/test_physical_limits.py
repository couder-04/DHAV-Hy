"""What the real robot can meet (physical_limits.py): anything outside is a stress run, never a verdict."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

HIL = Path(__file__).resolve().parents[1]
if str(HIL) not in sys.path:
    sys.path.insert(0, str(HIL))

import physical_limits as PL  # noqa: E402


def test_every_limit_names_where_it_comes_from():
    rows = PL.table()
    assert len(rows) >= 20
    for name, value, source in rows:
        assert value > 0 and len(source) > 10, name
    assert PL.lim("payload_kg") == 10 and PL.lim("push_n") == 250 and PL.lim("delay_ms") == 30
    assert (PL.lim("wheel_no_load_lo"), PL.lim("wheel_no_load_hi")) == (33, 35)


def test_payload_and_push_at_the_organisers_numbers_pass_and_beyond_them_fail():
    assert PL.check_payload([10, 7, 7, 14]) == []
    assert PL.check_payload([12, 0, 0, 14]) and PL.check_payload([10, 9, 0, 14]) and PL.check_payload([10, 0, 0, 20])
    assert PL.check_push(250, 0.1) == []
    assert PL.check_push(252, 0.1) == []                 # the suite's 1.1 m/s push on the bare robot: rounding
    assert "250" in PL.check_push(400, 0.1)[0]
    assert "N.s" in PL.check_push(200, 0.5)[0]           # inside the force, four times the impulse


def test_floor_must_hold_a_robot_on_the_slope_it_is_on():
    assert PL.check_mu(0.30) == [] and PL.check_mu(0.12)          # wet marble is below the venue floor
    assert PL.check_mu(0.45, slope_deg=25)                        # tan(25 deg) = 0.47: any robot slides
    assert PL.check_mu(0.62, slope_deg=25) == []                  # 1.3 x tan(25 deg) = 0.606
    assert PL.check_slope(25) == [] and PL.check_slope(30)


def test_model_delay_is_the_sum_the_run_applies():
    """CAN write + motor-frame wait + controller lag + sensor age; the Pi's own time is REAL and is not in this sum."""
    assert PL.check_factors({"can_write_ms": 2, "act_lag_ms": 17, "obs_delay_ms": 8}) == []
    why = PL.check_factors({"can_write_ms": 2, "act_lag_ms": 20, "obs_delay_ms": 8})
    assert why and "32.5 ms" in why[0] and "motor frame 2.5" in why[0] and "above 30 ms" in why[0]
    assert PL.check_factors({"act_lag_ms": 10}, fixed_delay_ms=25)   # a fixed delay counts too
    assert PL.check_factors({"act_lag_ms": 5}, fixed_delay_ms=25) == []   # and already holds the motor frame


def test_a_command_never_reaches_the_motor_sooner_than_20_ms():
    """Compulsory in every mode: CAN write + motor frame + controller lag is raised to at least 20 ms."""
    assert PL.lim("command_to_motor_ms") == PL.COMMAND_TO_MOTOR_MS == 20
    assert PL.controller_lag_ms(0, 2) == pytest.approx(15.5)       # 2 + 2.5 + 15.5 = 20
    assert PL.controller_lag_ms(0, 1) == pytest.approx(16.5)
    assert PL.controller_lag_ms(18, 2) == 18                       # asking for more is kept
    assert PL.controller_lag_ms(None, 2) == pytest.approx(15.5)
    assert PL.controller_lag_ms(0, 2, fixed_ms=9) == 11            # a fixed delay holds CAN write and the frame
    assert PL.controller_lag_ms(0, 2, fixed_ms=25) == 0
    # the default stack: 20 ms command to motor + the profiles' 8 ms sensor age = 28 ms, inside the 30 ms cap
    assert PL.check_factors({"can_write_ms": 2, "act_lag_ms": 0, "obs_delay_ms": 8}) == []
    why = PL.check_factors({"can_write_ms": 1, "act_lag_ms": 2, "obs_delay_ms": 12})
    assert why and "32 ms" in why[0] and "command to motor 20 (the minimum)" in why[0]


def test_a_drawn_sensor_age_gets_only_what_the_delay_cap_leaves():
    assert PL.command_to_motor_ms(2, 0) == 20 and PL.command_to_motor_ms(4, 20) == pytest.approx(26.5)
    assert PL.sensor_age_cap_ms(2, 15.5) == pytest.approx(10)
    assert PL.sensor_age_cap_ms(0, 0, fixed_ms=16) == 10           # gate 6: a fixed 16 ms still waits 20
    assert PL.sensor_age_cap_ms(4, 30) == 0
    assert PL.clip_range((1.0, 12.0), 10.0) == (1.0, 10.0)         # same shape: same RNG draws as the profile
    assert PL.clip_range((2.0, 8.0), 10.0) == (2.0, 8.0) and PL.clip_range(12.0, 10.0) == 10.0


@pytest.mark.parametrize("values, word", [
    ({"act_jitter_ms": 8, "loop_jitter_ms": 5}, "jitter"),
    ({"frame_drop": 0.10}, "frame_drop"),
    ({"motor_strength_global": 0.8, "supply_voltage": 0.8}, "below 0.7"),
    ({"kp_scale": 0.6}, "kp_scale"),
    ({"kd_scale": 1.5}, "kd_scale"),
    ({"gyro_bias": 0.1}, "gyro_bias"),
    ({"joint_friction": 1.0}, "joint_friction"),
    ({"wheel_max_speed": 45.0}, "33-35"),
    ({"wheel_max_speed": 20.0}, "33-35"),
    ({"payload": [15, 0, 0, 14]}, "payload"),
    ({"push": [400, 0.1]}, "push"),
    ({"ramp_deg": 35}, "deg"),
    ({"sim_timestep": 0.001}, "simulator setting"),
])
def test_each_factor_outside_its_limit_is_named(values, word):
    why = PL.check_factors(values)
    assert why and any(word in w for w in why), why


def test_values_at_the_limits_are_not_stress():
    assert PL.check_factors({"motor_strength_global": 0.85, "supply_voltage": 0.88, "kp_scale": 0.8, "kd_scale": 1.2,
                             "gyro_bias": 0.04, "wheel_max_speed": 33.0, "frame_drop": 0.03, "act_jitter_ms": 10,
                             "payload": [10, 7, 0, 14], "push": [250, 0.1], "ramp_deg": 25}) == []


def test_ideal_profiles_are_a_mathematical_robot():
    for name in ("off", "neutral", None, ""):
        kind, why = PL.check_profile(name)
        assert kind == "ideal" and "mathematical robot" in why
    assert PL.check_profile("organiser") == ("", "")
    kind, why = PL.check_profile("made_up")
    assert kind == "stress" and "unknown" in why


def test_a_profile_that_can_draw_past_the_limits_is_stress():
    kind, why = PL.check_profile("x", {"act_delay_ms": (30, 50), "obs_delay_ms": (0, 20), "kp_scale": (0.5, 1.0)})
    assert kind == "stress" and "delay 40 ms" in why and "kp_scale" in why
    assert PL.check_profile("x", {"act_delay_ms": (10, 20), "obs_delay_ms": (0, 10)}) == ("", "")
    # the run clips a drawn sensor age to what 20 ms command to motor leaves of the 30 ms cap
    assert PL.check_profile("x", {"act_delay_ms": (10, 20), "obs_delay_ms": (0, 20)}) == ("", "")


def test_drive_case_specs_are_checked_for_what_they_put_on_the_robot():
    assert PL.check_drive_spec({"track": 6, "payload": [10, 0, 0, 14], "ramp_deg": 25}) == []
    assert PL.check_drive_spec({"track": 6, "pushes": [(3.0, (0.0, 400.0, 0.0), 0.1)]})
    assert PL.check_drive_spec({"track": 6, "ev": "5:push left 400"})
    assert PL.check_drive_spec({"track": 6, "model_fixed_delay_ms": 40})
    assert PL.check_drive_spec({"track": 6, "surface": "wet_marble"})
    assert PL.check_drive_spec({"track": 6, "surface": "marble", "ramp_deg": 25})   # 0.30 on 25 deg: slides


def test_the_catalog_keeps_stress_and_ideal_out_of_every_scored_suite():
    import catalog as C

    cases = C.load(11.0, 3.0)
    stress = [c for c in cases.values() if c.stress]
    assert len(stress) == 65 and all(len(c.stress) > 8 for c in stress)      # each one says why
    for c in cases.values():
        if c.backend == "envsuite":
            continue                                   # classified from the suite's env + trial when it is loaded
        kind = PL.check_case(c)[0]
        assert (kind == "stress") == bool(c.stress), (c.id, kind, c.stress)
    banned = {c.id for c in stress}
    for name, ids in C.suites(cases).items():
        if name in ("stress", "ob-stress"):
            assert set(ids) <= banned, name            # and these two hold nothing else
        else:
            assert not (set(ids) & banned), name
