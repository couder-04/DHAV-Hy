import argparse

import pytest


def test_off_preset_keeps_the_verified_baseline_untouched():
    import realism

    ap = argparse.ArgumentParser()
    realism.add_arguments(ap)
    a = ap.parse_args([])
    got = realism.resolve(a)

    assert got["realism"] == "off"
    assert got["act_lag_ms"] == 0.0           # nothing asked for beyond the compulsory minimum
    assert realism.pipeline_ms(a) == pytest.approx(15.5)   # CAN 2 + motor frame 2.5 + 15.5 = 20 ms to the motor
    assert got["act_lag_mode"] == "fixed"
    assert got["settle_s"] == 0.0
    assert got["brake_model"] == "mirror"     # the copykit's mirrored P50, i.e. today's behaviour


def test_eval_preset_adds_the_pipeline_lag_and_a_long_enough_standstill():
    import realism

    ap = argparse.ArgumentParser()
    realism.add_arguments(ap)
    a = ap.parse_args(["--realism", "eval"])
    got = realism.resolve(a)

    # the same compulsory 20 ms command-to-motor as every preset; + sensor age 8 = 28 ms, inside the organisers' 30
    assert got["act_lag_ms"] == 0.0
    lag = realism.pipeline_ms(a)
    assert lag == pytest.approx(15.5)
    import physical_limits as PL
    assert PL.check_factors({"can_write_ms": 2.0, "act_lag_ms": lag, "obs_delay_ms": 8.0}) == []
    assert realism.LAG_MEAN_MS == pytest.approx(18.0)
    # YawKit2 needs 2-3 s of standstill to estimate gyro bias and mounting tilt (dark SIM2REAL_ASSUMPTIONS.md 3.1)
    assert got["settle_s"] >= 2.0
    # the braking envelope is NOT measured: stay on the pessimistic mirror unless asked
    assert got["brake_model"] == "mirror"


def test_an_explicit_flag_still_beats_the_preset():
    import realism

    ap = argparse.ArgumentParser()
    realism.add_arguments(ap)
    a = ap.parse_args(["--realism", "eval", "--act-lag-ms", "18", "--brake-model", "brk60"])
    got = realism.resolve(a)

    assert got["act_lag_ms"] == 18.0 and realism.pipeline_ms(a) == 18.0
    assert got["brake_model"] == "brk60"
    assert got["settle_s"] >= 2.0            # untouched flags still come from the preset


def test_sampled_pipeline_lag_follows_the_distribution_the_policy_was_trained_on():
    import realism

    assert realism.LAG_PROBS == (0.40, 0.35, 0.20, 0.05)
    draws = [realism.sample_pipeline_ms(seed=7, episode=e) for e in range(4000)]

    assert set(draws) <= {0.0, 20.0, 40.0, 60.0}
    assert sum(draws) / len(draws) == pytest.approx(realism.LAG_MEAN_MS, abs=1.2)
    share_zero = draws.count(0.0) / len(draws)
    assert share_zero == pytest.approx(0.40, abs=0.03)
    # a 60 ms stack is rare but must be reachable, or the sweep never sees the trained worst case
    assert 0.0 < draws.count(60.0) / len(draws) < 0.10
    # reproducible: same seed and episode, same robot
    assert realism.sample_pipeline_ms(seed=7, episode=11) == realism.sample_pipeline_ms(seed=7, episode=11)


def test_resolved_lag_reports_the_value_actually_used_in_sampled_mode():
    import realism

    ap = argparse.ArgumentParser()
    realism.add_arguments(ap)
    a = ap.parse_args(["--realism", "eval", "--act-lag-mode", "sampled"])
    realism.resolve(a)

    ms = realism.pipeline_ms(a, seed=3, episode=0)
    assert ms in (15.5, 20.0, 40.0, 60.0)          # a 0 ms draw still waits the compulsory minimum
    assert ms == max(realism.sample_pipeline_ms(seed=3, episode=0), 15.5)

    a.act_lag_mode = "fixed"
    assert realism.pipeline_ms(a, seed=3, episode=0) == pytest.approx(15.5)


def test_no_mode_reaches_the_motor_sooner_than_20_ms():
    import realism

    ap = argparse.ArgumentParser()
    realism.add_arguments(ap)
    ap.add_argument("--bus-delay-ms", type=float, default=2.0)
    ap.add_argument("--delay-from", default="pi")
    ap.add_argument("--fixed-delay-ms", type=float, default=10.0)
    for argv, lag in ((["--act-lag-ms", "5"], 15.5),
                      (["--bus-delay-ms", "4", "--act-lag-ms", "5"], 13.5),
                      (["--realism", "eval", "--bus-delay-ms", "0"], 17.5),
                      (["--delay-from", "fixed"], 10.0),            # the fixed 10 ms holds CAN write and the frame
                      (["--delay-from", "fixed", "--fixed-delay-ms", "25", "--act-lag-ms", "3"], 3.0)):
        a = ap.parse_args(argv)
        realism.resolve(a)
        assert realism.pipeline_ms(a) == pytest.approx(lag), argv
