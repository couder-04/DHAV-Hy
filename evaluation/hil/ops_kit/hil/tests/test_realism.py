import argparse

import pytest


def test_off_preset_keeps_the_verified_baseline_untouched():
    import realism

    ap = argparse.ArgumentParser()
    realism.add_arguments(ap)
    a = ap.parse_args([])
    got = realism.resolve(a)

    assert got["realism"] == "off"
    assert got["act_lag_ms"] == 0.0           # measured transport only, exactly as before
    assert got["act_lag_mode"] == "fixed"
    assert got["settle_s"] == 0.0
    assert got["brake_model"] == "mirror"     # the copykit's mirrored P50, i.e. today's behaviour


def test_eval_preset_adds_the_pipeline_lag_and_a_long_enough_standstill():
    import realism

    ap = argparse.ArgumentParser()
    realism.add_arguments(ap)
    a = ap.parse_args(["--realism", "eval"])
    got = realism.resolve(a)

    # one policy step of controller pipeline on top of the measured ~3.5 ms transport ~= the 23 ms training mean
    assert got["act_lag_ms"] == pytest.approx(20.0)
    assert realism.LAG_MEAN_MS == pytest.approx(18.0)
    # YawKit2 needs 2-3 s of standstill to estimate gyro bias and mounting tilt (dark SIM2REAL_ASSUMPTIONS.md 3.1)
    assert got["settle_s"] >= 2.0
    # the braking envelope is NOT measured: stay on the pessimistic mirror unless asked
    assert got["brake_model"] == "mirror"


def test_an_explicit_flag_still_beats_the_preset():
    import realism

    ap = argparse.ArgumentParser()
    realism.add_arguments(ap)
    a = ap.parse_args(["--realism", "eval", "--act-lag-ms", "0", "--brake-model", "brk60"])
    got = realism.resolve(a)

    assert got["act_lag_ms"] == 0.0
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
    assert ms in (0.0, 20.0, 40.0, 60.0)
    assert ms == realism.sample_pipeline_ms(seed=3, episode=0)

    a.act_lag_mode = "fixed"
    assert realism.pipeline_ms(a, seed=3, episode=0) == pytest.approx(20.0)
