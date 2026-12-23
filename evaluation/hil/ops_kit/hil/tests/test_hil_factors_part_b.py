"""Part B registry / resolver / wheel coupling / Halton / job builder."""
from __future__ import annotations

import pytest

import factor_sets as FS
import hil_factors as HF
import job_build as JB
from factor_registry import PRODUCT_FLOOR, batch_wheel_pin


def test_product_floor_rejects_080_x_085():
    with pytest.raises(HF.FactorError, match="0.72"):
        HF.resolve(with_=["motor_strength_global=0.80", "supply_voltage=0.85"])


def test_product_floor_accepts_080_x_090():
    r = HF.resolve(with_=["motor_strength_global=0.80", "kp_scale=0.80", "supply_voltage=0.90"])
    assert r.product() >= PRODUCT_FLOOR


def test_default_voltage_makes_set40_legal():
    r = HF.resolve(with_=["motor_strength_global=0.80"])
    assert r.voltage() == 1.0
    assert r.product() == 0.80


def test_profile_voltage_can_invalidate_motor_080():
    with pytest.raises(HF.FactorError, match="0.72"):
        HF.resolve(profile={"supply_voltage": 0.85}, with_=["motor_strength_global=0.80"])


def test_wheel_bare_with_pins_damp():
    r = HF.resolve(with_=["wheel_max_speed=34"])
    assert r.values["wheel_speed_mode"] == "damp"
    assert "wheel_speed_mode" in r.pinned


def test_wheel_mode_without_w_errors():
    with pytest.raises(HF.FactorError, match="without wheel_max_speed"):
        HF.resolve(with_=["wheel_speed_mode=v_nl"])


def test_without_w_excludes_mode_from_randomize():
    base = HF.resolve(without=["wheel_max_speed"])
    assert "wheel_speed_mode" in base.excluded
    samples = HF.randomize_valid(base, 3, eligible=["gyro_noise", "wheel_max_speed", "wheel_speed_mode"])
    for s in samples:
        assert "wheel_max_speed" not in s.values
        assert "wheel_speed_mode" not in s.values


def test_with_w_and_randomize_keeps_pinned_damp():
    base = HF.resolve(with_=["wheel_max_speed=34"])
    samples = HF.randomize_valid(base, 5, eligible=["gyro_noise", "wheel_max_speed", "wheel_speed_mode"])
    for s in samples:
        assert s.values["wheel_max_speed"] == 34.0
        assert s.values["wheel_speed_mode"] == "damp"
        # Task 9: randomize_valid uses scrambled Sobol (wheel Halton stays for Part B sample_wheel_halton)
        assert s.draw["qmc"] == "sobol_scramble"
        assert s.draw["qmc_index"] >= 0


def test_halton_index_starts_at_one():
    with pytest.raises(HF.FactorError, match=">= 1"):
        HF.sample_wheel_halton(0)
    w, mode = HF.sample_wheel_halton(1)
    assert 33.0 <= w <= 35.0
    assert mode in ("damp", "v_nl")


def test_without_mode_while_w_set_errors():
    with pytest.raises(HF.FactorError, match="coupled"):
        HF.resolve(with_=["wheel_max_speed=34"], without=["wheel_speed_mode"])


def test_batch_wheel_pins():
    assert batch_wheel_pin(10) is None
    assert batch_wheel_pin(21) == (35.0, "damp")
    assert batch_wheel_pin(30) == (35.0, "v_nl")
    assert batch_wheel_pin(41) == (33.0, "damp")
    assert batch_wheel_pin(42) == (33.0, "v_nl")
    assert batch_wheel_pin(34) == (34.0, "v_nl")


def test_named_sets_42_50_resolve():
    for sid in (32, 42, 43, 48, 49, 50):
        _id, name, with_, without, realism = FS.get_set(sid)
        r = HF.resolve(with_=with_, without=without)
        assert r.product() >= PRODUCT_FLOOR, name


def test_all_fifty_sets_resolve_under_defaults():
    for sid, name, with_, without, _r in FS.all_sets():
        r = HF.resolve(with_=with_, without=without)
        assert r.product() >= PRODUCT_FLOOR, f"set {sid} {name}"


def test_overlay_filters_rob_payload():
    r = HF.resolve(
        with_=["motor_strength_global=0.85", "payload=10/0/0/14", "act_lag_ms=8"],
        case_id="rob/payload_cmd1_kg10",
        case_spec={"payload_kg": 10},
    )
    assert "payload" not in r.values
    assert r.values["motor_strength_global"] == 0.85
    assert r.values["act_lag_ms"] == 8.0


def test_official_min_1_no_batch():
    job = JB.official_min_1_job()
    assert job["batch"] is None
    assert job["set_id"] is None
    assert job["factors"] == {}
    assert job["case"]["id"] == "ob/pi_nominal"


def test_build_job_set42():
    job = JB.build_job("std/hold_5", set_id=42)
    assert job["set_name"] == "stress_motor_floor"
    assert job["factors"]["supply_voltage"] == 0.90
    assert job["factors"]["wheel_max_speed"] == 33.0
    assert job["wheel_params"]["wheel_w_max"] == 33.0


def test_stage1_batch1_job_count():
    jobs = JB.build_stage_jobs("stage1_smoke")
    assert len(jobs) == 8 * 10


def test_ladder_job_count():
    assert JB.ladder_job_count(with_official=True) == 2501
    assert JB.ladder_job_count(with_official=False) == 2500
