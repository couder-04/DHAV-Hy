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


def test_wheel_is_one_number_the_no_load_speed():
    r = HF.resolve(with_=["wheel_max_speed=34"])
    assert r.values == {"wheel_max_speed": 34.0} and r.pinned == {"wheel_max_speed"}
    assert HF.resolve(with_=["wheel_max_speed"]).values["wheel_max_speed"] == 34.0


def test_wheel_mode_is_gone():
    """damp | v_nl solved a damping or a no-load speed on top of the 45 rad/s placeholder. The motor is
    measured now, so there is nothing to choose."""
    with pytest.raises(HF.FactorError, match="unknown factor"):
        HF.resolve(with_=["wheel_speed_mode=v_nl"])
    with pytest.raises(HF.FactorError, match="unknown factor"):
        HF.resolve(with_=["wheel_max_speed=34"], without=["wheel_speed_mode"])
    assert not hasattr(HF, "sample_wheel_halton") and not hasattr(HF, "free_spin_rad_s")


def test_wheel_outside_the_measured_range_is_refused():
    for bad in ("45", "32", "36"):
        with pytest.raises(HF.FactorError, match="outside"):
            HF.resolve(with_=[f"wheel_max_speed={bad}"])


def test_without_w_keeps_it_out_of_randomize():
    base = HF.resolve(without=["wheel_max_speed"])
    samples = HF.randomize_valid(base, 3, eligible=["gyro_noise", "wheel_max_speed"])
    for s in samples:
        assert "wheel_max_speed" not in s.values


def test_with_w_and_randomize_keeps_the_pin():
    base = HF.resolve(with_=["wheel_max_speed=34"])
    samples = HF.randomize_valid(base, 5, eligible=["gyro_noise", "wheel_max_speed"])
    for s in samples:
        assert s.values["wheel_max_speed"] == 34.0
        assert s.draw["qmc"] == "sobol_scramble"
        assert s.draw["qmc_index"] >= 0


def test_randomized_wheel_stays_in_the_measured_range():
    samples = HF.randomize_valid(HF.resolve(), 16, eligible=["wheel_max_speed"])
    ws = [s.values["wheel_max_speed"] for s in samples]
    assert all(33.0 <= w <= 35.0 for w in ws) and max(ws) - min(ws) > 1.0


def test_batch_wheel_pins():
    assert batch_wheel_pin(10) is None
    assert batch_wheel_pin(21) == 35.0 and batch_wheel_pin(30) == 35.0
    assert batch_wheel_pin(41) == 33.0 and batch_wheel_pin(42) == 33.0
    assert batch_wheel_pin(34) == 34.0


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
    assert job["set_name"] == "edge_motor_floor"       # ON the limit (0.80 x 0.90 = 0.72), not past it
    assert job["factors"]["supply_voltage"] == 0.90
    assert job["factors"]["wheel_max_speed"] == 33.0
    assert job["wheel_params"] == {"wheel_vnl": 33.0, "wheel_stall": 14.0, "wheel_w_max": 33.0}
    assert "wheel_speed_mode" not in job["factors"]


def test_stage1_batch1_job_count():
    jobs = JB.build_stage_jobs("stage1_smoke")
    assert len(jobs) == 7 * 10                # 7 realistic smoke cases (slip_6 is on ice: a stress case)


def test_ladder_job_count():
    assert JB.ladder_job_count(with_official=True) == 2141       # 214 realistic cases x 10 sets + 1 official
    assert JB.ladder_job_count(with_official=False) == 2140


def test_value_past_a_physical_limit_is_refused_unless_stress_is_allowed():
    for tok, word in (("push=270/0.1", "push 270 N"), ("payload=12/0/0/14", "payload 12 kg"),
                      ("payload=10/9/0/14", "CoM"), ("ramp_deg=30", "slope 30")):
        with pytest.raises(HF.FactorError, match="outside what the robot can meet") as e:
            HF.resolve(with_=[tok])
        assert word in str(e.value) and "--allow-stress" in str(e.value)
        assert HF.resolve_part_b(with_=[tok], allow_stress=True).values
    # the modelled delay is checked as a SUM: each part is inside its own range, together they are not
    with pytest.raises(HF.FactorError, match="MODEL delay 32.5 ms"):
        HF.resolve(with_=["can_write_ms=4", "act_lag_ms=18", "obs_delay_ms=8"])
    assert HF.resolve(with_=["can_write_ms=4", "act_lag_ms=15", "obs_delay_ms=8"]).values["act_lag_ms"] == 15.0
    with pytest.raises(HF.FactorError, match="frame_drop"):
        HF.resolve(with_=["frame_drop=0.05"])


def test_the_measured_wheel_is_never_negotiable():
    with pytest.raises(HF.FactorError, match="outside"):
        HF.resolve_part_b(with_=["wheel_max_speed=45"], allow_stress=True)


def test_randomized_draws_stay_inside_the_physical_limits():
    import physical_limits as PL
    for s in HF.randomize_valid(HF.resolve(), 64, master_seed=3):
        assert PL.check_factors(s.values) == [], s.values


def test_no_named_set_is_ideal_or_past_a_limit():
    import physical_limits as PL
    names = [name for _sid, name, _w, _wo, _r in FS.all_sets()]
    assert len(names) == len(set(names)) == 50
    assert not any(n.startswith(("ideal", "stress")) for n in names)
    for sid, name, with_, without, _r in FS.all_sets():
        assert "model" not in without, f"set {sid} {name} removes the modelled latency (an ideal robot)"
        vals = HF.resolve(with_=with_, without=without).values
        assert PL.check_factors(vals) == [], f"set {sid} {name}"
