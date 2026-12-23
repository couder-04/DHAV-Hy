import pytest

import body
import hil_factors as HF
import realism
import rz_adapter
import s2r
import s2r_hil
from envsuite import factors as ESF


def test_wheel_no_load_reaches_every_world_as_the_same_number():
    """wheel_max_speed is the motor's absolute no-load speed: one flag in the drive and envsuite worlds,
    world["wheel_wmax"] in the official one. There is no damping / placeholder construct behind it."""
    for world, kind, key in (("drive", "flag", "wheel_vnl"), ("envsuite", "flag", "wheel_vnl"),
                             ("official", "world", "wheel_wmax")):
        fs = HF.resolve(world, "organiser", "off", with_=["wheel_max_speed=33.5"])
        assert HF.plan_for(fs)[kind] == {key: 33.5}, world
        assert HF.wheel_no_load(fs.values) == 33.5
    assert HF.wheel_no_load({}) == 34.0
    assert HF.resolve("drive", "organiser", "off", with_=["wheel_max_speed"]).values["wheel_max_speed"] == 34.0
    assert HF.resolve("drive", "organiser", "off", with_=["wheel_vnl=35"]).values["wheel_max_speed"] == 35.0
    for bad in ("45", "32.9", "35.1", "0"):
        with pytest.raises(HF.FactorError, match="outside"):
            HF.resolve("drive", "organiser", "off", with_=[f"wheel_max_speed={bad}"])
    with pytest.raises(HF.FactorError, match="unknown factor"):
        HF.resolve("drive", "organiser", "off", with_=["wheel_speed_mode=damp"])
    assert HF.wheel_params(33.0) == {"wheel_vnl": 33.0, "wheel_stall": 14.0, "wheel_w_max": 33.0}
    assert HF.wheel_drive_torque(0.0) == 14.0 and HF.wheel_drive_torque(34.0) == 0.0
    assert HF.wheel_drive_torque(17.0, scale=0.8) == pytest.approx(5.6)


def test_supply_and_motor_strength_reach_the_drive_world_without_an_s2r_profile():
    """Both scale the torque envelope through s2r_hil.py flags, so they work with --profile off too."""
    fs = HF.resolve("drive", "off", "off", with_=["supply_voltage=0.9", "motor_strength_global=0.85"])
    assert HF.plan_for(fs)["flag"] == {"supply_voltage": 0.9, "motor_strength_global": 0.85}
    assert HF.plan_for(fs)["s2r"] == {}
    fs = HF.resolve("envsuite", "organiser", "off", with_=["supply_voltage=0.9", "motor_strength_global=0.85"])
    assert HF.plan_for(fs)["es"] == {"supply_voltage": 0.9, "torque_constant": 0.85}
    fs = HF.resolve("official", "organiser", "off", with_=["supply_voltage=0.9", "motor_strength_global=0.85"])
    assert HF.plan_for(fs)["world"] == {"voltage": 0.9, "leg_kt": 0.85, "wheel_kt": 0.85}
    assert HF.resolve("drive", "off", "off", with_=["supply_voltage"]).values["supply_voltage"] == 0.9


def test_every_envsuite_factor_resolves():
    names = set(HF.FACTORS) | set(HF.alias_table())
    assert [f.name for f in ESF.FACTORS if f.name not in names] == []


def test_every_s2r_key_resolves():
    names = set(HF.FACTORS) | set(HF.alias_table())
    s2r_targets = {f.target("drive")[1] for f in HF.FACTORS.values() if f.target("drive") and f.target("drive")[0] == "s2r"}
    keys = set().union(*(set(r) for r in s2r.RANGES.values()))
    assert sorted(k for k in keys if k not in names | s2r_targets) == []


def test_every_realism_key_is_a_flag_or_pi_target():
    exempt = {"act_lag_mode", "history_init"}
    tg = {f.target(w)[1] for f in HF.FACTORS.values() for w in ("drive", "envsuite")
          if f.target(w) and f.target(w)[0] in ("flag", "pi")}
    assert sorted(k for k in realism.PRESETS["off"] if k not in tg | exempt) == []


def test_flag_targets_exist_on_the_world_cli():
    dests = {"drive": {a.dest for a in s2r_hil.run_parser()._actions},
             "envsuite": {a.dest for a in body.build_parser()._actions}}
    bad = [(f.name, w) for f in HF.FACTORS.values() for w in dests
           if f.target(w) and f.target(w)[0] == "flag" and f.target(w)[1] not in dests[w]]
    assert bad == []


def test_rz_and_es_targets_are_valid():
    es = {f.name: f for f in ESF.FACTORS}
    for f in HF.FACTORS.values():
        t = f.target("drive")
        if t and t[0] == "rz":
            assert t[1] in rz_adapter.DRIVE_FIELDS, f.name
        t = f.target("envsuite")
        if t and t[0] == "es":
            assert t[1] in es and es[t[1]].owner in ("stress", "realism"), f.name
        if (f.target("drive") or ("",))[0] in ("rz", "event") or (f.target("envsuite") or ("",))[0] in ("rz", "event"):
            assert "add" in f.__dict__ and f.add is not None, f.name


def test_alias_units_convert():
    fs = HF.resolve("envsuite", "organiser", "off", with_=["cmd_delay_leg=0.015"])
    assert fs.values["act_lag_ms"] == pytest.approx(15.0)


def test_with_and_without_groups_and_fixed_rows():
    fs = HF.resolve("drive", "organiser", "eval", without=["link", "model"])
    assert fs.values["rc_link"] is False and fs.values["act_lag_ms"] == 0.0 and fs.values["can_write_ms"] == 0.0
    with pytest.raises(HF.FactorError, match="measured on the Pi"):
        HF.resolve("drive", "organiser", "off", without=["pi_compute_ms"])


def test_refusals_point_to_the_other_row():
    with pytest.raises(HF.FactorError, match="gravity_bias"):
        HF.resolve("envsuite", "organiser", "off", with_=["tilt_bias_deg=1"])
    fs = HF.resolve("envsuite", "organiser", "off", without=["tilt_bias_deg"])
    assert any("tilt_bias_deg" in n for n in fs.notes)
    with pytest.raises(HF.FactorError, match="profile neutral"):
        HF.resolve("drive", "off", "off", with_=["gyro_noise=0.05"])
    with pytest.raises(HF.FactorError, match="double-count"):
        HF.resolve("drive", "organiser", "off", with_=["act_delay_ms=10"])


def test_plan_routes_each_kind():
    fs = HF.resolve("drive", "organiser", "off",
                    with_=["act_lag_ms=12", "gyro_noise=0.04", "backlash", "payload=8/2/0/14", "load_sim"])
    p = HF.plan_for(fs)
    assert p["flag"]["act_lag_ms"] == 12.0 and p["s2r"]["gyro_noise"] == 0.04
    assert p["rz"]["backlash_rad"] == 0.005 and p["event"]["payload"] == [8.0, 2.0, 0.0, 14.0]
    # realism.py choices are auto|hw|off; registry add is "hw". onboard.py defaults to off until asked.
    assert p["pi"]["load_sim"] == "hw"


def test_requires_warns_and_skips():
    fs = HF.resolve("drive", "organiser", "off", with_=["rc_latency_ms=20"])
    assert "rc_latency_ms" not in HF.plan_for(fs)["flag"] and any("needs rc_link" in n for n in fs.notes)


def test_digest_is_stable():
    a = HF.resolve("drive", "organiser", "eval", with_=["crr=0.1"])
    b = HF.resolve("drive", "organiser", "eval", with_=["crr=0.10"])
    assert a.digest() == b.digest()
