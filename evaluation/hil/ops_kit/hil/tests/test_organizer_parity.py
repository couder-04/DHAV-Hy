import math
import numpy as np
import pytest


def test_dhav1w_table_matches_the_published_endpoints():
    import organizer_parity as P

    t = P.dhav1w_actuator_table()
    assert t["hip"]["effort_limit"] == 40.0 and t["calf"]["effort_limit"] == 80.0
    assert t["wheel"]["effort_limit"] == 14.0 and t["wheel"]["velocity_limit"] == 45.0
    assert t["rolling_ceiling_mps"] == pytest.approx(3.44, abs=0.01)
    assert t["fall_deg"] == 70.0 and t["soft_joint_pos_limit_factor"] == 0.9


def test_compare_deploy_flags_a_wrong_wheel_clip():
    import organizer_parity as P

    names = [f"FL_{j}_joint" for j in ("hip", "thigh", "calf", "wheel")]
    cfg = {"policy_dt": 0.02, "actuator": {
        "kind": ["dc_motor"] * 4,
        "effort_limit": [40, 40, 80, 14],
        "saturation_effort": [40, 40, 80, 14],
        "velocity_limit": [19.0315, 19.0315, 9.51575, 40.0],   # wrong: 40 instead of 45
    }}
    r = P.compare_deploy(cfg, names)
    assert r["ok"] is False
    assert any(m["field"] == "velocity_limit" and m["joint"] == "FL_wheel_joint" for m in r["mismatches"])


def test_compare_deploy_accepts_a_matching_yaml():
    import organizer_parity as P

    names = [f"FL_{j}_joint" for j in ("hip", "thigh", "calf", "wheel")]
    cfg = {"policy_dt": 0.02, "actuator": {
        "kind": ["dc_motor"] * 4,
        "effort_limit": [40, 40, 80, 14],
        "saturation_effort": [40, 40, 80, 14],
        "velocity_limit": [19.0315, 19.0315, 9.51575, 45.0],
    }}
    assert P.compare_deploy(cfg, names)["ok"] is True


def test_slope_gravity_tilts_toward_minus_x():
    import organizer_parity as P

    class M:
        class opt:
            gravity = np.array([0.0, 0.0, -9.81])
    m = M()
    r = P.apply_slope_gravity(m, 25.0)
    assert r["ramp_deg"] == 25.0 and r["body_pitched"] is False
    assert m.opt.gravity[0] < 0 and m.opt.gravity[2] < 0
    assert abs(math.hypot(m.opt.gravity[0], m.opt.gravity[2]) - 9.81) < 1e-6


def test_slope_gravity_pitches_the_free_joint_onto_the_slope():
    import organizer_parity as P

    class M:
        class opt:
            gravity = np.array([0.0, 0.0, -9.81])
    class D:
        qpos = np.array([0.0, 0.0, 0.45, 1.0, 0.0, 0.0, 0.0])   # identity quat
    m, d = M(), D()
    r = P.apply_slope_gravity(m, 25.0, data=d, free_qposadr=0)
    assert r["body_pitched"] is True
    # pitched by 25° about +y: w≈cos(12.5°), y≈sin(12.5°)
    assert d.qpos[3] == pytest.approx(math.cos(math.radians(12.5)), abs=1e-6)
    assert d.qpos[5] == pytest.approx(math.sin(math.radians(12.5)), abs=1e-6)


def test_crr_applies_a_drag_opposing_wheel_spin():
    import organizer_parity as P

    class Model:
        opt = type("o", (), {"gravity": np.array([0.0, 0.0, -9.81])})()
        body_mass = np.array([1.0, 10.0, 5.0])
    class Data:
        qvel = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0])
        qfrc_applied = np.zeros(7)
    d = Data()
    P.apply_crr(Model(), d, None, [6], crr=0.116, wheel_radius=0.086)
    assert d.qfrc_applied[6] < 0          # spin +ve → drag -ve


def test_mechanical_cot_is_work_over_mgd():
    import organizer_parity as P

    tau = np.array([[10.0, 0.0], [10.0, 0.0]])
    dq = np.array([[1.0, 0.0], [1.0, 0.0]])
    vx = np.array([1.0, 1.0])
    cot = P.mechanical_cot(tau, dq, vx, dt=0.5, mass=10.0)
    # work = 10*1*0.5 + 10*1*0.5 = 10; dist = 1; cot = 10/(10*9.81*1) ≈ 0.102
    assert cot == pytest.approx(0.102, abs=0.001)


def test_brief_pins_match_the_pdf():
    import organizer_parity as P

    b = P.brief_pins()
    assert b["payload_kg"] == 10.0 and b["push_n"] == 250.0 and b["fall_deg"] == 70.0
    assert b["com_xy_m"] == 0.07 and b["crr_eval"] == 0.116
