import numpy as np
import pytest

import rz_adapter as RZ


def _rand_quat(rng):
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


def test_quat_with_gravity_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = _rand_quat(rng)
        pg = RZ.proj_grav(q) + rng.normal(0, 0.02, 3)
        pg /= np.linalg.norm(pg)
        assert np.allclose(RZ.proj_grav(RZ.quat_with_gravity(q, pg)), pg, atol=1e-9)


def test_drive_realism_rejects_fields_the_drive_world_has():
    with pytest.raises(ValueError, match="kp_up_scale"):
        RZ.DriveRealism({"kp_up_scale": 1.2}, None, [False] * 16, 0)


def test_action_filter_and_wheel_clip_on_targets():
    # Repo filter: out = α·prev + (1−α)·x; first call passes input through (prev starts as x).
    # α=0.2: after zeros seed via first call's pass-through… use two steps from known prev.
    import mujoco
    m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>')
    wheel = np.array([i % 4 == 3 for i in range(16)])
    d = RZ.DriveRealism({"action_lpf": 0.2, "wheel_clip": 30.0}, m, wheel, 0)
    _ = d.targets(np.zeros(16))                 # first call: pass-through → prev = 0
    b = d.targets(np.full(16, 40.0))             # out = 0.2·0 + 0.8·40 = 32
    assert np.allclose(b[~wheel], 32.0, atol=1e-6)
    c = d.targets(np.full(16, 80.0))             # non-wheel: 0.2·32 + 0.8·80 = 70.4; wheel clipped to 30
    assert np.allclose(c[~wheel], 70.4, atol=1e-6)
    assert np.allclose(c[wheel], 30.0)


def test_es_plan_splits_by_owner():
    st, rz = RZ.split_es({"supply_voltage": 0.85, "gyro_noise": 0.05, "leg_kp": 0.8})
    assert st == {"voltage": 0.85, "kp_scale": 0.8} and rz == {"gyro_noise_std": 0.05}


def test_envsuite_events_build_dataclasses():
    ev = RZ.envsuite_events({"payload": [8.0, 2.0, -1.0, 14.0], "push": [200.0, 0.1]}, seed=3, secs=10.0)
    assert ev["payload"].mass == 8.0 and np.allclose(ev["payload"].pos, (0.02, -0.01, 0.14))
    assert len(ev["pushes"]) == 1 and abs(ev["pushes"][0].force[1]) == 200.0 and ev["pushes"][0].duration == 0.1
