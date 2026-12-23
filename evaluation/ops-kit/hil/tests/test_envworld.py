from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
XT = Path(__file__).resolve().parents[3]
POLICY = str(XT / "dark" / "submission" / "final.pt")


def test_lists_suite_and_builtin_scenarios():
    from envworld import EnvWorld
    names = EnvWorld.scenarios()
    assert "flat_cruise" in names and "terrain_sweep_flat" in names and "stress_push" in names


def test_stands_with_default_targets():
    from envworld import EnvWorld
    w = EnvWorld("flat_cruise", POLICY)
    for i in range(int(round(2.0 / w.sim_dt))):
        w.step(w.default_targets)
        if i % w.decim == 0:
            assert w.check() is None
    q, dq, quat, gyro = w.sensors()
    assert q.shape == (16,) and dq.shape == (16,) and quat.shape == (4,) and gyro.shape == (3,)
    assert abs(np.linalg.norm(quat) - 1) < 1e-6
    assert w.summary()["base_height_m"] > 0.25


def test_settle_takes_the_gravity_sag_of_a_real_standing_robot_without_moving_the_clock():
    from envsuite.contract import WHEEL_MASK
    from envworld import EnvWorld
    w = EnvWorld("flat_cruise", POLICY)
    spawn = w.data.qpos[w.rb.qadr].copy()
    info = w.settle(1.5)

    assert w.data.time == 0.0 and w.step_count == 0      # the scenario's schedule still starts at t = 0
    legs = ~WHEEL_MASK
    sag = np.abs(w.data.qpos[w.rb.qadr] - spawn)[legs]
    # the knees carry the load and sit about 11 deg below the spawn angles the bench hands the policy
    assert 0.05 < sag.max() < 0.35
    assert info["sag_rad"] == pytest.approx(sag.max(), abs=1e-4)
    assert w.check() is None                             # a standing equilibrium, not a collapse
    assert w.summary()["base_height_m"] > 0.25

    held = w.data.qpos[w.rb.qadr].copy()
    w.settle(0.5)                                        # holding longer barely moves it: it has settled
    assert np.abs(w.data.qpos[w.rb.qadr] - held)[legs].max() < 0.05
    assert w.settle(0.0) == {"settle_s": 0.0, "sag_rad": 0.0}


def test_walks_with_onboard_controller_in_lockstep():
    """Physics sanity: the onboard step driving this world (no network) completes flat_cruise."""
    from controller import OnboardController
    from envworld import EnvWorld
    w = EnvWorld("flat_cruise", POLICY)
    c = OnboardController(POLICY)
    tgt = w.default_targets
    term = None
    while term is None:
        if w.step_count % w.decim == 0:
            tgt = c.step(*w.sensors(), w.command(), c.nominal_pose).targets
            term = w.check()
            if term:
                break
        w.step(tgt)
    s = w.summary()
    assert s["termination"] in ("timeout", "completed"), s
    assert s["progress"] > 0.5, s


def test_envworld_applies_stress_realism_and_events():
    import rz_adapter as RZ
    from envworld import EnvWorld
    st, rz = RZ.split_es({"supply_voltage": 0.8, "trunk_mass_error": 0.1, "gyro_noise": 0.05})
    w = EnvWorld(EnvWorld.scenarios(None)[0], POLICY, seed=1, stress=st, realism=rz,
                 events=RZ.envsuite_events({"payload": [6.0, 0.0, 0.0, 10.0]}, 1, 10.0))
    assert w.trial.stress.voltage == 0.8 and w.rz is not None and w.model is w.rz.model
    assert w.trial.payload.mass == 6.0
    d = w.rz.describe()
    assert d["gyro_noise_std"] == 0.05 and d["mass_scale"] != 1.0
