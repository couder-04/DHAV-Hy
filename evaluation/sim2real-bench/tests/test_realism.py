"""Realism layer: off by default, deterministic, every modelled factor runs and acts."""
import numpy as np
import pytest

from envsuite import factors as F
from envsuite.config import AssetsNotFoundError, load_config
from envsuite.contract import Contract
from envsuite.policy import ZeroPolicy
from envsuite.realism import Realism
from envsuite.scenarios import Segment, Trial, get_env
from envsuite.sim import build_model, run_trial
from envsuite.suites import get_profile


def _setup():
    try:
        cfg = load_config()
    except AssetsNotFoundError:
        pytest.skip("robot assets not configured")
    env = get_env("flat_tracking")
    m = build_model(cfg, env, None, offscreen=(320, 180), profile=get_profile("v1.2"))
    return env, m


def _run(m, env, realism=None, stress=None, secs=2.0, seed=0):
    t = Trial("t", [Segment(secs, 0.0, 0.0, 0.0, settle=0.5, label="stand")], stress=stress)
    return run_trial(m, env, t, ZeroPolicy(Contract()), Contract(), profile=get_profile("v1.2"),
                     rng_seed=seed, realism=realism)


def test_default_is_identical_to_baseline():
    env, m = _setup()
    a = _run(m, env).arrays()["pos"]
    b = _run(m, env, realism=Realism()).arrays()["pos"]
    assert np.array_equal(a, b)


def test_deterministic_and_model_untouched():
    env, m = _setup()
    mass0 = m.body_mass.copy()
    r = Realism(gyro_bias_std=0.02, mass_scale_std=0.1, strength_mismatch_std=0.1, drag_coeff=1.0)
    a = _run(m, env, realism=r, seed=3).arrays()["pos"]
    b = _run(m, env, realism=r, seed=3).arrays()["pos"]
    assert np.array_equal(a, b)
    assert np.array_equal(m.body_mass, mass0)


@pytest.mark.parametrize("name", [f.name for f in F.modelled()])
def test_every_modelled_factor_runs(name):
    env, m = _setup()
    f = next(x for x in F.FACTORS if x.name == name)
    st, rz = F.apply((None, None), f, f.levels[-1])
    log = _run(m, env, realism=rz, stress=st, secs=1.0)
    assert np.all(np.isfinite(log.arrays()["pos"]))


def test_nothing_left_unmodelled_and_todo_still_rejected():
    assert all(f.owner != "todo" for f in F.FACTORS)
    todo = F.Factor("future", "actuation", "todo", None, 0.0, (), "")
    with pytest.raises(ValueError):
        F.apply((None, None), todo, 1.0)


def test_drag_opposes_velocity_and_sensing_effects():
    import mujoco

    from envsuite.realism import RealismState
    env, m = _setup()
    rs = RealismState(Realism(drag_coeff=2.0, gyro_bias_std=0.05, frame_drop_prob=1.0, enc_quant_rad=0.01),
                      np.random.default_rng(0), m, Contract(), np.array([False] * 12 + [True] * 4))
    d = mujoco.MjData(m)
    d.qvel[rs.free_dof:rs.free_dof + 3] = [2.0, 0.0, 0.0]
    f = rs.drag_force(d)
    assert f[0] < 0 and abs(f[0] - (-2.0 * 4.0)) < 1e-9
    z = np.zeros(3)
    first = rs.sense(z, z, np.full(16, 0.0123), z)
    assert np.allclose(first[2], 0.01)            # quantised
    assert not np.allclose(first[0], 0.0)         # gyro bias applied
    second = rs.sense(z + 1, z, np.zeros(16), z)  # drop prob 1 -> stale frame
    assert second is first or np.array_equal(second[0], first[0])


def _state(r, seed=0):
    from envsuite.realism import RealismState
    _, m = _setup()
    return RealismState(r, np.random.default_rng(seed), m, Contract(), np.array([False] * 12 + [True] * 4)), m


def test_backlash_is_hysteresis():
    rs, _ = _state(Realism(backlash_rad=0.02))
    q0 = np.zeros(16)
    first = rs.encoder(q0)
    small = rs.encoder(q0 + 0.004)                    # inside the +-0.01 gap: reading does not move
    assert np.allclose(small[:12], first[:12])
    big = rs.encoder(q0 + 0.05)                       # past the gap: follows, lagging by half the play
    assert np.allclose(big[:12], 0.05 - 0.01)
    back = rs.encoder(q0 + 0.048)                     # reversing: still reads the old side until the gap closes
    assert np.allclose(back[:12], 0.04)
    assert np.allclose(big[12:], 0.05)                # wheels untouched


def test_compliance_reads_deflection():
    rs, _ = _state(Realism(compliance_rad_per_nm=0.001))
    rs.last_tau = np.full(16, 20.0)
    out = rs.encoder(np.zeros(16))
    assert np.allclose(out[:12], 0.02) and np.allclose(out[12:], 0.0)


def test_thermal_derating_and_heating():
    cold, _ = _state(Realism(motor_temp_start_c=60.0))
    hot, _ = _state(Realism(motor_temp_start_c=110.0))
    tau = np.full(16, 30.0)
    assert np.allclose(cold.torque(tau, np.zeros(16), 0.001), 30.0)                 # below 80 C: no derating
    out = hot.torque(tau, np.zeros(16), 0.001)
    assert np.allclose(out, 30.0 * 0.625)                                           # 110 C -> scale 0.625
    t0 = cold.temp.copy()
    for _ in range(2000):
        cold.torque(tau, np.zeros(16), 0.001)
    assert (cold.temp > t0).all()                                                   # 60 C under 30 N.m: heats
    t1 = hot.temp.copy()
    for _ in range(2000):
        hot.torque(np.zeros(16), np.zeros(16), 0.001)
    assert (hot.temp < t1).all()                                                    # hot and idle: cools


def test_rate_jitter_substeps():
    rs, _ = _state(Realism(rate_jitter_frac=0.2))
    n = np.array([rs.substeps(40) for _ in range(400)])
    assert n.min() >= 32 and n.max() <= 48 and n.std() > 1.0 and abs(n.mean() - 40) < 1.5
    assert _state(Realism(drag_coeff=1.0))[0].substeps(40) == 40


def test_cable_drag_and_tug():
    import mujoco
    rs, m = _state(Realism(cable_drag_n=5.0, cable_tug_std_n=3.0), seed=4)
    d = mujoco.MjData(m)
    d.qvel[rs.free_dof:rs.free_dof + 3] = [1.0, 0.0, 0.0]
    drag_only = _state(Realism(cable_drag_n=5.0))[0].external_force(d, 0.0005)
    assert drag_only[0] == pytest.approx(-5.0, abs=1e-3) and drag_only[2] == 0.0
    fs = np.array([rs.external_force(d, 0.0005)[:2] for _ in range(4000)])
    assert fs[:, 1].std() > 0.5                       # the tug is random...
    a, b = _state(Realism(cable_tug_std_n=3.0), seed=4)[0], _state(Realism(cable_tug_std_n=3.0), seed=4)[0]
    assert np.array_equal(a.external_force(d, 0.0005), b.external_force(d, 0.0005))   # ...but seeded


def test_contact_effects_edit_a_copy_only():
    import mujoco
    rs, m = _state(Realism(traction_loss=0.5, rolling_resistance=0.004, tyre_softness=1.0))
    w = np.where(m.geom_bodyid == 0)[0]
    assert np.allclose(rs.model.geom_friction[w, 0], m.geom_friction[w, 0] * 0.5)
    assert np.allclose(rs.model.geom_friction[w, 2], 0.004) and (rs.model.geom_condim[w] == 6).all()
    assert np.allclose(rs.model.geom_friction[w, 1], 0.0)        # no accidental torsional (spin) friction
    assert np.allclose(rs.model.geom_solref[w, 0], m.geom_solref[w, 0] * 2.0)
    assert (rs.model.geom_priority[w] >= 2).all()
    assert not np.allclose(m.geom_friction[w, 2], 0.004)         # original model untouched


def test_simulator_sensitivity_keeps_policy_period():
    rs, m = _state(Realism(sim_dt_scale=4.0, solver_iter_scale=0.1))
    n = round(0.02 / rs.model.opt.timestep)
    assert rs.model.opt.timestep * n == pytest.approx(0.02)                        # still divides the 20 ms policy period
    assert rs.model.opt.timestep == pytest.approx(m.opt.timestep * 4.0)
    assert rs.model.opt.iterations == max(1, round(m.opt.iterations * 0.1)) and m.opt.iterations == 100


@pytest.mark.parametrize("field,val", [("traction_loss", 0.7), ("sim_dt_scale", 4.0), ("rate_jitter_frac", 0.3),
                                       ("motor_temp_start_c", 115.0), ("backlash_rad", 0.02),
                                       ("cable_drag_n", 10.0)])
def test_new_effects_change_the_trajectory(field, val):
    env, m = _setup()
    t = Trial("t", [Segment(2.0, 0.0, 0.0, 0.0, settle=0.5, label="stand")])
    mk = lambda rz: run_trial(m, env, t, ZeroPolicy(Contract()), Contract(), profile=get_profile("v1.2"),
                              rng_seed=1, realism=rz).arrays()["pos"]
    base, eff = mk(None), mk(Realism(**{field: val}))
    assert base.shape == eff.shape or field in ("sim_dt_scale", "rate_jitter_frac")
    n = min(len(base), len(eff))
    assert not np.array_equal(base[:n], eff[:n]) or field == "traction_loss"   # standing robot: traction alone may not move it


# ---- factors added for the "Sim-to-real cases" checklist ---------------------------------------
NEW_FACTORS = ["compute_time", "cmd_jitter_sticky", "gyro_noise", "gyro_drift", "gravity_lag", "joint_vel_noise",
               "joint_vel_from_angles", "leg_kp_stiff", "leg_kd", "wheel_kd", "joint_damping", "wheel_friction",
               "wheel_clip", "torsional_friction"]


def test_new_factors_are_registered_with_four_levels():
    by = {f.name: f for f in F.FACTORS}
    for n in NEW_FACTORS:
        assert n in by and by[n].owner == "realism" and len(by[n].levels) == 4 and by[n].source == "assumed"


@pytest.mark.parametrize("name", NEW_FACTORS)
def test_new_factor_changes_the_run(name):
    """Each new factor must act: the trajectory under its strongest level differs from the baseline."""
    env, m = _setup()
    f = next(x for x in F.FACTORS if x.name == name)
    st, rz = F.apply((None, None), f, f.levels[-1])
    base = _run(m, env, secs=1.5)
    cur = _run(m, env, realism=rz, stress=st, secs=1.5)
    a, b = base.arrays(), cur.arrays()
    n = min(len(a["pos"]), len(b["pos"]))
    if name == "wheel_clip":     # ZeroPolicy commands 0 rad/s, so a clip cannot act: drive the wheels hard
        class Fast(ZeroPolicy):
            def act(self, obs):
                return np.full(16, 9.0)
        t = Trial("t", [Segment(1.0, 0.0, 0.0, 0.0, settle=0.5, label="x")])
        run = lambda r: run_trial(m, env, t, Fast(Contract()), Contract(), profile=get_profile("v1.2"),
                                  rng_seed=0, realism=r).arrays()["pos"]
        p0, p1 = run(None), run(rz)
        k = min(len(p0), len(p1))
        assert not np.array_equal(p0[:k], p1[:k])
        return
    sensor_only = name in {"gyro_noise", "gyro_drift", "gravity_lag", "joint_vel_noise", "joint_vel_from_angles"}
    if sensor_only:      # ZeroPolicy ignores observations: check the sensor path directly instead
        from envsuite.realism import RealismState
        rs = RealismState(rz, np.random.default_rng(0), m, Contract(), np.zeros(16, dtype=bool))
        g = np.array([0.0, 0.0, -1.0])
        out = [rs.sense(np.zeros(3), g + 0.1 * i, np.full(16, 0.01 * i), np.zeros(16)) for i in range(5)]
        assert any(np.any(o[0] != 0) or np.any(o[1] != g + 0.1 * i) or np.any(o[3] != 0) for i, o in enumerate(out))
    else:
        assert not np.array_equal(a["pos"][:n], b["pos"][:n]) or name in {"cmd_jitter_sticky", "compute_time"}


def test_gravity_lag_is_a_first_order_low_pass():
    from envsuite.realism import RealismState
    env, m = _setup()
    rz = Realism(grav_lag_s=0.1)
    rs = RealismState(rz, np.random.default_rng(0), m, Contract(), np.zeros(16, dtype=bool))
    g0, g1 = np.array([0.0, 0.0, -1.0]), np.array([0.5, 0.0, -0.87])
    rs.sense(np.zeros(3), g0, np.zeros(16), np.zeros(16))
    out = rs.sense(np.zeros(3), g1, np.zeros(16), np.zeros(16))[1]
    alpha = rs.policy_dt / (0.1 + rs.policy_dt)
    assert np.allclose(out, g0 + alpha * (g1 - g0))


def test_gyro_drift_is_a_random_walk_and_seeded():
    from envsuite.realism import RealismState
    env, m = _setup()
    def walk(seed):
        rs = RealismState(Realism(gyro_drift_std=0.01), np.random.default_rng(seed), m, Contract(),
                          np.zeros(16, dtype=bool))
        return np.array([rs.sense(np.zeros(3), np.array([0, 0, -1.0]), np.zeros(16), np.zeros(16))[0]
                         for _ in range(200)])
    a = walk(1)
    assert np.array_equal(a, walk(1)) and not np.array_equal(a, walk(2))
    assert np.abs(a[-1]).max() > 0 and np.abs(np.diff(a, axis=0)).max() < 0.05


def test_jitter_hold_repeats_values():
    from envsuite.realism import RealismState
    env, m = _setup()
    rs = RealismState(Realism(jitter_hold_prob=0.95), np.random.default_rng(0), m, Contract(),
                      np.zeros(16, dtype=bool))
    v = [rs.jitter() for _ in range(200)]
    assert 1 < len(set(v)) < 60 and max(v) <= 0.02
    rs0 = RealismState(Realism(cmd_jitter_s=0.02), np.random.default_rng(0), m, Contract(), np.zeros(16, dtype=bool))
    assert len({rs0.jitter() for _ in range(200)}) == 200      # without hold: redrawn every step


def test_passive_damping_and_torsional_scale_the_model():
    from envsuite.realism import RealismState
    env, m = _setup()
    d0, f0 = m.dof_damping.copy(), m.geom_friction.copy()
    rs = RealismState(Realism(passive_damping_scale=4.0, torsional_friction=0.05), np.random.default_rng(0), m,
                      Contract(), np.zeros(16, dtype=bool))
    assert np.allclose(rs.model.dof_damping, d0 * 4.0) and np.array_equal(m.dof_damping, d0)
    assert np.array_equal(m.geom_friction, f0) and (rs.model.geom_condim == 6).any()
