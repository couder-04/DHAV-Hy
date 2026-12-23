"""Suite v1.1 rules: hardware limits, RC commands, dash, stand push, leg collisions,
history init, 50 Hz. Tests that need the robot assets skip themselves."""

import numpy as np
import pytest

import envsuite
from envsuite import ENV_IDS_V1_1
from envsuite.contract import Contract, ObsBuilder
from envsuite.scenarios import ENV_IDS, get_env, resolve_trial
from envsuite.suites import (
    HW_TORQUE_NM,
    HW_VELOCITY_RADS,
    CommandLimits,
    get_profile,
    history_init_choice,
    resolve_command_limits,
)

NEW = ("dash_100m", "dash_100m_grass", "dash_100m_marble", "stand_push_250n", "slopes_25deg",
       "lateral_shuffle")


def _cfg():
    from envsuite.config import load_config
    try:
        return load_config()
    except FileNotFoundError as e:
        pytest.skip(f"robot assets not found: {e}")


def test_new_envs_listed():
    assert ENV_IDS_V1_1[-len(NEW):] == NEW
    for e in NEW:
        assert get_env(e).since == "v1.1"
    assert get_env("flat_tracking").since == "v1"


def test_profiles():
    v1, v11 = get_profile("v1"), get_profile("v1.1")
    assert not v1.hw_limits and v1.friction_priority == 1 and v1.history_init_default == "deploy"
    assert v11.hw_limits and v11.friction_priority == 2 and v11.require_policy_hz == 50
    assert v11.history_init_default == "current"
    assert get_profile() is get_profile("v1.2.2") and get_profile("1.1") is v11
    assert HW_TORQUE_NM == (40.0, 40.0, 80.0, 40.0) and HW_VELOCITY_RADS == (19.0, 19.0, 9.5, 40.0)
    with pytest.raises(ValueError):
        get_profile("v9")


def test_command_limit_precedence():
    assert resolve_command_limits().scale().tolist() == [5.0, 0.5, 1.0]          # latest suite (v1.2.2)
    for s in ("v1.1", "v1.2"):
        assert resolve_command_limits(profile=get_profile(s)).scale().tolist() == [3.0, 0.5, 1.0]
    lim = resolve_command_limits(deploy={"rc": {"vx_max": 2.0}}, config={"commands": {"vx_max": 4.0, "vy_max": 0.8}},
                                 overrides={"wz_max": 1.5})
    assert (lim.vx_max, lim.vy_max, lim.wz_max) == (2.0, 0.8, 1.5)
    assert "explicit" in lim.source and "deploy" in lim.source and "config" in lim.source
    assert resolve_command_limits(overrides={"vx_max": -2.5}).vx_max == 2.5
    with pytest.raises(ValueError):
        resolve_command_limits(overrides={"vx_max": 0.0})


def test_rc_scaling():
    env = get_env("dash_100m")
    assert env.command_mode == "rc" and env.score_kind == "dash"
    tr = resolve_trial(env, env.trials[0], CommandLimits(vx_max=2.0).scale())
    go = tr.schedule[env.dash.go_segment]
    assert go.vx == pytest.approx(2.0) and tr.schedule[0].vx == 0 and tr.schedule[-1].vx == 0
    # every RC fraction stays in [-1, 1]
    for e in ENV_IDS:
        spec = get_env(e)
        if spec.command_mode == "rc":
            for t in spec.trials:
                for s in t.schedule:
                    assert max(abs(s.vx), abs(s.vy), abs(s.wz)) <= 1.0 + 1e-9
    # absolute envs are untouched
    ft = get_env("flat_tracking")
    assert resolve_trial(ft, ft.trials[0], np.array([9.0, 9.0, 9.0])) == ft.trials[0]


def test_dash_schedule_logic():
    from envsuite.sim import CommandSchedule
    env = get_env("dash_100m")
    tr = resolve_trial(env, env.trials[0], CommandLimits().scale())
    s = CommandSchedule(env, tr, 0.02)
    assert s.at(0.5, 0.0)[0] == 0                      # standing
    assert s.at(1.5, 10.0)[0] == env.dash.go_segment   # going
    assert not s.done
    k, t0 = s.at(30.0, 100.5)                           # crossed: stop
    assert k == env.dash.go_segment + 1 and s.t_cross == 30.0 and t0 == 30.0
    s.at(30.0 + env.dash.stop_s, 101.0)
    assert s.done
    s2 = CommandSchedule(env, tr, 0.02)
    for i in range(int(13 / 0.02)):
        t = i * 0.02
        s2.at(t, 0.0)
        if s2.stalled(t, 0.0):
            break
    assert s2.stalled(t, 0.0) and t >= env.dash.stall_after_s


def test_history_init():
    with pytest.raises(ValueError):
        history_init_choice("bogus", get_profile())
    assert history_init_choice(None, get_profile("v1.1")) == "current"
    assert history_init_choice("ZEROS", get_profile("v1.1")) == "zeros"
    from dataclasses import replace
    args = (np.array([1.0, 0, 0]), np.zeros(3), np.array([0, 0, -1.0]), np.zeros(16), np.zeros(16),
            np.zeros(16), np.zeros(3))
    cur = ObsBuilder(replace(Contract(), backfill_first_frame=True)).push(*args)
    zer = ObsBuilder(replace(Contract(), backfill_first_frame=False)).push(*args)
    h = Contract().history_size
    assert np.allclose(cur[:3 * h].reshape(h, 3)[:, 0], 1.0)       # every frame = current
    assert np.allclose(zer[:3 * h].reshape(h, 3)[:-1], 0.0) and zer[3 * h - 3] == 1.0


def test_effective_contract_and_rate():
    from envsuite.run import check_policy_rate, effective_contract
    c = Contract()
    c2, hi = effective_contract(replace_bf(c, False), get_profile("v1.1"), None)
    assert hi == "current" and c2.backfill_first_frame
    c3, hi = effective_contract(c, get_profile("v1"), None)
    assert hi == "deploy" and c3 is c
    check_policy_rate(c, get_profile("v1.1"))
    from dataclasses import replace
    with pytest.raises(ValueError, match="50 Hz"):
        check_policy_rate(replace(c, policy_dt=0.01), get_profile("v1.1"))
    check_policy_rate(replace(c, policy_dt=0.01), get_profile("v1"))


def replace_bf(c, v):
    from dataclasses import replace
    return replace(c, backfill_first_frame=v)


def test_hw_limits_contract():
    from envsuite.sim import apply_hw_limits
    c = Contract()
    h = apply_hw_limits(c, get_profile("v1.1"))
    eff = np.asarray(h.effort_limit).reshape(4, 4)
    assert np.all(eff <= np.array(HW_TORQUE_NM) + 1e-9)
    vel = np.asarray(h.velocity_limit).reshape(4, 4)
    assert np.all(vel <= np.array(HW_VELOCITY_RADS) + 1e-9)
    assert apply_hw_limits(c, get_profile("v1")) is c
    assert np.all(h.target_hi[3::4] <= HW_VELOCITY_RADS[3])


def test_models_get_hw_ctrlrange():
    from envsuite.sim import build_model
    cfg = _cfg()
    for env_id in ("flat_tracking", "dash_100m_marble"):
        env = get_env(env_id)
        m = build_model(cfg, env, None, offscreen=(64, 64), profile=get_profile("v1.1"))
        hi = m.actuator_ctrlrange[:, 1].reshape(4, 4)
        assert np.allclose(hi, np.array(HW_TORQUE_NM)[None, :])


def test_friction_priority():
    import mujoco

    from envsuite.sim import build_model
    cfg = _cfg()
    env = get_env("dash_100m_marble")
    for suite, pr in (("v1", 1), ("v1.1", 2)):
        m = build_model(cfg, env, None, offscreen=(64, 64), profile=get_profile(suite))
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "" for i in range(m.ngeom)]
        pri = [int(m.geom_priority[i]) for i, n in enumerate(names) if m.geom_friction[i, 0] == pytest.approx(0.4)]
        assert pri and all(p == pr for p in pri)


@pytest.mark.parametrize("env_id", NEW)
def test_new_env_steps_within_limits(env_id):
    from envsuite.policy import RandomPolicy
    from envsuite.scenarios import Segment, Trial
    from envsuite.sim import build_model, run_trial
    cfg = _cfg()
    env = get_env(env_id)
    prof = get_profile("v1.1")
    tr = env.trials[0]
    m = build_model(cfg, env, tr.payload, offscreen=(64, 64), profile=prof)
    short = Trial(tr.name, [Segment(1.0, 0.3, 0.2, 0.0, settle=0.0, label="go")], pushes=[], payload=tr.payload)
    c = Contract()
    log = run_trial(m, env, short, RandomPolicy(c, seed=1), c, profile=prof)
    a = log.arrays()
    assert len(a["t"]) > 0 and np.all(np.isfinite(a["pos"]))
    tq = np.asarray(log.max_abs_torque).reshape(4, 4)
    assert np.all(tq <= np.array(HW_TORQUE_NM) + 1e-6)


def test_leg_mapping():
    from envsuite.sim import LEG_PREFIXES
    assert len(LEG_PREFIXES) == 4


def test_zero_policy_dash(tmp_path):
    _cfg()
    res = envsuite.evaluate("zero", scenarios=["dash_100m"], out_dir=tmp_path, video=False,
                            suite="v1.1")
    m = res["scenarios"]["dash_100m"]
    assert m["score"] == 0.0 and m["fell"] is False
    assert res["suite_version"] == "v1.1"
    assert res["suite_config"]["command_limits"]["vx_max"] == 3.0
    det = __import__("json").loads((tmp_path / "details" / "dash_100m.json").read_text(encoding="utf-8"))
    dm = det["metrics"]["dash"]
    assert dm["crossed"] is False and dm["stalled"] is True and dm["time_to_distance_s"] is None


def test_cli_list_suite(capsys):
    import json

    from envsuite.cli import main
    assert main(["list", "--json", "--suite", "v1"]) == 0
    assert json.loads(capsys.readouterr().out) == list(envsuite.ENV_IDS_V1)
    assert main(["list", "--json", "--suite", "v1.1"]) == 0
    assert json.loads(capsys.readouterr().out) == list(envsuite.ENV_IDS_V1_1)
