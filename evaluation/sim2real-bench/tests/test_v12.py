"""Suite v1.2: scenarios, stress conditions, step logs, selection and scores."""

import csv
import json
from dataclasses import replace

import numpy as np
import pytest

import envsuite
from envsuite import ENV_IDS_V1_2
from envsuite.contract import Contract
from envsuite.rewards import REWARD_TERMS, TERMINATION_TILT_DEG, table_markdown
from envsuite.scenarios import Stress, get_env, resolve_trial
from envsuite.scenarios_v12 import STRESS_AXES, sweep_commands
from envsuite.selection import DOMAINS, TOL, compare, deciding_criterion, simple_sum
from envsuite.sim import available_torque, stress_motor
from envsuite.suites import get_profile


def _cfg():
    from envsuite.config import load_config
    try:
        return load_config()
    except FileNotFoundError as e:
        pytest.skip(f"robot assets not found: {e}")


def test_v12_envs():
    assert envsuite.SUITE_VERSION == "v1.2.3"
    p = get_profile("v1.2")
    assert p.env_ids == ENV_IDS_V1_2 and p.default_episodes == 3
    for e in ENV_IDS_V1_2:
        env = get_env(e)
        assert env.since == "v1.2" and env.trials
    for axis, (_, _, points, _) in STRESS_AXES.items():
        env = get_env(f"stress_{axis}")
        assert len(env.trials) == len(points)
        nominal = [t for t in env.trials if t.meta["nominal"]]
        assert len(nominal) == 1 and nominal[0] is env.trials[0]
        assert all(t.meta["axis"] == axis for t in env.trials)
    assert len(set(sweep_commands())) == len(sweep_commands())


def test_v12_payloads_and_falls():
    assert TERMINATION_TILT_DEG == 70.0
    com = get_env("stress_payload_com")
    zs = [t.payload.pos[2] for t in com.trials]
    assert max(zs) >= 0.14 and all(t.payload.mass == 10.0 for t in com.trials)
    assert any(abs(t.payload.pos[0]) == 0.07 for t in com.trials)
    assert any(abs(t.payload.pos[1]) == 0.07 for t in com.trials)
    mass = [t.payload.mass for t in get_env("stress_payload_mass").trials if t.payload]
    assert max(mass) >= 10.0
    dp = get_env("dash_standing_payload").trials[0]
    assert dp.payload is not None and dp.payload.mass >= 10.0
    obst = [t.meta["value"] for t in get_env("stress_obstacle").trials]
    assert 0.10 in obst
    fr = [t.meta["value"] for t in get_env("stress_friction").trials]
    assert len(fr) >= 4 and min(fr) < 0.2


def test_stress_motor():
    c = Contract()
    v12 = get_profile("v1.2")                       # the linear DC law of the suites up to v1.2.2
    nom = stress_motor(c, None, v12)
    low = stress_motor(c, Stress(voltage=0.8), v12)
    kt = stress_motor(c, Stress(kt=0.85), v12)
    assert np.allclose(low.sat, nom.sat * 0.8) and np.allclose(low.v_nl, nom.v_nl * 0.8)
    assert np.allclose(kt.effort, nom.effort * 0.85) and np.allclose(kt.v_nl, nom.v_nl / 0.85)
    tau = np.ones_like(np.asarray(nom.sat))
    assert np.all(available_torque(low, tau, np.zeros_like(tau)) <= available_torque(nom, tau, np.zeros_like(tau)))


def test_resolve_mrs():
    env = get_env("dash_standing")
    if env.command_mode != "mrs":
        env = get_env("turn_at_speed")
    assert env.command_mode == "mrs"
    with pytest.raises(ValueError):
        resolve_trial(env, env.trials[0], (1, 1, 1))
    t = resolve_trial(env, env.trials[0], (1, 1, 1), mrs=2.0)
    assert max(s.vx for s in t.schedule) <= 2.0 + 1e-9


def test_reward_table():
    assert len(REWARD_TERMS) == 28
    md = table_markdown()
    for k in REWARD_TERMS:
        assert f"`{k}`" in md


def _sel(gate=True, rs=1.0, mrs=2.0, deg=0.2, dash=20.0, hw=1.0, top=3.0, cot=0.3):
    return {"gate": {"pass": gate}, "robust_speed_mps": rs, "max_reliable_speed_mps": mrs, "degradation": deg,
            "dash": {"time_100m_s": dash}, "hardware_load_index": hw, "nominal_top_speed_mps": top,
            "nominal_cot": cot}


def test_rank_order():
    a = _sel()
    assert compare(a, _sel()) == 0
    assert compare(a, _sel(gate=False, rs=3.0)) == 1 and deciding_criterion(a, _sel(gate=False)) == "gate"
    assert compare(_sel(rs=1.2), a) == 1
    # inside the tolerance: falls through to the next criterion
    assert compare(_sel(rs=1.0 + TOL["robust_speed"] / 4, mrs=1.0), a) == -1
    assert deciding_criterion(_sel(dash=25.0), a) == "dash_100m"
    assert compare(_sel(dash=None), a) == -1


def test_domain_sums():
    sc = {d: 0.5 for d in DOMAINS}
    assert simple_sum(sc) == pytest.approx(3.5)
    sc["speed"] = None
    assert simple_sum(sc) == pytest.approx(3.0)


def test_zero_policy_v12_run(tmp_path):
    _cfg()
    res = envsuite.evaluate("zero", scenarios=["stress_obs_delay", "stress_kp"], out_dir=tmp_path, video=False,
                            episodes=1, workers=1, plots="none", suite="v1.2")
    assert res["suite_version"] == "v1.2" and res["seeds"] == [0]
    assert res["suite_config"]["history_init"] == "current"
    assert res["suite_config"]["command_limits"]["vx_max"] == 3.0
    sel = res["selection"]
    for k in ("gate", "robust_speed_mps", "degradation", "rank_key", "domains", "simple_sum",
              "scenario_scores"):
        assert k in sel
    assert sel["robust_speed_mps"] >= 0.0
    assert 0.0 <= sel["degradation"] <= 1.0
    assert set(sel["domains"]["scores"]) == set(DOMAINS)
    for s in ("stress_obs_delay", "stress_kp"):
        assert s in sel["scenario_scores"]
        pts = res["scenarios"][s]["points"]
        assert len(pts) == 1 and len(pts[0]) == len(get_env(s).trials)  # [seed][trial]
    # results.csv has the score, domain, raw and per-scenario columns
    rows = list(csv.DictReader((tmp_path / "results.csv").open(encoding="utf-8")))
    assert len(rows) == 1
    cols = rows[0].keys()
    assert "simple_sum" in cols
    assert any(c.startswith("d_") for c in cols) and any(c.startswith("raw_") for c in cols)
    assert "s_stress_kp" in cols
    assert (tmp_path / "scenarios.csv").is_file()
    # step logs round-trip
    from envsuite.steplog import load_npz
    logs = sorted((tmp_path / "logs").rglob("*.npz"))
    assert logs
    a, meta = load_npz(logs[0])
    assert "joint_range" in meta and len(meta["trials"]) == len(get_env(meta["env_id"]).trials)
    t = a["t"][a["trial_index"] == 0]
    assert len(t) > 100 and np.allclose(np.diff(t)[:10], 0.02, atol=1e-5)
    json.dumps(res)


def test_old_suites_unchanged():
    p = get_profile("v1.1")
    assert p.version == "v1.1" and replace(p) == p


def test_steplog_payload_and_no_payload_trials_share_widths(tmp_path):
    """A run mixing payload and no-payload trials writes one npz (body_pose width fixed)."""
    from envsuite.scenarios import Payload
    from envsuite.sim import Robot, build_model
    from envsuite.steplog import StepRecorder, _pad_tail, load_npz, write_npz
    cfg = _cfg()
    env = get_env("stress_payload_mass")
    c = Contract()
    widths = []
    for pl in (None, Payload(10.0, (0.0, 0.0, 0.14))):
        m = build_model(cfg, env, pl, offscreen=(64, 48), profile=get_profile(env.since))
        widths.append(len(StepRecorder(m, Robot(m, c), c).bodies))
    assert widths[0] == widths[1]
    pad = _pad_tail([np.zeros((2, 3)), np.ones((1, 4))])
    assert [p.shape for p in pad] == [(2, 4), (1, 4)] and np.isnan(pad[0][0, 3])
    trials = [{"steps": {"_n": 2, "x": np.zeros((2, 3))}}, {"steps": {"_n": 1, "x": np.ones((1, 4))}}]
    arrays, _ = load_npz(write_npz(tmp_path / "a.npz", trials, {}))
    assert arrays["x"].shape == (3, 4)
