"""xfarm 0.3: suite v1.2 support (rank order, CSV, gate), section 6/7 layers, metrics, final.pt."""

from __future__ import annotations

import csv
import io
import json
import math
import types

import pytest
import yaml

from tests.test_v11 import DEPLOY, _ckpt, _mlp
import importlib.util

needs_envsuite = pytest.mark.skipif(importlib.util.find_spec("envsuite") is None,
                                    reason="envsuite (private energy-dust/environments) not installed")


def _v12(run_id, gate=True, robust=1.0, mrs=2.0, degr=0.1, dash=30.0, hw=0.1, top=3.0, cot=0.4, scen=None):
    from envsuite.selection import rank_key
    sel = {"gate": {"pass": gate, "reasons": [] if gate else ["tilt>=70deg at stress_push/x"]},
           "robust_speed_mps": robust, "max_reliable_speed_mps": mrs, "degradation": degr,
           "dash": {"time_100m_s": dash}, "dash_payload": {"time_100m_s": dash and dash + 5},
           "hardware_load_index": hw, "nominal_top_speed_mps": top, "nominal_cot": cot,
           "domains": {"scores": {"speed": 0.5, "tracking": 0.6, "controllability": 0.7, "stability": 1.0,
                                  "efficiency": 0.7, "self_collision": 1.0, "robustness": 0.4},
                       "raw": {"rmse_vx": 0.2, "fall_count": 0}},
           "simple_sum": 4.9}
    sel["rank_key"] = rank_key(sel)
    scen = scen or {"stress_kp": 0.9, "dash_standing": 0.5}
    return {"experiment": "e" + run_id, "run_id": run_id, "meta": {},
            "results": {"suite_version": "v1.2", "envsuite_version": "1.2.0",
                        "aggregate": {"score": 50.0, "falls": 0, "complete_suite": True},
                        "scenarios": {k: {"score": v} for k, v in scen.items()}, "selection": sel}}


# --------------------------------------------------------------------------- ranking / leaderboard
@needs_envsuite
def test_v12_rank_order_and_deciding_criterion():
    from xfarm.results import dash_time, deciding_criterion, ranked
    a = _v12("a", robust=1.0, hw=0.5)
    b = _v12("b", robust=1.0, hw=0.1)            # ties to dash, wins on hardware load
    c = _v12("c", robust=3.0, gate=False)        # faster but fails the gate -> last
    d = _v12("d", robust=1.3)                    # robust speed decides
    order = [e["run_id"] for e in ranked([a, b, c, d])]
    assert order == ["d", "b", "a", "c"]
    assert deciding_criterion(b["results"], a["results"]) == "hardware_load"
    assert deciding_criterion(d["results"], b["results"]) == "robust_speed"
    assert deciding_criterion(a["results"], c["results"]) == "gate"
    assert dash_time(a["results"]) == 30.0


@needs_envsuite
def test_v12_leaderboard_md_and_csv():
    from tests.conftest import make_results
    from xfarm.results import leaderboard_csv, render_leaderboard
    old = {"experiment": "x", "run_id": "o1", "results": make_results(70.0), "meta": {}}
    ents = [_v12("a"), _v12("b", robust=2.0), old]
    md = render_leaderboard(ents)
    assert "## Suite v1.2" in md and "## Suite v1.1" in md
    assert "not dash-weighted" in md and "25/60/5/10" in md
    assert md.index("`b`") < md.index("`a`")
    assert "Domain subscores" in md and "Per-scenario scores" in md and "stress_kp" in md
    rows = list(csv.DictReader(io.StringIO(leaderboard_csv(ents, "v1.2"))))
    assert [r["run_id"] for r in rows] == ["b", "a"]
    for col in ("rank", "gate", "robust_speed_mps", "simple_sum", "d_speed", "d_robustness", "raw_rmse_vx",
                "s_stress_kp", "decided_by_vs_above"):
        assert col in rows[0], col
    assert rows[1]["decided_by_vs_above"] == "robust_speed"


@needs_envsuite
def test_v12_gate():
    from xfarm.results import gate
    base = _v12("base")["results"]
    ok, why = gate(_v12("c", robust=1.5)["results"], base)
    assert ok and "robust_speed" in why
    ok, why = gate(_v12("c")["results"], base)
    assert not ok and "ties" in why
    ok, why = gate(_v12("c", gate=False, robust=9.0)["results"], base)
    assert not ok and "suite gate failed" in why
    ok, why = gate(_v12("c", gate=False, robust=9.0)["results"], base, require_suite_gate=False)
    assert not ok and "decided by gate" in why          # the gate is still the first rank criterion
    assert gate(_v12("c", gate=False)["results"], _v12("b", gate=False, robust=0.5)["results"],
                require_suite_gate=False)[0]
    assert gate(_v12("c")["results"], None)[0]


def test_empty_csv():
    from xfarm.results import leaderboard_csv
    assert leaderboard_csv([]).strip() == ""


# --------------------------------------------------------------------------- section 6 / termination
class _T(types.SimpleNamespace):
    pass


@needs_envsuite
def test_section6_rewards_and_overrides():
    from envsuite.rewards import REWARD_TERMS

    from xfarm.rewards_map import TASK_NAMES, apply_rewards, mapping_markdown
    assert set(TASK_NAMES) == set(REWARD_TERMS)
    rewards = {tn: _T(weight=123.0, params={}) for tn in TASK_NAMES.values() if tn}
    warn = apply_rewards(rewards, {"reward_preset": "section6",
                                   "rewards": {"track_yaw_rate": 1.7, "base_height": {"weight": -3.0, "params": {"h": 1}},
                                               "nope": 1.0}})
    assert rewards["track_ang_vel_z"].weight == 1.7
    assert rewards["base_height"].weight == -3.0 and rewards["base_height"].params == {"h": 1}
    assert rewards["track_lin_vel_x"].weight == REWARD_TERMS["track_lin_vel_x_exp"][1]
    assert all(w.weight != 123.0 for w in rewards.values())
    # mech_power is a real task term since xfarm 3.0 (gate_terms), so it no longer warns.
    assert not any("mech_power" in w for w in warn) and any("rewards.nope" in w for w in warn)
    r2 = {"track_ang_vel_z": _T(weight=9.0, params={})}
    apply_rewards(r2, {"reward_preset": "task"})
    assert r2["track_ang_vel_z"].weight == 9.0
    assert "track_planar_vel_1s" in mapping_markdown()


def test_tilt_termination():
    pytest.importorskip("mjlab")  # builds mjlab term configs
    from xfarm.rewards_map import apply_tilt_termination
    terms: dict = {}
    assert apply_tilt_termination(terms, {}) == []
    assert terms["fell_over"].params["limit_angle"] == pytest.approx(math.radians(70))
    terms2: dict = {}
    apply_tilt_termination(terms2, {"termination": {"tilt_deg": None}})
    assert terms2 == {}


# --------------------------------------------------------------------------- section 7
def _env_cfg():
    ev = {"foot_friction": _T(mode="startup", params={"ranges": (0.3, 1.2)}),
          "push_robot": _T(params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.1, 0.1)}}),
          "base_inertia": _T(params={"alpha_range": (-0.1, 0.2), "t1_range": (-0.03, 0.03),
                                     "t2_range": (-0.03, 0.03), "t3_range": (-0.03, 0.03)})}
    return types.SimpleNamespace(events=ev)


def test_section7_layer():
    pytest.importorskip("mjlab")  # builds mjlab term configs
    from xfarm.randomisation import SECTION7, apply_section7, mapping_markdown
    env = _env_cfg()
    warn, rep = apply_section7(env, {"section7_overrides": {"joint_damping_scale": [0.6, 1.6],
                                                            "rotor_inertia_scale": None, "bogus": 1}})
    ev = env.events
    assert ev["foot_friction"].mode == "reset" and ev["foot_friction"].params["ranges"] == (0.04, 1.5)
    assert ev["push_robot"].params["velocity_range"]["y"] == (-1.2, 1.2)
    assert ev["push_robot"].params["velocity_range"]["z"] == (-0.1, 0.1)
    assert ev["xf_joint_damping"].params["ranges"] == (0.6, 1.6)
    assert ev["xf_calf_friction"].params["ranges"] == (0.1, 0.8)
    lo, hi = ev["xf_link_mass"].params["alpha_range"]      # mass and inertia scale by exp(2 alpha)
    assert abs(math.exp(2 * lo) - 0.9) < 1e-9 and abs(math.exp(2 * hi) - 1.1) < 1e-9
    assert "xf_rotor_inertia" not in ev and rep["rotor_inertia_scale"] == "skipped"
    assert rep["voltage_scale"] == "not-applied" and rep["payload"] == "evaluation-only"
    assert any("bogus" in w for w in warn) and any("cmd_delay_legs_ms" in w for w in warn)
    assert set(rep) >= {k for k, v in SECTION7.items() if v[1] != "unsupported" or v[0] is not None}
    env2 = _env_cfg()
    assert apply_section7(env2, {"section7": False}) == ([], {"section7": "disabled"})
    assert env2.events["foot_friction"].mode == "startup"
    assert "rolling_resistance" in mapping_markdown()


def test_apply_experiment_payload_off_and_report():
    pytest.importorskip("mjlab")  # builds mjlab term configs
    from tests.test_v11 import _cfgs, _exp
    from xfarm.train import apply_experiment
    env, agent = _cfgs()
    env.events.update(_env_cfg().events | {"base_inertia": env.events["base_inertia"]})
    env.terminations = {}
    exp = _exp(domain_rand={"com_offset_m": None})
    report: dict = {}
    apply_experiment(env, agent, exp, report)
    bi = env.events["base_inertia"].params
    assert bi["alpha_range"] == (0.0, 0.0) and bi["t3_range"] == (-0.005, 0.005)
    assert report["randomisation"]["joint_friction_nm"] == "applied"
    assert "fell_over" in env.terminations


# --------------------------------------------------------------------------- training metrics
def test_train_metrics_rows_and_health(tmp_path):
    torch = pytest.importorskip("torch")
    from xfarm.train_metrics import instrument, read_rows, write_health
    T, N = 4, 3
    storage = types.SimpleNamespace(values=torch.rand(T, N, 1), returns=torch.rand(T, N, 1),
                                    advantages=torch.randn(T, N, 1), rewards=torch.rand(T, N, 1),
                                    dones=torch.zeros(T, N, 1), num_transitions_per_env=T, num_envs=N)
    calls = []
    alg = types.SimpleNamespace(storage=storage, gamma=0.99, clip_param=0.2,
                                actor=types.SimpleNamespace(is_recurrent=True), critic=types.SimpleNamespace(is_recurrent=False))
    alg.update = lambda: calls.append("u") or {"value": 0.5}
    logger = types.SimpleNamespace(ep_extras=[{"Episode_Reward/track_lin_vel_x": torch.tensor(0.7),
                                               "Episode_Reward/action_rate": torch.tensor(-0.1),
                                               "Episode_Reward/joint_torques": torch.tensor(0.0),
                                               "Episode_Reward/upright": torch.tensor(0.3),
                                               "Episode_Termination/time_out": torch.tensor(1.0)}])
    logger.log = lambda **kw: calls.append("l")
    runner = types.SimpleNamespace(alg=alg, logger=logger, cfg={"num_steps_per_env": T},
                                   env=types.SimpleNamespace(num_envs=N))
    path = instrument(runner, tmp_path, {})
    for it in range(3):
        runner.alg.update()
        runner.logger.log(it=it, collect_time=1.0, learn_time=0.5, loss_dict={"value": 0.5}, learning_rate=1e-3,
                          action_std=torch.tensor([0.3, 0.8]))
    assert calls == ["u", "l"] * 3
    rows = read_rows(path)
    assert len(rows) == 3 and rows[-1]["iteration"] == 2
    r = rows[0]
    assert r["reward/track_lin_vel_x"] == pytest.approx(0.7) and r["termination/time_out"] == 1.0
    assert r["tracking_share"] == pytest.approx(0.7) and r["steps_per_s"] == pytest.approx(T * N / 1.5, rel=1e-3)
    assert r["action_std_min"] == pytest.approx(0.3) and "explained_variance" in r and "td_error_rms" in r
    h = write_health(tmp_path)
    assert (tmp_path / "health.json").is_file() and h["iterations"] == 3
    assert json.loads((tmp_path / "health.json").read_text(encoding="utf-8"))["means"]["tracking_share"] == pytest.approx(0.7)


# --------------------------------------------------------------------------- export
def test_export_final_pt_alias(tmp_path):
    from xfarm.checks import locate
    from xfarm.export import export
    run = tmp_path / "run"
    _mlp(run / "policy" / "policy.pt")
    (run / "policy" / "deploy.yaml").write_text(yaml.safe_dump(DEPLOY), encoding="utf-8")
    (run / "train").mkdir(parents=True)
    _ckpt(run / "train" / "model_5.pt", 0.3)
    out = tmp_path / "sub"
    export(run, out, name="demo")
    assert (out / "final.pt").read_bytes() == (out / "policy.pt").read_bytes()
    assert locate(out)["policy"] == out / "final.pt"
    card = (out / "model.card").read_text(encoding="utf-8")
    assert "final.pt" in card and "25 %" in card and "not dash-weighted" in card and "70 deg" in card
    sums = (out / "SHA256SUMS").read_text(encoding="utf-8")
    assert "final.pt" in sums and "policy.pt" in sums
