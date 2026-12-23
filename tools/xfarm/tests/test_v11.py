"""Suite v1.1 rules: checks, export, teleop helpers, training knobs, suite pinning."""

import json
import types
from pathlib import Path

import pytest
import yaml

from tests.conftest import make_results

DEPLOY = {"policy_dt": 0.02, "history_size": 6, "num_one_step_obs": 60,
          "history_layout": "term_major_oldest_first"}


def _mlp(path: Path, obs=360, act=16, recurrent=False, hidden=32):
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    if recurrent:
        class R(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.rnn = torch.nn.GRU(obs, hidden, batch_first=True)
                self.out = torch.nn.Linear(hidden, act)

            def forward(self, x):
                y, _ = self.rnn(x.unsqueeze(1))
                return self.out(y[:, -1])
        net = R()
    else:
        net = torch.nn.Sequential(torch.nn.Linear(obs, hidden), torch.nn.ELU(), torch.nn.Linear(hidden, act))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.save(torch.jit.script(net.eval()), str(path))
    return path


def _ckpt(path: Path, std: float):
    torch = pytest.importorskip("torch")
    torch.save({"actor_state_dict": {"distribution.std_param": torch.full((16,), std)}}, str(path))
    return path


def _status(res, name):
    return next(c for c in res["checks"] if c["name"] == name)["status"]


# --------------------------------------------------------------------------- checks
def test_checks_pass_and_std_warning(tmp_path):
    from xfarm.checks import format_checks, run_checks
    pol = _mlp(tmp_path / "policy" / "policy.pt")
    (tmp_path / "policy" / "deploy.yaml").write_text(yaml.safe_dump(DEPLOY), encoding="utf-8")
    (tmp_path / "train").mkdir()
    _ckpt(tmp_path / "train" / "model_10.pt", 0.2)
    r = run_checks(tmp_path, latency_iters=20)
    assert r["policy"] == str(pol)
    assert {_status(r, n) for n in ("policy_rate", "network", "latency", "action_std")} == {"ok"}
    assert r["status"] == "ok"
    _ckpt(tmp_path / "train" / "model_20.pt", 0.9)          # newest checkpoint wins
    r = run_checks(tmp_path, latency_iters=20)
    assert _status(r, "action_std") == "warn" and r["status"] == "warn"
    assert "action_std" in format_checks(r)


def test_checks_fail_wrong_rate_dim_recurrent(tmp_path):
    from xfarm.checks import run_checks
    _mlp(tmp_path / "a" / "policy.pt", act=12)
    (tmp_path / "a" / "deploy.yaml").write_text(yaml.safe_dump({**DEPLOY, "policy_dt": 0.01}), encoding="utf-8")
    r = run_checks(tmp_path / "a", latency_iters=5)
    assert _status(r, "policy_rate") == "fail" and _status(r, "network") == "fail" and r["status"] == "fail"
    _mlp(tmp_path / "b" / "policy.pt", recurrent=True)
    r = run_checks(tmp_path / "b" / "policy.pt", latency_iters=5)
    assert _status(r, "network") == "fail"


def test_checks_latency_budget(tmp_path):
    from xfarm.checks import run_checks
    _mlp(tmp_path / "policy.pt")
    r = run_checks(tmp_path / "policy.pt", latency_iters=5, laptop_budget_ms=1e-6)
    assert _status(r, "latency") == "warn"   # laptop timing is a proxy, so warn only


# --------------------------------------------------------------------------- export
def test_export_folder(tmp_path):
    from xfarm.export import export
    run = tmp_path / "run"
    _mlp(run / "policy" / "policy.pt")
    (run / "policy" / "deploy.yaml").write_text(yaml.safe_dump(DEPLOY), encoding="utf-8")
    (run / "train" / "params").mkdir(parents=True)
    _ckpt(run / "train" / "model_5.pt", 0.3)
    (run / "train" / "params" / "env.yaml").write_text(yaml.safe_dump(
        {"curriculum": {"speed_levels": {"params": {"x_max": 4.0, "y_cap": 0.6, "yaw_cap": 1.5}}}}), encoding="utf-8")
    (run / "eval").mkdir()
    (run / "eval" / "results.json").write_text(json.dumps(make_results(55.0, dash_s=31.5)), encoding="utf-8")
    out = tmp_path / "sub"
    r = export(run, out, name="demo", contact="<team>")
    assert r["verified"] and r["max_abs_err"] < 1e-4
    for f in ("policy.pt", "deploy.yaml", "architecture.json", "architecture.py", "runner.py",
              "actor_weights.npz", "model.card", "SHA256SUMS"):
        assert (out / f).is_file(), f
    dep = yaml.safe_load((out / "deploy.yaml").read_text(encoding="utf-8"))
    assert dep["commands"] == {"vx_max": 4.0, "vy_max": 0.6, "wz_max": 1.5}
    assert dep["history_backfill_first_frame"] is True and dep["history_init"] == "standing"
    card = (out / "model.card").read_text(encoding="utf-8")
    assert "demo" in card and "MLP 360 -> 32 -> 16" in card and "31.5" in card and "${" not in card
    with pytest.raises(FileExistsError):
        export(run, out)


def test_command_limits_precedence():
    from xfarm.export import command_limits, finalize_deploy
    exp = {"curriculum": {"speed": {"x_max": 3.5}}}
    lim, src = command_limits(None, exp, {})
    assert lim == {"vx_max": 3.5, "vy_max": 0.5, "wz_max": 1.0} and src == "speed curriculum"
    lim, src = command_limits(None, exp, {"commands": {"vx_max": 2.0, "vy_max": 0.4, "wz_max": 0.8}})
    assert lim["vx_max"] == 2.0 and src == "deploy.yaml"
    lim, _ = command_limits(None, None, {"commands": {"vx_max": -2.5}})
    assert lim == {"vx_max": 2.5, "vy_max": 0.5, "wz_max": 1.0}
    dep, _ = finalize_deploy({}, None, {"obs": {"history_init": "zeros"}})
    assert dep["history_backfill_first_frame"] is False and dep["policy_dt"] == 0.02
    assert dep["history_init"] == "zeros"
    dep, _ = finalize_deploy({}, None, {})
    assert dep["history_init"] == "standing" and dep["history_backfill_first_frame"] is True
    dep, _ = finalize_deploy({}, None, {"obs": {"history_init": "current"}})
    assert dep["history_init"] == "current" and dep["history_backfill_first_frame"] is True
    with pytest.raises(ValueError):
        finalize_deploy({}, None, {"obs": {"history_init": "deploy"}})


# --------------------------------------------------------------------------- teleop helpers
def test_teleop_keys_and_pad():
    from xfarm import teleop as t
    c = t.Command()
    for _ in range(15):
        t.apply_key(c, t.KEY_UP)
    assert c.vx == 1.0                      # clipped to full stick
    t.apply_key(c, t.KEY_LEFT)
    t.apply_key(c, t.KEY_COMMA)
    assert (c.wz, c.vy) == (0.1, 0.1)
    assert list(c.scaled([3.0, 0.5, 1.0])) == pytest.approx([3.0, 0.05, 0.1])
    t.apply_key(c, t.KEY_END)
    assert (c.vx, c.vy, c.wz) == (0, 0, 0)
    t.apply_key(c, t.KEY_HOME)
    assert c.reset
    assert t.axes_to_command([0.01, -0.02, 0.0, 0.03], yaw_axis=3) is None
    p = t.axes_to_command([0.0, -1.0, 0.0, 0.5], yaw_axis=3)
    assert (p.vx, p.vy, p.wz) == (1.0, 0.0, -0.5)
    assert t.axes_to_command([0.0, 0.0, 0.7], yaw_axis=2).wz == -0.7


def test_teleop_script_and_display(monkeypatch):
    from xfarm import teleop as t
    s = t.parse_script("2:0.5;1:0,0.2,-0.3")
    assert [d for d, _ in s] == [2.0, 1.0] and s[1][1].frac().tolist() == [0.0, 0.2, -0.3]
    with pytest.raises(ValueError):
        t.parse_script("0:1,0,0")
    if t.sys.platform.startswith("linux"):
        monkeypatch.delenv("DISPLAY", raising=False)
        monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
        assert not t.display_available()


# --------------------------------------------------------------------------- training knobs
def _term(**params):
    return types.SimpleNamespace(params=params, func=None, weight=1.0)


def _cfgs():
    sub = {"slope": types.SimpleNamespace(slope_range=(0.0, 0.364)), "flat": types.SimpleNamespace()}
    gen = types.SimpleNamespace(sub_terrains=sub)
    env = types.SimpleNamespace(
        scene=types.SimpleNamespace(num_envs=1, terrain=types.SimpleNamespace(terrain_generator=gen)),
        curriculum={"terrain_levels": _term(command_name="twist"), "speed_levels": _term(x_max=3.0)},
        events={"base_inertia": _term(alpha_range=(-0.1, 0.2), t3_range=(-0.03, 0.03))},
        observations={"actor": None, "critic": None}, rewards={})
    net = types.SimpleNamespace(hidden_dims=(1,), activation="elu", obs_normalization=False)
    agent = types.SimpleNamespace(algorithm=types.SimpleNamespace(), actor=net, critic=net, obs_groups={},
                                  max_iterations=1, num_steps_per_env=1, seed=0)
    return env, agent


def _exp(**extra):
    from xfarm.experiment import parse
    text = Path(__file__).resolve().parents[1].joinpath("experiments/baseline/config.yaml").read_text(encoding="utf-8")
    exp = parse({"config.yaml": text})
    # The fake configs have no robot entity; realism and gate terms have their own tests.
    exp["realism"], exp["gate_terms"] = False, False
    for k, v in extra.items():
        exp[k] = {**(exp.get(k) or {}), **v}
    return exp


def test_apply_experiment_v11_defaults():
    import math

    from xfarm.train import apply_experiment, speed_first_terrain_levels
    env, agent = _cfgs()
    exp = _exp(curriculum={"speed_first": {"enabled": True, "terrain_after_vx": 2.5}})
    warn = apply_experiment(env, agent, exp)
    assert not [w for w in warn if "slope" in w or "base_inertia" in w]
    assert env.scene.terrain.terrain_generator.sub_terrains["slope"].slope_range[1] == pytest.approx(
        math.tan(math.radians(25)), abs=1e-4)
    bi = env.events["base_inertia"].params
    assert bi["t1_range"] == bi["t2_range"] == bi["t3_range"] == (-0.005, 0.005)
    assert bi["alpha_range"] == (0.0, 0.0)               # v0.3: payload false -> no added mass
    env2, agent2 = _cfgs()
    apply_experiment(env2, agent2, _exp(domain_rand={"payload": True}))
    assert env2.events["base_inertia"].params["alpha_range"] == (-0.1, 0.2)  # payload true keeps the task band
    tl = env.curriculum["terrain_levels"]
    assert tl.func is speed_first_terrain_levels and tl.params["terrain_after_vx"] == 2.5


def test_speed_first_gate():
    torch = pytest.importorskip("torch")
    from xfarm.train import speed_first_terrain_levels
    calls = []

    def inner(env, env_ids, command_name="twist"):
        calls.append(command_name)
        return {"mean": torch.tensor(3.0)}
    env = types.SimpleNamespace(_xt_speed_cap_x=1.0,
                                scene=types.SimpleNamespace(terrain=types.SimpleNamespace(
                                    terrain_levels=torch.tensor([0, 2]))))
    r = speed_first_terrain_levels(env, None, 2.0, inner=inner)
    assert float(r["gated"]) == 1.0 and float(r["mean"]) == 1.0 and not calls
    env._xt_speed_cap_x = 2.0
    r = speed_first_terrain_levels(env, None, 2.0, inner=inner)
    assert float(r["gated"]) == 0.0 and calls == ["twist"]


def test_validate_rule_knobs(repo):
    from xfarm.experiment import validate
    ok = _exp()
    assert validate(ok) == []
    bad = _exp(domain_rand={"com_offset_m": 0.2}, terrain={"max_slope_deg": 80},
               overrides={"env": {"scene.robot.actuators.0.stiffness": 40}})
    bad["pd_gains"] = {"stiffness": 40}
    bad["obs"] = {"history_init": "deploy"}
    errs = "\n".join(validate(bad))
    for key in ("pd_gains", "stiffness", "max_slope_deg", "com_offset_m", "history_init"):
        assert key in errs


# --------------------------------------------------------------------------- suites
def test_pinned_suite_and_eval(repo, fake_envsuite, tmp_path):
    from xfarm.evaluate import dash_time, pinned_suite, run_eval, summary_line
    assert pinned_suite(repo) == "v1.2.2"
    assert pinned_suite(repo, "v1.2") == "v1.2"
    assert pinned_suite(repo, "v1") == "v1"
    with pytest.raises(RuntimeError):
        pinned_suite(repo, "v9")
    res = run_eval(repo, "zero", tmp_path / "e", video=False)
    assert fake_envsuite.calls[-1]["suite"] == "v1.2.2"
    assert dash_time(res) == 30.0 and "dash_100m=30.0" in summary_line(res)


def test_leaderboard_separates_suites():
    from xfarm.results import ranked, render_leaderboard
    ents = [{"experiment": "a", "run_id": "r1", "results": make_results(80.0, suite="v1"), "meta": {}},
            {"experiment": "b", "run_id": "r2", "results": make_results(40.0, dash_s=29.4), "meta": {}},
            {"experiment": "c", "run_id": "r3", "results": make_results(50.0), "meta": {}}]
    assert [e["run_id"] for e in ranked(ents, "v1.1")] == ["r3", "r2"]
    md = render_leaderboard(ents)
    v11, v1 = md.index("## Suite v1.1"), md.index("## Suite v1\n")
    assert v11 < v1 and "Dash 100 m" in md[v11:v1] and "29.40 s" in md and "Dash 100 m" not in md[v1:]
    only = render_leaderboard(ents, "v1")
    assert "Suite v1.1" not in only and "r1" in only
