from types import SimpleNamespace

import pytest
import yaml

from xfarm import cli
from xfarm.config import is_placeholder, load_config
from xfarm.experiment import apply_profile, load, parse, scaffold, set_dotted
from xfarm.train import apply_experiment


def test_new_scaffolds_and_loads(repo, capsys):
    assert cli.main(["new", "demo"]) == 0
    d = repo.root / "experiments" / "demo"
    assert (d / "config.yaml").is_file() and (d / "policy.py").is_file()
    exp, files = load(repo, "demo")
    assert exp["name"] == "demo" and exp["compute"]["target"] == "kaggle"
    compile(files["policy.py"], "policy.py", "exec")
    assert cli.main(["new", "demo"]) == 2          # exists
    assert cli.main(["new", "Bad Name"]) == 2      # invalid
    assert cli.main(["new", "demo2", "--from", "demo"]) == 0
    assert load(repo, "demo2")[0]["name"] == "demo2"


def test_config_layers(repo, tmp_path):
    (repo.root / "config" / "xfarm.yaml").write_text("gate: {margin_rel: 0.1}\npaths: {assets_dir: /a}\n", encoding="utf-8")
    cfg = load_config(root=repo.root, env={"XFARM_GATE__ALLOW_EXTRA_FALLS": "2", "DHAV_ASSETS_DIR": "/b",
                                           "XFARM_QUEUE__REMOTE": "file:///x"})
    assert cfg["gate"]["margin_rel"] == 0.1 and cfg["gate"]["allow_extra_falls"] == 2
    assert cfg["paths"]["assets_dir"] == "/b" and cfg["queue"]["remote"] == "file:///x"
    assert is_placeholder(cfg["train"]["task_id"]) and cfg.get_path("train", "task_id") is None
    assert cfg.worker_name.startswith("w-")    # anonymous by default


def test_validation_and_profiles(repo):
    scaffold(repo, "e1")
    text = (repo.root / "experiments" / "e1" / "config.yaml").read_text(encoding="utf-8")
    exp = parse({"config.yaml": text})
    assert exp["eval"]["video"] is False and exp["eval"]["episodes"] is None  # 2.0 template: suite seeds, no video
    exp["eval"]["video"] = True
    s = apply_profile(exp, "smoke")
    assert s["task"]["num_envs"] == 16 and s["eval"]["scenarios"] == ["flat_tracking", "push_recovery"]
    assert s["eval"]["video"] is False and exp["eval"]["video"] is True  # copy, not in-place
    f = apply_profile(exp, "full")
    assert f["compute"]["target"] == "param" and f["task"]["num_envs"] == 8192
    bad = yaml.safe_load(text)
    bad["compute"]["target"] = "moon"
    with pytest.raises(ValueError):
        parse({"config.yaml": yaml.safe_dump(bad)})


def _term(**kw):
    return SimpleNamespace(weight=kw.get("weight", 1.0), params=kw.get("params", {}), interval_range_s=(1, 2))


def test_apply_experiment_maps_knobs(repo):
    scaffold(repo, "e2")
    exp = parse({"config.yaml": (repo.root / "experiments" / "e2" / "config.yaml").read_text(encoding="utf-8")})
    exp["rewards"] = {"action_rate": -0.5, "base_height": {"weight": 2.0, "params": {"target": 0.4}}, "nope": 1}
    exp["domain_rand"].update(friction=[0.1, 1.0], push_interval_s=[2.0, 4.0])
    exp["overrides"]["env"] = {"commands.twist.resampling_time_range": [5.0, 5.0]}
    exp["overrides"]["agent"] = {"save_interval": 7}
    # This fake config has no robot entity; realism and gate terms have their own tests.
    exp["realism"], exp["gate_terms"] = False, False
    env = SimpleNamespace(
        scene=SimpleNamespace(num_envs=1), observations={"actor": 1, "critic": 2},
        curriculum={"speed_levels": _term(params={"x_min": 0.5, "command_name": "twist"}), "terrain_levels": _term()},
        events={"foot_friction": _term(params={"ranges": (0.04, 1.5)}), "push_robot": _term(params={})},
        rewards={"action_rate": _term(), "base_height": _term()},
        commands={"twist": SimpleNamespace(resampling_time_range=(7.0, 7.0))})
    net = lambda: SimpleNamespace(hidden_dims=(1,), activation="relu", obs_normalization=True,  # noqa: E731
                                  distribution_cfg={"init_std": 1.0})
    agent = SimpleNamespace(algorithm=SimpleNamespace(), max_iterations=1, num_steps_per_env=1, seed=0,
                            actor=net(), critic=net(), obs_groups={"actor": ("actor",), "critic": ("actor",)},
                            save_interval=50)
    warn = apply_experiment(env, agent, exp)
    assert env.scene.num_envs == 4096 and agent.max_iterations == 2000
    assert agent.algorithm.learning_rate == 1e-3 and agent.actor.hidden_dims == (512, 256, 128)
    assert agent.obs_groups["critic"] == ("critic",)
    assert env.curriculum["speed_levels"].params["x_max"] == 5.0
    assert env.curriculum["speed_levels"].params["command_name"] == "twist"
    assert env.events["foot_friction"].params["ranges"] == (0.1, 1.0)
    assert env.events["push_robot"].interval_range_s == (2.0, 4.0)
    assert env.rewards["action_rate"].weight == -0.5
    assert env.rewards["base_height"].params["target"] == 0.4
    assert env.commands["twist"].resampling_time_range == (5.0, 5.0) and agent.save_interval == 7
    assert any("nope" in w for w in warn)
    exp["model"]["asymmetric_critic"] = False
    exp["domain_rand"]["push"] = False
    exp["curriculum"]["terrain"] = False
    apply_experiment(env, agent, exp)
    assert agent.obs_groups["critic"] == ("actor",) and "push_robot" not in env.events
    assert "terrain_levels" not in env.curriculum


def test_set_dotted_errors():
    o = SimpleNamespace(a=SimpleNamespace(b=1))
    set_dotted(o, "a.b", 2)
    assert o.a.b == 2
    with pytest.raises(AttributeError):
        set_dotted(o, "a.zz", 1)


def test_eval_wrapper(repo, fake_envsuite, tmp_path):
    pol = tmp_path / "pol"
    pol.mkdir()
    (pol / "policy.pt").write_bytes(b"x")
    assert cli.main(["eval", str(pol), "--out", str(tmp_path / "o"), "--scenarios", "flat_tracking"]) == 0
    assert fake_envsuite.calls[-1]["policy"].endswith("policy.pt")
    assert (tmp_path / "o" / "results.json").is_file()


def test_new_from_a_missing_experiment_leaves_no_folder(repo):
    with pytest.raises(FileNotFoundError):
        scaffold(repo, "e2", from_exp="not_there")
    assert not (repo.root / "experiments" / "e2").exists()
