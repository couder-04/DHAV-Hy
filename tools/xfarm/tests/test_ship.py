"""`xfarm ship`: organiser submission/ folder from one trained + evaluated run."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from xfarm import ship as S  # noqa: E402
from xfarm.ship import ShipError  # noqa: E402

OBS = 360
HID = [8, 8]


class _Actor(nn.Module):
    def __init__(self, act=nn.ELU):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(OBS, HID[0]), act(), nn.Linear(HID[0], HID[1]), act(),
                                 nn.Linear(HID[1], 16))

    def forward(self, x):
        return self.mlp(x)


def _agent(**actor):
    a = {"class_name": "MLPModel", "hidden_dims": list(HID), "activation": "elu", "obs_normalization": False,
         "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"}}
    a.update(actor)
    return {"seed": 42, "num_steps_per_env": 24, "max_iterations": 10, "class_name": "OnPolicyRunner",
            "actor": a, "algorithm": {"class_name": "PPO", "learning_rate": 0.001, "schedule": "adaptive",
                                      "gamma": 0.99, "lam": 0.95, "entropy_coef": 0.01, "desired_kl": 0.01,
                                      "num_learning_epochs": 5, "num_mini_batches": 8, "clip_param": 0.2}}


def _deploy(vx=3.0, vy=1.0, wz=1.0, joints=None):
    j = joints or list(S.ORG_JOINTS)
    return {"schema_version": 2, "joint_names": j, "action_joint_order": j, "actions": {"a": 1},
            "default_joint_pos": [0.0] * 16, "observations": [{"name": "velocity_commands"}, {"name": "last_action"}],
            "policy_dt": 0.02, "decimation": 4, "history_size": 6, "num_one_step_obs": 60,
            "history_layout": "term_major_oldest_first",
            "twist_command": {"lin_vel_x": [-vx, vx], "lin_vel_y": [-vy, vy], "ang_vel_z": [-wz, wz]}}


ENV_YAML = """curriculum:
  terrain_levels: {}
  speed_levels:
    params: {x_min: 0.5, x_max: 3.0, y_cap: 1.0, yaw_cap: 1.0, step_up: 0.1}
commands:
  twist:
    ranges:
      lin_vel_x: !!python/tuple [-0.5, 0.5]
      lin_vel_y: [-1.0, 1.0]
      ang_vel_z: [-1.0, 1.0]
"""


def make_ship_run(root: Path, exp="baseline", rid="20261104-000000-baseline-abcd", it=10, deploy=None,
                  agent=None, actor=None, extra_sd=None, suite="v1.2.2", eval_vy=1.0, ts_actor=None):
    run = root / "runs" / exp / rid
    (run / "train" / "params").mkdir(parents=True)
    (run / "policy").mkdir()
    (run / "eval").mkdir()
    torch.manual_seed(0)
    actor = actor or _Actor()
    sd = {f"mlp.{k}": v for k, v in actor.mlp.state_dict().items()}
    sd["distribution.std_param"] = torch.ones(16)
    sd.update(extra_sd or {})
    torch.save({"actor_state_dict": sd, "critic_state_dict": {}, "optimizer_state_dict": {}, "iter": it,
                "infos": None}, run / "train" / f"model_{it}.pt")
    torch.save({"actor_state_dict": sd, "iter": it - 5}, run / "train" / f"model_{it - 5}.pt")
    ts = torch.jit.script(ts_actor or actor)
    ts.save(str(run / "policy" / "final.pt"))
    agent_txt = yaml.safe_dump(agent or _agent())
    (run / "train" / "params" / "agent.yaml").write_text(agent_txt, encoding="utf-8")
    (run / "policy" / "agent.yaml").write_text(agent_txt, encoding="utf-8")
    dep = deploy or _deploy()
    (run / "train" / "params" / "deploy.yaml").write_text(yaml.safe_dump(dep, sort_keys=False), encoding="utf-8")
    (run / "policy" / "deploy.yaml").write_text(yaml.safe_dump({**dep, "commands": {"vx_max": 3.0}}), encoding="utf-8")
    (run / "train" / "params" / "env.yaml").write_text(ENV_YAML, encoding="utf-8")
    (run / "train_summary.json").write_text(json.dumps({
        "trainer": "rsl_rl", "iterations": it, "planned_iterations": it, "stopped_early": False,
        "num_envs": 64, "device": "cpu", "train_seconds": 12.5, "checkpoint": f"train/model_{it}.pt",
        "exported_checkpoint": f"train/model_{it}.pt", "exported_iteration": it, "task_id": "Task-Id-v0",
        "stack": {"torch": torch.__version__, "python": "3.x"},
        "health": {"ok": False, "flags": [{"metric": "tracking_share", "value": 0.9, "message": "outside band"}]}}),
        encoding="utf-8")
    (run / "job_result.json").write_text(json.dumps({"job_id": rid, "experiment": exp, "status": "done",
                                                     "commit": "abc123"}), encoding="utf-8")
    pol_sha = S.sha256(run / "policy" / "final.pt")
    (run / "eval" / "results.json").write_text(json.dumps({
        "suite_version": suite, "envsuite_version": "1.2.2", "seed": 0, "episodes": 1, "manifest_sha256": "m" * 8,
        "policy": {"path": "x/final.pt", "sha256": pol_sha},
        "aggregate": {"score": 43.7, "falls": 2, "mean_rmse_vx": 0.4, "mean_cot": 0.27, "scenarios_run": 21},
        "selection": {"domains": {"scores": {"speed": 0.31, "tracking": 0.81}}},
        "suite_config": {"command_limits": {"vx_max": 3.0, "vy_max": eval_vy, "wz_max": 1.0}}}), encoding="utf-8")
    return run


@pytest.fixture
def cfg(repo):
    return repo


def _ship(cfg, run, **kw):
    return S.ship(cfg, str(run), out=cfg.root / "ship", fetch=lambda *a: None, log=lambda *a: None, **kw)


def test_file_set_and_manifest(cfg):
    run = make_ship_run(cfg.root)
    r = _ship(cfg, run)
    sub = r["submission"]
    assert sorted(q.name for q in sub.iterdir()) == sorted(S.SUBMISSION_FILES)
    assert r["dest"].name == f"baseline__{run.name}" and (r["dest"] / "SHIP.json").is_file()
    assert (sub / "final.pt").read_bytes() == (run / "policy" / "final.pt").read_bytes()
    assert (sub / "final_weights.pt").read_bytes() == (run / "train" / "model_10.pt").read_bytes()
    assert (sub / "agent.yaml").read_bytes() == (run / "train/params/agent.yaml").read_bytes()
    assert (sub / "deploy.yaml").read_bytes() == (run / "train/params/deploy.yaml").read_bytes()
    m = json.loads((r["dest"] / "SHIP.json").read_text(encoding="utf-8"))
    for n in S.SUBMISSION_FILES:
        assert m["files"][n] == S.sha256(sub / n)
    assert m["iteration"] == 10 and m["suite"] == "v1.2.2" and m["score"] == 43.7 and m["xfarm_commit"] == "abc123"
    assert m["checks"]["policy_match"]["weights_max_abs_err"] <= S.WEIGHT_TOL
    assert m["checks"]["organiser_eval"]["status"] == "skipped"


def test_model_card_headings_and_facts(cfg):
    r = _ship(cfg, make_ship_run(cfg.root))
    card = (r["submission"] / "MODEL_CARD.md").read_text(encoding="utf-8")
    assert card.startswith("# Model card — ")
    pos = [card.index(h) for h in S.CARD_HEADINGS]
    assert pos == sorted(pos)
    assert "TODO" in card.split("## Known limitations")[1].split("## Reproducing")[0]
    assert "Task-Id-v0" in card and "43.7" in card and "tracking_share" in card and "scripts/eval_hs_dhav1w.sh" in card
    assert r["manifest"]["files"]["final.pt"] in card
    assert "xterra" not in card.lower()


def test_refuses_other_suite_unless_force(cfg):
    run = make_ship_run(cfg.root, suite="v1.2.1")
    with pytest.raises(ShipError, match="evaluated on v1.2.1"):
        _ship(cfg, run)
    r = _ship(cfg, run, force=True)
    assert any("v1.2.1" in w for w in r["manifest"]["warnings"]) and r["manifest"]["forced"]


def test_same_run_enforced(cfg):
    run = make_ship_run(cfg.root)
    (run / "policy" / "agent.yaml").write_text("other: 1\n", encoding="utf-8")
    with pytest.raises(ShipError, match="different runs"):
        _ship(cfg, run)
    run2 = make_ship_run(cfg.root, rid="r2")
    s = json.loads((run2 / "train_summary.json").read_text(encoding="utf-8"))
    s["exported_checkpoint"] = "train/model_5.pt"  # not the exported iteration
    (run2 / "train_summary.json").write_text(json.dumps(s), encoding="utf-8")
    with pytest.raises(ShipError, match="not the exported iteration"):
        _ship(cfg, run2)
    run3 = make_ship_run(cfg.root, rid="r3")
    res = json.loads((run3 / "eval" / "results.json").read_text(encoding="utf-8"))
    res["policy"]["sha256"] = "0" * 64
    (run3 / "eval" / "results.json").write_text(json.dumps(res), encoding="utf-8")
    with pytest.raises(ShipError):
        _ship(cfg, run3)


def test_checkpoint_vs_torchscript_mismatch(cfg):
    torch.manual_seed(1)
    other = _Actor()
    run = make_ship_run(cfg.root, ts_actor=other)
    with pytest.raises(ShipError, match="differ from the evaluated TorchScript"):
        _ship(cfg, run)


def test_velocity_mismatch_and_fix(cfg):
    run = make_ship_run(cfg.root, deploy=_deploy(vx=0.5))
    with pytest.raises(ShipError, match="twist_command"):
        _ship(cfg, run)
    r = _ship(cfg, run, fix_velocity=True)
    dep = yaml.safe_load((r["submission"] / "deploy.yaml").read_text(encoding="utf-8"))
    assert dep["twist_command"]["lin_vel_x"] == [-3.0, 3.0] and r["manifest"]["velocity_fixed"]
    assert dep["joint_names"] == S.ORG_JOINTS


def test_eval_limits_differ_warns(cfg):
    r = _ship(cfg, make_ship_run(cfg.root, eval_vy=0.5))
    assert any("lin_vel_y" in w and "eval command limit" in w for w in r["manifest"]["warnings"])


def test_joint_order(cfg):
    j = list(S.ORG_JOINTS)
    j[0], j[4] = j[4], j[0]
    with pytest.raises(ShipError, match="organiser joints"):
        _ship(cfg, make_ship_run(cfg.root, deploy=_deploy(joints=j)))


def test_non_finite_weights(cfg):
    a = _Actor()
    with torch.no_grad():
        a.mlp[0].weight[0, 0] = float("nan")
    with pytest.raises(ShipError, match="non-finite"):
        _ship(cfg, make_ship_run(cfg.root, actor=a))


def test_custom_architecture_refused_with_port_list(cfg):
    agent = _agent(class_name="xfarm.him_ppo:HIMActor")
    agent["algorithm"]["class_name"] = "xfarm.him_ppo:HIMPPO"
    run = make_ship_run(cfg.root, agent=agent, extra_sd={"him_velocity_head.0.weight": torch.zeros(3, 8)})
    with pytest.raises(ShipError) as e:
        _ship(cfg, run)
    msg = str(e.value)
    assert "custom architecture" in msg and "xfarm/him_ppo.py" in msg and "runner.py" in msg
    assert "him_velocity_head.0.weight" in msg


def test_obs_normalization_and_activation_refused(cfg):
    with pytest.raises(ShipError, match="obs_normalization"):
        _ship(cfg, make_ship_run(cfg.root, rid="n", agent=_agent(obs_normalization=True)))
    with pytest.raises(ShipError, match="activation"):
        _ship(cfg, make_ship_run(cfg.root, rid="t", agent=_agent(activation="tanh"), actor=_Actor(nn.Tanh)))


def test_custom_trainer_refused(cfg):
    run = make_ship_run(cfg.root)
    s = json.loads((run / "train_summary.json").read_text(encoding="utf-8"))
    s["trainer"] = "custom"
    (run / "train_summary.json").write_text(json.dumps(s), encoding="utf-8")
    with pytest.raises(ShipError, match="own train"):
        _ship(cfg, run)


def test_missing_checkpoint_lists_on_disk(cfg):
    run = make_ship_run(cfg.root)
    (run / "train" / "model_10.pt").unlink()
    with pytest.raises(ShipError, match="model_5.pt"):
        _ship(cfg, run)


def test_lenient_yaml_and_trained_limits(tmp_path):
    p = tmp_path / "env.yaml"
    p.write_text(ENV_YAML, encoding="utf-8")
    lim, src = S.trained_limits(S.load_yaml(p))
    assert lim == {"lin_vel_x": [-3.0, 3.0], "lin_vel_y": [-1.0, 1.0], "ang_vel_z": [-1.0, 1.0]}
    assert "speed_levels" in src


def test_fetch_when_not_local(cfg):
    calls = []

    def fetch(c, ref):
        calls.append(ref)
        make_ship_run(cfg.root, rid="20261104-111111-baseline-ffff")
    r = S.ship(cfg, "20261104-111111", out=cfg.root / "ship", fetch=fetch, log=lambda *a: None)
    assert calls == ["20261104-111111"] and r["manifest"]["run_id"] == "20261104-111111-baseline-ffff"
    with pytest.raises(ShipError, match="fetching job"):
        S.ship(cfg, "nope", fetch=lambda *a: (_ for _ in ()).throw(RuntimeError("no job")))


def _git(cwd, *a):
    return subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def dark(tmp_path):
    if not shutil.which("git"):
        pytest.skip("git")
    d = tmp_path / "dark"
    (d / "submission").mkdir(parents=True)
    (d / "scripts").mkdir()
    (d / "submission" / "final.pt").write_bytes(b"example")
    (d / "scripts" / "eval_hs_dhav1w.sh").write_text(
        '#!/usr/bin/env bash\nset -e\ntest -f "$1"\ntest -f submission/deploy.yaml\necho EVAL_OK\n', encoding="utf-8")
    _git(d, "init", "-q")
    _git(d, "add", "-A")
    _git(d, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init")
    return d


def test_into_dark_commits_on_local_branch(cfg, dark):
    run = make_ship_run(cfg.root)
    r = _ship(cfg, run, dark=dark, into=True)
    assert _git(dark, "rev-parse", "--abbrev-ref", "HEAD") == f"submission/{run.name}"
    assert _git(dark, "log", "-1", "--format=%an <%ae>") == "xfarm dev <dev@xfarm.invalid>"
    assert sorted(_git(dark, "show", "--name-only", "--format=", "HEAD").split()) == sorted(
        f"submission/{n}" for n in S.SUBMISSION_FILES)
    assert (dark / "submission" / "final_weights.pt").read_bytes() == (run / "train" / "model_10.pt").read_bytes()
    assert r["manifest"]["into_dark"]["pushed"] is False
    if shutil.which("bash"):
        oe = r["manifest"]["checks"]["organiser_eval"]
        assert oe["status"] == "ok" and "EVAL_OK" in oe["tail"] and oe["copy"] == "git archive HEAD"


def test_into_dark_refuses_dirty_submission(cfg, dark):
    (dark / "submission" / "final.pt").write_bytes(b"local edit")
    with pytest.raises(ShipError, match="uncommitted"):
        _ship(cfg, make_ship_run(cfg.root), dark=dark, into=True, no_check=True)


def test_dark_eval_timeout_reported(cfg, dark, tmp_path):
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "final.pt").write_bytes(b"x")

    def boom(*a, **k):
        raise subprocess.TimeoutExpired(a[0], 1)
    if not shutil.which("bash"):
        pytest.skip("bash")
    assert S.dark_eval(dark, sub, 1, run=boom)["status"] == "timeout"


def test_rsl_rl_strict_load_real_model():
    pytest.importorskip("rsl_rl")
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict
    ag = _agent()
    m = MLPModel(TensorDict({"actor": torch.zeros(1, OBS)}, batch_size=[1]), {"actor": ["actor"]}, "actor", 16,
                 hidden_dims=tuple(HID), activation="elu", distribution_cfg=dict(ag["actor"]["distribution_cfg"]))
    sd = m.state_dict()
    assert S.rsl_rl_strict_load(ag, sd, OBS) == "ok"
    seq = S.organiser_actor(sd, "elu")
    ts = torch.jit.script(m.as_jit()) if not isinstance(m.as_jit(), torch.jit.ScriptModule) else m.as_jit()
    p = Path(__import__("tempfile").mkdtemp()) / "p.pt"
    ts.save(str(p))
    assert S.check_policy_match(seq, sd, p, OBS)["forward_max_abs_err"] <= S.FORWARD_TOL
    bad = {**sd, "him_head.weight": torch.zeros(1)}
    with pytest.raises(ShipError):
        S.rsl_rl_strict_load(ag, bad, OBS)


def test_train_summary_records_exported_checkpoint(tmp_path):
    from xfarm.train import exported_checkpoint_info, prune_checkpoints
    (tmp_path / "train").mkdir()
    (tmp_path / "policy").mkdir()
    for i in (100, 200, 299, 300):
        (tmp_path / "train" / f"model_{i}.pt").write_bytes(str(i).encode())
    (tmp_path / "policy" / "final.pt").write_bytes(b"ts")
    final = tmp_path / "train" / "model_200.pt"  # NaN-guard fallback: exported iteration is not the newest
    prune_checkpoints(tmp_path / "train", keep=1, final=final)
    assert sorted(q.name for q in (tmp_path / "train").glob("model_*.pt")) == ["model_200.pt", "model_300.pt"]
    info = exported_checkpoint_info(final, tmp_path, 200)
    assert info["exported_checkpoint"] == "train/model_200.pt" and info["exported_iteration"] == 200
    assert info["exported_checkpoint_sha256"] == S.sha256(final) and info["policy_sha256"]


def test_cli_ship_parser():
    from xfarm import cli
    p = cli.build_parser() if hasattr(cli, "build_parser") else None
    if p is None:
        pytest.skip("no build_parser")
    a = p.parse_args(["ship", "exp/id", "--dark", "d", "--into-dark", "--fix-velocity", "--no-check"])
    assert a.fn is cli.cmd_ship and a.into_dark and a.fix_velocity and a.no_check
