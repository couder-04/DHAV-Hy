"""policy.py train() hook: custom trainer replaces the rsl_rl loop; export like PPO (mocked mjlab)."""
import json
import sys
import types
from dataclasses import dataclass, field

import pytest
import torch
import yaml

from xfarm import train as T
from xfarm.experiment import default_exp

OBS, ACT = 12, 16

HOOK = '''
import torch

SEEN = {}


def train(env, exp, log_dir, device):
    SEEN.update(obs=env.get_observations()["actor"].shape, algo=dict(exp["algo"]), device=device)
    norm = torch.nn.Identity()  # obs normalisation lives inside the module
    return torch.nn.Sequential(norm, torch.nn.Linear(env.obs_dim, 16))
'''


@dataclass
class _Scene:
    num_envs: int = 4


@dataclass
class _EnvCfg:
    seed: int = 0
    scene: _Scene = field(default_factory=_Scene)


@dataclass
class _AgentCfg:
    seed: int = 1
    max_iterations: int = 7
    clip_actions: float = 100.0
    logger: str = "x"
    upload_model: bool = True


class _Unwrapped:
    def __init__(self):
        self.observation_manager = types.SimpleNamespace(group_obs_term_dim={"actor": [(3,), (3,)]})
        self.cfg = types.SimpleNamespace(observations={"actor": types.SimpleNamespace(history_length=2)})


class _Env:
    def __init__(self, cfg=None, device="cpu"):
        self.unwrapped = _Unwrapped()
        self.closed = False

    def close(self):
        self.closed = True


class _Wrapper:
    obs_dim = OBS

    def __init__(self, env, clip_actions=None):
        self.unwrapped = env.unwrapped
        self._env = env

    def get_observations(self):
        return {"actor": torch.zeros(4, OBS)}

    def close(self):
        self._env.close()


def _dump_deploy_descriptor(env, log_dir, num_one_step_obs=None, raw_action_clip=None):
    from pathlib import Path
    (Path(log_dir) / "params" / "deploy.yaml").write_text(
        yaml.safe_dump({"num_one_step_obs": num_one_step_obs, "raw_action_clip": raw_action_clip}), encoding="utf-8")


@pytest.fixture
def fake_mjlab(monkeypatch):
    runner_mod = types.ModuleType("fake_task_runner")
    runner_mod.dump_deploy_descriptor = _dump_deploy_descriptor
    calls = {"runner": 0}

    class Runner:
        def __init__(self, *a, **k):
            calls["runner"] += 1

    Runner.__module__ = "fake_task_runner"
    runner_mod.Runner = Runner
    mods = {
        "mjlab": types.ModuleType("mjlab"),
        "mjlab.envs": types.SimpleNamespace(ManagerBasedRlEnv=_Env),
        "mjlab.rl": types.SimpleNamespace(MjlabOnPolicyRunner=Runner, RslRlVecEnvWrapper=_Wrapper),
        "mjlab.tasks": types.ModuleType("mjlab.tasks"),
        "mjlab.tasks.registry": types.SimpleNamespace(load_env_cfg=lambda t: _EnvCfg(), load_rl_cfg=lambda t: _AgentCfg(),
                                                      load_runner_cls=lambda t: Runner),
        "mjlab.utils": types.ModuleType("mjlab.utils"),
        "mjlab.utils.os": types.SimpleNamespace(dump_yaml=lambda p, d: p.write_text(yaml.safe_dump(d), encoding="utf-8")),
        "fake_task_runner": runner_mod,
    }
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    monkeypatch.setattr(T, "register_task", lambda cfg: "Fake-Task")
    monkeypatch.setattr(T, "apply_experiment", lambda e, a, x, r=None: [])
    import xfarm.history_init as H
    monkeypatch.setattr(H, "install_history_init", lambda env, mode: 0)
    return calls


def test_custom_train_hook_exports_like_ppo(tmp_path, repo, fake_mjlab):
    exp_dir = tmp_path / "exp"
    exp_dir.mkdir()
    (exp_dir / "policy.py").write_text(HOOK, encoding="utf-8")
    exp = default_exp()
    out = tmp_path / "run"
    s = T.train(repo, exp, exp_dir, out, device="cpu", time_limit_min=3)
    assert fake_mjlab["runner"] == 0                       # rsl_rl runner never built
    assert s["trainer"] == "custom" and s["obs_dim"] == OBS
    pol = out / "policy"
    assert (pol / "final.pt").read_bytes() == (pol / "policy.pt").read_bytes()
    m = torch.jit.load(str(pol / "final.pt"))
    assert tuple(m(torch.zeros(3, OBS)).shape) == (3, ACT)
    dep = yaml.safe_load((pol / "deploy.yaml").read_text(encoding="utf-8"))
    assert dep["num_one_step_obs"] == 3 and dep["raw_action_clip"] == 100.0   # (3+3) / history 2
    assert dep["history_init"] and "commands" in dep
    assert (pol / "agent.yaml").is_file()
    summ = json.loads((out / "train_summary.json").read_text(encoding="utf-8"))
    assert summ["trainer"] == "custom" and summ["health"]["ok"] is True
    assert exp["algo"]["time_limit_min"] == 3 and exp["algo"]["max_iterations"] == default_exp()["algo"]["max_iterations"]


def test_export_module_traces_unscriptable(tmp_path):
    class Odd(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(OBS, ACT)

        def forward(self, x, *rest):          # varargs: not scriptable -> traced
            return self.lin(x)

    log = tmp_path / "train"
    (log / "params").mkdir(parents=True)
    info = T.export_module(Odd(), log, tmp_path / "policy", OBS, exp=default_exp())
    assert (tmp_path / "policy" / "final.pt").is_file() and info["obs_dim"] == OBS
    assert info["deploy_yaml"] is False


def test_requirements_validated_and_installed(monkeypatch):
    from xfarm import runjob
    from xfarm.experiment import validate
    exp = default_exp()
    assert exp["requirements"] == [] and not validate(exp)
    exp["requirements"] = "sb3"
    assert any("requirements" in e for e in validate(exp))
    calls = []
    monkeypatch.setattr("subprocess.run", lambda argv, check: calls.append(argv))
    assert runjob.install_requirements({"requirements": ["pkg==1.0"]}) == ["pkg==1.0"]
    assert calls[0][1:4] == ["-m", "pip", "install"] and calls[0][-1] == "pkg==1.0"
    assert runjob.install_requirements({}) == [] and len(calls) == 1
