import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xfarm.config import load_config  # noqa: E402

SCEN = ["flat_speed_sweep", "flat_tracking", "rough_5cm", "rough_10cm", "steps_10cm", "slopes_15deg",
        "push_recovery", "payload_shift", "low_friction", "mixed_course",
        "dash_100m", "dash_100m_grass", "dash_100m_marble", "stand_push_250n", "slopes_25deg", "lateral_shuffle"]


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A throwaway xfarm root (config/ + experiments/) with an empty env."""
    (tmp_path / "config").mkdir()
    (tmp_path / "experiments").mkdir()
    for k in list(__import__("os").environ):
        if k.startswith("XFARM_") or k in ("DHAV_ASSETS_DIR", "GITHUB_TOKEN", "GH_TOKEN"):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("XFARM_ROOT", str(tmp_path))
    cfg = load_config(root=tmp_path, env={})
    return cfg


@pytest.fixture
def bare_remote(tmp_path):
    r = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(r)], check=True)
    return str(r)


def make_results(score, falls=0, full=True, suite="v1.1", dash_s=None):
    names = SCEN if full else SCEN[:2]
    if suite == "v1":
        names = [n for n in names if n in SCEN[:10]]
    scen = {n: {"fell": False, "mean_vx": 1.0, "rmse_vx": 0.2, "rmse_vy": 0.1, "rmse_yaw": 0.1,
                "cot": 0.3, "progress": 1.0, "duration_s": 10.0, "score": score} for n in names}
    if "dash_100m" in scen:
        scen["dash_100m"]["dash"] = {"crossed": dash_s is not None, "time_to_distance_s": dash_s,
                                     "progress_m": 100.0 if dash_s is not None else 12.0}
    return {"schema_version": 1, "suite_version": suite, "seed": 0, "seeds": [0, 1, 2],
            "envsuite_version": {"v1.2.2": "1.2.2", "v1.2.1": "1.2.1", "v1.2": "1.2.0", "v1.1": "1.1.0"}.get(suite, "1.0.0"), "manifest_sha256": "0" * 64,
            "policy": {"path": "/home/someone/x/policy.pt", "sha256": "ab"},
            "scenarios": scen,
            "aggregate": {"score": score, "falls": falls, "mean_rmse_vx": 0.2, "mean_cot": 0.3,
                          "scenarios_run": len(names), "complete_suite": full},
            "videos": {}}


def make_run(runs_dir: Path, exp: str, run_id: str, score: float, falls=0, full=True) -> Path:
    d = runs_dir / exp / run_id
    (d / "eval").mkdir(parents=True)
    (d / "experiment").mkdir()
    (d / "experiment" / "config.yaml").write_text(f"name: {exp}\ncompute: {{target: kaggle}}\n", encoding="utf-8")
    res = make_results(score, falls, full)
    (d / "eval" / "results.json").write_text(json.dumps(res), encoding="utf-8")
    (d / "job_result.json").write_text(json.dumps({"status": "done", "experiment": exp, "job_id": run_id,
                                                   "aggregate": res["aggregate"], "commit": "abc123"}), encoding="utf-8")
    return d


@pytest.fixture
def fake_envsuite(monkeypatch, tmp_path):
    """Stand-in for envsuite (the real suite needs MuJoCo + robot assets)."""
    m = types.ModuleType("envsuite")
    m.__version__, m.SUITE_VERSION, m.SUITES = "1.2.2", "v1.2.2", ("v1", "v1.1", "v1.2", "v1.2.1", "v1.2.2")
    m.list_scenarios = lambda: list(SCEN)
    calls = []

    def evaluate(policy, scenarios=None, out_dir="results", seed=0, video=True, episodes=1, suite=None, **kw):
        calls.append(dict(policy=policy, scenarios=scenarios, out_dir=out_dir, suite=suite, **kw))
        res = make_results(42.0, full=scenarios is None, suite=suite or m.SUITE_VERSION, dash_s=30.0)
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "results.json").write_text(json.dumps(res), encoding="utf-8")
        return res
    m.evaluate = evaluate
    m.calls = calls
    c = types.ModuleType("envsuite.contract")
    c.OBS_DIM, c.ACT_DIM = 360, 16
    m.contract = c
    monkeypatch.setitem(sys.modules, "envsuite", m)
    monkeypatch.setitem(sys.modules, "envsuite.contract", c)
    return m


def _git(cwd, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True,
                   capture_output=True)


@pytest.fixture
def code_repos(repo, tmp_path):
    """Make the xfarm root a git repo pinning a tiny local envsuite clone (tag v1.2.2)."""
    env = tmp_path / "environments"
    (env / "envsuite").mkdir(parents=True)
    (env / "envsuite" / "__init__.py").write_text('__version__ = "1.2.2"\n', encoding="utf-8")
    (env / "pyproject.toml").write_text(
        '[project]\nname = "dhav-envsuite"\nversion = "1.2.2"\n[project.optional-dependencies]\n'
        'onnx = []\ntorch = []\n[build-system]\nrequires = ["setuptools>=69"]\n'
        'build-backend = "setuptools.build_meta"\n[tool.setuptools.packages.find]\ninclude = ["envsuite*"]\n', encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(env)], check=True)
    _git(env, "add", "-A")
    _git(env, "commit", "-qm", "suite")
    _git(env, "tag", "v1.2.2")
    esha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=env, text=True, capture_output=True, check=True, encoding="utf-8").stdout.strip()
    root = repo.root
    (root / "xfarm").mkdir(exist_ok=True)
    (root / "xfarm" / "__init__.py").write_text('__version__ = "0.2.1"\n', encoding="utf-8")
    (root / "pyproject.toml").write_text(
        '[project]\nname = "xfarm"\nversion = "0.2.1"\ndependencies = ["dhav-envsuite[onnx,torch]"]\n'
        '[project.optional-dependencies]\ntrain = []\n[build-system]\nrequires = ["setuptools>=69"]\n'
        'build-backend = "setuptools.build_meta"\n[tool.setuptools.packages.find]\ninclude = ["xfarm*"]\n'
        '[tool.uv.sources]\ndhav-envsuite = { git = "https://github.com/energy-dust/environments", tag = "v1.2.2" }\n', encoding="utf-8")
    (root / "uv.lock").write_text(
        f'[[package]]\nname = "dhav-envsuite"\nversion = "1.2.2"\nsource = {{ git = '
        f'"https://github.com/energy-dust/environments?tag=v1.2.2#{esha}" }}\n', encoding="utf-8")
    (root / ".gitignore").write_text("runs/\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "xfarm")
    xsha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, text=True, capture_output=True, check=True, encoding="utf-8").stdout.strip()
    cfg = load_config(root=root, env={"XFARM_PATHS__ENVSUITE_REPO": str(env)})
    return types.SimpleNamespace(cfg=cfg, env=env, esha=esha, xsha=xsha)
