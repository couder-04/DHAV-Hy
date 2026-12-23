import ast
import base64
import json
import re
from pathlib import Path

import pytest
import yaml

from xfarm.config import load_config
from xfarm.runners.colab import ColabRunner
from xfarm.runners.kaggle import KaggleRunner, kernel_slug
from xfarm.runners.param import ParamRunner, missing

ROOT = Path(__file__).resolve().parents[1]
SECRET_TASK = "Secret-Task-Id-v9"
SECRET_MOD = "secret_pkg.tasks"


@pytest.fixture
def cfg(repo):
    return load_config(root=repo.root, env={"XFARM_TASK_ID": SECRET_TASK, "XFARM_TRAIN__TASK_MODULE": SECRET_MOD,
                                            "XFARM_REMOTE__ASSETS_SUBDIR": "robot/assets",
                                            "XFARM_KAGGLE__STARTER_DATASET": "someone/starter-kit"})


def job():
    return {"id": "20261103-101010-demo-ab12", "experiment": "demo", "target": "kaggle", "profile": "default",
            "commit": "0123456789abcdef", "files": {"config.yaml": "name: demo\n", "policy.py": ""}, "budget_h": 6,
            "time_limit_min": 340}


def test_kaggle_kernel(cfg, tmp_path):
    cfg["remote"]["code_source"] = "git"  # legacy path; archive mode is covered in test_codepack.py
    d = KaggleRunner(cfg, pool=object()).generate(job(), "kuser", tmp_path / "k")
    meta = json.loads((d / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == f"kuser/{kernel_slug(job()['id'])}" and len(meta["id"].split("/")[1]) <= 50
    assert meta["is_private"] and meta["enable_gpu"] and meta["enable_internet"]
    assert meta["dataset_sources"] == ["someone/starter-kit"]
    src = (d / "run.py").read_text(encoding="utf-8")
    ast.parse(src)
    assert "$" + "job_b64" not in src and "0123456789abcdef" in src
    # task id/module only reach the generated kernel, never the queued job JSON
    assert SECRET_TASK not in json.dumps(job())
    settings = json.loads(base64.b64decode(re.search(r'SETTINGS = json.loads\(base64.b64decode\("([^"]+)"', src)[1]))
    assert settings["env"]["XFARM_TASK_ID"] == SECRET_TASK
    assert settings["env"]["XFARM_TRAIN__TASK_MODULE"] == SECRET_MOD


def test_colab_notebook(cfg, tmp_path):
    cfg["remote"]["code_source"] = "git"
    cfg["drive"]["local_path"] = str(tmp_path / "drive")
    cfg["paths"]["runs_dir"] = str(tmp_path / "runs")
    r = ColabRunner(cfg)
    j = {**job(), "target": "colab"}
    h = r.submit(j)
    nb = json.loads(Path(h["notebook"]).read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and nb["metadata"]["accelerator"] == "GPU"
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert any("drive.mount" in "".join(c["source"]) for c in code)
    ast.parse("".join(code[-1]["source"]))
    assert (tmp_path / "drive" / "jobs" / j["id"] / "run.ipynb").is_file()
    assert h["drive_dir_rel"] == f"jobs/{j['id']}/out"
    assert r.poll({**j, "remote": h}) == "running"
    out = tmp_path / "drive" / "jobs" / j["id"] / "out"
    out.mkdir(parents=True)
    (out / "job_result.json").write_text('{"status": "done"}', encoding="utf-8")
    (out / "DONE").write_text("done\n", encoding="utf-8")
    assert r.poll({**j, "remote": h}) == "done"


def test_param_dry_run(cfg, tmp_path, capsys):
    pc = yaml.safe_load((ROOT / "config" / "param.example.yaml").read_text(encoding="utf-8"))
    assert set(missing(pc)) >= {"host", "user", "partition", "account"}
    pc.update(host="login.example.org", user="u", ssh_key="~/.ssh/k", partition="gpu", account="acc", qos="normal",
              gres="gpu:1", max_cores=16, remote_workdir="/scratch/u/xfarm", module_loads=["module load cuda"])
    assert missing(pc) == []
    cfg["paths"]["runs_dir"] = str(tmp_path / "runs")
    cfg["remote"]["code_source"] = "git"
    r = ParamRunner(cfg, pc=pc)
    j = {**job(), "target": "param"}
    s = r.sbatch(j)
    for want in ("#SBATCH --partition=gpu", "#SBATCH --account=acc", "#SBATCH --gres=gpu:1", "module load cuda",
                 "/scratch/u/xfarm/starter/robot/assets", f"export XFARM_TASK_ID={SECRET_TASK}",
                 "python -m xfarm run-job", "HF_HUB_OFFLINE=1"):
        assert want in s, want
    assert "$" + "{" not in s.split("set -euo")[0]
    h = r.submit(j, dry_run=True)
    out = capsys.readouterr().out
    assert h["dry_run"] and "sbatch" in out and "login.example.org" in out
    pc["login_node_internet"] = False
    steps = [" ".join(a) for _, a in ParamRunner(cfg, pc=pc).plan(j, Path(h["stage"]))]
    assert any("--no-index" in s for s in steps)


def test_kaggle_env_is_isolated(cfg, monkeypatch):
    import shutil as sh
    monkeypatch.setattr(sh, "which", lambda n: "/usr/bin/kaggle")
    monkeypatch.setenv("KAGGLE_KEY", "owner-key")
    r = KaggleRunner(cfg, pool=object())
    e = r._env({"username": "u1", "key": "legacykey"})
    assert e["KAGGLE_USERNAME"] == "u1" and e["KAGGLE_KEY"] == "legacykey" and "KAGGLE_API_TOKEN" not in e
    e = r._env({"username": "u2", "key": "KGAT_x"})
    assert e["KAGGLE_API_TOKEN"] == "KGAT_x" and "KAGGLE_KEY" not in e
