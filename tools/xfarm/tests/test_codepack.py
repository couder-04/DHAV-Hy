"""Code shipping (remote.code_source: archive): no GitHub access on Kaggle / Colab / PARAM."""
import base64
import json
import re
import subprocess
import types
import zipfile
from pathlib import Path

import pytest

from xfarm import codepack
from xfarm.doctor import remote_code_checks
from xfarm.runners.base import AccountBusy, RunnerError
from xfarm.runners.colab import ColabRunner
from xfarm.runners.kaggle import KaggleRunner
from xfarm.runners.param import ParamRunner

BOOT = Path(__file__).resolve().parents[1] / "xfarm" / "templates" / "bootstrap.py"


def _settings(src: str) -> dict:
    return json.loads(base64.b64decode(re.search(r'SETTINGS = json.loads\(base64.b64decode\("([^"]+)"', src)[1]))


def _job(code_repos, target="kaggle"):
    return {"id": "20261103-101010-demo-ab12", "experiment": "demo", "target": target, "profile": "default",
            "commit": code_repos.xsha, "files": {"config.yaml": "name: demo\n"}, "budget_h": 6,
            "time_limit_min": 340, "kaggle": {"account": "acc01", "week": "2026-W45"}}


def test_pin_and_pack(code_repos):
    cfg = code_repos.cfg
    pin = codepack.pinned_envsuite(cfg, code_repos.xsha)
    assert pin["tag"] == "v1.2.2" and pin["commit"] == code_repos.esha
    man = codepack.build_pack(cfg, code_repos.xsha)
    assert man["key"] == f"xfarm-code-{code_repos.xsha[:10]}-{code_repos.esha[:8]}" and not man["cached"]
    fs = codepack.files(man)
    assert all(f.is_file() for f in fs)
    assert man["envsuite"]["file"].endswith(".whl") and man["xfarm"]["file"].endswith(".whl")
    with zipfile.ZipFile(fs[0]) as z:
        assert "envsuite/__init__.py" in z.namelist()
    again = codepack.build_pack(cfg, code_repos.xsha)
    assert again["cached"] and again["envsuite"]["sha256"] == man["envsuite"]["sha256"]
    (Path(man["dir"]) / man["xfarm"]["file"]).write_bytes(b"tampered")  # bad sha -> rebuilt
    assert not codepack.build_pack(cfg, code_repos.xsha)["cached"]


def test_lock_mismatch_is_an_error(code_repos, tmp_path):
    other = tmp_path / "other-env"
    subprocess.run(["git", "clone", "-q", str(code_repos.env), str(other)], check=True)
    (other / "README").write_text("x", encoding="utf-8")
    for a in (["add", "-A"], ["commit", "-qm", "moved"], ["tag", "-f", "v1.2.2"]):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=other, check=True,
                       capture_output=True)
    code_repos.cfg["paths"]["envsuite_repo"] = str(other)
    with pytest.raises(codepack.PackError, match="uv.lock"):
        codepack.resolve_envsuite(code_repos.cfg, codepack.pinned_envsuite(code_repos.cfg, code_repos.xsha),
                                  clone=False)


def test_kaggle_archive_dataset(code_repos, tmp_path):
    cfg = code_repos.cfg
    r = KaggleRunner(cfg, pool=object())
    pack = r.pack(_job(code_repos))
    d = r.generate(_job(code_repos), "kuser", tmp_path / "k", pack)
    meta = json.loads((d / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert f"kuser/{pack['key']}" in meta["dataset_sources"]
    src = (d / "run.py").read_text(encoding="utf-8")
    code = _settings(src)["code"]
    assert code["source"] == "archive" and code["dir"] == "/kaggle/input" and "inline" not in code
    assert "git+" not in json.dumps(code) and "github.com" not in json.dumps(code)
    h = r.submit(_job(code_repos), dry_run=True)
    assert h["code_source"] == "archive" and h["code_transport"] == "dataset" and len(h["code_files"]) == 3


def test_kaggle_inline_and_git_fallback(code_repos, tmp_path):
    cfg = code_repos.cfg
    cfg["kaggle"]["code_transport"] = "inline"
    r = KaggleRunner(cfg, pool=object())
    pack = r.pack(_job(code_repos))
    d = r.generate(_job(code_repos), "kuser", tmp_path / "k", pack)
    assert not any("xfarm-code" in s for s in json.loads((d / "kernel-metadata.json").read_text(encoding="utf-8"))["dataset_sources"])
    inl = _settings((d / "run.py").read_text(encoding="utf-8"))["code"]["inline"]
    assert set(inl) == {pack["envsuite"]["file"], pack["xfarm"]["file"]}
    cfg["remote"]["code_source"] = "git"
    r = KaggleRunner(cfg, pool=object())
    assert r.pack(_job(code_repos)) is None
    code = _settings((r.generate(_job(code_repos), "kuser", tmp_path / "g") / "run.py").read_text(encoding="utf-8"))["code"]
    assert code == {"source": "git", "envsuite_git": "https://github.com/energy-dust/environments",
                    "envsuite_tag": "v1.2.2", "xfarm_git": code["xfarm_git"]}
    cfg["remote"]["code_source"] = "zip"
    with pytest.raises(Exception, match="code_source"):
        codepack.code_source(cfg)


class FakeKaggle:
    """Stands in for the kaggle CLI: datasets status/create, kernels list/status/push."""

    def __init__(self, running=0, push_out="Kernel version 1 successfully pushed."):
        self.calls, self.created, self.running, self.push_out = [], False, running, push_out

    def __call__(self, argv, env=None, check=True, input=None, text=True, capture_output=True, **kw):
        self.calls.append(argv[1:3])
        out = ""
        if argv[1:3] == ["datasets", "status"]:
            out = "ready" if self.created else ""
            rc = 0 if self.created else 1
            return types.SimpleNamespace(returncode=rc, stdout=out, stderr="")
        if argv[1:3] == ["datasets", "create"]:
            meta = json.loads((Path(argv[-1]) / "dataset-metadata.json").read_text(encoding="utf-8"))
            assert meta["id"].startswith("kuser/xfarm-code-") and "isPrivate" not in meta or meta["isPrivate"]
            self.created = True
            return types.SimpleNamespace(returncode=0, stdout="Dataset is being created", stderr="")
        if argv[1:3] == ["kernels", "list"]:
            rows = ["ref,title,author,lastRunTime,totalVotes"]
            rows += [f"kuser/k{i},k{i},kuser,2099-01-01 00:00:00,0" for i in range(3)]
            return "\n".join(rows)
        if argv[1:3] == ["kernels", "status"]:
            i = int(argv[3][-1])
            st = "RUNNING" if i < self.running else "COMPLETE"
            return f'{argv[3]} has status "KernelWorkerStatus.{st}"'
        if argv[1:3] == ["kernels", "push"]:
            if "error" in self.push_out.lower():
                raise RunnerError(self.push_out)
            return self.push_out
        raise AssertionError(argv)


def _kaggle(code_repos, monkeypatch, fake):
    import xfarm.runners.kaggle as km
    monkeypatch.setattr(km, "run", fake)
    monkeypatch.setattr(km, "subprocess", types.SimpleNamespace(run=fake))
    monkeypatch.setattr(KaggleRunner, "_env", lambda self, a: {})
    code_repos.cfg["kaggle"]["dataset_wait_s"] = 0
    pool = types.SimpleNamespace(get=lambda n: {"name": n, "username": "kuser", "key": "x"})
    return KaggleRunner(code_repos.cfg, pool=pool)


def test_kaggle_submit_creates_dataset_once(code_repos, monkeypatch):
    fake = FakeKaggle(running=1)
    r = _kaggle(code_repos, monkeypatch, fake)
    h = r.submit(_job(code_repos))
    assert h["code_pack"].startswith("xfarm-code-") and ["datasets", "create"] in fake.calls
    n = fake.calls.count(["datasets", "create"])
    r.submit(_job(code_repos))  # same commit pair: dataset reused
    assert fake.calls.count(["datasets", "create"]) == n == 1
    assert r.running_kernels({"username": "kuser", "key": "x"}) == ["kuser/k0"]


def test_kaggle_submit_busy(code_repos, monkeypatch):
    r = _kaggle(code_repos, monkeypatch, FakeKaggle(running=2))
    with pytest.raises(AccountBusy, match="2 running/queued"):
        r.submit(_job(code_repos))
    assert r.busy_accounts([{"name": "acc01"}, {"name": "acc02", "enabled": False}]) == {"acc01": 2}
    fake = FakeKaggle(running=0, push_out="error: Maximum number of concurrent GPU sessions reached")
    r = _kaggle(code_repos, monkeypatch, fake)
    with pytest.raises(AccountBusy) as e:
        r.submit(_job(code_repos))
    assert e.value.account == "acc01"
    r = _kaggle(code_repos, monkeypatch, FakeKaggle(push_out="error: notebook slug invalid"))
    with pytest.raises(RunnerError) as e:
        r.submit(_job(code_repos))
    assert not isinstance(e.value, AccountBusy)


def test_colab_drive_and_inline(code_repos, tmp_path):
    cfg = code_repos.cfg
    cfg["drive"]["local_path"] = str(tmp_path / "drive")
    j = _job(code_repos, "colab")
    h = ColabRunner(cfg).submit(j)
    code_dir = tmp_path / "drive" / "jobs" / j["id"] / "code"
    assert (code_dir / "xfarm-code.json").is_file() and len(list(code_dir.glob("*.whl"))) == 2
    nb = json.loads(Path(h["notebook"]).read_text(encoding="utf-8"))
    src = "".join(nb["cells"][-1]["source"])
    code = _settings(src)["code"]
    assert code["dir"].endswith(f"jobs/{j['id']}/code") and "inline" not in code
    cfg["drive"]["local_path"] = ""
    r = ColabRunner(cfg)
    assert "inline" in r.settings(j, r.pack(j))["code"]


def test_param_plan_uses_pack(code_repos, tmp_path):
    import yaml
    pc = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "param.example.yaml").read_text(encoding="utf-8"))
    pc.update(host="login.example.org", user="u", ssh_key="~/.ssh/k", partition="gpu", account="acc",
              remote_workdir="/scratch/u/xfarm")
    r = ParamRunner(code_repos.cfg, pc=pc)
    j = _job(code_repos, "param")
    h = r.submit(j, dry_run=True)
    steps = [" ".join(a) for _, a in r.plan(j, Path(h["stage"]), r.pack(j))]
    joined = "\n".join(steps)
    assert "file://" in joined and "/scratch/u/xfarm/code/xfarm-code-" in joined and "git+" not in joined


def test_doctor_remote_code(code_repos):
    rows = remote_code_checks(code_repos.cfg)
    assert any(r[1] is True and "no GitHub token needed" in r[2] for r in rows), rows
    code_repos.cfg["remote"]["code_source"] = "git"
    assert any(r[1] is None and "GITHUB_TOKEN" in r[2] for r in remote_code_checks(code_repos.cfg))


def test_bootstrap_has_no_quiet_pip():
    src = BOOT.read_text(encoding="utf-8")
    assert '"-q"' not in src and "--progress-bar" in src and "GIT_TERMINAL_PROMPT" in src
