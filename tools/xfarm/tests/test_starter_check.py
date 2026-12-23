"""Starter dataset visibility: bootstrap fails early, pool check / doctor warn, workers skip."""
import ast
import subprocess
import zipfile

import pytest

from xfarm import doctor
from xfarm.config import load_config
from xfarm.runners.kaggle import KaggleRunner

from .test_runners import job
from .test_worker import FakeRunner, _busy_setup

DS = "owner/xfarm-starter"


@pytest.fixture
def cfg(repo):
    return load_config(root=repo.root, env={"XFARM_KAGGLE__STARTER_DATASET": DS})


def _find_starter(cfg, tmp_path):
    d = KaggleRunner(cfg, pool=object()).generate(job(), "pool-user-1", tmp_path / "k")
    src = (d / "run.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("_listing", "find_starter")]
    ns: dict = {}
    exec("import pathlib, shutil, tarfile, zipfile\n" + "\n".join(ast.unparse(f) for f in fns), ns)  # noqa: S102
    return ns["find_starter"], src


def test_bootstrap_fails_early_when_dataset_missing(cfg, tmp_path, capsys):
    find_starter, _src = _find_starter(cfg, tmp_path)
    inp = tmp_path / "input"
    (inp / "other-data").mkdir(parents=True)
    (inp / "other-data" / "a.csv").write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        find_starter(inp / "xfarm-starter", tmp_path / "work" / "starter", DS, "pool-user-1", str(inp))
    assert e.value.code == 3
    out = capsys.readouterr().out
    assert f"starter dataset {DS} not mounted; share it with Kaggle user pool-user-1 as Viewer" in out
    assert "input/other-data/" in out and "input/other-data/a.csv" in out
    assert not (tmp_path / "work" / "starter").exists()


def test_bootstrap_unpacks_starter_and_finds_nested_mount(cfg, tmp_path):
    find_starter, _ = _find_starter(cfg, tmp_path)
    nested = tmp_path / "input" / "datasets" / "owner" / "xfarm-starter"
    nested.mkdir(parents=True)
    with zipfile.ZipFile(nested / "kit.zip", "w") as z:
        z.writestr("kit/pkg/__init__.py", "")
    got = find_starter(tmp_path / "input" / "xfarm-starter", tmp_path / "w" / "starter", DS, "u", str(tmp_path / "input"))
    assert got.name == "kit" and (got / "pkg" / "__init__.py").is_file()


def test_bootstrap_copies_unzipped_starter_without_git(cfg, tmp_path):
    find_starter, _ = _find_starter(cfg, tmp_path)
    src = tmp_path / "input" / "xfarm-starter" / "dark"
    (src / "pkg").mkdir(parents=True)
    (src / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (src / ".git" / "objects").mkdir(parents=True)
    (src / ".git" / "objects" / "blob").write_text("x", encoding="utf-8")
    got = find_starter(src.parent, tmp_path / "w" / "starter", DS, "u", str(tmp_path / "input"))
    assert got.name == "dark" and (got / "pkg" / "__init__.py").is_file()
    assert not (got / ".git").exists()


def test_settings_carry_dataset_and_username(cfg):
    s = KaggleRunner(cfg, pool=object()).settings(job(), None, "pool-user-1")
    assert s["starter_dataset"] == DS and s["kaggle_username"] == "pool-user-1"
    assert s["starter_src"] == "/kaggle/input/xfarm-starter" and s["input_root"] == "/kaggle/input"


OK_LIST = "name  size  creationDate\n----  ----  ----\nstarter.zip  1  2026-01-01"


def _fake_status(monkeypatch, by_user):
    calls = []

    def run(argv, env=None, **kw):
        calls.append((argv, env.get("KAGGLE_USERNAME")))
        rc, out = by_user[env.get("KAGGLE_USERNAME")]
        return subprocess.CompletedProcess(argv, rc, stdout=out, stderr="")
    monkeypatch.setattr("xfarm.runners.kaggle.subprocess.run", run)
    monkeypatch.setattr("xfarm.runners.kaggle.shutil.which", lambda n: "/usr/bin/kaggle")
    KaggleRunner._access_cache.clear()
    return calls


def test_starter_access_classifies(cfg, monkeypatch):
    calls = _fake_status(monkeypatch, {"u1": (0, OK_LIST), "u2": (1, "403 Client Error: Forbidden for url"),
                                       "u3": (1, "Connection reset")})
    r = KaggleRunner(cfg, pool=object())
    assert r.starter_access({"username": "u1", "key": "k1"})[0] is True
    ok, msg = r.starter_access({"username": "u2", "key": "k2"})
    assert ok is False and "share it with Kaggle user u2 as Viewer" in msg and DS in msg
    assert r.starter_access({"username": "u3", "key": "k3"})[0] is None
    assert calls[0][0] == ["kaggle", "datasets", "files", DS, "--page-size", "1"] and calls[1][1] == "u2"


class _Pool:
    def __init__(self, accts):
        self._a = accts

    def accounts(self, enabled_only=True):
        return [a for a in self._a if a.get("enabled", True) or not enabled_only]

    def get(self, name):
        return next(a for a in self._a if a["name"] == name)


ACCTS = [{"name": "acc01", "username": "u1", "key": "k1"}, {"name": "acc02", "username": "u2", "key": "k2"},
         {"name": "acc03", "username": "u3", "key": "k3", "enabled": False}]


def test_pool_check_rows_and_cache(cfg, monkeypatch, capsys):
    calls = _fake_status(monkeypatch, {"u1": (0, OK_LIST), "u2": (1, "404 Not Found"), "u3": (0, OK_LIST)})
    pool = _Pool(ACCTS)
    rows = doctor.starter_access_checks(cfg, pool=pool)
    assert [(n, ok) for n, ok, _ in rows] == [("starter @ acc01", True), ("starter @ acc02", False)]
    r = KaggleRunner(cfg, pool=pool)
    assert list(r.starter_blocked(ACCTS)) == ["acc02"]
    assert "[worker] kaggle: skipping acc02: cannot see starter dataset owner/xfarm-starter" in capsys.readouterr().out
    n = len(calls)
    assert list(r.starter_blocked(ACCTS)) == ["acc02"] and len(calls) == n  # cached
    assert capsys.readouterr().out == ""  # logged once per check, not every tick


def test_pool_check_without_dataset(repo):
    c = load_config(root=repo.root, env={})
    assert doctor.starter_access_checks(c, pool=_Pool(ACCTS))[0][1] is None


def test_worker_skips_accounts_without_starter(repo, bare_remote, tmp_path, capsys):
    from xfarm.worker import tick
    cfg, store, _jobs, accts = _busy_setup(repo, bare_remote, tmp_path, n_jobs=2)
    fake = FakeRunner(tmp_path)
    fake.starter_blocked = lambda accounts: {"acc01": "cannot see starter dataset"}
    s = tick(cfg, store, ["kaggle"], "me", accounts=accts, runners={"kaggle": fake},
             running={"acc01": 0, "acc02": 0, "acc03": 0})
    used = {j["kaggle"]["account"] for j in fake.submitted}
    assert len(s["submitted"]) == 2 and "acc01" not in used


def test_worker_all_accounts_without_starter_stay_queued(repo, bare_remote, tmp_path, capsys):
    from xfarm.worker import tick
    cfg, store, jobs, accts = _busy_setup(repo, bare_remote, tmp_path)
    fake = FakeRunner(tmp_path)
    fake.starter_blocked = lambda accounts: {a["name"]: "x" for a in accounts}
    s = tick(cfg, store, ["kaggle"], "me", accounts=accts, runners={"kaggle": fake}, running={})
    assert s["claimed"] == [] and store.get(jobs[0]["id"])["state"] == "queued"
    assert "no pool account can see the starter dataset" in capsys.readouterr().out
