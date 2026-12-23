import importlib.util
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("bootstrap", ROOT / "bootstrap.py")
bootstrap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bootstrap)


def _git(path, *args):
    return subprocess.run(["git", "-C", str(path), *args], check=True, capture_output=True, text=True).stdout.strip()


def _remote(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    _git(src, "init", "-q")
    author = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    _git(src, *author, "commit", "-q", "--allow-empty", "-m", "first")
    first = _git(src, "rev-parse", "HEAD")
    _git(src, *author, "commit", "-q", "--allow-empty", "-m", "second")
    return src, first


def test_real_lock_file_parses_with_all_five_repos():
    lock = bootstrap.read_lock(ROOT / "repos.lock")
    assert set(lock) == {"dark", "benchmarks", "environments", "GPU_Runner", "xfarm"}
    assert all(e["url"].startswith("https://") and len(e["commit"]) == 40 for e in lock.values())


def test_clones_a_missing_repo_at_its_tested_commit(tmp_path):
    src, first = _remote(tmp_path)
    parent = tmp_path / "work"
    parent.mkdir()
    assert bootstrap.clone_missing({"dark": {"url": str(src), "commit": first}}, parent) == []
    assert _git(parent / "dark", "rev-parse", "HEAD") == first
    assert _git(parent / "dark", "branch", "--show-current") != ""       # or job cards can't be pushed


def test_an_existing_repo_is_never_changed(tmp_path):
    src, first = _remote(tmp_path)
    parent = tmp_path / "work"
    (parent / "dark").mkdir(parents=True)
    (parent / "dark" / "mine.txt").write_text("keep")
    assert bootstrap.clone_missing({"dark": {"url": str(src), "commit": first}}, parent) == []
    assert (parent / "dark" / "mine.txt").read_text() == "keep" and not (parent / "dark" / ".git").exists()


def test_a_failed_clone_is_reported(tmp_path):
    parent = tmp_path / "work"
    parent.mkdir()
    assert bootstrap.clone_missing({"dark": {"url": str(tmp_path / "nope"), "commit": "abc"}}, parent) == ["dark"]


def test_only_python_3_12_and_3_13_are_accepted():
    assert bootstrap.version_ok((3, 12, 1)) and bootstrap.version_ok((3, 13, 0))
    assert not bootstrap.version_ok((3, 14, 0)) and not bootstrap.version_ok((3, 11, 9))


def test_it_finds_a_supported_python_newest_first():
    which = lambda n: f"/x/{n}" if n in ("python3.12", "python3.13") else None
    assert bootstrap.other_python(which) == ["/x/python3.13"]
    assert bootstrap.other_python(lambda n: None) is None


def test_it_notices_a_venv_made_with_another_python(tmp_path):
    assert bootstrap.env_version(tmp_path) is None
    (tmp_path / "pyvenv.cfg").write_text("home = /x\nversion = 3.14.7\n")
    assert bootstrap.env_version(tmp_path) == "3.14"


def test_a_failed_install_is_reported_by_name(tmp_path):
    for name in ("environments", "xfarm", "GPU_Runner"):
        (tmp_path / name).mkdir()
    fail_env = lambda cmd: 1 if cmd[-1].endswith("environments") else 0
    assert bootstrap.install_all("py", tmp_path, call=fail_env) == ["environments"]
