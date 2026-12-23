from xfarm_cli import doctor


def _lock(tmp_path):
    (tmp_path / "xfarm-cli").mkdir()
    (tmp_path / "xfarm-cli" / "repos.lock").write_text("xfarm:\n  url: https://example.com/xfarm\n  commit: abc\n")
    return tmp_path / "xfarm-cli"


def test_missing_tool_fails_with_a_fix(tmp_path, monkeypatch):
    root = _lock(tmp_path)
    monkeypatch.setattr(doctor.shutil, "which", lambda name: None)
    checks = {c.name: c for c in doctor.run_doctor(root)}
    assert not checks["git"].ok and checks["git"].fix


def test_missing_repo_fails(tmp_path, monkeypatch):
    root = _lock(tmp_path)
    monkeypatch.setattr(doctor.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(doctor, "github_reachable", lambda: True)
    checks = {c.name: c for c in doctor.run_doctor(root)}
    assert not checks["repo xfarm"].ok and "git clone" in checks["repo xfarm"].fix


def test_no_github_access_fails_with_a_fix(tmp_path, monkeypatch):
    root = _lock(tmp_path)
    monkeypatch.setattr(doctor.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(doctor, "github_reachable", lambda: False)
    checks = {c.name: c for c in doctor.run_doctor(root)}
    assert not checks["GitHub access"].ok and "gh auth login" in checks["GitHub access"].fix


def test_repos_are_looked_for_next_to_xfarm_cli(tmp_path, monkeypatch):
    root = _lock(tmp_path)
    (tmp_path / "xfarm").mkdir()
    monkeypatch.setattr(doctor.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(doctor, "github_reachable", lambda: True)
    checks = {c.name: c for c in doctor.run_doctor(root)}
    assert "not a git repo" in checks["repo xfarm"].fix or not checks["repo xfarm"].ok


def _git_repo(path, email):
    import subprocess
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    if email:
        subprocess.run(["git", "-C", str(path), "config", "user.email", email], check=True)


def test_a_private_email_gives_a_warning_with_the_fix_not_a_failure(tmp_path, monkeypatch):
    root = _lock(tmp_path)
    _git_repo(tmp_path / "xfarm", "me@example.com")
    _git_repo(root, "1+me@users.noreply.github.com")
    monkeypatch.setattr(doctor.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(doctor, "github_reachable", lambda: True)
    checks = {c.name: c for c in doctor.run_doctor(root)}
    bad, good = checks["git identity xfarm"], checks["git identity xfarm-cli"]
    assert bad.ok and "rejected" in bad.warning and "user.email" in bad.fix and "me@example.com" in bad.warning
    assert good.ok and not good.warning


def test_a_repo_with_no_email_set_is_warned_too(tmp_path, monkeypatch):
    root = _lock(tmp_path)
    _git_repo(tmp_path / "xfarm", None)
    monkeypatch.setattr(doctor.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(doctor, "github_reachable", lambda: True)
    monkeypatch.setattr(doctor, "git_email", lambda repo: "")
    assert "no email" in {c.name: c for c in doctor.run_doctor(root)}["git identity xfarm"].warning
