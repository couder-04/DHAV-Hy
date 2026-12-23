import subprocess

import pytest

from xfarm_cli.repos import REPOS, check_repos, find_repos, load_lock


def _git(path, *args):
    return subprocess.run(["git", "-C", str(path), *args], check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def git_repo(tmp_path):
    repo = tmp_path / "dark"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "--allow-empty", "-m", "x")
    return repo


def test_the_five_repos_are_known():
    assert set(REPOS) == {"dark", "benchmarks", "environments", "GPU_Runner", "xfarm"}


def test_finds_only_the_repos_that_exist(tmp_path):
    (tmp_path / "dark").mkdir()
    assert find_repos(tmp_path) == {"dark": tmp_path / "dark"}


def test_missing_repo_names_the_fix(tmp_path):
    lock = {"xfarm": {"url": "https://example.com/xfarm", "commit": "abc"}}
    issues = check_repos(tmp_path, lock)
    assert len(issues) == 1 and issues[0].repo == "xfarm" and issues[0].blocking
    assert "git clone https://example.com/xfarm" in issues[0].fix


def test_folder_that_is_not_a_git_repo_is_reported(tmp_path):
    (tmp_path / "xfarm").mkdir()
    issues = check_repos(tmp_path, {"xfarm": {"url": "u", "commit": "abc"}})
    assert issues[0].blocking and "not a git repo" in issues[0].problem


def test_different_commit_warns_so_people_can_still_develop(git_repo, tmp_path):
    issues = check_repos(tmp_path, {"dark": {"url": "u", "commit": "0" * 40}})
    assert len(issues) == 1 and not issues[0].blocking and issues[0].problem.startswith("on commit")


def test_matching_commit_has_no_issue(git_repo, tmp_path):
    assert check_repos(tmp_path, {"dark": {"url": "u", "commit": _git(git_repo, "rev-parse", "HEAD")}}) == []


def test_lock_with_no_commit_only_needs_the_repo_to_exist(git_repo, tmp_path):
    assert check_repos(tmp_path, {"dark": {"url": "u", "commit": None}}) == []


def test_lock_file_loads(tmp_path):
    (tmp_path / "repos.lock").write_text("dark:\n  url: u\n  commit: abc\n")
    assert load_lock(tmp_path / "repos.lock") == {"dark": {"url": "u", "commit": "abc"}}
