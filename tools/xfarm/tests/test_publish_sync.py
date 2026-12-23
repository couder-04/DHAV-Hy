"""Concurrent publishers: two clones of one bare benchmarks remote."""
import json
import subprocess

import pytest

from xfarm import publish as pub
from xfarm.config import load_config
from xfarm.publish import PublishError, publish

from .conftest import make_run


def _g(cwd, *a):
    return subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True, text=True, encoding="utf-8").stdout.strip()


@pytest.fixture
def two_clones(repo, tmp_path, bare_remote):
    seed = tmp_path / "seed"
    _g(tmp_path, "clone", "-q", bare_remote, str(seed))
    _g(seed, "checkout", "-q", "-b", "main")
    (seed / "README.md").write_text("bench\n", encoding="utf-8")
    _g(seed, "add", ".")
    _g(seed, "-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "-qm", "init")
    _g(seed, "push", "-q", "origin", "main")
    _g(bare_remote, "symbolic-ref", "HEAD", "refs/heads/main")
    out = []
    for name in ("a", "b"):
        c = tmp_path / f"bench_{name}"
        _g(tmp_path, "clone", "-q", bare_remote, str(c))
        _g(c, "config", "user.email", f"{name}@example.com")
        _g(c, "config", "user.name", name)
        cfg = load_config(root=repo.root, env={"XFARM_BENCHMARKS": str(c),
                                               "XFARM_PATHS__RUNS_DIR": str(tmp_path / f"runs_{name}"),
                                               "XFARM_DRIVE__FOLDER_LINK": "https://drive.example/folder"})
        out.append((cfg, c))
    return out, bare_remote


def _remote_files(bare, path):
    return _g(bare, "show", f"main:{path}")


def test_stale_clone_syncs_before_publishing(two_clones):
    (ca, a), (cb, b) = two_clones[0]
    make_run(ca.runs_dir, "exp-a", "ra", 50.0)
    make_run(cb.runs_dir, "exp-b", "rb", 60.0)
    assert publish(ca, "exp-a/ra", push=True)["pushed"]
    out = publish(cb, "exp-b/rb", push=True)            # b never pulled: publish fetches first
    assert out["pushed"] and out["push_attempts"] == 1
    lb = _remote_files(two_clones[1], "LEADERBOARD.md")
    assert "exp-a" in lb and "exp-b" in lb and lb.index("exp-b") < lb.index("exp-a")
    csv = _remote_files(two_clones[1], "LEADERBOARD.csv")
    assert len(csv.splitlines()) == 3                   # header + both runs
    log = _g(two_clones[1], "log", "--format=%s", "main")
    assert log.count("results:") == 2 and "Merge" not in log


def test_rejected_push_is_retried_on_top_of_origin(two_clones, monkeypatch):
    (ca, a), (cb, b) = two_clones[0]
    bare = two_clones[1]
    make_run(ca.runs_dir, "exp-a", "ra", 50.0)
    make_run(cb.runs_dir, "exp-b", "rb", 60.0)
    real_push, calls = pub._push, []

    def racing_push(bench):                             # a publishes between b's fetch and b's push
        calls.append(bench)
        if len(calls) == 1:
            assert publish(ca, "exp-a/ra", push=True)["pushed"]
        return real_push(bench)

    monkeypatch.setattr(pub, "_push", lambda bench: racing_push(bench) if bench == b else real_push(bench))
    out = publish(cb, "exp-b/rb", push=True)
    assert out["pushed"] and out["push_attempts"] == 2
    files = _g(bare, "ls-tree", "-r", "--name-only", "main")
    assert "runs/exp-a/ra/results.json" in files and "runs/exp-b/rb/results.json" in files
    lb = _remote_files(bare, "LEADERBOARD.md")
    assert "exp-a" in lb and "exp-b" in lb             # regenerated after the retry, not a's stale board
    log = _g(bare, "log", "--format=%s", "main").splitlines()
    assert log[0].startswith("results: exp-b/rb") and log[1].startswith("results: exp-a/ra")
    assert _g(b, "status", "--porcelain") == ""


def test_gives_up_after_retries_without_forcing(two_clones, monkeypatch):
    (ca, a), (cb, b) = two_clones[0]
    bare = two_clones[1]
    make_run(cb.runs_dir, "exp-b", "rb", 60.0)
    n = {"i": 0}
    real_push = pub._push

    def always_beaten(bench):                           # someone else wins every race
        n["i"] += 1
        (a / f"other{n['i']}.txt").write_text("x\n", encoding="utf-8")
        _g(a, "pull", "-q", "--ff-only")
        _g(a, "add", ".")
        _g(a, "commit", "-qm", f"other {n['i']}")
        _g(a, "push", "-q", "origin", "main")
        return real_push(bench)

    monkeypatch.setattr(pub, "_push", always_beaten)
    with pytest.raises(PublishError, match="rejected 4 times"):
        publish(cb, "exp-b/rb", push=True)
    assert n["i"] == pub.PUSH_RETRIES + 1
    assert _g(bare, "log", "-1", "--format=%s", "main") == "other 4"   # remote history untouched
    assert _g(b, "log", "-1", "--format=%s").startswith("results: exp-b/rb")  # kept locally


def test_local_unpushed_commit_is_rebased(two_clones):
    (ca, a), (cb, b) = two_clones[0]
    bare = two_clones[1]
    make_run(ca.runs_dir, "exp-a", "ra", 50.0)
    make_run(cb.runs_dir, "exp-b", "rb", 60.0)
    make_run(cb.runs_dir, "exp-c", "rc", 55.0)
    publish(cb, "exp-c/rc")                             # committed, not pushed (touches LEADERBOARD.*)
    assert publish(ca, "exp-a/ra", push=True)["pushed"]
    assert publish(cb, "exp-b/rb", push=True)["pushed"]  # rebases rc over ra, regenerates, pushes both
    csv = _remote_files(bare, "LEADERBOARD.csv").splitlines()
    assert [r.split(",")[1] for r in csv[1:]] == ["exp-b", "exp-c", "exp-a"]
    res = json.loads(_remote_files(bare, "runs/exp-c/rc/results.json"))
    assert res["aggregate"]["score"] == 55.0


def test_auth_failure_is_not_retried(two_clones, monkeypatch):
    (cb, b) = two_clones[0][1]
    make_run(cb.runs_dir, "exp-b", "rb", 60.0)
    calls = []

    def denied(*a, **k):
        calls.append(a)
        raise pub.gitutil.GitError("git push failed (128): Permission denied")

    real = pub.gitutil.git
    monkeypatch.setattr(pub.gitutil, "git", lambda *a, **k: denied(*a, **k) if a[0] == "push" else real(*a, **k))
    with pytest.raises(PublishError, match="push failed"):
        publish(cb, "exp-b/rb", push=True)
    assert len(calls) == 1
