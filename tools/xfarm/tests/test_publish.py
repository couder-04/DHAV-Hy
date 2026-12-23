import json
import subprocess

import pytest

from xfarm import cli
from xfarm.config import load_config
from xfarm.jobs import check_gate
from xfarm.publish import PublishError, publish
from xfarm.results import gate, load_entries, ranked, render_leaderboard

from .conftest import make_results, make_run


@pytest.fixture
def bench(repo, tmp_path):
    b = tmp_path / "benchmarks"
    b.mkdir()
    g = lambda *a: subprocess.run(["git", *a], cwd=b, check=True, capture_output=True)  # noqa: E731
    g("init", "-q", "-b", "main")
    g("config", "user.email", "t@example.com")
    g("config", "user.name", "t")
    (b / "README.md").write_text("bench\n", encoding="utf-8")
    g("add", ".")
    g("commit", "-qm", "init")
    cfg = load_config(root=repo.root, env={"XFARM_BENCHMARKS": str(b), "XFARM_PATHS__RUNS_DIR": str(tmp_path / "runs"),
                                           "XFARM_DRIVE__FOLDER_LINK": "https://drive.example/folder"})
    return cfg, b


def test_publish_and_leaderboard(bench):
    cfg, b = bench
    make_run(cfg.runs_dir, "baseline", "r1", 50.0, falls=1)
    make_run(cfg.runs_dir, "wide-net", "r2", 61.5, falls=0)
    out = publish(cfg, "baseline/r1")
    assert out["committed"] and not out["pushed"]
    publish(cfg, "r2")                                 # by run-id prefix
    res = json.loads((b / "runs" / "wide-net" / "r2" / "results.json").read_text(encoding="utf-8"))
    assert res["policy"]["path"] == "policy.pt"        # local path stripped
    meta = json.loads((b / "runs" / "wide-net" / "r2" / "meta.json").read_text(encoding="utf-8"))
    assert meta["artifacts"]["folder"] == "https://drive.example/folder" and meta["git_commit"] == "abc123"
    lb = (b / "LEADERBOARD.md").read_text(encoding="utf-8")
    assert lb.index("wide-net") < lb.index("baseline") and "61.500" in lb
    log = subprocess.run(["git", "log", "--oneline"], cwd=b, capture_output=True, text=True, encoding="utf-8").stdout
    assert log.count("results:") == 2
    assert [e["experiment"] for e in ranked(load_entries(b))] == ["wide-net", "baseline"]
    assert cli.main(["results"]) == 0


def test_partial_refused(bench):
    cfg, _ = bench
    make_run(cfg.runs_dir, "smk", "s1", 10.0, full=False)
    with pytest.raises(PublishError):
        publish(cfg, "smk/s1")
    assert publish(cfg, "smk/s1", allow_partial=True)["committed"]


def test_gate_rules():
    base = make_results(50.0, falls=1)
    assert gate(make_results(51.1, 1), base)[0]
    assert not gate(make_results(50.5, 1), base)[0]           # < 2% better
    assert not gate(make_results(60.0, 2), base)[0]           # extra fall
    assert gate(make_results(60.0, 2), base, allow_extra_falls=1)[0]
    assert not gate(make_results(90.0, 0, suite="v2"), base)[0]
    assert gate(make_results(1.0), None)[0]
    assert "No full-suite runs yet" in render_leaderboard([])


def test_check_gate_uses_leaderboard(bench):
    cfg, _ = bench
    make_run(cfg.runs_dir, "baseline", "r1", 50.0)
    publish(cfg, "baseline/r1")
    make_run(cfg.runs_dir, "cand", "c1", 52.0)
    ok, why, info = check_gate(cfg, "cand")
    assert ok, why
    make_run(cfg.runs_dir, "cand2", "c2", 50.2)
    assert not check_gate(cfg, "cand2")[0]
    assert not check_gate(cfg, "nothing")[0]
