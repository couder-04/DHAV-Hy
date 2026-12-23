"""Regression tests for the pipeline robustness fixes (submit / fetch / retry / publish / train)."""
import json
import sys
import types
from pathlib import Path

import pytest

from xfarm import cli, runjob
from xfarm.config import load_config
from xfarm.experiment import scaffold
from xfarm.jobs import submit
from xfarm.publish import PublishError, publish, publish_problems
from xfarm.queue import QueueStore, week_key
from xfarm.runners.base import (RunnerError, TransientError, find_result_dir, is_transient, marker_outcome,
                                retry)
from xfarm.runners.kaggle import parse_push
from xfarm.runners.base import AccountBusy
from xfarm import worker as W

from .conftest import make_results, make_run

ACCTS = [{"name": "k1", "weekly_gpu_hours": 30}]


# ---- runners/base + kaggle -------------------------------------------------------------
def test_parse_push_needs_success_line():
    assert parse_push("Kernel version 7 successfully pushed.  Please check progress at ...", "k1") == 7
    with pytest.raises(RunnerError, match="no success message"):
        parse_push("Kernel push error: Notebook not found", "k1")  # exit 0, no 'successfully pushed'
    with pytest.raises(TransientError):
        parse_push("503 Service Unavailable", "k1")
    assert parse_push("Kernel version 3 successfully pushed (an error-free run)", "k1") == 3


def test_retry_backoff_only_transient():
    calls, waits = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise TransientError("connection reset by peer")
        return "ok"
    assert retry(flaky, attempts=3, base_s=1, log=lambda *_: None, sleep=waits.append) == "ok"
    assert waits == [1, 3]

    def broken():
        raise RunnerError("403 forbidden")
    with pytest.raises(RunnerError):
        retry(broken, sleep=waits.append, log=lambda *_: None)
    assert waits == [1, 3]  # permanent errors are not retried
    assert is_transient("HTTP 429 Too Many Requests") and not is_transient("permission denied")


def test_find_result_dir_picks_this_job(tmp_path):
    for sub, jid in (("stale", "old-job"), ("a/b/mine", "job-1"), ("nested/starter/x", "other")):
        (tmp_path / sub).mkdir(parents=True)
        (tmp_path / sub / "job_result.json").write_text(json.dumps({"job_id": jid}), encoding="utf-8")
    assert find_result_dir(tmp_path, "job-1") == tmp_path / "a/b/mine"
    with pytest.raises(RunnerError, match="from other jobs"):
        find_result_dir(tmp_path, "job-2")


def test_marker_outcome(tmp_path):
    assert marker_outcome(tmp_path) == "running"
    (tmp_path / "DONE").write_text("done\n", encoding="utf-8")
    assert marker_outcome(tmp_path) == "done"
    (tmp_path / "DONE").write_text("failed: boom\n", encoding="utf-8")  # old xfarm
    assert marker_outcome(tmp_path) == "failed"
    (tmp_path / "DONE").unlink()
    (tmp_path / "FAILED").write_text("boom\n", encoding="utf-8")
    assert marker_outcome(tmp_path) == "failed"


# ---- runjob: session budget + training child ----------------------------------------------
def test_session_budget(monkeypatch, repo):
    assert runjob.train_time_limit(100, None, 90) == 100
    assert runjob.train_time_limit(None, 600, 90) == 510
    assert runjob.train_time_limit(600, 120, 90) == 30
    assert runjob.train_time_limit(600, 50, 90) == 5.0  # never below 5 min
    monkeypatch.setenv("XFARM_SESSION_DEADLINE", str(__import__("time").time() + 600))
    assert 9 < runjob.remaining_min() <= 10
    assert runjob.eval_reserve_min(repo, {"eval": {"reserve_min": 30}}) == 30
    assert runjob.eval_reserve_min(repo, {"eval": {}}) == 90


def test_kaggle_job_keeps_eval_time(repo, tmp_path):
    scaffold(repo, "demo")
    from xfarm.jobs import make_job
    repo["train"]["mode"] = "combined"  # eval in the same session: keep time for it
    j = make_job(repo, "demo", "kaggle")
    assert j["mode"] == "combined" and j["time_limit_min"] == j["budget_h"] * 60 - 20 - 90
    repo["train"]["mode"] = "split"  # the default: the eval is its own job
    j = make_job(repo, "demo", "kaggle")
    assert j["mode"] == "split" and j["time_limit_min"] == j["budget_h"] * 60 - 20


class FakeProc:
    def __init__(self, rc, polls=0):
        self.rc, self.polls, self.pid = rc, polls, 1

    def poll(self):
        if self.polls > 0:
            self.polls -= 1
            return None
        return self.rc

    def wait(self, timeout=None):
        return self.rc


def _popen(out_dir, rc, write_result=None, export=False, polls=0):
    def popen(argv, **kw):
        assert kw["cwd"] == str(Path(out_dir).resolve())  # not the checkout root (package shadowing)
        if export:
            (out_dir / "policy").mkdir(exist_ok=True)
            (out_dir / "policy" / "final.pt").write_bytes(b"x")
            (out_dir / "train_summary.json").write_text(json.dumps({"iterations": 10}), encoding="utf-8")
        if write_result is not None:
            (out_dir / runjob.TRAIN_RESULT).write_text(json.dumps(write_result), encoding="utf-8")
        return FakeProc(rc, polls)
    return popen


def test_train_isolated_ok_segfault_hang_fail(repo, tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    w = []
    r = runjob.train_isolated(repo, {}, tmp_path, out, "cpu", None, w,
                              popen=_popen(out, 0, {"ok": True, "train": {"iterations": 5}}))
    assert r == {"iterations": 5} and not w
    # segfault in teardown after export: policy kept, warning
    r = runjob.train_isolated(repo, {}, tmp_path, out, "cpu", None, w, popen=_popen(out, -11, export=True))
    assert r == {"iterations": 10} and "died after export (exit -11)" in w[-1]
    # hang after export: killed after the grace period
    killed = []
    monkeypatch.setattr(runjob, "_kill_group", killed.append)
    monkeypatch.setattr(runjob.time, "sleep", lambda s: None)
    r = runjob.train_isolated(repo, {}, tmp_path, out, "cpu", None, w, close_grace_s=-1,
                              popen=_popen(out, -9, export=True, polls=5))
    assert killed and "hung after export" in w[-1]
    # real failure: the child's error surfaces
    for f in ("policy/final.pt", "train_summary.json"):
        (out / f).unlink()
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        runjob.train_isolated(repo, {}, tmp_path, out, "cpu", None, w,
                              popen=_popen(out, 1, {"ok": False, "error": "RuntimeError: CUDA out of memory"}))
    with pytest.raises(RuntimeError, match="signal 9"):
        runjob.train_isolated(repo, {}, tmp_path, out, "cpu", None, w, popen=_popen(out, -9))


def test_failed_run_writes_failed_not_done(tmp_path):
    runjob._write(tmp_path, {"status": "failed", "error": "boom"}, 0, done=True)
    assert not (tmp_path / "DONE").exists() and (tmp_path / "FAILED").read_text(encoding="utf-8").startswith("boom")
    runjob._write(tmp_path, {"status": "done"}, 0, done=True)
    assert (tmp_path / "DONE").read_text(encoding="utf-8") == "done\n" and not (tmp_path / "FAILED").exists()


# ---- bootstrap -----------------------------------------------------------------------------
def test_bootstrap_compiles(repo):
    from xfarm.runners.kaggle import KaggleRunner, bootstrap_source
    job = {"id": "20260101-000000-demo-ab12", "experiment": "demo", "files": {}, "commit": "abc"}
    src = bootstrap_source(job, KaggleRunner(repo).settings(job, pack=None, username="u"))
    compile(src, "run.py", "exec")
    assert "{{" not in src


# ---- worker: fetch flatten, journal, submit retries, fetch backoff ------------------------
def test_flatten_fetch_cache(tmp_path):
    dest = tmp_path / "runs" / "demo" / "j1"
    out = dest / ".fetch" / "out"
    (out / "train").mkdir(parents=True)
    (out / "train" / "model_10.pt").write_bytes(b"new")
    (out / "job_result.json").write_text("{}", encoding="utf-8")
    (dest / ".fetch" / "j1.log").write_text("host log", encoding="utf-8")
    (dest / "train").mkdir()
    (dest / "train" / "model_10.pt").write_bytes(b"old")
    W._flatten(out, dest)
    assert (dest / "train" / "model_10.pt").read_bytes() == b"new"
    assert (dest / "logs" / "host-j1.log").is_file() and not (dest / ".fetch").exists()
    assert not (dest / "out").exists()


class Runner:
    def __init__(self):
        self.pushes, self.state, self.fail = [], "running", []

    def submit(self, job, dry_run=False):
        if self.fail:
            raise self.fail.pop(0)
        self.pushes.append(job["id"])
        return {"kernel": f"u/{job['id']}", "account": job["kaggle"]["account"]}

    def poll(self, job):
        return self.state

    def fetch(self, job, dest):
        raise TransientError("connection reset by peer")

    def used_hours(self, job):
        return 0.0

    def cancel(self, job):
        return {"stopped": False, "how": "stop it on kaggle.com", "url": "https://www.kaggle.com/code/u/x"}


def _setup(repo, bare_remote, tmp_path):
    cfg = load_config(root=repo.root, env={"XFARM_PATHS__RUNS_DIR": str(tmp_path / "runs"),
                                           "XFARM_WORKER__AUTO_PUBLISH": "false"})
    scaffold(cfg, "demo")
    store = QueueStore(bare_remote, workdir=tmp_path / "q")
    return cfg, store, submit(cfg, "demo", "kaggle", store=store)


def test_push_ok_queue_update_failed_is_not_pushed_twice(repo, bare_remote, tmp_path, monkeypatch):
    cfg, store, j = _setup(repo, bare_remote, tmp_path)
    r = Runner()
    real = store.update
    boom = {"n": 1}

    def update(job_id, by, state=None, **kw):
        if state == "running" and boom["n"]:
            boom["n"] -= 1
            raise RuntimeError("git push to the queue failed")
        return real(job_id, by, state=state, **kw)
    monkeypatch.setattr(store, "update", update)
    W.tick(cfg, store, ["kaggle"], "me", accounts=ACCTS, runners={"kaggle": r})
    assert store.get(j["id"])["state"] == "claimed" and r.pushes == [j["id"]]
    W.tick(cfg, store, ["kaggle"], "me", accounts=ACCTS, runners={"kaggle": r})
    job = store.get(j["id"])
    assert job["state"] == "running" and job["remote"]["kernel"] == f"u/{j['id']}"
    assert r.pushes == [j["id"]]  # replayed from the journal, not pushed again
    assert not (cfg.runs_dir / "_pending" / f"{j['id']}.json").exists()


def test_journal_of_older_claim_is_ignored(repo, tmp_path):
    job = {"id": "j", "history": [{"state": "claimed", "at": "2026-01-01T00:00:00Z"}]}
    W._journal_put(repo, job, {"kernel": "u/j"})
    assert W._journal_get(repo, job) == {"kernel": "u/j"}
    job["history"].append({"state": "claimed", "at": "2026-01-02T00:00:00Z"})
    assert W._journal_get(repo, job) is None


def test_transient_submit_keeps_claim_then_fails(repo, bare_remote, tmp_path):
    cfg, store, j = _setup(repo, bare_remote, tmp_path)
    r = Runner()
    r.fail = [TransientError("502 bad gateway")] * 3
    W.tick(cfg, store, ["kaggle"], "me", accounts=ACCTS, runners={"kaggle": r})
    job = store.get(j["id"])
    assert job["state"] == "claimed" and job["submit_attempts"] == 1
    W.tick(cfg, store, ["kaggle"], "me", accounts=ACCTS, runners={"kaggle": r})
    assert store.get(j["id"])["submit_attempts"] == 2
    W.tick(cfg, store, ["kaggle"], "me", accounts=ACCTS, runners={"kaggle": r})
    assert store.get(j["id"])["state"] == "failed"
    assert not store.ledger()["weeks"][week_key()]["k1"]["reserved"]


def test_fetch_failure_backs_off(repo, bare_remote, tmp_path, monkeypatch):
    cfg, store, j = _setup(repo, bare_remote, tmp_path)
    r = Runner()
    W.tick(cfg, store, ["kaggle"], "me", accounts=ACCTS, runners={"kaggle": r})
    r.state = "done"
    W.tick(cfg, store, ["kaggle"], "me", accounts=ACCTS, runners={"kaggle": r})
    job = store.get(j["id"])
    assert job["state"] == "running" and job["fetch_attempts"] == 1 and job["next_fetch_at"]
    polled = []
    monkeypatch.setattr(r, "poll", lambda job: polled.append(1) or "done")
    W.tick(cfg, store, ["kaggle"], "me", accounts=ACCTS, runners={"kaggle": r})
    assert not polled and store.get(j["id"])["fetch_attempts"] == 1  # not due yet
    assert [W.fetch_backoff_min(n) for n in (1, 2, 3, 6, 9)] == [2, 4, 8, 60, 60]


def test_requeue_stale_frees_reservation(repo, bare_remote, tmp_path):
    cfg, store, j = _setup(repo, bare_remote, tmp_path)
    r = Runner()
    r.fail = [TransientError("timed out")]
    W.tick(cfg, store, ["kaggle"], "me", accounts=ACCTS, runners={"kaggle": r})
    assert store.ledger()["weeks"][week_key()]["k1"]["reserved"][j["id"]] == 6.0
    assert store.requeue_stale("me", minutes=-1) == [j["id"]]
    job = store.get(j["id"])
    assert job["state"] == "queued" and job["kaggle"] is None and "submit_attempts" not in job
    assert not store.ledger()["weeks"][week_key()]["k1"]["reserved"]


# ---- cli: retry / cancel --------------------------------------------------------------------
def test_retry_refuses_running_and_cancel_says_why(repo, bare_remote, tmp_path, monkeypatch, capsys):
    cfg, store, j = _setup(repo, bare_remote, tmp_path)
    r = Runner()
    W.tick(cfg, store, ["kaggle"], "me", accounts=ACCTS, runners={"kaggle": r})
    monkeypatch.setattr(cli, "_store", lambda cfg: store)
    import xfarm.runners as runners
    monkeypatch.setattr(runners, "get_runner", lambda t, cfg: r)
    with pytest.raises(SystemExit, match="still running remotely"):
        cli.cmd_retry(cfg, types.SimpleNamespace(job=j["id"], force=False))
    cli.cmd_retry(cfg, types.SimpleNamespace(job=j["id"], force=True))
    job = store.get(j["id"])
    assert job["state"] == "queued" and job["remote"] is None and job["kaggle"] is None
    assert not store.ledger()["weeks"][week_key()]["k1"]["reserved"]
    W.tick(cfg, store, ["kaggle"], "me", accounts=ACCTS, runners={"kaggle": r})
    cli.cmd_cancel(cfg, types.SimpleNamespace(job=j["id"]))
    out = capsys.readouterr().out
    assert "NOT stopped" in out and "kaggle.com/code" in out
    job = store.get(j["id"])
    assert job["state"] == "cancelled" and job["remote_stopped"] is False


# ---- publish --------------------------------------------------------------------------------
def test_publish_problems():
    ok = make_results(50.0)
    assert publish_problems(ok) == []
    one = {**ok, "seeds": [0]}
    assert "1 seed(s)" in publish_problems(one)[0]
    legacy = {k: v for k, v in ok.items() if k != "seeds"}
    assert publish_problems(legacy)  # only "seed": 0 -> a single seed
    inc = {**ok, "incomplete": {"reason": "eval deadline"}}
    assert "eval deadline" in publish_problems(inc)[0]
    assert publish_problems(ok, {"eval_status": "partial"})


def test_publish_rejects_single_seed(repo, tmp_path):
    cfg = load_config(root=repo.root, env={"XFARM_PATHS__RUNS_DIR": str(tmp_path / "runs"),
                                           "XFARM_PATHS__BENCHMARKS_DIR": str(tmp_path / "bench")})
    d = make_run(cfg.runs_dir, "demo", "r1", 50.0)
    res = json.loads((d / "eval" / "results.json").read_text(encoding="utf-8"))
    res["seeds"] = [0]
    (d / "eval" / "results.json").write_text(json.dumps(res), encoding="utf-8")
    with pytest.raises(PublishError, match="seed.*--allow-partial"):
        publish(cfg, str(d))


# ---- train: checkpoints + one tfevents file ------------------------------------------------
def test_prune_checkpoints(tmp_path):
    from xfarm.train import prune_checkpoints
    for i in (0, 50, 100, 150, 199, 200):
        (tmp_path / f"model_{i}.pt").write_bytes(b"x")
    assert prune_checkpoints(tmp_path, keep=3, final=tmp_path / "model_200.pt") == 3
    assert sorted(p.name for p in tmp_path.glob("*.pt")) == ["model_100.pt", "model_150.pt", "model_200.pt"]
    assert prune_checkpoints(tmp_path, keep="all", final=tmp_path / "model_200.pt") == 0


def test_single_log_writer():
    from xfarm.train import close_log_writer, single_log_writer
    events = []

    class Logger:
        writer = None

        def init_logging_writer(self):
            events.append("init")
            self.writer = types.SimpleNamespace(close=lambda: events.append("close"))

        def stop_logging_writer(self):
            events.append("stop")
    runner = types.SimpleNamespace(logger=Logger())
    single_log_writer(runner)
    for _ in range(4):  # learn() per chunk
        runner.logger.init_logging_writer()
        runner.logger.stop_logging_writer()
    assert events == ["init"]
    close_log_writer(runner)
    assert events == ["init", "stop", "close"]


def test_run_eval_stays_serial_on_unpatched_envsuite(tmp_path, monkeypatch):
    """The v1.2.1 envsuite tag (no video_scenarios) seeds worker policies per episode: never parallel."""
    import sys, types
    from xfarm import evaluate as ev
    seen = {}

    def old_eval(spec, scenarios=None, out_dir=None, seed=0, video=True, episodes=None, workers=1, suite=None):
        seen["old"] = workers
        return {"aggregate": {}}

    def new_eval(spec, scenarios=None, out_dir=None, seed=0, video=True, episodes=None, workers=1, suite=None,
                 video_scenarios=None, deadline_s=None):
        seen["new"] = workers
        return {"aggregate": {}}

    fake = types.SimpleNamespace(evaluate=old_eval)
    monkeypatch.setitem(sys.modules, "envsuite", fake)
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    ev.run_eval(None, "p.pt", tmp_path / "a", workers=4, video=False)
    fake.evaluate = new_eval
    ev.run_eval(None, "p.pt", tmp_path / "b", workers=4, video=False)
    assert seen == {"old": 1, "new": 4}
