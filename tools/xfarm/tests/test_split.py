"""Split mode: train job exits hard, a separate eval job scores final.pt into the train run."""
import json
import threading
import time

import pytest

from xfarm import cli, evaljob, osutil, runjob
from xfarm.config import load_config
from xfarm.experiment import scaffold
from xfarm.jobs import make_job, submit
from xfarm.queue import QueueStore, week_key
from xfarm.render import unpack_policy
from xfarm.train import close_env
from xfarm.worker import finish, kaggle_prepare

from .conftest import make_results


def _cfg(repo, tmp_path, **env):
    e = {"XFARM_PATHS__RUNS_DIR": str(tmp_path / "runs"), "XFARM_WORKER__AUTO_PUBLISH": "false"}
    e.update(env)
    return load_config(root=repo.root, env=e)


class TrainRunner:
    """Fetch leaves what a split train job writes: policy, summary, no eval."""

    def __init__(self, status="done", policy=True):
        self.status, self.policy, self.fetched = status, policy, []

    def fetch(self, job, dest):
        self.fetched.append(job["id"])
        dest.mkdir(parents=True, exist_ok=True)
        if job.get("kind") == "eval":
            (dest / "eval").mkdir(exist_ok=True)
            res = make_results(61.0)
            (dest / "eval" / "results.json").write_text(json.dumps(res), encoding="utf-8")
            (dest / "job_result.json").write_text(json.dumps(
                {"status": "done", "kind": "eval", "aggregate": res["aggregate"], "eval_status": "ok",
                 "suite_version": res["suite_version"], "wall_s": 1800, "warnings": []}), encoding="utf-8")
            return dest
        if self.policy:
            (dest / "policy").mkdir(exist_ok=True)
            (dest / "policy" / "final.pt").write_bytes(b"weights")
            (dest / "policy" / "deploy.yaml").write_text("a: 1\n", encoding="utf-8")
        (dest / "train_summary.json").write_text("{}", encoding="utf-8")
        (dest / "job_result.json").write_text(json.dumps(
            {"status": self.status, "mode": "split", "eval_status": "deferred", "experiment": job["experiment"],
             "wall_s": 3600, "error": None if self.status == "done" else "boom"}), encoding="utf-8")
        return dest

    def used_hours(self, job):
        return 0.0


def _running(store, job, me="me", account="k1"):
    j = store.claim(me, ["kaggle"])
    assert j["id"] == job["id"]
    return store.update(j["id"], me, state="running", kaggle={"account": account, "week": week_key()})


@pytest.fixture
def split_setup(repo, bare_remote, tmp_path):
    cfg = _cfg(repo, tmp_path)
    scaffold(cfg, "demo")
    store = QueueStore(bare_remote, workdir=tmp_path / "q")
    j = submit(cfg, "demo", "kaggle", store=store)
    assert j["mode"] == "split"
    return cfg, store, _running(store, j)


# ---- hard exit -------------------------------------------------------------------------------
def test_hard_exit_syncs_flushes_and_exits(tmp_path):
    (tmp_path / "policy").mkdir()
    (tmp_path / "policy" / "final.pt").write_bytes(b"x")
    codes = []
    osutil.hard_exit(3, sync=tmp_path, _exit=codes.append)
    assert codes == [3]


def test_run_job_hard_exits_for_split_and_eval_only(repo, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(runjob, "execute", lambda cfg, job, out, **kw: {"status": "done"})
    monkeypatch.setattr(osutil, "hard_exit", lambda code, sync=None: calls.append((code, sync)))
    for job, want in (({"mode": "split"}, 1), ({"kind": "eval"}, 1), ({}, 0)):
        p = tmp_path / "job.json"
        p.write_text(json.dumps(job), encoding="utf-8")
        calls.clear()
        assert cli.main(["run-job", str(p), "--out", str(tmp_path / "o")]) == 0
        assert len(calls) == want, job
    calls.clear()
    (tmp_path / "job.json").write_text(json.dumps({"mode": "split"}), encoding="utf-8")
    cli.main(["run-job", str(tmp_path / "job.json"), "--out", str(tmp_path / "o"), "--no-hard-exit"])
    assert calls == []


def test_split_execute_defers_eval(repo, tmp_path, monkeypatch):
    scaffold(repo, "demo")
    job = make_job(repo, "demo", "local")
    seen = {}

    def fake_train(cfg, exp, exp_dir, out_dir, device="auto", time_limit_min=None, close="timeout", **kw):
        seen["close"] = close
        (out_dir / "policy").mkdir(parents=True, exist_ok=True)
        (out_dir / "policy" / "final.pt").write_bytes(b"w")
        (out_dir / "train_summary.json").write_text("{}", encoding="utf-8")
        return {"iterations": 1}
    monkeypatch.setattr("xfarm.train.train", fake_train)
    monkeypatch.setattr(runjob, "_eval", lambda *a, **k: pytest.fail("split train job must not evaluate"))
    r = runjob.execute(repo, job, tmp_path / "out", isolate=False)
    assert r["status"] == "done" and r["eval_status"] == "deferred" and r["mode"] == "split"
    assert seen["close"] == "skip"
    assert runjob.train_mode(repo, {}) == "combined" and runjob.train_mode(repo) == "split"
    with pytest.raises(ValueError):
        runjob.train_mode(repo, {"mode": "both"})


# ---- combined: bounded env.close ---------------------------------------------------------------
def test_combined_close_timeout_warns_and_continues():
    class Hung:
        def close(self):
            threading.Event().wait(30)
    logs = []
    t0 = time.time()
    assert close_env(Hung(), "timeout", 0.2, log=logs.append) == "timeout"
    assert time.time() - t0 < 5 and "did not return" in logs[0]

    class Ok:
        closed = False

        def close(self):
            Ok.closed = True
    assert close_env(Ok(), "timeout", 5) == "closed" and Ok.closed
    assert close_env(Ok(), "skip", log=lambda m: None) == "skipped"


# ---- auto-spawn ----------------------------------------------------------------------------------
def test_finish_spawns_eval_with_embedded_policy(split_setup, tmp_path):
    cfg, store, job = split_setup
    done = finish(cfg, store, job, "me", TrainRunner(), "done")
    assert done["state"] == "done" and done["result"]["eval_status"] == "deferred"
    evals = [j for j in store.list_jobs() if j.get("kind") == "eval"]
    assert len(evals) == 1 and done["eval_job"] == evals[0]["id"]
    ej = evals[0]
    assert ej["parent"] == job["id"] and ej["target"] == "kaggle" and ej["prefer_account"] == "k1"
    assert ej["eval"]["run"] == f"demo/{job['id']}" and "http" not in json.dumps(ej)
    pol = unpack_policy(ej["eval"]["policy"], tmp_path / "unpacked")
    assert pol.read_bytes() == b"weights"
    finish(cfg, store, store.get(job["id"]), "me", TrainRunner(), "done")  # re-collect: idempotent
    assert len([j for j in store.list_jobs() if j.get("kind") == "eval"]) == 1


def test_failed_train_spawns_no_eval(split_setup):
    cfg, store, job = split_setup
    done = finish(cfg, store, job, "me", TrainRunner(status="failed", policy=False), "failed")
    assert done["state"] == "failed"
    assert not [j for j in store.list_jobs() if j.get("kind") == "eval"]


def test_eval_job_merges_into_train_run_and_settles(split_setup):
    cfg, store, job = split_setup
    finish(cfg, store, job, "me", TrainRunner(), "done")
    ej = [j for j in store.list_jobs() if j.get("kind") == "eval"][0]
    prep = kaggle_prepare(cfg, [{"name": "k0", "weekly_gpu_hours": 30}, {"name": "k1", "weekly_gpu_hours": 30}])
    ej = store.claim("me", ["kaggle"], prepare=prep)
    assert ej["kaggle"]["account"] == "k1"  # the train job's account although k0 has more hours left
    ej = store.update(ej["id"], "me", state="running")
    out = finish(cfg, store, ej, "me", TrainRunner(), "done")
    assert out["state"] == "done"
    run = cfg.runs_dir / "demo" / job["id"]
    jr = json.loads((run / "job_result.json").read_text(encoding="utf-8"))
    assert jr["aggregate"]["score"] == 61.0 and jr["eval_job"] == ej["id"] and jr["eval_status"] == "ok"
    assert (run / "eval" / "results.json").is_file() and (run / "policy" / "final.pt").is_file()
    parent = store.get(job["id"])
    assert parent["result"]["aggregate"]["score"] == 61.0
    assert not store.ledger()["weeks"][week_key()]["k1"]["reserved"].get(ej["id"])


def test_prefer_account_falls_back_when_busy(repo, tmp_path, bare_remote):
    cfg = _cfg(repo, tmp_path)
    store = QueueStore(bare_remote, workdir=tmp_path / "q")
    store.submit({"id": "e1", "kind": "eval", "experiment": "demo", "target": "kaggle", "budget_h": 2.0,
                  "prefer_account": "k1", "files": {}}, by="me")
    prep = kaggle_prepare(cfg, [{"name": "k0", "weekly_gpu_hours": 30}, {"name": "k1", "weekly_gpu_hours": 30}],
                          running={"k1": 9})
    assert store.claim("me", ["kaggle"], prepare=prep)["kaggle"]["account"] == "k0"


# ---- manual eval -------------------------------------------------------------------------------
def test_manual_eval_of_job_id_and_file(split_setup, tmp_path, monkeypatch, capsys, bare_remote):
    cfg, store, job = split_setup
    finish(cfg, store, job, "me", TrainRunner(), "done")
    monkeypatch.setenv("XFARM_QUEUE__REMOTE", bare_remote)
    monkeypatch.setenv("XFARM_PATHS__RUNS_DIR", str(tmp_path / "runs"))
    assert cli.main(["eval", job["id"], "--dry-run"]) == 0
    assert "queued nothing" in capsys.readouterr().out
    assert cli.main(["eval", job["id"], "--target", "colab", "--scenarios", "a,b", "--episodes", "3"]) == 0
    assert "queued " in capsys.readouterr().out
    pol = tmp_path / "loose" / "final.pt"
    pol.parent.mkdir()
    pol.write_bytes(b"w2")
    assert cli.main(["eval", str(pol), "--target", "kaggle", "--experiment", "demo"]) == 0
    st = QueueStore(bare_remote, workdir=tmp_path / "q2")
    evals = [j for j in st.list_jobs() if j.get("kind") == "eval"]
    colab = [e for e in evals if e["target"] == "colab"][0]
    assert colab["parent"] == job["id"] and colab["eval"]["settings"]["scenarios"] == ["a", "b"]
    loose = [e for e in evals if e["parent"] is None][0]
    assert loose["eval"]["run"].startswith("demo/") and loose["eval"]["run_id"] == loose["id"]
    with pytest.raises(SystemExit):
        cli.main(["eval", "no-such-job"])


def test_manual_eval_refuses_unfinished_job(split_setup):
    cfg, store, job = split_setup
    with pytest.raises(evaljob.EvalJobError, match="running"):
        evaljob.resolve_source(cfg, job["id"], store)


def test_execute_eval_unpacks_and_scores(repo, tmp_path, monkeypatch):
    from xfarm.render import pack_policy
    (tmp_path / "p").mkdir()
    (tmp_path / "p" / "final.pt").write_bytes(b"w")
    job = {"id": "e1", "kind": "eval", "parent": "t1", "profile": "smoke",
           "eval": {"run": "demo/t1", "run_id": "t1", "suite": "v1.2.2", "settings": {"seed": 0},
                    "policy": pack_policy(tmp_path / "p")}}
    seen = {}

    def fake_eval(cfg, exp, out_dir, result, suite=None):
        seen.update(exp=exp, suite=suite, pol=(out_dir / "policy" / "policy.pt").read_bytes())
        (out_dir / "eval").mkdir()
        (out_dir / "eval" / "results.json").write_text("{}", encoding="utf-8")
        result.update(eval_status="ok", aggregate={"score": 1})
    monkeypatch.setattr(runjob, "_eval", fake_eval)
    r = evaljob.execute_eval(repo, job, tmp_path / "out")
    assert r["status"] == "done" and r["eval_of"] == "t1" and seen["suite"] == "v1.2.2" and seen["pol"] == b"w"
    jr = json.loads((tmp_path / "out" / "job_result.json").read_text(encoding="utf-8"))
    assert jr["status"] == "done" and jr["kind"] == "eval"


# ---- progress + status ---------------------------------------------------------------------------
def test_progress_watcher_lines(tmp_path):
    logs = []
    from xfarm.evaluate import ProgressWatcher
    w = ProgressWatcher(
        tmp_path, ["flat", "dash"], seed=0, episodes=2, log=logs.append)
    d = tmp_path / "details"
    d.mkdir()
    (d / "flat.json").write_text("{}")
    w.poll()
    (d / "flat_s1.json").write_text("{}")  # e.g. from another worker process
    (d / "dash.json").write_text("{}")
    w.poll()
    (d / "dash_s1.json").write_text("{}")
    w.poll()
    assert logs[0] == "[xfarm][eval] flat: episode 1/2 (0/2 scenarios done)"
    assert "[xfarm][eval] 1/2 scenarios done: flat" in logs
    assert logs[-1] == "[xfarm][eval] 2/2 scenarios done: dash" and w.done == ["flat", "dash"]


def test_status_shows_train_eval_link(split_setup, monkeypatch, capsys, bare_remote, tmp_path):
    cfg, store, job = split_setup
    finish(cfg, store, job, "me", TrainRunner(), "done")
    monkeypatch.setenv("XFARM_QUEUE__REMOTE", bare_remote)
    assert cli.main(["status", "demo", "--no-refresh"]) == 0
    out = capsys.readouterr().out
    assert "train -> eval:" in out and f"{job['id']} (done) -> " in out and "(queued)" in out
