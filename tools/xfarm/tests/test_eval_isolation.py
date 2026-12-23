"""xfarm 0.3.1: eval/video in a subprocess, job_result.json always written, policy-only collect."""

import json
import sys
from pathlib import Path

import pytest

from xfarm import cli, safe_eval
from xfarm.config import load_config
from xfarm.evaluate import find_policy, run_dir_of
from xfarm.experiment import load, scaffold
from xfarm.jobs import submit
from xfarm.queue import QueueStore
from xfarm.worker import finish, tick

from .conftest import make_results


# ---------------------------------------------------------------- safe_eval

@pytest.fixture(autouse=True)
def _linux_gl_backends(monkeypatch):
    """These tests describe the Linux/Kaggle egl->osmesa fallback; pin it so they also pass on macOS."""
    monkeypatch.setattr(safe_eval, "GL_BACKENDS", ("egl", "osmesa"))

def fake_spawn(script):
    """script: list of (returncode, log tail); writes results.json for rc 0 like the real child."""
    calls = []

    def spawn(argv, env, timeout_s=None):
        spec = json.loads(Path(argv[-1]).read_text(encoding="utf-8"))
        rc, tail = script[len(calls)]
        calls.append({"gl": env["MUJOCO_GL"], "pyopengl": env["PYOPENGL_PLATFORM"], "video": spec["video"],
                      "suite": spec["suite"]})
        out = Path(spec["out_dir"])
        if spec["video"]:
            (out / "flat.mp4").write_bytes(b"partial")
        if rc == 0:
            (out / "results.json").write_text(json.dumps(make_results(42.0, suite="v1.2.2")), encoding="utf-8")
        return rc, tail
    spawn.calls = calls
    return spawn


def test_gl_order(monkeypatch):
    monkeypatch.setenv("MUJOCO_GL", "osmesa")
    assert safe_eval.gl_order() == ["osmesa", "egl"]
    monkeypatch.setenv("MUJOCO_GL", "glfw")
    assert safe_eval.gl_order() == ["egl", "osmesa"]
    monkeypatch.delenv("MUJOCO_GL")
    assert safe_eval.gl_order() == ["egl", "osmesa"]
    monkeypatch.setenv("XFARM_GL", "glfw")      # 2.0: opt-in backend tried first (CPU nodes)
    assert safe_eval.gl_order() == ["glfw", "egl", "osmesa"]
    assert safe_eval.crashed(-11) and safe_eval.crashed(139) and not safe_eval.crashed(1)


def test_egl_ok_first_try(tmp_path, monkeypatch):
    monkeypatch.delenv("MUJOCO_GL", raising=False)
    sp = fake_spawn([(0, "")])
    r = safe_eval.run_isolated(tmp_path / "p.pt", tmp_path / "eval", suite="v1.2.2", video=True, spawn=sp, log=lambda *_: None)
    assert r["eval_status"] == "ok" and r["gl"] == "egl" and r["video"] and r["results"]["aggregate"]["score"] == 42.0
    assert sp.calls == [{"gl": "egl", "pyopengl": "egl", "video": True, "suite": "v1.2.2"}]
    assert not list((tmp_path / "eval").glob("_eval_spec_*"))


def test_render_segfault_falls_back_to_osmesa_then_no_video(tmp_path, monkeypatch):
    monkeypatch.delenv("MUJOCO_GL", raising=False)
    sp = fake_spawn([(-11, "Segmentation fault"), (1, "OSMesa: libOSMesa.so not found"), (0, "")])
    r = safe_eval.run_isolated(tmp_path / "p.pt", tmp_path / "eval", video=True, spawn=sp, log=lambda *_: None)
    assert [(c["gl"], c["video"]) for c in sp.calls] == [("egl", True), ("osmesa", True), ("egl", False)]
    assert r["eval_status"] == "no_video" and not r["video"] and r["results"]["aggregate"]["score"] == 42.0
    assert r["attempts"][0]["crashed"] and not r["attempts"][2].get("crashed")
    assert not list((tmp_path / "eval").glob("*.mp4"))  # no partial videos left behind


def test_osmesa_rescues_video(tmp_path, monkeypatch):
    monkeypatch.delenv("MUJOCO_GL", raising=False)
    sp = fake_spawn([(-11, ""), (0, "")])
    r = safe_eval.run_isolated(tmp_path / "p.pt", tmp_path / "eval", video=True, spawn=sp, log=lambda *_: None)
    assert r["eval_status"] == "ok" and r["gl"] == "osmesa" and r["video"]


def test_python_error_skips_gl_retry_and_reports_failed(tmp_path, monkeypatch):
    monkeypatch.delenv("MUJOCO_GL", raising=False)
    sp = fake_spawn([(1, "RuntimeError: envsuite 1.2.0 has suites ['v1.2'], not the pinned v1.2.2"),
                     (1, "RuntimeError: envsuite 1.2.0 has suites ['v1.2'], not the pinned v1.2.2")])
    r = safe_eval.run_isolated(tmp_path / "p.pt", tmp_path / "eval", video=True, spawn=sp, log=lambda *_: None)
    assert [(c["gl"], c["video"]) for c in sp.calls] == [("egl", True), ("egl", False)]
    assert r["eval_status"] == "failed" and r["results"] is None and "pinned v1.2.2" in r["error"]


def test_no_video_requested(tmp_path, monkeypatch):
    monkeypatch.delenv("MUJOCO_GL", raising=False)
    sp = fake_spawn([(0, "")])
    r = safe_eval.run_isolated(tmp_path / "p.pt", tmp_path / "eval", video=False, spawn=sp, log=lambda *_: None)
    assert r["eval_status"] == "ok" and sp.calls[0]["video"] is False


def test_real_child_segfault_is_contained(tmp_path, monkeypatch):
    """A real child process that segfaults when rendering, and scores fine without video."""
    monkeypatch.delenv("MUJOCO_GL", raising=False)
    child = ("import json,os,signal,sys,pathlib\n"
             "s=json.load(open(sys.argv[1]))\n"
             "print('rendering with', os.environ['MUJOCO_GL'], flush=True)\n"
             "if s['video']: import ctypes; ctypes.string_at(0)\n"  # a real segfault on every OS
             "pathlib.Path(s['out_dir'],'results.json').write_text(json.dumps({'aggregate':{'score':7}}))\n")

    def spawn(argv, env, timeout_s=None):
        return safe_eval._spawn([sys.executable, "-c", child, argv[-1]], env, timeout_s, log=lambda *_: None)
    r = safe_eval.run_isolated(tmp_path / "p.pt", tmp_path / "eval", video=True, spawn=spawn, log=lambda *_: None)
    rcs = [a["returncode"] for a in r["attempts"]]
    assert rcs[2] == 0 and all(safe_eval.crashed(rc) for rc in rcs[:2]), rcs  # -11 POSIX, 0xC0000005 Windows
    assert "rendering with osmesa" in r["attempts"][1]["log_tail"]
    assert r["eval_status"] == "no_video" and r["results"] == {"aggregate": {"score": 7}}


# ---------------------------------------------------------------- run-job
def _fake_train(cfg, exp, exp_path, out_dir, device="auto", time_limit_min=None):
    out_dir = Path(out_dir)
    (out_dir / "policy").mkdir(parents=True, exist_ok=True)
    for n in ("final.pt", "policy.pt", "policy.onnx", "deploy.yaml"):
        (out_dir / "policy" / n).write_text("x", encoding="utf-8")
    (out_dir / "train").mkdir(exist_ok=True)
    (out_dir / "train" / "model_299.pt").write_text("x", encoding="utf-8")
    (out_dir / "train_summary.json").write_text(json.dumps({"iterations": 300}), encoding="utf-8")
    return {"iterations": 300}


@pytest.fixture
def job_env(repo, monkeypatch):
    import xfarm.runjob as rj
    import xfarm.train
    scaffold(repo, "demo")
    _exp, files = load(repo, "demo")
    monkeypatch.setattr(xfarm.train, "train", _fake_train)
    monkeypatch.setattr(rj, "_checks", lambda cfg, out: None)
    return repo, {"id": "20261104-000000-demo-ab12", "files": files, "profile": "default"}


@pytest.mark.parametrize("status", ["ok", "no_video", "failed"])
def test_execute_always_writes_job_result(job_env, tmp_path, monkeypatch, status):
    from xfarm.runjob import execute
    cfg, job = job_env
    out = tmp_path / "out"
    seen = {}

    def fake_isolated(policy, out_dir, **kw):
        seen["early"] = json.loads((out / "job_result.json").read_text(encoding="utf-8"))  # written before eval starts
        seen["kw"] = kw
        res = make_results(50.0, suite="v1.2.2") if status != "failed" else None
        return {"eval_status": status, "results": res, "video": status == "ok", "gl": "egl",
                "attempts": [], **({"error": "eval subprocess exit -11: Segmentation fault"} if res is None else {})}
    monkeypatch.setattr(safe_eval, "run_isolated", fake_isolated)
    r = execute(cfg, job, out)
    jr = json.loads((out / "job_result.json").read_text(encoding="utf-8"))
    assert seen["early"]["status"] == "done" and seen["early"]["eval_status"] == "pending"
    assert seen["kw"]["suite"] == "v1.2.2"
    assert jr["status"] == "done" == r["status"] and jr["eval_status"] == status
    assert (out / "DONE").read_text(encoding="utf-8").strip() == "done"
    assert jr["artifacts"]["policy"] == ["deploy.yaml", "final.pt", "policy.onnx", "policy.pt"]
    assert jr["artifacts"]["checkpoints"] == 1 and jr["artifacts"]["train_summary"]
    if status == "failed":
        assert jr["aggregate"] is None if "aggregate" in jr else True
        assert jr["local_eval"] == "uv run xfarm eval runs/demo/20261104-000000-demo-ab12 --suite v1.2.2"
        assert any("Segmentation fault" in w for w in jr["warnings"])
    else:
        assert jr["aggregate"]["score"] == 50.0 and "local_eval" not in jr
        assert bool(jr["warnings"]) == (status == "no_video")


def test_execute_wrapper_exception_is_a_warning(job_env, tmp_path, monkeypatch):
    from xfarm.runjob import execute
    cfg, job = job_env

    def boom(*a, **k):
        raise OSError("no space left")
    monkeypatch.setattr(safe_eval, "run_isolated", boom)
    r = execute(cfg, job, tmp_path / "out")
    assert r["status"] == "done" and r["eval_status"] == "failed" and "no space left" in r["warnings"][0]


def test_execute_train_failure_still_writes(job_env, tmp_path, monkeypatch):
    import xfarm.train
    from xfarm.runjob import execute
    cfg, job = job_env

    def bad(*a, **k):
        raise RuntimeError("CUDA out of memory")
    monkeypatch.setattr(xfarm.train, "train", bad)
    r = execute(cfg, job, tmp_path / "out")
    jr = json.loads((tmp_path / "out" / "job_result.json").read_text(encoding="utf-8"))
    assert r["status"] == jr["status"] == "failed" and "CUDA" in jr["error"]
    assert not (tmp_path / "out" / "DONE").exists()  # a failed run never gets DONE
    assert "CUDA" in (tmp_path / "out" / "FAILED").read_text(encoding="utf-8")


def test_run_job_exit_code_zero_on_eval_failure(job_env, tmp_path, monkeypatch):
    cfg, job = job_env
    monkeypatch.setattr(safe_eval, "run_isolated", lambda *a, **k: {"eval_status": "failed", "results": None,
                                                                     "video": False, "gl": None, "attempts": [],
                                                                     "error": "x"})
    jp = tmp_path / "job.json"
    jp.write_text(json.dumps(job), encoding="utf-8")
    # --no-isolate: the fake train() is patched into this process (train_isolated has its own tests)
    assert cli.main(["run-job", str(jp), "--out", str(tmp_path / "out"), "--no-isolate"]) == 0


# ---------------------------------------------------------------- worker collect
class SegfaultedKaggle:
    """Kaggle kernel whose run-job died after export: out/ has policy + train, no job_result.json."""

    def __init__(self, write=True):
        self.state, self.write = "running", write

    def submit(self, job, dry_run=False):
        return {"kernel": f"u/{job['id']}", "account": job["kaggle"]["account"]}

    def poll(self, job):
        return self.state

    def fetch(self, job, dest):
        from xfarm.runners.base import find_result_dir
        if self.write:
            _fake_train(None, None, None, dest / "out")
            (dest / "out" / "experiment").mkdir()
            (dest / "MUJOCO_LOG.TXT").write_text("WARNING: Attach conflict\n", encoding="utf-8")
        dest.mkdir(parents=True, exist_ok=True)
        return find_result_dir(dest)

    def used_hours(self, job):
        return 1.5


def _worker(repo, bare_remote, tmp_path, runner):
    cfg = load_config(root=repo.root, env={"XFARM_PATHS__RUNS_DIR": str(tmp_path / "runs"),
                                           "XFARM_WORKER__AUTO_PUBLISH": "false"})
    scaffold(cfg, "demo")
    store = QueueStore(bare_remote, workdir=tmp_path / "q")
    j = submit(cfg, "demo", "kaggle", store=store)
    accts = [{"name": "k1", "weekly_gpu_hours": 30}]
    tick(cfg, store, ["kaggle"], "me", accounts=accts, runners={"kaggle": runner})
    runner.state = "failed"  # the kernel exited non-zero
    tick(cfg, store, ["kaggle"], "me", accounts=accts, runners={"kaggle": runner})
    return cfg, store, j


def test_worker_collects_policy_without_eval(repo, bare_remote, tmp_path, capsys):
    cfg, store, j = _worker(repo, bare_remote, tmp_path, SegfaultedKaggle())
    job = store.get(j["id"])
    dest = cfg.runs_dir / "demo" / j["id"]
    assert job["state"] == "done" and job["result"]["eval_status"] == "failed"
    cmd = f"uv run xfarm eval runs/demo/{j['id']} --suite v1.2.2"  # relative to the xfarm root
    assert job["result"]["local_eval"] == cmd and "done with warnings: eval failed" in job["history"][-1]["note"]
    out = capsys.readouterr().out
    assert "done with warnings (eval failed)" in out and cmd in out
    jr = json.loads((dest / "job_result.json").read_text(encoding="utf-8"))
    assert jr["status"] == "done" and jr["recovered"] and jr["train"] == {"iterations": 300}
    assert (dest / "policy" / "final.pt").is_file()  # flattened from out/
    assert run_dir_of(dest) == dest and find_policy(dest) == dest / "policy" / "final.pt"
    assert not (dest / "out").exists()  # moved up, not copied: checkpoints are not duplicated
    assert len(list((dest / "train").glob("model_*.pt"))) == 1 and (dest / "experiment").is_dir()


def test_worker_no_policy_is_still_failed(repo, bare_remote, tmp_path):
    cfg, store, j = _worker(repo, bare_remote, tmp_path, SegfaultedKaggle(write=False))
    job = store.get(j["id"])
    assert job["state"] == "failed" and "no job_result.json" in job["result"]["error"]


def test_recollect_failed_job_from_folder(repo, bare_remote, tmp_path):
    """A job the old worker marked failed (as with the 0.3.0 segfault) can be collected again."""
    cfg, store, j = _worker(repo, bare_remote, tmp_path, SegfaultedKaggle(write=False))
    assert store.get(j["id"])["state"] == "failed"
    used = store.get(j["id"])["used_h"]
    src = tmp_path / "download"
    _fake_train(None, None, None, src / "out")
    job = store.update(j["id"], "me", owner_check=False, remote={"collect_from": str(src)})
    job = finish(cfg, store, job, "me", SegfaultedKaggle(write=False), "done")
    assert job["state"] == "done" and job["result"]["eval_status"] == "failed" and job["used_h"] == used
    assert (cfg.runs_dir / "demo" / j["id"] / "policy" / "policy.onnx").is_file()


def test_recollect_in_place(repo, bare_remote, tmp_path):
    """The real case: runs/<exp>/<id>/{MUJOCO_LOG.TXT,out/} already downloaded; collect --from that folder."""
    cfg, store, j = _worker(repo, bare_remote, tmp_path, SegfaultedKaggle(write=False))
    dest = cfg.runs_dir / "demo" / j["id"]
    _fake_train(None, None, None, dest / "out")
    (dest / "MUJOCO_LOG.TXT").write_text("WARNING: Attach conflict\n", encoding="utf-8")
    job = store.update(j["id"], "me", owner_check=False, remote={"collect_from": str(dest)})
    job = finish(cfg, store, job, "me", SegfaultedKaggle(write=False), "done")
    assert job["state"] == "done" and job["result"]["eval_status"] == "failed"
    assert find_policy(dest) == dest / "policy" / "final.pt" and not (dest / "out").exists()
    assert json.loads((dest / "job_result.json").read_text(encoding="utf-8"))["artifacts"]["checkpoints"] == 1


def test_worker_done_with_no_video_warning(repo, bare_remote, tmp_path):
    class NoVideo(SegfaultedKaggle):
        def fetch(self, job, dest):
            dest.mkdir(parents=True, exist_ok=True)
            res = make_results(55.0, suite="v1.2.2")
            (dest / "job_result.json").write_text(json.dumps(
                {"status": "done", "eval_status": "no_video", "aggregate": res["aggregate"], "wall_s": 3600,
                 "warnings": ["eval: video rendering failed (egl and osmesa)"]}), encoding="utf-8")
            return dest
    cfg, store, j = _worker(repo, bare_remote, tmp_path, NoVideo())
    job = store.get(j["id"])
    assert job["state"] == "done" and job["result"]["eval_status"] == "no_video"
    assert job["result"]["local_eval"] is None and job["history"][-1]["note"] == "done with warnings: eval no_video"
    assert job["result"]["aggregate"]["score"] == 55.0


# ---------------------------------------------------------------- local eval of a run dir
def test_cli_eval_run_dir_records_result(repo, tmp_path, monkeypatch, capsys):
    import xfarm.evaluate as ev
    run = tmp_path / "runs" / "him-ppo" / "r1"
    _fake_train(None, None, None, run)
    (run / "job_result.json").write_text(json.dumps({"status": "done", "eval_status": "failed",
                                                     "warnings": ["collected without eval: x", "other"],
                                                     "local_eval": "uv run ..."}), encoding="utf-8")
    seen = {}

    def fake_run_eval(cfg, policy, out_dir, **kw):
        seen.update(policy=policy, out=Path(out_dir), **kw)
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        res = make_results(61.0, suite=kw.get("suite"))
        (Path(out_dir) / "results.json").write_text(json.dumps(res), encoding="utf-8")
        return res
    monkeypatch.setattr(ev, "run_eval", fake_run_eval)
    assert cli.main(["eval", str(run), "--suite", "v1.2.2"]) == 0
    assert seen["out"] == run / "eval" and seen["suite"] == "v1.2.2" and seen["video"] is False  # 2.0: video opt-in
    jr = json.loads((run / "job_result.json").read_text(encoding="utf-8"))
    assert jr["eval_status"] == "ok" and jr["aggregate"]["score"] == 61.0 and jr["warnings"] == ["other"]
    assert "local_eval" not in jr and jr["suite_version"] == "v1.2.2"
    # a plain policy file keeps the old default (./results), and the run dir is untouched
    monkeypatch.chdir(tmp_path)
    assert cli.main(["eval", str(run / "policy" / "policy.pt"), "--no-video"]) == 0
    assert seen["out"] == Path("results") and seen["video"] is False


def test_video_timeout_goes_straight_to_no_video(tmp_path, monkeypatch):
    """A video attempt that hangs/renders too slowly is killed; no second GL backend, eval without video."""
    monkeypatch.delenv("MUJOCO_GL", raising=False)
    child = ("import json,sys,time,pathlib\n"
             "s=json.load(open(sys.argv[1]))\n"
             "if s['video']: time.sleep(60)\n"
             "pathlib.Path(s['out_dir'],'results.json').write_text(json.dumps({'aggregate':{'score':3}}))\n")

    def spawn(argv, env, timeout_s=None):
        return safe_eval._spawn([sys.executable, "-c", child, argv[-1]], env, 1.0, log=lambda *_: None)
    r = safe_eval.run_isolated(tmp_path / "p.pt", tmp_path / "eval", video=True, spawn=spawn, log=lambda *_: None)
    assert [(a["gl"], a["video"]) for a in r["attempts"]] == [("egl", True), ("egl", False)]
    assert r["attempts"][0]["timed_out"] and not r["attempts"][0]["crashed"]
    assert r["eval_status"] == "no_video" and r["results"] == {"aggregate": {"score": 3}}


@pytest.mark.parametrize("org_status", ["ok", "failed"])
def test_execute_runs_orgcheck_unscored(job_env, tmp_path, monkeypatch, org_status):
    import xfarm.orgcheck as oc
    from xfarm.runjob import execute
    cfg, job = job_env
    out = tmp_path / "out"
    res = make_results(50.0, suite="v1.2.2")
    monkeypatch.setattr(safe_eval, "run_isolated", lambda policy, out_dir, **kw: (
        (out_dir.mkdir(parents=True, exist_ok=True), (out_dir / "results.json").write_text(json.dumps(res), encoding="utf-8"))
        and {"eval_status": "ok", "results": res, "video": True, "gl": "egl", "attempts": []}))
    seen = {}

    def fake_org(cfg_, target, out_dir=None, **kw):
        seen["target"], seen["out"] = target, out_dir
        if org_status == "ok":
            return {"org_status": "ok", "org_vx_max_cmd": 5.0, "org_vx_max_achieved": 4.2, "org_falls": 0}
        return {"org_status": "failed", "org_vx_max_cmd": 5.0, "error": "exit 1", "warn": True}
    monkeypatch.setattr(oc, "run_orgcheck", fake_org)
    execute(cfg, job, out)
    jr = json.loads((out / "job_result.json").read_text(encoding="utf-8"))
    assert seen["out"] == out / "orgcheck"
    assert jr["status"] == "done" and jr["orgcheck"]["org_status"] == org_status
    assert jr["aggregate"] == res["aggregate"]
    er = json.loads((out / "eval" / "results.json").read_text(encoding="utf-8"))
    assert er["orgcheck"]["org_status"] == org_status and er["aggregate"] == res["aggregate"]
    assert any("orgcheck failed" in w for w in jr["warnings"]) == (org_status == "failed")
