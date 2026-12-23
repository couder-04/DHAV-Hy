"""`xfarm render`: on-demand videos for a finished run; scores never change."""
import hashlib
import json
from pathlib import Path

import pytest

from xfarm import cli, render
from xfarm.config import load_config
from xfarm.queue import QueueStore, week_key
from xfarm.runjob import execute
from xfarm.worker import tick

from .conftest import make_run

SUITE = ["cmd_sweep_flat", "dash_standing", "stress_push", "terrain_sweep_stairs"]


@pytest.fixture
def fake_suite(monkeypatch):
    monkeypatch.setattr(render, "suite_scenarios", lambda suite: list(SUITE))


def fake_isolated(calls):
    """Stand-in for safe_eval.run_isolated: films the requested scenarios."""
    def run(policy, out_dir, suite=None, scenarios=None, seed=0, video=True, episodes=None,
            timeout_min=None, workers=None, video_scenarios=None, log=print):
        calls.append(dict(policy=Path(policy), scenarios=scenarios, seed=seed, episodes=episodes,
                          video_scenarios=video_scenarios, suite=suite))
        (Path(out_dir) / "videos").mkdir(parents=True, exist_ok=True)
        for s in video_scenarios:
            (Path(out_dir) / "videos" / f"{s}.mp4").write_bytes(b"mp4" + s.encode())
        (Path(out_dir) / "results.json").write_text(json.dumps({"aggregate": {"score": -1}}), encoding="utf-8")
        return {"video": True, "gl": "egl", "eval_status": "ok", "aggregate": {"score": -1}}
    return run


def _run(tmp_path):
    cfg = load_config(root=tmp_path, env={"XFARM_PATHS__RUNS_DIR": str(tmp_path / "runs"),
                                          "XFARM_DRIVE__LOCAL_PATH": str(tmp_path / "drive")})
    d = make_run(cfg.runs_dir, "demo", "20260101-000000-demo-ab12", 50.0)
    (d / "policy").mkdir()
    (d / "policy" / "final.pt").write_bytes(b"policy-bytes")
    (d / "policy" / "deploy.yaml").write_text("commands: {vx_max: 4.0}\n", encoding="utf-8")
    return cfg, d


def _digest(d):
    return {p: hashlib.sha256((d / p).read_bytes()).hexdigest() for p in ("eval/results.json", "job_result.json")}


def test_parse_scenarios_validates_against_suite():
    assert render.parse_scenarios("stress_push, dash_standing", SUITE) == ["stress_push", "dash_standing"]
    assert render.parse_scenarios("all", SUITE) == SUITE
    with pytest.raises(render.RenderError, match="dash_100m.*suite has: cmd_sweep_flat"):
        render.parse_scenarios("dash_100m,stress_push", SUITE)
    with pytest.raises(render.RenderError, match="--list"):
        render.parse_scenarios("", SUITE)


def test_real_suite_names_v121():
    pytest.importorskip("envsuite.suites")
    names = render.suite_scenarios("v1.2.1")
    assert len(names) == 23 and "dash_standing" in names and "stress_drop" in names


def test_render_local_writes_videos_and_keeps_scores(repo, tmp_path, fake_suite):
    cfg, d = _run(tmp_path)
    before = _digest(d)
    calls = []
    rec = render.render_run(cfg, "demo/20260101-000000-demo-ab12", "stress_push,terrain_sweep_stairs", seed=1,
                            run_isolated=fake_isolated(calls))
    assert calls[0]["policy"].name == "final.pt" and calls[0]["episodes"] == 1 and calls[0]["seed"] == 1
    assert calls[0]["video_scenarios"] == ["stress_push", "terrain_sweep_stairs"]
    assert rec["videos"] == ["stress_push_s1.mp4", "terrain_sweep_stairs_s1.mp4"] and rec["status"] == "ok"
    assert (d / "renders" / "stress_push_s1.mp4").read_bytes() == b"mp4stress_push"
    assert not (d / "renders" / "_work").exists()  # the throwaway rollout scores are gone
    assert _digest(d) == before and not (d / "eval" / "videos").exists()
    up = tmp_path / "drive" / "runs" / "demo" / d.name / "renders"
    assert rec["drive"]["uploaded"] and sorted(p.name for p in up.iterdir()) == rec["videos"]
    assert json.loads((d / "renders" / "index.json").read_text(encoding="utf-8"))["renders"][0]["seed"] == 1


def test_render_without_drive_keeps_local(repo, tmp_path, fake_suite):
    cfg, d = _run(tmp_path)
    cfg["drive"]["local_path"] = None
    cfg["drive"]["colab_root"] = str(tmp_path / "not-mounted" / "xfarm")
    rec = render.render_run(cfg, str(d), "dash_standing", run_isolated=fake_isolated([]))
    assert rec["drive"] == {"uploaded": False, "why": rec["drive"]["why"]} and "local_path" in rec["drive"]["why"]
    assert (d / "renders" / "dash_standing_s0.mp4").is_file()


def test_render_missing_video_is_reported(repo, tmp_path, fake_suite):
    cfg, d = _run(tmp_path)

    def no_gl(policy, out_dir, **kw):
        return {"video": False, "eval_status": "no_video"}
    rec = render.render_run(cfg, str(d), "dash_standing", run_isolated=no_gl, do_upload=False)
    assert rec["status"] == "failed" and rec["missing"] == ["dash_standing"] and "rendering" in rec["error"]


def test_cli_render_list_and_bad_name(repo, tmp_path, fake_suite, monkeypatch, capsys):
    cfg, d = _run(tmp_path)
    monkeypatch.setenv("XFARM_PATHS__RUNS_DIR", str(cfg.runs_dir))
    monkeypatch.setenv("XFARM_ROOT", str(tmp_path))
    assert cli.main(["render", "--list"]) == 0
    assert "stress_push" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="unknown scenario"):
        cli.main(["render", d.name[:15], "--scenarios", "stairs_up"])


def test_policy_pack_roundtrip(tmp_path):
    _, d = _run(tmp_path)
    packed = render.pack_policy(d)
    pol = render.unpack_policy(packed, tmp_path / "x")
    assert pol.name == "final.pt" and pol.read_bytes() == b"policy-bytes"
    assert (tmp_path / "x" / "deploy.yaml").is_file()


class RenderRunner:
    """Pretends to be Kaggle: runs the render job in-process via run-job."""

    def __init__(self, cfg, tmp):
        self.cfg, self.tmp, self.state, self.submitted = cfg, tmp, "running", []

    def submit(self, job, dry_run=False):
        self.submitted.append(job)
        return {"kernel": f"u/{job['id']}", "account": job["kaggle"]["account"]}

    def poll(self, job):
        return self.state

    def fetch(self, job, dest):
        out = self.tmp / "remote-out"
        r = execute(self.cfg, job, out)
        assert r["status"] == "done"
        return out

    def used_hours(self, job):
        return 0.0


def test_render_job_via_worker(repo, bare_remote, tmp_path, fake_suite, monkeypatch):
    cfg, d = _run(tmp_path)
    before = _digest(d)
    calls = []
    import xfarm.safe_eval as se
    monkeypatch.setattr(se, "run_isolated", fake_isolated(calls))
    job = render.make_render_job(cfg, d.name, "stress_push", "kaggle", seed=2)
    assert job["kind"] == "render" and job["budget_h"] == 0.5 and job["render"]["seed"] == 2
    store = QueueStore(bare_remote, workdir=tmp_path / "q")
    store.submit(job, by="me")
    fake = RenderRunner(load_config(root=tmp_path, env={"XFARM_DRIVE__LOCAL_PATH": ""}), tmp_path)
    accts = [{"name": "k1", "weekly_gpu_hours": 30}]
    tick(cfg, store, ["kaggle"], "me", accounts=accts, runners={"kaggle": fake})
    fake.state = "done"
    s = tick(cfg, store, ["kaggle"], "me", accounts=accts, runners={"kaggle": fake})
    done = store.get(job["id"])
    assert s["finished"] == [job["id"]] and done["state"] == "done", done.get("note")
    assert done["result"]["render"]["videos"] == ["stress_push_s2.mp4"]
    assert (d / "renders" / "stress_push_s2.mp4").is_file() and _digest(d) == before
    assert (tmp_path / "drive" / "runs" / "demo" / d.name / "renders" / "stress_push_s2.mp4").is_file()
    assert not (cfg.runs_dir / "demo" / job["id"]).exists()  # not a run: no leaderboard entry
    assert not store.ledger()["weeks"][week_key()]["k1"]["reserved"]
