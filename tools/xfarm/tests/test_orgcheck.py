"""xfarm orgcheck: organiser sweep (unscored), mocked subprocess."""
import json
from pathlib import Path

import yaml

from xfarm import orgcheck
from xfarm.config import load_config

RUNS = ("axis,cmd_vx,vx_mean,fell,vx_err_rms,vy_err_rms,alive_frac\n"
        "forward,1.0,0.9,0,0.1,0.01,1.0\n"
        "forward,3.5,2.8,0,0.7,0.02,1.0\n"
        "forward,4.0,3.9,1,0.9,0.02,0.5\n"
        "yaw,0.0,0.0,0,0.0,0.0,1.0\n")
SUMMARY = ("terrain,vx_err_rms_mean,vy_err_rms_mean,yaw_err_rms_mean,track_lin_exp_mean,cot_mean,alive_frac_mean\n"
           "flat,0.4,0.02,0.1,0.8,0.5,0.875\nAGG (mean),0.5,0.03,0.2,0.7,0.6,0.9\n")
QUIET = {"log": lambda *_: None}


def _starter(root: Path, script=True):
    s = root
    (s / "scripts").mkdir(parents=True)
    (s / "assets" / "xmls").mkdir(parents=True)
    (s / "assets" / "xmls" / "robot.xml").write_text("<mujoco/>", encoding="utf-8")
    (s / "assets" / "xmls" / "scene_flat.xml").write_text("<mujoco/>", encoding="utf-8")
    (s / "analysis").mkdir()
    if script:
        (s / "scripts" / "eval_hs_dhav1w.sh").write_text("#!/bin/bash\n", encoding="utf-8")
        (s / "scripts" / "eval_policy_dhav1w.py").write_text("", encoding="utf-8")
    return s


def _run(tmp_path, vx_max=3.5):
    run = tmp_path / "run"
    (run / "policy").mkdir(parents=True)
    (run / "eval").mkdir()
    (run / "policy" / "final.pt").write_bytes(b"x")
    (run / "policy" / "deploy.yaml").write_text(yaml.safe_dump({"commands": {"vx_max": vx_max}}), encoding="utf-8")
    (run / "job_result.json").write_text(json.dumps({"status": "done", "score": 1.0}), encoding="utf-8")
    (run / "eval" / "results.json").write_text(json.dumps({"aggregate": {"score": 1.0}}), encoding="utf-8")
    return run


def _cfg(tmp_path, starter, **org):
    (tmp_path / "config").mkdir(exist_ok=True)
    (tmp_path / "config" / "xfarm.yaml").write_text(yaml.safe_dump({"orgcheck": org} if org else {}), encoding="utf-8")
    return load_config(root=tmp_path, env={"XFARM_STARTER_DIR": str(starter)} if starter else {})


def _fake_spawn(calls, rc=0, write=True):
    def spawn(argv, env, timeout_s, log=print, cwd=None):
        calls.append({"argv": argv, "env": env, "timeout": timeout_s, "cwd": cwd})
        out = Path(argv[argv.index("--out") + 1]) if "--out" in argv else Path(env["OUT"]) / "flat"
        if write:
            out.mkdir(parents=True, exist_ok=True)
            (out / "runs.csv").write_text(RUNS, encoding="utf-8")
            (out / "summary.csv").write_text(SUMMARY, encoding="utf-8")
        return rc, "boom\n" if rc else ""
    return spawn


def test_vx_list_and_resolve(tmp_path):
    assert orgcheck.vx_list(3.0)[-1] == 3.0
    assert orgcheck.vx_list(5.0)[-4:] == [3.5, 4.0, 4.5, 5.0]
    run = _run(tmp_path, vx_max=4.5)
    assert orgcheck.resolve_vx_max(run / "policy" / "final.pt") == (4.5, "deploy.yaml")
    assert orgcheck.resolve_vx_max(run / "policy" / "final.pt", 2.0)[0] == 2.0
    (run / "policy" / "deploy.yaml").unlink()
    assert orgcheck.resolve_vx_max(run / "policy" / "final.pt")[0] == 5.0


def test_settings_defaults(repo):
    s = orgcheck.settings(repo)
    assert s["enabled"] is True and s["terrain"] is False and s["timeout_min"] == 30 and s["vx_max"] is None


def test_run_orgcheck_ok_records(tmp_path):
    starter = _starter(tmp_path / "starter")
    before = sorted(str(p.relative_to(starter)) for p in starter.rglob("*"))
    run = _run(tmp_path)
    calls = []
    block = orgcheck.run_orgcheck(_cfg(tmp_path, starter, timeout_min=7), run, spawn=_fake_spawn(calls), **QUIET)
    assert block["org_status"] == "ok"
    assert block["org_vx_max_cmd"] == 3.5 and block["org_vx_max_achieved"] == 2.8
    assert block["org_falls"] == 1 and block["org_runs"] == 4
    assert block["org_vx_err_rms"] == 0.5 and block["org_alive_frac"] == 0.9   # AGG row
    assert "org_terrain_runs" not in block and orgcheck.warning_of(block) is None
    argv = calls[0]["argv"]
    assert Path(argv[0]).stem == "bash" and Path(argv[1]).as_posix().endswith("scripts/eval_hs_dhav1w.sh")
    assert not argv[1].startswith(str(starter))           # runs in a temporary shadow copy
    assert argv[argv.index("--vx") + 1:][-1] == "3.5"
    env = calls[0]["env"]
    assert "VIEWER" not in env and "DISPLAY" not in env and env["MUJOCO_GL"]
    assert calls[0]["timeout"] == 7 * 60
    assert (run / "orgcheck" / "orgcheck.json").is_file()
    assert sorted(str(p.relative_to(starter)) for p in starter.rglob("*")) == before   # kit untouched
    orgcheck.record(run, block)
    jr = json.loads((run / "job_result.json").read_text(encoding="utf-8"))
    res = json.loads((run / "eval" / "results.json").read_text(encoding="utf-8"))
    assert jr["orgcheck"]["org_status"] == "ok" and res["orgcheck"]["org_vx_max_achieved"] == 2.8
    assert jr["score"] == 1.0 and res["aggregate"] == {"score": 1.0}


def test_run_orgcheck_terrain(tmp_path):
    starter, run = _starter(tmp_path / "starter"), _run(tmp_path)
    calls = []
    block = orgcheck.run_orgcheck(_cfg(tmp_path, starter), run, terrain=True, spawn=_fake_spawn(calls), **QUIET)
    assert len(calls) == 2 and "--terrain" in calls[1]["argv"]
    assert block["org_terrain_runs"] == 4 and block["org_terrain_falls"] == 1


def test_run_orgcheck_missing_script_and_failure(tmp_path):
    run = _run(tmp_path)
    b = orgcheck.run_orgcheck(_cfg(tmp_path, _starter(tmp_path / "s1", script=False)), run,
                              spawn=_fake_spawn([]), **QUIET)
    assert b["org_status"] == "skipped" and "not found" in orgcheck.warning_of(b)
    b = orgcheck.run_orgcheck(_cfg(tmp_path, _starter(tmp_path / "s2")), run,
                              spawn=_fake_spawn([], rc=1, write=False), **QUIET)
    assert b["org_status"] == "failed" and orgcheck.warning_of(b)


def test_run_orgcheck_quiet_skips(tmp_path):
    run = _run(tmp_path)
    b = orgcheck.run_orgcheck(_cfg(tmp_path, None), run, spawn=_fake_spawn([]), **QUIET)
    assert b["org_status"] == "skipped" and orgcheck.warning_of(b) is None
    (run / "policy" / "final.pt").unlink()
    b = orgcheck.run_orgcheck(_cfg(tmp_path, _starter(tmp_path / "s")), run, spawn=_fake_spawn([]), **QUIET)
    assert b["org_status"] == "skipped"


def test_org_columns_never_touch_rank_or_gate():
    from tests.conftest import make_results
    from xfarm import results as R
    res = make_results(0.7)
    res2 = json.loads(json.dumps(res))
    res2["orgcheck"] = {"org_status": "ok", "org_vx_max_achieved": 2.8, "org_falls": 0}
    row = R.flat_row(res2)
    assert row["org_status"] == "ok" and row["org_vx_max_achieved"] == 2.8
    assert {k: v for k, v in row.items() if not k.startswith("org_")} == \
        {k: v for k, v in R.flat_row(res).items() if not k.startswith("org_")}
    assert R.rank_key(res) == R.rank_key(res2)
    base = make_results(0.6)
    assert R.gate(res2, base) == R.gate(res, base)
    worse = make_results(0.9)
    assert R.gate(res2, worse) == R.gate(res, worse)
    md = "\n".join(R._unscored_section([{"experiment": "a", "run_id": "r", "results": res2}]))
    assert "xfarm orgcheck" in md and "2.8" in md


def test_cli_orgcheck(repo, tmp_path, monkeypatch, capsys):
    from xfarm import cli
    run = _run(tmp_path)
    seen = {}

    def fake(cfg, target, out_dir=None, **kw):
        seen.update(kw, target=target)
        return {"org_status": "ok", "org_vx_max_cmd": 4.0, "org_vx_max_achieved": 3.0, "org_falls": 0, "org_runs": 9,
                "dir": str(run / "orgcheck")}
    monkeypatch.setattr(orgcheck, "run_orgcheck", fake)
    assert cli.main(["orgcheck", str(run), "--terrain", "--vx-max", "4", "--timeout-min", "5"]) == 0
    assert seen["terrain"] is True and seen["vx_max"] == 4.0 and seen["timeout_min"] == 5
    assert "orgcheck ok (unscored)" in capsys.readouterr().out
    assert json.loads((run / "job_result.json").read_text(encoding="utf-8"))["orgcheck"]["org_vx_max_achieved"] == 3.0
