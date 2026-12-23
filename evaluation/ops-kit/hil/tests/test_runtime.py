import json
import sys
from pathlib import Path

import pytest

HIL = Path(__file__).resolve().parents[1]
XT = HIL.parents[1]
if str(HIL) not in sys.path:
    sys.path.insert(0, str(HIL))

import runtime as RT

POLICY = str(XT / "dark" / "submission" / "final.pt")  # #17 lock: obs_dim from deploy.yaml


def test_pi_check_uses_deploy_obs_size_and_refuses_mismatch(tmp_path):
    import yaml
    dep_path = Path(POLICY).with_name("deploy.yaml")
    dep = yaml.safe_load(dep_path.read_text())
    expect = int(dep["num_one_step_obs"]) * int(dep["history_size"])
    rows = RT.pi_check([str(POLICY)], iters=50, load_sim="off")
    r = rows[0]
    assert r["obs_dim"] == expect and r["p99_ms"] >= r["p50_ms"] > 0
    assert r["verdict"] in ("safe", "fits", "over")
    assert set(r["predicted"]) == {"real_ms", "model_ms", "rig_ms", "note"} and r["predicted"]["rig_ms"] == 0.0


def test_from_reports_aggregates_latency(tmp_path):
    t = {"latency": {"applied_mean_ms": 10.0, "mean_ms": {"pi_compute": 5.0, "pi_io": 1.0, "model": 4.0, "rig": 0.0},
                     "rig_free": True}}
    p = tmp_path / "t.json"
    p.write_text(json.dumps(t))
    agg = RT.from_reports([p, p])
    assert agg["runs"] == 2 and agg["real_ms"] == 6.0 and agg["model_ms"] == 4.0 and agg["rig_applied_runs"] == 0


def test_estimate():
    e = RT.estimate(n_runs=115, sim_s=3480.0)
    assert e["wall_s"] == pytest.approx(5568.0) and e["wall_text"] == "1 h 33 min"


def test_threads_sweep_picks_fastest_safe():
    rows = [
        {"threads": 1, "p50_ms": 5.0, "p99_ms": 6.0, "verdict": "safe"},
        {"threads": 2, "p50_ms": 4.5, "p99_ms": 5.5, "verdict": "safe"},
        {"threads": 4, "p50_ms": 8.0, "p99_ms": 15.0, "verdict": "over"},
    ]
    out = RT._choose_threads(rows)
    assert out["chosen"] == 2 and out["note"].startswith("fastest safe")


def test_choose_threads_never_calls_an_over_budget_setting_safe():
    """A policy that misses the 20 ms budget must not be reported as a safe setting."""
    rows = [
        {"threads": 1, "p50_ms": 33.4, "p99_ms": 36.0, "verdict": "over"},
        {"threads": 2, "p50_ms": float("inf"), "p99_ms": float("inf"), "verdict": "over",
         "error": "torch 2.15.0+cu132 on aarch64 crashes with SIGILL at threads=2"},
    ]
    out = RT._choose_threads(rows)
    assert out["chosen"] == 1                      # the refused setting is never chosen
    assert "NO setting fits" in out["note"] and "safe" not in out["note"]

    fits = [{"threads": 1, "p50_ms": 15.0, "p99_ms": 18.0, "verdict": "fits"}]
    assert "NO safe setting" in RT._choose_threads(fits)["note"]


def test_threads_sweep_skips_aarch64_cu_multi_thread_without_sigill(monkeypatch, tmp_path):
    """threads>=2 on aarch64 +cu must be refused before set_num_threads (SIGILL)."""
    from controller import check_torch_threads

    calls = []

    def fake_check(threads, torch_version=None, machine=None):
        check_torch_threads(threads, torch_version="2.15.0+cu132", machine="aarch64")

    def fake_pi_check(policies, iters=2000, load_sim="auto", deploy=None, threads=1, **_):
        calls.append(int(threads))
        fake_check(int(threads))
        return [{
            "policy": str(policies[0]), "threads": int(threads),
            "p50_ms": 5.0, "p99_ms": 6.0, "verdict": "safe",
            "policy_sha256": "a" * 64,
        }]

    monkeypatch.setattr("controller.check_torch_threads", fake_check)
    monkeypatch.setattr(RT, "pi_check", fake_pi_check)
    monkeypatch.setattr(RT, "_policy_sha", lambda *_: "a" * 64)
    monkeypatch.setattr(RT, "_deploy_sha", lambda *_: "b" * 64)

    with pytest.raises(ValueError, match="SIGILL"):
        fake_check(2)

    out = RT.threads_sweep([POLICY], thread_list=(1, 2, 4), iters=10, load_sim="off", out_dir=tmp_path)
    assert calls == [1]
    assert out["chosen"] == 1
    assert [r["threads"] for r in out["rows"]] == [1, 2, 4]
    assert out["rows"][1]["verdict"] == "over" and "SIGILL" in out["rows"][1]["error"]
    assert out["rows"][2]["verdict"] == "over"


def test_threads_report_freshness_fields(tmp_path):
    from datetime import datetime, timezone, timedelta
    rep = {
        "policy_sha256": "abc", "deploy_sha": "dep1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "chosen": 1, "rows": [],
    }
    p = tmp_path / "t_threads.json"
    p.write_text(json.dumps(rep))
    assert RT.report_is_fresh(p, "abc", "dep1", max_age_h=24)
    assert not RT.report_is_fresh(p, "other", "dep1", max_age_h=24)
    rep["created_at"] = (datetime.now(timezone.utc) - timedelta(hours=25)).isoformat()
    p.write_text(json.dumps(rep))
    assert not RT.report_is_fresh(p, "abc", "dep1", max_age_h=24)
