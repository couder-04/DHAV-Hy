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
