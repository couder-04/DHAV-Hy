"""Task 8: hil.py list / factors / bench dry-run (+ local Pi smoke)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HIL = Path(__file__).resolve().parents[1]
XT = HIL.parents[1]
POLICY = str(XT / "dark" / "submission" / "final.pt")
PY = sys.executable


def _hil(*args, timeout=120):
    return subprocess.run([PY, str(HIL / "hil.py"), *args], capture_output=True, text=True, timeout=timeout)


def test_list_shows_counts():
    r = _hil("list")
    assert r.returncode == 0 and "everything  222" in r.stdout and "ladder  214" in r.stdout
    assert "stage1_smoke  7" in r.stdout and "full  21" in r.stdout
    assert "65 stress cases" in r.stdout and "48 removed" in r.stdout


def test_list_names_what_was_removed_and_the_limits():
    r = _hil("list", "--removed")
    assert r.returncode == 0 and "REMOVED from the catalog (48)" in r.stdout and "duplicate of" in r.stdout
    lim = _hil("list", "--limits")
    assert lim.returncode == 0 and "payload_kg" in lim.stdout and "wheel_no_load_hi" in lim.stdout
    assert "delay_ms                  30" in lim.stdout


def test_factors_shows_values_refusals_and_latency_labels():
    r = _hil("factors", "--world", "envsuite", "--realism", "eval", "--without", "tilt_bias_deg", "--with", "act_lag_ms=15")
    assert r.returncode == 0
    assert "act_lag_ms  15.0 ms  MODEL" in r.stdout and "pi_compute_ms  measured  REAL" in r.stdout
    assert "tilt_bias_deg: not modelled in the envsuite world" in r.stdout
    bad = _hil("factors", "--world", "envsuite", "--with", "tilt_bias_deg=1")
    assert bad.returncode == 2 and "gravity_bias" in bad.stderr


def test_bench_dry_run_lists_jobs_and_time(tmp_path):
    r = _hil("bench", "--policy", POLICY, "--suite", "full", "--gate", "off", "--dry-run",
             "--out", str(tmp_path))
    assert r.returncode == 0 and "105 runs" in r.stdout and "wall" in r.stdout
    jobs = sorted((tmp_path).glob("*_jobs/*.json"))
    # out is a directory; jobs land in <out>_jobs next to it — also accept nested
    if not jobs:
        jobs = sorted(Path(str(tmp_path) + "_jobs").glob("*.json"))
    assert len(jobs) == 105 and json.loads(jobs[0].read_text())["case"]["backend"] == "drive"
    assert "execution" in json.loads(jobs[0].read_text())


def _shard_job_ids(tmp_path):
    jobs = sorted(tmp_path.glob("*_jobs/*.json"))
    if not jobs:
        jobs = sorted(Path(str(tmp_path) + "_jobs").glob("*.json"))
    return {json.loads(p.read_text())["case"]["id"] + f"|{json.loads(p.read_text())['seed']}" for p in jobs}


def test_bench_shard_partitions_suite_disjointly(tmp_path):
    full = _hil("bench", "--policy", POLICY, "--suite", "full", "--gate", "off", "--dry-run",
                "--out", str(tmp_path / "all"))
    assert full.returncode == 0 and "105 runs" in full.stdout
    all_ids = _shard_job_ids(tmp_path / "all")
    assert len(all_ids) == 105

    seen: set[str] = set()
    for k in range(3):
        r = _hil("bench", "--policy", POLICY, "--suite", "full", "--gate", "off", "--dry-run",
                 "--shard", f"{k}/3", "--out", str(tmp_path / f"s{k}"))
        assert r.returncode == 0 and f"shard {k}/3" in r.stdout
        ids = _shard_job_ids(tmp_path / f"s{k}")
        assert ids and not (ids & seen)        # disjoint lanes
        seen |= ids
    assert seen == all_ids                     # together they cover the whole ladder


def test_bench_shard_rejects_bad_spec(tmp_path):
    bad = _hil("bench", "--policy", POLICY, "--suite", "full", "--gate", "off", "--dry-run",
               "--shard", "3/3", "--out", str(tmp_path))
    assert bad.returncode == 2 and "0<=k<n" in bad.stderr
    worse = _hil("bench", "--policy", POLICY, "--suite", "full", "--gate", "off", "--dry-run",
                 "--shard", "oops", "--out", str(tmp_path))
    assert worse.returncode == 2 and "k/n" in worse.stderr


def test_bench_runs_two_cases_against_local_pi(local_pi, tmp_path):
    sp, tp = local_pi
    r = _hil(
        "bench", "--policy", POLICY, "--suite", "quick", "--seeds", "0", "--limit", "2", "--clock", "sim",
        "--pi", "127.0.0.1", "--sensor-port", str(sp), "--target-port", str(tp), "--out", str(tmp_path),
        "--gate", "off",
        timeout=900,
    )
    # 0 PASS, 1 FAIL, 3 RERUN NEEDED: the exit code is the verdict, and this old policy may fail its cases
    assert r.returncode in (0, 1, 3), r.stdout[-3000:] + r.stderr[-3000:]
    reps = list(tmp_path.glob("*.json")) + list(tmp_path.glob("**/*.json"))
    reps = [p for p in reps if "jobs" not in str(p) and "timing" not in p.name]
    assert reps, r.stdout[-2000:]
    rep = json.loads(reps[0].read_text())
    assert len(rep["runs"]) == 2 and rep["verdict"] in ("PASS", "FAIL", "RERUN NEEDED")
    assert r.returncode == {"PASS": 0, "FAIL": 1, "RERUN NEEDED": 3}[rep["verdict"]]
    for run in rep["runs"].values():           # each scored run carries the checks the audit added
        row = run.get("scored", run)
        assert row["status"] in ("PASS", "FAIL") and "longest_s" in row["torque_dwell"]
        assert 20.0 < row["mass_kg"] < 26.0     # the robot, not the robot + the switched-off 10 kg box
    mds = list(tmp_path.glob("*.md")) + list(tmp_path.glob("**/*.md"))
    assert mds
    md = mds[0].read_text()
    assert "REAL" in md and "MODEL" in md and "RIG" in md and "RIG reached the robot" in md


def _jobs(out):
    return [json.loads(p.read_text()) for p in sorted(Path(out).glob("*_jobs/*.json"))]


def test_stress_runs_need_allow_stress(tmp_path):
    """Nothing the real robot cannot meet is scored unless it is asked for by name."""
    r = _hil("bench", "--policy", POLICY, "--suite", "stress", "--gate", "off", "--dry-run", "--out", str(tmp_path / "a"))
    assert r.returncode == 2 and "--allow-stress" in r.stdout + r.stderr
    ok = _hil("bench", "--policy", POLICY, "--suite", "stress", "--seeds", "0", "--gate", "off", "--dry-run",
              "--allow-stress", "--out", str(tmp_path / "b"))
    assert ok.returncode == 0 and "56 runs" in ok.stdout
    assert all(j["stress"] for j in _jobs(tmp_path / "b"))


def test_a_factor_value_outside_the_limits_is_refused(tmp_path):
    args = ("bench", "--policy", POLICY, "--suite", "stage1_smoke", "--seeds", "0", "--gate", "off", "--dry-run",
            "--with", "act_lag_ms=45")
    bad = _hil(*args, "--out", str(tmp_path / "a"))
    assert bad.returncode == 2 and "act_lag_ms=45" in bad.stdout + bad.stderr
    ok = _hil(*args, "--allow-stress", "--out", str(tmp_path / "b"))
    assert ok.returncode == 0
    assert all("above 30 ms" in " ".join(j["stress"]) for j in _jobs(tmp_path / "b"))


def test_batch_and_set_put_factor_sets_in_the_jobs(tmp_path):
    base = ("bench", "--policy", POLICY, "--suite", "stage1_smoke", "--seeds", "0", "--gate", "off", "--dry-run")
    r = _hil(*base, "--batch", "stage", "--out", str(tmp_path / "b"))
    assert r.returncode == 0 and "70 runs" in r.stdout and "factor sets=10" in r.stdout
    jobs = _jobs(tmp_path / "b")
    assert len({j["set_id"] for j in jobs}) == 10 and not any(j["stress"] for j in jobs)
    one = _hil(*base, "--set", "7", "--out", str(tmp_path / "s"))
    assert one.returncode == 0 and "7 runs" in one.stdout
    assert {j["set_id"] for j in _jobs(tmp_path / "s")} == {7}


def test_g6_delay_is_a_model_fixed_delay(tmp_path):
    r = _hil("bench", "--policy", POLICY, "--suite", "g6-S", "--seeds", "0", "--limit", "1", "--gate", "off",
             "--dry-run", "--out", str(tmp_path))
    assert r.returncode == 0
    link = _jobs(tmp_path)[0]["link"]
    assert link["delay_from"] == "fixed" and link["fixed_delay_ms"] > 0


def _lane_report(d, shard, runs):
    d.mkdir(parents=True)
    rows = {k: {"scored": {"id": k, "pass": True, "status": "PASS", "rig_fault": False, "rig_applied": False,
                           "stairs": False, "latency": {}}, "kind": "fixed"} for k in runs}
    (d / "report.json").write_text(json.dumps({"verdict": "PASS", "readiness": {}, "detail": {},
                                               "meta": {"suite": "stage1_smoke", "seeds": [0], "shard": shard},
                                               "unresolved_rig_faults": 0, "runs": rows}))


def test_merge_refuses_a_missing_lane(tmp_path):
    """Three Pis, one bench: a merged verdict over two of three lanes is not the bench."""
    _lane_report(tmp_path / "laneA", "0/3", ["a0", "a1"])
    _lane_report(tmp_path / "laneB", "1/3", ["b0"])
    r = _hil("merge", str(tmp_path / "laneA"), str(tmp_path / "laneB"), "--out", str(tmp_path / "m"))
    assert r.returncode == 2 and "shard(s) [2] of 3 are missing" in r.stderr
    assert not (tmp_path / "m" / "report.json").exists()
    part = _hil("merge", str(tmp_path / "laneA"), str(tmp_path / "laneB"), "--partial", "--out", str(tmp_path / "m"))
    rep = json.loads((tmp_path / "m" / "report.json").read_text())
    # what is there is merged, but two lanes of three cannot be a PASS
    assert part.returncode == 3 and rep["verdict"] == "RERUN NEEDED" and len(rep["runs"]) == 3
    assert rep["detail"]["missing_shards"] == [2] and rep["detail"]["partial"] is True
    assert "PARTIAL — lane(s) [2]" in (tmp_path / "m" / "report.md").read_text()
