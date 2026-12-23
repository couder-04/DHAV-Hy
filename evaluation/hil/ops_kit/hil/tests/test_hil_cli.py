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
    assert r.returncode == 0 and "everything  260" in r.stdout and "ladder  250" in r.stdout
    assert "stage1_smoke  8" in r.stdout and "full  23" in r.stdout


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
    assert r.returncode == 0 and "115 runs" in r.stdout and "wall" in r.stdout
    jobs = sorted((tmp_path).glob("*_jobs/*.json"))
    # out is a directory; jobs land in <out>_jobs next to it — also accept nested
    if not jobs:
        jobs = sorted(Path(str(tmp_path) + "_jobs").glob("*.json"))
    assert len(jobs) == 115 and json.loads(jobs[0].read_text())["case"]["backend"] == "drive"
    assert "execution" in json.loads(jobs[0].read_text())


def test_bench_runs_two_cases_against_local_pi(local_pi, tmp_path):
    sp, tp = local_pi
    r = _hil(
        "bench", "--policy", POLICY, "--suite", "quick", "--seeds", "0", "--limit", "2", "--clock", "sim",
        "--pi", "127.0.0.1", "--sensor-port", str(sp), "--target-port", str(tp), "--out", str(tmp_path),
        "--gate", "off",
        timeout=900,
    )
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    reps = list(tmp_path.glob("*.json")) + list(tmp_path.glob("**/*.json"))
    reps = [p for p in reps if "jobs" not in str(p) and "timing" not in p.name]
    assert reps, r.stdout[-2000:]
    rep = json.loads(reps[0].read_text())
    assert len(rep["runs"]) == 2 and rep["verdict"] in ("PASS", "FAIL", "RERUN NEEDED")
    mds = list(tmp_path.glob("*.md")) + list(tmp_path.glob("**/*.md"))
    assert mds
    md = mds[0].read_text()
    assert "REAL" in md and "MODEL" in md and "RIG" in md and "RIG reached the robot" in md
