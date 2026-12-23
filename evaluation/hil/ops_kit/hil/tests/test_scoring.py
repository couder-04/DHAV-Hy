"""Task 7: scoring, Wilson verdict, latency line."""
from __future__ import annotations

import sys
from pathlib import Path

HIL = Path(__file__).resolve().parents[1]
if str(HIL) not in sys.path:
    sys.path.insert(0, str(HIL))

import scoring as SC  # noqa: E402


def _row(ok, rig_fault=False, rig_applied=False, stairs=False):
    return {"pass": ok, "rig_fault": rig_fault, "rig_applied": rig_applied, "stairs": stairs}


def test_rig_faults_excluded_rerun_only_after_threshold_or_unresolved():
    # Single fault after successful per-job recovery path → excluded, not auto RERUN of whole bench
    rows = [_row(True)] * 9 + [_row(False, rig_fault=True)]
    v, d = SC.verdict(rows, [], unresolved_rig_faults=0)
    assert d["fixed_rate"] == 1.0 and d["excluded"] == 1 and v == "PASS"
    v2, _ = SC.verdict(rows, [], unresolved_rig_faults=1)
    assert v2 == "RERUN NEEDED"


def test_pass_needs_fixed_and_random_bounds():
    fixed = [_row(True)] * 19 + [_row(False)]
    assert SC.verdict(fixed, [])[0] == "PASS"
    # N=10 < 16 → random half informational; fixed PASS still PASS
    rand_small = [_row(True)] * 8 + [_row(False)] * 2
    assert SC.verdict(fixed, rand_small)[0] == "PASS"
    # N=16 all pass → Wilson lo = 16/19.84 ≈ 0.806 ≥ 0.8 → PASS
    rand_ok = [_row(True)] * 16
    assert SC.verdict(fixed, rand_ok)[0] == "PASS"
    # N=16 with enough fails that Wilson lo < 0.8 → FAIL
    rand_bad = [_row(True)] * 12 + [_row(False)] * 4
    assert SC.verdict(fixed, rand_bad)[0] == "FAIL"


def test_stairs_do_not_count_toward_fixed_rate():
    rows = [_row(True)] * 9 + [_row(False, stairs=True)]
    assert SC.verdict(rows, [])[1]["fixed_rate"] == 1.0


def test_latency_line_shape():
    t = {
        "latency": {
            "applied_mean_ms": 10.4,
            "mean_ms": {"pi_compute": 5.5, "pi_io": 0.6, "model": 4.3, "rig": 0.0},
            "model_parts_ms": {"can": 2.0, "motor_frame": 2.3},
            "rig_free": True,
            "rig_p99_ms": 3.2,
            "slow_ticks": {"pi": 3, "rig": 0},
            "dropped": 0,
        }
    }
    s = SC.latency_line(t)
    assert s.startswith(
        "applied mean 10.4 ms = REAL 6.1 (compute 5.5 + Pi I/O 0.6) + MODEL 4.3 "
        "(CAN 2.0 + motor frame 2.3) + RIG 0.0"
    )
    assert "measured, not applied" in s and "Slow ticks 3 (Pi compute 3, rig 0); dropped 0." in s


def test_om_adapter_from_drive_npz():
    """P0: map drive-world HIL npz → score_case-compatible fields without metrics.json."""
    import numpy as np

    # Minimal synthetic log: col layout matches battery / gate_s2r
    n = 50
    L = np.zeros((n, 50), dtype=float)
    L[:, 0] = np.arange(n) * 0.02
    L[:, 2] = np.linspace(0, 5, n)  # x
    L[:, 8] = 3.0  # vx
    # fell at the end
    L[-5:, 1] = 1.0
    row = SC.om_row_from_log(L, cmd=(3.0, 0.0, 0.0), name="synth", selfcol_steps=0, min_clearance_m=0.05)
    assert row["fell"] is True
    assert row["ok"] is True
    assert SC.om_verdict(row) == "FALL"
    row2 = SC.om_row_from_log(L[:-5], cmd=(3.0, 0.0, 0.0), name="ok", selfcol_steps=2, min_clearance_m=0.01)
    assert SC.om_verdict(row2) == "SELF-CONTACT"
    row3 = SC.om_row_from_log(L[:-5], cmd=(3.0, 0.0, 0.0), name="near", selfcol_steps=0, min_clearance_m=0.01)
    assert SC.om_verdict(row3) == "NEAR-MISS"


def test_score_run_marks_missing_npz_as_error():
    from types import SimpleNamespace

    case = SimpleNamespace(id="std/hold_5", scorer="bench_std", spec={"kind": "hold"})
    r = SC.score_run(case, None, {"run_rc": 1})
    assert r["status"] == "ERROR"
    assert r["reason"] == "missing_npz"
