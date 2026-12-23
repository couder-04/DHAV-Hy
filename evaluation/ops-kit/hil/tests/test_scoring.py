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


# ---------------------------------------------------------------- what a scored row means (5 Dec audit)
def _drive_npz(tmp_path, selfcol_rows=()):
    """A drive-world log that stays in its lane and never falls; selfcol_rows are rows with a self-contact."""
    import numpy as np

    n = 100
    L = np.zeros((n, 62), dtype=float)
    L[:, 0] = np.arange(n) * 0.02
    sc = np.zeros((n, 2))
    for k in selfcol_rows:
        sc[k] = (3, 120.0)
    p = tmp_path / "run.npz"
    np.savez(p, log=L, mass=32.9, track=0, s2r="{}", selfcol=sc, selfcol_pairs="{}")
    return p


def _bench_case():
    from types import SimpleNamespace

    return SimpleNamespace(id="std/hold_5", scorer="bench_std", spec={"kind": "hold", "track": 0})


def _fake_bench(monkeypatch, checks, seen=None):
    """bench_std.score replaced by a fixed answer; its self-collision rule is the real one."""
    import sys as _sys

    _sys.path.insert(0, str(SC.ROOT / "sim2real_bench"))
    import bench_std as B

    def score(L, spec, s2r_json, mass):
        if seen is not None:
            seen["mass"] = mass
        return {"pass": all(c[1] for c in checks), "checks": list(checks)}

    monkeypatch.setattr(B, "score", score)


def test_a_failed_check_is_not_reported_as_self_collision(tmp_path, monkeypatch):
    """check_self_collision redoes metrics["pass"] over every check; a lane exit must not read as a contact."""
    _fake_bench(monkeypatch, [("lane", False, "left the lane")])
    r = SC.score_run(_bench_case(), _drive_npz(tmp_path), {"valid": True})
    assert r["status"] == "FAIL" and r["selfcol"] is False
    assert "self_collision" not in r["reason"] and "bench_fail" in r["reason"]
    assert r["metrics"]["self_collided"] is False


def test_a_real_self_collision_fails_the_run(tmp_path, monkeypatch):
    _fake_bench(monkeypatch, [("lane", True, "")])
    r = SC.score_run(_bench_case(), _drive_npz(tmp_path, selfcol_rows=(40,)), {"valid": True})
    assert r["status"] == "FAIL" and r["selfcol"] is True and "self_collision" in r["reason"]


def test_cost_of_transport_uses_the_mass_the_robot_had(tmp_path, monkeypatch):
    """The npz mass is fixed when the model is built (it counts the payload box when the box is off)."""
    seen = {}
    _fake_bench(monkeypatch, [("lane", True, "")], seen)
    r = SC.score_run(_bench_case(), _drive_npz(tmp_path), {"mass_kg": 22.9})
    assert seen["mass"] == 22.9 and r["mass_kg"] == 22.9 and r["pass"] is True
    SC.score_run(_bench_case(), _drive_npz(tmp_path), {})
    assert seen["mass"] == 32.9                       # a log from before 5 Dec: the only number there is


def test_torque_dwell_fails_a_drive_run_and_says_when_it_was_not_measured(tmp_path, monkeypatch):
    _fake_bench(monkeypatch, [("lane", True, "")])
    dwell = {"longest_s": 0.4, "joint": "FL_calf_joint", "group": "calf", "frac": 0.8, "fail": True}
    r = SC.score_run(_bench_case(), _drive_npz(tmp_path), {"torque_dwell": dwell})
    assert r["pass"] is False and r["pass_std2"] is True
    assert "torque_dwell(calf/FL_calf_joint,0.4s)" in r["reason"]
    r = SC.score_run(_bench_case(), _drive_npz(tmp_path), {})
    assert r["pass"] is True and r["torque_dwell"]["measured"] is False


def test_official_keeps_the_package_verdict_when_torque_dwells():
    from types import SimpleNamespace

    case = SimpleNamespace(id="ob/flat", scorer="official", spec={})
    dwell = {"longest_s": 0.4, "joint": "FL_calf_joint", "group": "calf", "frac": 0.8, "fail": True}
    r = SC.score_run(case, None, {"result": {"passed": True, "fell": False}, "torque_dwell": dwell})
    assert r["pass"] is True and r["torque_dwell"]["applied"] is False


def test_official_without_a_result_is_an_error_not_a_fail():
    from types import SimpleNamespace

    r = SC.score_run(SimpleNamespace(id="ob/flat", scorer="official", spec={}), None, {"error": "ImportError: x"})
    assert r["status"] == "ERROR" and r["reason"] == "missing_result"


def test_envsuite_row_follows_the_suite_verdict_and_the_torque_rule():
    from types import SimpleNamespace

    case = SimpleNamespace(id="es/flat_dash", scorer="envsuite", spec={})
    world = {"termination": "completed", "progress": 0.9, "pass": True}
    assert SC.score_run(case, None, {"report": {"world": dict(world)}})["pass"] is True
    r = SC.score_run(case, None, {"report": {"world": {**world, "pass": False, "termination": "tilt"}}})
    assert r["status"] == "FAIL" and "envsuite_tilt" in r["reason"]
    dwell = {"longest_s": 0.3, "joint": "RL_thigh_joint", "group": "thigh", "frac": 0.8, "fail": True}
    r = SC.score_run(case, None, {"report": {"world": {**world, "torque_dwell": dwell}}})
    assert r["pass"] is False and r["pass_std2"] is True and "torque_dwell(thigh" in r["reason"]
    r = SC.score_run(case, None, {})
    assert r["status"] == "ERROR" and r["reason"] == "missing_report"


def test_a_run_the_harness_could_not_score_forces_a_rerun():
    """An ERROR row is the rig's failure: out of every rate, and the verdict cannot be PASS or FAIL."""
    rows = [_row(True) for _ in range(6)]
    bad = dict(_row(False))
    bad["status"] = "ERROR"
    v, detail = SC.verdict(rows + [bad], [])
    assert v == "RERUN NEEDED" and detail["errors"] == 1 and detail["fixed_rate"] == 1.0


def test_a_commanded_standstill_is_judged_by_creep(tmp_path, monkeypatch):
    """bench_std's hold rule at 0 m/s is "never below 0.0 m/s": 1 mm/s backwards failed, any roll forward passed."""
    import sys as _sys

    import numpy as np

    _sys.path.insert(0, str(SC.ROOT / "sim2real_bench"))
    import bench_std as B

    case_spec = {"kind": "hold", "track": 0, "v": 0.0, "t_cmd": 0.0}

    def run(vx):
        n = 600                                             # 12 s
        L = np.zeros((n, 62))
        L[:, 0] = np.arange(n) * 0.02
        L[:, 8] = vx
        res = {"pass": False, "checks": [("no fall", True, ""), ("no low-speed dwell", False, "below 0.0 m/s")]}
        SC._stand_check(B, res, L, case_spec, 0)
        return res

    still = run(-0.001)                                     # 12 mm in 12 s: standing
    assert still["pass"] is True and still["standstill_creep_m"] == 0.012
    assert [c[0] for c in still["checks"]] == ["no fall", "holds position"]
    rolling = run(+0.05)                                    # 0.6 m downhill or uphill: not holding
    assert rolling["pass"] is False and rolling["standstill_creep_m"] == 0.6
