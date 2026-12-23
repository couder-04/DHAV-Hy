"""Round 3 job (D54/D55): configs, the step 0 gate, and a CPU dry run through step 1."""

import json
import sys
import traceback
from dataclasses import replace
from pathlib import Path

from deep.experiments import round3
from deep.jobs.round3 import gate
from deep.jobs.round3.reporting import pairing_map


def test_configs():
    assert [config["name"] for config in round3.step0_configs()] == [
        round3.STEP0_TCN,
        round3.STEP0_LRU,
    ]
    without_lru, with_lru = round3.step1_configs(False), round3.step1_configs(True)
    assert (len(without_lru), len(with_lru)) == (13, 17)
    names = [config["name"] for config in with_lru]
    assert len(set(names)) == len(names) and "N1_K1_s0" in names and "N4_K2_s0" in names
    assert len(round3.GUESSES) == 57
    assert {"fall_h05", "fall_h10", "grip_margin", "torque_headroom"} <= set(round3.GUESSES)
    n3 = next(config for config in with_lru if config["name"] == "N3_s1")
    assert n3["net"]["store_surprise_rule"] == "fixed" and n3["net"]["store_surprise_fused"]
    for config in with_lru:
        assert config["train"]["loss_clip_nats"] == 20 and config["net"]["spike_heads"] == "auto"
    assert pairing_map(["N1", "N2", "N4"]) == {"N2": "N1", "N4": "N1"}


def _fake_run(directory: Path, rows: list[dict], done: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (directory / "DONE.json").write_text(json.dumps(done))
    return directory


def test_gate_criteria(out: Path):
    good_gain = {"payload": -0.1, "stickiness": -0.2, "vx": -1.0}
    rows = [
        {"update": 50, "of": 100, "val_fit_score": -1.0, "head_gain": good_gain},
        {"update": 80, "of": 100, "val_fit_score": -1.2, "head_gain": good_gain},
        {"update": 100, "of": 100, "val_fit_score": -1.15, "head_gain": good_gain},
    ]
    done = {"best_update": 80, "best_fraction": 0.8, "stopped_early_at": None, "guesses": []}
    assert gate.evaluate_gate(_fake_run(out / "pass", rows, done)).passed
    early = dict(done, best_update=50, best_fraction=0.5, stopped_early_at=None)
    late_rows = [dict(row, val_fit_score=-1.3 if row["update"] == 50 else -1.25) for row in rows]
    assert not gate.evaluate_gate(_fake_run(out / "early", late_rows, early)).passed
    stopped = dict(early, stopped_early_at=70)
    assert gate.evaluate_gate(_fake_run(out / "stopped", late_rows, stopped)).passed
    drift = [dict(row) for row in rows]
    drift[-1]["val_fit_score"] = -1.0  # 0.2 nats above the best
    assert not gate.evaluate_gate(_fake_run(out / "drift", drift, done)).passed
    bad_gain = [dict(row, head_gain=dict(good_gain, payload=0.05)) for row in rows]
    assert not gate.evaluate_gate(_fake_run(out / "payload", bad_gain, done)).passed
    nan_rows = [dict(row) for row in rows]
    nan_rows[-1]["loss"] = float("nan")
    assert not gate.evaluate_gate(_fake_run(out / "nan", nan_rows, done)).passed


def test_dry_job_through_step1(out: Path):
    """Both gates forced to pass on the tiny pack: step 1 runs, the W2 probe, best reports."""
    from deep.jobs.round3 import __main__ as entry  # noqa: PLC0415
    from deep.jobs.round3 import job as job_module  # noqa: PLC0415
    from tests.data import test_s2data  # noqa: PLC0415

    fixture = test_s2data.build(out / "pack_fixture")
    original = job_module.evaluate_gate
    job_module.evaluate_gate = lambda run_dir: replace(original(run_dir), passed=True)
    try:
        code = entry.main(
            [
                *("--pack", str(fixture["pack"]), "--split", str(fixture["split"])),
                *("--out", str(out / "job"), "--dry", "--runs", "N1_s0,N3_s0,N1_K2_s0"),
                *("--config-overrides", json.dumps({"guesses": list(round3.GUESSES)})),
            ]
        )
    finally:
        job_module.evaluate_gate = original
    assert code == 0
    summary = json.loads((out / "job" / "report_job_summary.json").read_text())
    status = {row["run"]: row["status"] for row in summary["runs"]}
    assert status["N1_s0"] == status["N1_K2_s0"] == "done", status
    assert status["N3_s0_probe"] == "done" and status["N3_s0"] in ("done", "skipped")
    for run in ("N1_s0", "s0_tcn_store_base_s0"):
        report_dir = out / "job" / "report" / "runs" / run
        assert (report_dir / "head_gains.csv").is_file()
        assert (report_dir / "fall_scores.csv").is_file() and (
            report_dir / "fall_reliability.csv"
        ).is_file()
    best = out / "job" / "step1" / "N1_s0" / "best"
    if not best.exists():
        best = next((out / "job").glob("*/N1_s0/best"))
    assert json.loads((best / "DONE.json").read_text())["checkpoint_kind"] == "best"


def test_ram_rule(_out: Path = None):
    """At 62 GB per run and a 16 GB reserve, a 187 GB node takes 2 runs, not 6 (814208)."""
    from deep.jobs.round3 import job as job_module  # noqa: PLC0415

    original = job_module.memory_gb
    try:
        job_module.memory_gb = lambda: (187.0, 150.0)
        assert job_module.has_ram_for_run(1, is_dry=False)
        assert not job_module.has_ram_for_run(2, is_dry=False)
        job_module.memory_gb = lambda: (187.0, 30.0)  # a report holds RAM: wait
        assert not job_module.has_ram_for_run(1, is_dry=False)
        assert job_module.has_ram_for_run(9, is_dry=True)
    finally:
        job_module.memory_gb = original
    total_gb, available_gb = original()
    assert total_gb > 0 and 0 <= available_gb <= total_gb


def run(out: Path) -> list[tuple[str, str, str]]:
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for check, needs_dir in (
        (test_configs, False),
        (test_gate_criteria, True),
        (test_ram_rule, False),
        (test_dry_job_through_step1, True),
    ):
        try:
            check(out / check.__name__) if needs_dir else check()
            results.append((check.__name__, "pass", ""))
        except Exception:
            results.append((check.__name__, "FAIL", traceback.format_exc()))
    return results


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        checks = run(Path(sys.argv[1] if len(sys.argv) > 1 else scratch))
    for name, status, note in checks:
        print(f"[{status}] {name}" + (f"\n{note}" if note else ""))
    raise SystemExit(any(status == "FAIL" for _, status, _ in checks))
