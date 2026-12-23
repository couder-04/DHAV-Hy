"""The round 4 node chain and the old-data plan on CPU (dry jobs, stub collector, stub S4 smoke).

usage: python -m tests.training.test_round4_chain <scratch dir>
"""

import json
import os
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path

from deep.experiments import round4
from deep.experiments.round4_old_data import OldDataOptions, old_data_configs
from deep.jobs.round3.ram_probe import has_trained
from deep.jobs.round4_chain.chain import ChainJob
from deep.jobs.round4_chain.data_steps import (
    CollectionLine,
    check_collection_plan,
    read_collection_plan,
)
from deep.jobs.round4_chain.settings import ChainSettings, SideGpuWork
from tests.data import test_s2data

REPO_ROOT = Path(__file__).resolve().parents[2]
FAMILY_WITH_ROOM = {"drvA": "f1", "drvB": "f1", "drvC": "f1", "drvD": "f2"}
VALUES = dict(
    reference_updates=4,
    drop_min_height_m=0.05,
    push_min_impulse_n_s=10.0,
    grip_lower_bound_tau=0.1,
    event_tick_weight=3.0,
)
COLLECTOR_STUB = """
import sys
from pathlib import Path
from tests.data import test_s2data
arguments = dict(zip(sys.argv[1::2], sys.argv[2::2]))
test_s2data.write_folder(Path(arguments["--out"]), 0, int(arguments["--seed"]) % 100_000)
"""
SMOKE_STUB = 'mkdir -p "$1" && echo smoke > "$1/ran.txt"\n'


def test_controlled_collection_plan():
    """Require the D68 quotas and reuse them with the same budget for D107."""
    shares = dict.fromkeys(("grip", "motor", "slope", "payload", "delays"), 0.5)
    options = ("--guaranteed-axis-shares", json.dumps(shares), "--budget", "16")
    base = CollectionLine("S2-1", 2, (*options, "--matched-grip-pairs", "1"), 1)
    extra = CollectionLine("S2-6", 2, options, 2)
    validation = CollectionLine("C4", 2, (), 3)
    check_collection_plan([base, extra, validation])
    try:
        check_collection_plan(
            [base, replace(extra, collector_arguments=(*options[:-1], "8")), validation]
        )
    except ValueError as error:
        assert "S2-6 must use" in str(error)
    else:
        raise AssertionError("mismatched cohort budget accepted")


def test_plan_seeds_above_round3(out: Path):
    """Plan lines draw worlds above every round-3 batch seed (300,000-1,750,000)."""
    out.mkdir(parents=True, exist_ok=True)
    plan = out / "seed_plan.txt"
    plan.write_text("C4 2 --drivers a\nS2-1 2 --drivers a\nS2-6 2 --drivers a\n")
    lines = read_collection_plan(plan)
    assert min(line.first_seed for line in lines) > 1_750_000
    assert len({line.first_seed for line in lines}) == 3


def test_missing_s4_smoke(out: Path):
    """An explicitly requested S4 smoke is skipped when its script is absent."""
    out.mkdir(parents=True)
    settings = ChainSettings(
        out,
        out / "family.json",
        {},
        (),
        time.time(),
        side_gpu=SideGpuWork(s4_smoke_script=out / "missing.sh"),
    )
    saved_family = os.environ.get("GAIT_FAMILY")
    try:
        job = ChainJob(settings)
        job._start_side_gpu_work()
    finally:
        if saved_family is None:
            os.environ.pop("GAIT_FAMILY", None)
        else:
            os.environ["GAIT_FAMILY"] = saved_family
    record = json.loads(job.record_path.read_text())
    assert record["event"] == "skipped" and record["reason"] == "script absent"


def test_old_data_plan():
    """Round-3 guesses, C3 only on request, S2-2 only with offline grip labels."""
    old_values = round4.values_from(
        {
            **VALUES,
            "drop_min_height_m": None,
            "push_min_impulse_n_s": None,
            "heldout_driver_2": "x",
        },
        data_generation="old",
    )
    try:
        round4.values_from({**VALUES, "drop_min_height_m": None, "heldout_driver_2": "x"})
    except ValueError:
        pass
    else:
        raise AssertionError("new data accepted a missing C2 floor")
    plain = old_data_configs(old_values, OldDataOptions())
    names = [config["name"] for config in plain]
    assert len(names) == 12 + 4 * 3 and "r4o_N1_S2-2_s0" not in names and names[0] == "r4o_N1_s0"
    assert all("sigma_floor_fraction_only_heads" not in config["net"] for config in plain)
    assert all(config["guesses"] == list(round4.round3.GUESSES) for config in plain)
    with_labels = old_data_configs(old_values, OldDataOptions(True, True))
    grip_arm = next(config for config in with_labels if config["name"] == "r4o_N1_S2-2_s0")
    assert set(round4.GRIP_CHANGE_GUESSES) <= set(grip_arm["guesses"])
    assert all(config["net"]["sigma_floor_fraction_only_heads"] for config in with_labels)


def test_measured_after_updates(out: Path):
    """A run counts as measured only once its log reaches the configured update."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.jsonl").write_text(json.dumps({"update": 50}) + "\n")
    assert has_trained(out) and not has_trained(out, 300)
    with (out / "metrics.jsonl").open("a") as metrics:
        metrics.write(json.dumps({"update": 300}) + "\n")
    assert has_trained(out, 300)


def test_rescore_commands():
    """Each round-3 run: step 4 with the independent prior and the floor table."""
    from deep.jobs.round4_chain import rescore  # noqa: PLC0415

    arguments = rescore.parse(["--runs", "r/N3_s0", "--pack", "p", "--split", "s", "--out", "o"])
    (report,) = rescore.run_commands(Path("r/N3_s0"), arguments)
    assert report[2] == "deep.standard_report" and "--sigma-floor-diagnostic" in report
    assert report[report.index("--fit-prior") + 1] == "independent"
    assert report[report.index("--best-checkpoint") + 1] == "checkpoint/best.pt"
    assert "--delay-diagnostic" in report


def _chain_arguments(out: Path) -> list[str]:
    raw = [
        str(test_s2data.write_folder(out / "round3_raw" / f"c{i}", 0, 40 + i)[0]) for i in range(3)
    ]
    family = out / "family.json"
    family.write_text(json.dumps(FAMILY_WITH_ROOM))
    collector, smoke, plan = out / "collector_stub.py", out / "smoke.sh", out / "plan.txt"
    collector.write_text(COLLECTOR_STUB)
    smoke.write_text(SMOKE_STUB)
    plan.write_text("# name target collector args\nnew_a 20 --scripts s --drivers a\n")
    old_job = [
        "--data-generation",
        "old",
        "--runs",
        "r4o_N1_s0,r4o_N1_S2-5a_s0",
        "--speed-probe",
        "off",
    ]
    old_job += ["--unmeasured-admission", "one_per_gpu", "--measure-after-updates", "2"]
    new_job = [
        "--part",
        "data",
        "--data-source",
        "S2-1",
        "--data-generation",
        "old",
        "--runs",
        "r4o_N1_S2-1_s0",
    ]
    new_job += ["--speed-probe", "off"]
    return [
        *("--out", str(out / "chain"), "--gait-family", str(family)),
        *("--round4-values", json.dumps(VALUES), "--old-dirs", *raw, "--dry"),
        *("--walltime-end-s", str(time.time() + 3 * 3600)),
        *("--old-job-args", json.dumps(old_job), "--new-job-args", json.dumps(new_job)),
        *("--collect-plan", str(plan), "--collector-script", str(collector)),
        *("--s4-smoke-script", str(smoke), "--admitted-runs-for-side-work", "1"),
    ]


def test_dry_chain(out: Path):
    """Old-data training, side GPU work, collection, new pack and new-data training all end."""
    from deep.jobs.round4_chain.__main__ import main  # noqa: PLC0415

    os.environ["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(REPO_ROOT), os.environ.get("PYTHONPATH")))
    )
    arguments = _chain_arguments(out)
    assert main(arguments) == 0, (out / "chain" / "chain.jsonl").read_text()
    chain = out / "chain"
    records = [json.loads(line) for line in (chain / "chain.jsonl").open()]
    events = [(record["stage"], record["event"]) for record in records]
    for expected in (("old_data", "done"), ("side_gpu", "start"), ("new_data", "done")):
        assert expected in events, events
    ends = [
        record
        for record in records
        if record["event"] == "end" and record["stage"] != "side_gpu" and "exit_code" in record
    ]
    assert [record["exit_code"] for record in ends] == [0, 0], ends
    old_choice = json.loads((chain / "old_data/data/split_heldout_choice.json").read_text())
    inputs = json.loads((chain / "old_data/job/job_inputs.json").read_text())
    assert inputs["round4_values"]["heldout_driver_2"] == old_choice["second"]
    assert inputs["data_generation"] == "old" and inputs["old_data"]["has_grip_change_labels"]
    summary = json.loads((chain / "old_data/job/report_job_summary.json").read_text())
    status = {row["run"]: row["status"] for row in summary["runs"]}
    assert status == {"r4o_N1_s0": "done", "r4o_N1_S2-5a_s0": "done"}, status
    new_summary = json.loads((chain / "new_data/job/report_job_summary.json").read_text())
    assert {row["run"]: row["status"] for row in new_summary["runs"]} == {"r4o_N1_S2-1_s0": "done"}
    counts = [r for r in records if r["stage"] == "collect" and r["event"] == "end"][0]["counts"]
    assert counts["new_a"]["collected"] >= 20
    for _ in range(50):  # the smoke stub runs in the background
        if (chain / "s4_smoke" / "ran.txt").is_file():
            break
        time.sleep(0.1)
    assert (chain / "s4_smoke" / "ran.txt").is_file()


def test_data_only_chain(out: Path):
    """--data-only (CPU box, garuda): old pack, collection and new pack, but no training."""
    from deep.jobs.round4_chain.__main__ import main  # noqa: PLC0415

    os.environ["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(REPO_ROOT), os.environ.get("PYTHONPATH")))
    )
    arguments = _chain_arguments(out)
    arguments.remove("--dry")
    smoke_at = arguments.index("--s4-smoke-script")
    del arguments[smoke_at : smoke_at + 2]
    assert main([*arguments, "--data-only"]) == 0, (out / "chain" / "chain.jsonl").read_text()
    chain = out / "chain"
    events = [
        (record["stage"], record["event"])
        for record in (json.loads(line) for line in (chain / "chain.jsonl").open())
    ]
    assert ("old_data", "done") in events and ("new_data", "done") in events, events
    assert not (chain / "old_data" / "job").exists() and not (chain / "s4_smoke").exists()


def run(out: Path) -> list[tuple[str, str, str]]:
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for check, needs_dir in (
        (test_controlled_collection_plan, False),
        (test_plan_seeds_above_round3, True),
        (test_missing_s4_smoke, True),
        (test_old_data_plan, False),
        (test_measured_after_updates, True),
        (test_rescore_commands, False),
        (test_dry_chain, True),
        (test_data_only_chain, True),
    ):
        try:
            detail = check(out / check.__name__) if needs_dir else check()
            results.append((check.__name__, "pass", detail or ""))
        except Exception:
            results.append((check.__name__, "FAIL", traceback.format_exc()))
    return results


if __name__ == "__main__":
    checks = run(Path(sys.argv[1]))
    for name, status, note in checks:
        print(f"[{status}] {name}" + (f"\n{note}" if note else ""))
    raise SystemExit(any(status == "FAIL" for _, status, _ in checks))
