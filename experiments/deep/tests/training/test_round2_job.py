"""The round 2 node job on CPU: smoke, the shared queue, collection stub, fill items, reports.

usage: python -m tests.training.test_round2_job <scratch dir>
"""

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

from deep.jobs.round2 import fill, pairing, reports
from deep.jobs.round2.__main__ import parse, settings_from
from deep.jobs.round2.gpu_pool import GpuPool, RunTask
from deep.jobs.round2.job import Round2Job, merged
from deep.jobs.round2.long_run import gain_block_rows, state_norm_rows
from deep.jobs.round2.settings import CollectionSettings, FillSettings, JobSettings, SmokeSettings
from tests.training.test_trainer import FEAT, GUESSES

COLLECTOR_STUB = """
import json, sys
from pathlib import Path
arguments = dict(zip(sys.argv[1::2], sys.argv[2::2]))
out = Path(arguments["--out"]); out.mkdir(parents=True, exist_ok=True)
episodes = [{"key": index} for index in range(int(arguments["--episodes"]))]
(out / "part_000_000.json").write_text(json.dumps({"episodes": episodes}))
"""
DRY_OVERRIDES = {
    "guesses": GUESSES,
    "features": FEAT,
    "train": {"updates": 4, "log_every": 2, "fit_subset": 4, "ckpt_every_s": 1e9},
}
DRY_RUNS = ("tcn_store_base_s0", "tcn_store_W1_s0")


def dry_settings(out: Path) -> JobSettings:
    """Return job settings for a CPU dry run on the synthetic pack."""
    from tests.data import test_s2data  # noqa: PLC0415

    fixture = test_s2data.build(out / "pack_fixture")
    stub = out / "collector_stub.py"
    stub.write_text(COLLECTOR_STUB)
    # The host RAM share must not decide whether the dry job starts its fill runs (laptops with a
    # full desktop sit near the 0.85 production ceiling): lift the ceiling for this test only.
    collection = CollectionSettings(
        (sys.executable, str(stub)), out / "collect", 3, 6, ram_ceiling_share=1.0
    )
    return JobSettings(
        pack=Path(fixture["pack"]),
        split=Path(fixture["split"]),
        out=out / "job",
        devices=("cpu",),
        cpu_count=8,
        walltime_end_s=time.time() + 6 * 3600,
        python=sys.executable,
        smoke=SmokeSettings(4, 2, 2),
        collection=collection,
        fill=FillSettings(("lru_6x", "long_run_stress")),
        is_dry=True,
        run_names=DRY_RUNS,
        config_overrides=DRY_OVERRIDES,
        report_workers=1,
    )


def test_dry_job(out: Path) -> None:
    """The whole job ends: both main runs, collection target, fill runs, per-run reports."""
    settings = dry_settings(out)
    settings.out.mkdir(parents=True, exist_ok=True)
    assert Round2Job(settings).run() == 0
    summary = json.loads((settings.out / "report" / "job_summary.json").read_text())
    status = summary["status"]
    for name in DRY_RUNS:
        assert status[name]["exit_code"] == 0, status
        assert (settings.out / "runs" / name / "val_score_stitched_pred.npz").exists()
    assert all(status[f"lru_base6x_s{seed}"]["exit_code"] == 0 for seed in range(3)), status
    assert all(status[f"long60_{name}"]["exit_code"] == 0 for name in DRY_RUNS), status
    assert (settings.out / "fill_long_run" / DRY_RUNS[0] / "long_run_state_norm.csv").exists()
    assert summary["reports"][f"run:{DRY_RUNS[0]}"] == 0, summary["reports"]
    packing = json.loads((settings.out / "smoke" / "packing.json").read_text())
    assert packing["tcn_store"]["alone_updates_per_s"] > 0
    collected = [json.loads(line) for line in (out / "collect" / "collection.jsonl").open()]
    assert collected[-1]["total_episodes"] >= 6
    stages = [json.loads(line) for line in (settings.out / "stages.jsonl").open()]
    assert any(record["stage"] == "job" and record["event"] == "done" for record in stages)


def test_queue_and_shares(out: Path) -> None:
    """A GPU takes runs while its free share fits; the most free device is chosen."""
    settings = JobSettings(out, out, out, ("cuda:0", "cuda:1"), 8, 0.0, sys.executable)
    pool = GpuPool(settings)
    half = RunTask("a", {}, out / "a", gpu_share=0.5)
    assert pool.device_for(half) == "cuda:0"
    assert pool.free_share("cuda:1") == 1.0


def test_pairs_and_fill_names(_out: Path) -> None:
    """Switches pair with their own base; fill names are unique and marked by item."""
    names = ["tcn_store_base_s0", "tcn_store_W1_s0", "lru_W1_s1", "attn_full_K5_s0"]
    assert reports.pair_arguments(names) == ["--pair", "tcn_store_W1=tcn_store_base"]
    planner = fill.FillPlanner(("other_arms", "lru_6x"), Path("runs"), {})
    names = [config["name"] for _, config in planner.static_tasks()]
    assert len(names) == len(set(names)) == 12 and "lru_base6x_s2" in names
    assert planner.static_tasks() == []
    template = {"name": "tcn_W5a_s0", "arch": "tcn", "train": {"seed": 0, "updates": 9}}
    planner = fill.FillPlanner(
        ("extra_seeds",),
        Path("runs"),
        {"tcn_W5a_s0": template, "tcn_base_s0": {**template, "name": "tcn_base_s0"}},
    )
    extra = [config["name"] for _, config in planner.extra_seed_tasks(["tcn_W5a"])]
    assert extra == ["tcn_W5a_s3", "tcn_W5a_s4", "tcn_base_s3", "tcn_base_s4"]
    assert pairing.arms_without_clear_win(Path("/nonexistent")) == []


def test_long_run_tables(_out: Path) -> None:
    """State norm per second and gain per 12 s block on a hand case."""
    import numpy as np  # noqa: PLC0415

    times_s = np.array([0.2, 0.7, 1.5, 13.0])
    rows = state_norm_rows(times_s, np.array([1.0, 3.0, 5.0, 7.0]))
    assert [(row["second"], row["n"], row["mean"]) for row in rows] == [
        (0, 2, 2.0),
        (1, 1, 5.0),
        (13, 1, 7.0),
    ]
    predictions = {
        "Y": np.array([[0.0], [0.0], [0.0], [0.0]]),
        "mu": np.zeros((4, 1)),
        "sigma": np.full((4, 1), 0.5),
        "p": np.zeros((4, 0)),
    }
    prior = dict(
        guesses=["vx"],
        gauss=[0],
        bern=[],
        mean=np.array([0.0]),
        sd=np.array([1.0]),
        base=np.array([]),
    )
    gains = gain_block_rows(predictions, prior, times_s)
    assert [row["block"] for row in gains] == ["0-12", "12-24"]
    assert abs(gains[0]["gain"] - np.log(0.5)) < 1e-12


def test_cli_and_overrides(out: Path) -> None:
    """The CLI builds the settings; collection is off without its inputs; overrides merge."""
    arguments = parse(
        [
            "--pack",
            str(out),
            "--split",
            str(out / "s.json"),
            "--out",
            str(out / "o"),
            "--ram-ceiling",
            "0.95",
        ]
    )
    settings = settings_from(arguments)
    assert (
        settings.collection.command_prefix == () and settings.collection.ram_ceiling_share == 0.95
    )
    assert settings.devices == ("cuda:0", "cuda:1")
    config = {"name": "x", "train": {"seed": 1, "updates": 5}}
    assert merged(config, {"train": {"updates": 2}})["train"] == {"seed": 1, "updates": 2}


def test_report_job_helpers(out: Path) -> None:
    """Only finished runs get a report; long-run tables merge with a run column."""
    from deep.jobs.round2 import report_job  # noqa: PLC0415

    for name, status in (("a_s0", "done"), ("b_s0", "running")):
        (out / "runs" / name).mkdir(parents=True, exist_ok=True)
        (out / "runs" / name / "DONE.json").write_text(json.dumps({"status": status}))
        (out / "fill_long_run" / name).mkdir(parents=True, exist_ok=True)
        (out / "fill_long_run" / name / "long_run_state_norm.csv").write_text("second,n\n0,5\n")
    assert [path.name for path in report_job.finished_runs(out / "runs")] == ["a_s0"]
    counts = report_job.merge_long_run_tables(out)
    assert counts == {"long_run_state_norm.csv": 2, "long_run_gain_blocks.csv": 0}
    merged = (out / "report" / "job" / "long_run_state_norm.csv").read_text().splitlines()
    assert merged == ["run,second,n", "a_s0,0,5", "b_s0,0,5"]


CHECKS = (
    test_report_job_helpers,
    test_queue_and_shares,
    test_pairs_and_fill_names,
    test_long_run_tables,
    test_cli_and_overrides,
    test_dry_job,
)


def run(out: Path) -> list[tuple[str, str, str]]:
    """Return every check in the shared suite's result format."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for check in CHECKS:
        try:
            check(out / check.__name__)
            results.append((check.__name__, "pass", ""))
        except Exception:
            results.append((check.__name__, "FAIL", traceback.format_exc()))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    checks = run(parser.parse_args().out)
    for name, status, note in checks:
        print(f"[{status}] {name}" + (f"\n{note}" if note else ""))
    raise SystemExit(any(status == "FAIL" for _, status, _ in checks))
