"""Check trainer sidecars, run discovery and numeric reference comparison."""

import json
from pathlib import Path

from deep.standard_report.__main__ import main
from deep.standard_report.csv_diff import compare_tables
from deep.standard_report.tables_io import write_csv
from tests.standard_report.fixtures import select_row, suite_main


def check_run_tables(out_dir: Path) -> None:
    """Build run tables from JSONL, calibration, DONE and per-run report."""
    job = out_dir / "job"
    trainer = job / "task" / "run"
    trainer.mkdir(parents=True, exist_ok=True)
    (job / "task" / "DONE.json").write_text('{"task":"E1"}', encoding="utf-8")
    (trainer / "DONE.json").write_text(
        '{"name":"h1_s1","updates":2,"guesses":["payload","push_recent"]}',
        encoding="utf-8",
    )
    (trainer / "metrics.jsonl").write_text(
        '{"update":1,"head_gain":{"payload":1}}\n'
        '{"update":2,"head_gain":{"payload":-0.25}}\n'
        '{"status":"done"}\n',
        encoding="utf-8",
    )
    (trainer / "calibration.json").write_text('{"c_k":{"payload":2}}', encoding="utf-8")
    tallies = {"h1_s1": {"nll_gain": {"A": 3, "tie": 1, "B": 2}, "r2": {"A": 0, "tie": 6, "B": 0}}}
    (job / "screen_summary.json").write_text(
        json.dumps({"compare_vs_ref": tallies}), encoding="utf-8"
    )
    (trainer / "report.json").write_text(
        json.dumps({"guesses": {"push_recent": {"slices": {"all": {"nll_gain": -0.5}}}}}),
        encoding="utf-8",
    )
    output = out_dir / "tables"
    assert main([str(job), "--steps", "runs", "--out", str(output)]) == 0
    row = select_row(output / "runs.csv", run="h1_s1")
    assert (row["network"], row["seed"], row["updates"]) == ("h1", "1", "2")
    assert (row["nll_better"], row["nll_tie"], row["nll_worse"]) == ("3", "1", "2")
    assert (row["r2_tie"], row["logloss_better"]) == ("6", "")
    payload = select_row(output / "head_gains.csv", head="payload")
    assert (payload["loss"], float(payload["gain_nats"]), float(payload["calibration_c_k"])) == (
        "Gaussian NLL",
        -0.25,
        2,
    )
    push = select_row(output / "head_gains.csv", head="push_recent")
    assert (push["loss"], float(push["gain_nats"])) == ("cross-entropy", -0.5)


def check_diff(out_dir: Path) -> None:
    """Accept close floats and require identical integer counts."""
    reference = out_dir / "reference.csv"
    produced = out_dir / "produced.csv"
    write_csv(reference, [{"n_ticks": 10_000_000, "gain_nats": 1.0}])
    write_csv(produced, [{"n_ticks": 10_000_000, "gain_nats": 1.0000005}])
    assert compare_tables(produced, reference).is_passing()
    write_csv(produced, [{"n_ticks": 10_000_001, "gain_nats": 1.0000005}])
    assert not compare_tables(produced, reference).is_passing()


def run(out_dir: Path) -> list[tuple[str, str, str]]:
    """Run the sidecar and reference diff checks."""
    check_run_tables(out_dir)
    check_diff(out_dir)
    return [
        (
            "standard_report_run_tables",
            "pass",
            "run discovery, metrics, calibration, report and tallies",
        ),
        ("standard_report_csv_diff", "pass", "exact counts and float tolerance"),
    ]


if __name__ == "__main__":
    suite_main(run)
