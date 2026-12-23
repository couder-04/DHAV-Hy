"""M0.12 checks: the episode summary on a synthetic five-episode run folder."""

import csv
from dataclasses import asdict
from pathlib import Path

import numpy as np

from deep.jobs.s3_tests.storage import write_json
from deep.s3.harness.grid import Cell
from deep.s3.harness.timeline import Phase
from deep.s3.summary.__main__ import summarize
from deep.s3.summary.cells import binomial_upper_bound, cell_outcome
from tests.s3 import run_checks
from tests.s3.test_harness import _scripted_trace


def _write_episode(run_folder: Path, cell: Cell, seed_index: int, *, has_leg_hit: bool) -> None:
    hooks = _scripted_trace(cell)
    if has_leg_hit:
        first_test = next(
            index for index, tick in enumerate(hooks.samples) if tick["phase"] == Phase.TEST
        )
        hooks.samples[first_test]["leg_hit"] = True
        hooks.pairs[first_test] = ["FL_calf_collision:terrain"]
    row = hooks.result({"period_s": 0.02, "mass_kg": 20}, 0.35).row
    row |= {
        "test": cell.test,
        "cell_id": cell.identifier,
        "settings": asdict(cell),
        "seed": seed_index + 100,
        "seed_index": seed_index,
        "policy": "p",
        "outcome": "fail" if has_leg_hit else "pass",
        "early_stopped": has_leg_hit,
    }
    folder = run_folder / "episodes" / "p" / cell.identifier
    write_json(folder / f"{seed_index:03d}.json", row)
    write_json(folder / f"{seed_index:03d}.receipt.json", {"ignored": True})


def test_summary_rows_cells_and_line_check(output: Path) -> None:
    run_folder = output / "run"
    passing = Cell(test="T1", axis="grip", speed_m_s=2)
    failing = Cell(test="T1", axis="grip", speed_m_s=2, grip=0.1)
    for seed_index in range(3):
        _write_episode(run_folder, passing, seed_index, has_leg_hit=False)
    for seed_index in range(2):
        _write_episode(run_folder, failing, seed_index, has_leg_hit=seed_index == 1)
    line = {
        "policy": "p",
        "priority": 2,
        "cell_ids": [passing.identifier, failing.identifier],
        "coarse": {"0": "pass", "1": "fail"},
        "confirmation": {},
    }
    write_json(run_folder / "lines" / "P2" / "line.json", line)
    facts = summarize(run_folder, output / "summary")
    assert facts["episode_jsons"] == facts["episode_rows"] == 5 and not facts["unreadable_jsons"]
    assert facts["line_check"] == {"match": 2, "mismatch": 0, "missing": 0, "examples": []}
    with (output / "summary" / "episodes.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 5 and {row["priority"] for row in rows} == {"2"}
    assert {row["smoothness_source"] for row in rows} == {"missing"}
    assert "test.smoothness.joint_jerk_rms_rad_s3" in rows[0]
    hit = next(row for row in rows if row["leg_hit"] == "True")
    assert hit["first_leg_hit_pairs"] == "FL_calf_collision:terrain"
    assert hit["first_event_phase"] == "test" and hit["events_leg_hit"] == "1"
    with (output / "summary" / "cells.csv").open(encoding="utf-8") as stream:
        cells = {row["cell_id"]: row for row in csv.DictReader(stream)}
    assert cells[failing.identifier]["fails"] == "1"
    assert cells[failing.identifier]["most_common_first_contact_part"] == "FL_calf_collision"
    assert (output / "summary" / "README.md").read_text().count("episode JSONs: 5") == 1


def test_bounds_and_cell_replay(_output: Path) -> None:
    assert np.isclose(binomial_upper_bound(0, 30), 1 - 0.05 ** (1 / 30))
    assert 0.1 < binomial_upper_bound(1, 30) < 0.2
    assert cell_outcome({0: "pass", 1: "fail"}, 3) == "fail"
    assert cell_outcome({0: "pass"}, 3) == "missing"
    assert cell_outcome({0: "pass", 1: "pass", 2: "pass"}, 3) == "pass"


def run(output_dir: Path) -> list[tuple[str, str, str]]:
    """Run the summary checks in the repository suite."""
    return run_checks(output_dir, globals())
