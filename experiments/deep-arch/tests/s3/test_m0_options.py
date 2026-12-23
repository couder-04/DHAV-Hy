"""M0.11 checks: v6 plan hash, D95 edges, all-cells mode, speed cells, official gains."""

import json
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from deep.jobs.s3_tests.estimate import estimate_all_cells
from deep.jobs.s3_tests.planner import PolicyRange, plan_sha256, priority_queue
from deep.jobs.s3_tests.run_flags import add_harness_flags, harness_options, speed_list
from deep.s3.edges import AllCellsEdgeSearch, EdgeSearch, all_easier_pass_index
from deep.s3.harness.grid import FLAGSHIP, Cell, GridSpeeds, lines_for_policy
from deep.s3.harness.run_options import HarnessOptions, apply_official_gains
from tests.s3 import run_checks

FIXTURES = Path(__file__).resolve().parent / "fixtures"
WIDE_RANGE = PolicyRange((-3, -3, -3), (12, 3, 3))
# Line file -> (old first-fail edge index, D95 every-easier-passes edge index), M0.11 brief.
V6_LINES = {
    "P4_5f2afe5cd2e74dd9e46d4fd7.json": (2, 0),
    "P4_17f994255e794b8df63d0f4e.json": (3, 3),
    "P4_f482eb97cf82f2ebd2541741.json": (3, 0),
    "P2_0ec47728df61b8362969851b.json": (None, None),
}


def _line(count: int) -> tuple[Cell, ...]:
    return tuple(
        Cell(test="T2", axis="brake", speed_m_s=4, brake_m_s2=index + 1) for index in range(count)
    )


def test_default_options_keep_the_v6_plan_hash(_output: Path) -> None:
    fixture = json.loads((FIXTURES / "v6_plan_settings.json").read_text())
    settings = fixture["settings"] | HarnessOptions().plan_entries()
    queue = priority_queue(fixture["manifest_order"])
    assert HarnessOptions().plan_entries() == {}
    assert plan_sha256(queue, settings) == fixture["cell_plan_sha256"]
    parser = ArgumentParser()
    add_harness_flags(parser)
    assert harness_options(parser.parse_args([])) == HarnessOptions()


def _replay(row: dict) -> dict:
    """Run the old search against the recorded outcomes; an unrecorded check is an error.

    A cell's first check (from seed 0) is its coarse screen and a second one
    its confirmation; the recorded outcome is the first seed's, later seeds pass.
    """
    line = _line(len(row["cell_ids"]))
    position = {cell.identifier: str(index) for index, cell in enumerate(line)}
    starts: Counter = Counter()

    def check(cell: Cell, seed_index: int, _is_audit: bool) -> str:
        index = position[cell.identifier]
        starts[index] += seed_index == 0
        stage = "coarse" if starts[index] == 1 and index in row["coarse"] else "confirmation"
        recorded = row[stage].get(index)
        if recorded is None:
            raise AssertionError(f"search checked cell {index} ({stage}), which v6 never ran")
        return recorded if seed_index == 0 else "pass"

    search = EdgeSearch(line, check, lambda cell: True)
    search.coarse_screen()
    search.audit([])
    return search.report(search.confirm())


def test_d95_edge_on_v6_t2_lines(_output: Path) -> None:
    for file_name, (old_index, d95_index) in V6_LINES.items():
        row = json.loads((FIXTURES / "v6_t2" / file_name).read_text())
        merged = {int(key): value for key, value in (row["coarse"] | row["confirmation"]).items()}
        assert all_easier_pass_index(merged, len(row["cell_ids"])) == d95_index, file_name
        old_edge = row["edge_cell_id"]
        assert (row["cell_ids"].index(old_edge) if old_edge else None) == old_index, file_name
        report = _replay(row)
        assert report["hardest_confirmed_index"] == row["hardest_confirmed_index"], file_name
        replayed_edge = report["edge_cell_id"]
        replayed_index = (
            [cell.identifier for cell in _line(5)].index(replayed_edge) if replayed_edge else None
        )
        assert replayed_index == old_index, file_name
        assert report["edge_all_easier_pass_index"] == d95_index, file_name


def test_all_easier_pass_skips_out_of_range_cells(_output: Path) -> None:
    outcomes = {0: "pass", 2: "pass", 3: "fail"}
    assert all_easier_pass_index(outcomes, 4, out_of_range={1}) == 2
    assert all_easier_pass_index({0: "fail", 1: "pass"}, 2) is None
    assert all_easier_pass_index({0: "pass", 1: "unavailable", 2: "pass"}, 3) == 0


def test_all_cells_search_confirms_every_cell(_output: Path) -> None:
    pattern = ["pass", "fail", "pass", "fail", "fail"]
    line = _line(5)
    checked: dict[int, int] = {}

    def run(cell: Cell, seed_index: int, _is_audit: bool) -> str:
        index = line.index(cell)
        checked[index] = max(checked.get(index, 0), seed_index + 1)
        return "fail" if pattern[index] == "fail" and seed_index == 7 else "pass"

    search = AllCellsEdgeSearch(line, run, lambda cell: cell.brake_m_s2 != 5)
    search.coarse_screen()
    search.audit([])
    report = search.report(search.confirm())
    # Passing cells ran all 30 seeds; failing ones stopped at their first fail (seed 7).
    assert checked == {0: 30, 1: 8, 2: 30, 3: 8}
    assert not search.pruned and report["coarse"][4] == "out_of_range"
    assert report["confirmation"] == {0: "pass", 1: "fail", 2: "pass", 3: "fail"}
    assert report["hardest_confirmed_index"] == 2 and report["edge_cell_id"] == line[2].identifier
    assert report["edge_all_easier_pass_index"] == 0


def test_speed_cells_and_priorities(_output: Path) -> None:
    speeds = GridSpeeds(shared_m_s=speed_list("2,4,6,8,9,10"), brake_m_s=(4, 6, 8, 9, 10))
    assert speed_list("2,4.0,9.5") == (2, 4, 9.5)
    default_cells = {cell for line in lines_for_policy("p") for cell in line}
    cells = {cell for line in lines_for_policy("p", speeds) for cell in line}
    # Every v6 cell keeps its identity; the new cells are only at the new speeds.
    assert default_cells <= cells
    assert {cell.speed_m_s for cell in cells - default_cells} <= {9, 10}
    assert {cell.speed_m_s for cell in cells if cell.test == "T2"} == {4, 6, 8, 9, 10}
    queue = priority_queue(["p"], speeds)
    grip_lines = [line for line in queue if line.cells[0].axis == "grip" and line.priority < 6]
    speed_lines = [line for line in grip_lines if len({c.speed_m_s for c in line.cells}) > 1]
    fixed_lines = [line for line in grip_lines if len({c.speed_m_s for c in line.cells}) == 1]
    assert {len(line.cells) for line in speed_lines} == {6}
    assert {line.priority for line in speed_lines if line.cells[0].delay_level == "nominal"} == {2}
    assert {line.priority for line in fixed_lines if line.cells[0].delay_level == "nominal"} == {3}
    estimate = estimate_all_cells(priority_queue([FLAGSHIP]), {FLAGSHIP: WIDE_RANGE}, 30, 60.0)
    flagship_cells = {cell for line in lines_for_policy(FLAGSHIP) for cell in line}
    assert estimate.cells == len(flagship_cells)
    assert estimate.episodes_upper_bound == 30 * estimate.cells
    assert np.isclose(estimate.core_hours_upper_bound, estimate.episodes_upper_bound / 60)


def test_official_gains_and_plan_entries(_output: Path) -> None:
    runtime = SimpleNamespace(
        kp=np.tile([30.0, 30.0, 30.0, 0.0], 4).astype(np.float32),
        kd=np.tile([1.15, 0.2, 0.05, 0.9], 4).astype(np.float32),
        target_lo=np.tile([-np.inf, -np.inf, -np.inf, -40.0], 4),
        target_hi=np.tile([np.inf, np.inf, np.inf, 40.0], 4),
    )
    applied = apply_official_gains(runtime)
    np.testing.assert_array_equal(runtime.kp, np.tile([40, 40, 40, 0], 4))
    np.testing.assert_allclose(runtime.kd, np.tile([1, 1, 1, 0.5], 4))
    np.testing.assert_array_equal(runtime.target_hi[3::4], [45] * 4)
    np.testing.assert_array_equal(runtime.target_lo[3::4], [-45] * 4)
    assert np.isinf(runtime.target_hi[0]) and applied["wheel_target_hi"] == [45.0] * 4
    json.dumps(applied, allow_nan=False)
    entries = HarnessOptions(gains="official", is_all_cells=True).plan_entries()
    assert entries["gains"] == "official" and entries["all_cells"] is True
    assert entries["official_gains"]["wheel_kd"] == 0.5


def run(output_dir: Path) -> list[tuple[str, str, str]]:
    """Run the M0.11 checks in the repository suite."""
    return run_checks(output_dir, globals())
