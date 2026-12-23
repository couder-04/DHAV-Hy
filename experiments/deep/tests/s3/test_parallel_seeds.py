"""Running a cell's seeds side by side must give the same line reports as one at a time."""

import json
from pathlib import Path
from threading import Lock
from time import sleep, time

from deep.jobs.s3_tests.episodes import Episodes, RunLimits
from deep.jobs.s3_tests.planner import PolicyRange, WorkLine
from deep.jobs.s3_tests.stages import Node, Stages
from deep.jobs.s3_tests.storage import EpisodeStore
from deep.s3.edges import EdgeOptions
from deep.s3.harness.episode import EpisodeResult
from deep.s3.harness.grid import FLAGSHIP, Cell
from tests.s3 import run_checks
from tests.s3.test_jobs import _result

WIDE_RANGE = PolicyRange((-3, -3, -3), (8, 3, 3))
GRIPS = (0.9, 0.7, 0.5, 0.4, 0.3, 0.2, 0.1)
SPEEDS_M_S = (1, 2, 3)
WORKER_COUNT = 6


class FakeSimulator:
    """Seed-dependent falls on low grip, with a short sleep so episodes overlap."""

    def __init__(self) -> None:
        self.guard = Lock()
        self.running_by_cell: dict[str, int] = {}
        self.most_running_one_cell = 0
        self.episode_count = 0

    def __call__(self, policy: str, cell: Cell, seed: int) -> EpisodeResult:
        with self.guard:
            self.episode_count += 1
            running = self.running_by_cell.get(cell.identifier, 0) + 1
            self.running_by_cell[cell.identifier] = running
            self.most_running_one_cell = max(self.most_running_one_cell, running)
        sleep(0.002)
        result = _result(policy, cell, seed)
        # A hard floor plus late-seed falls near the edge, so confirmation sees reversals.
        is_late_fall = cell.grip <= 0.5 and seed % (3 + cell.speed_m_s) == 1
        result.row["fall"] = cell.grip <= 0.2 or is_late_fall
        with self.guard:
            self.running_by_cell[cell.identifier] -= 1
        return result


def _run(output: Path, *, is_seed_parallel: bool) -> FakeSimulator:
    lines = [
        WorkLine(
            1,
            FLAGSHIP,
            tuple(Cell(test="T1", axis="grip", speed_m_s=speed, grip=grip) for grip in GRIPS),
        )
        for speed in SPEEDS_M_S
    ]
    output.mkdir(parents=True)
    simulator = FakeSimulator()
    episodes = Episodes(
        EpisodeStore(output, "plan"),
        {FLAGSHIP: {}},
        simulator,
        RunLimits(time() + 120),
        output / "STOP",
    )
    stages = Stages(
        episodes,
        Node("node1", ("node1",), output, WORKER_COUNT),
        {FLAGSHIP: WIDE_RANGE},
        EdgeOptions(coarse_seeds=3, confirmation_seeds=12),
        is_seed_parallel=is_seed_parallel,
    )
    assert stages.run(lines, 1)
    return simulator


def _line_reports(output: Path) -> dict[str, dict]:
    return {
        path.name: json.loads(path.read_text())
        for path in sorted((output / "lines").rglob("*.json"))
    }


def test_parallel_seeds_write_the_same_line_reports(output: Path) -> None:
    sequential = _run(output / "sequential", is_seed_parallel=False)
    parallel = _run(output / "parallel", is_seed_parallel=True)
    sequential_reports = _line_reports(output / "sequential")
    assert len(sequential_reports) == len(SPEEDS_M_S)
    assert _line_reports(output / "parallel") == sequential_reports
    assert any(report["edge_cell_id"] for report in sequential_reports.values())
    assert sequential.most_running_one_cell == 1
    assert parallel.most_running_one_cell > 1
    # Seeds past a fall may run before they are cancelled; nothing the decision needs is skipped.
    assert parallel.episode_count >= sequential.episode_count


def test_one_worker_keeps_the_sequential_search(output: Path) -> None:
    episodes = Episodes(
        EpisodeStore(output, "plan"),
        {FLAGSHIP: {}},
        FakeSimulator(),
        RunLimits(time() + 60),
        output,
    )
    stages = Stages(episodes, Node("node1", ("node1",), output, 1), {FLAGSHIP: WIDE_RANGE})
    assert not stages.is_seed_parallel


def run(output_dir: Path) -> list[tuple[str, str, str]]:
    """Run the parallel-seed checks in the repository suite."""
    output_dir.mkdir(parents=True, exist_ok=True)
    return run_checks(output_dir, globals())
