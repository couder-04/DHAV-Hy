"""Exercise S3 scheduling, storage and pilot reporting without simulator imports."""

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import time
from typing import BinaryIO
from unittest.mock import patch

import numpy as np

from deep.jobs.s3_tests.audits import allocate_audits
from deep.jobs.s3_tests.episodes import EPISODES, Episodes, RunLimits
from deep.jobs.s3_tests.pilot import run_pilot
from deep.jobs.s3_tests.planner import (
    PolicyRange,
    WorkLine,
    node_lines,
    pilot_cells,
    priority_queue,
)
from deep.jobs.s3_tests.stages import Node, Stages
from deep.jobs.s3_tests.stop_rules import StopRules
from deep.jobs.s3_tests.storage import EpisodeStore, atomic_write, read_json
from deep.s3.edges import EdgeOptions
from deep.s3.harness.episode import EpisodeResult
from deep.s3.harness.grid import FLAGSHIP, Cell, paired_seed
from deep.s3.harness.timeline import Phase
from tests.s3 import run_checks
from tests.s3 import test_provenance as provenance_checks

WIDE_RANGE = PolicyRange((-3, -3, -3), (8, 3, 3))
MANIFEST = Path(__file__).resolve().parents[2] / "deep/s3/policies.json"


def _result(_policy: str, cell: Cell, _seed: int) -> EpisodeResult:
    phases = [Phase.STAND, Phase.HOLD, Phase.TEST, Phase.STANDSTILL]
    if cell.speed_m_s:
        phases.append(Phase.RUN_UP)
    if cell.test != "T2" and (cell.speed_m_s or cell.test in {"T8a", "T8c"}):
        phases.append(Phase.STOP_RAMP)
    return EpisodeResult(
        {
            "fall": False,
            "leg_hit": False,
            "off_terrain": False,
            "simulated_s": 22,
            "stop_timeout": False,
            "patch_timeout": False,
            "standstill": [{"phase": Phase.STANDSTILL, "duration_s": 10}],
            "phases": {phase.name.lower(): {} for phase in phases},
        },
        {"phase": np.array(phases), "motion": np.zeros((len(phases), 3))},
    )


def test_atomic_writes_and_resume(output_dir: Path) -> None:
    """Leave the previous file intact after a failed write and resume complete rows."""
    path = output_dir / "atomic"
    atomic_write(path, lambda stream: stream.write(b"previous"))

    def failing_write(stream: BinaryIO) -> None:
        stream.write(b"partial")
        assert path.read_bytes() == b"previous"
        raise RuntimeError("injected interrupted write")

    try:
        atomic_write(path, failing_write)
    except RuntimeError as error:
        assert str(error) == "injected interrupted write"
    else:
        raise AssertionError("expected a write failure")
    assert sorted(output_dir.iterdir()) == [path]
    assert path.read_bytes() == b"previous"

    attempts = []

    def simulate(policy: str, cell: Cell, seed: int) -> EpisodeResult:
        attempts.append(seed)
        return _result(policy, cell, seed)

    store = EpisodeStore(output_dir, "plan")
    cell = Cell(test="T1", axis="grip", speed_m_s=2)
    limits, stop = RunLimits(time() + 60), output_dir / "STOP.json"
    first = Episodes(store, {FLAGSHIP: {}}, simulate, limits, stop)
    assert first.check(FLAGSHIP, cell, 0, False) == "pass"
    resumed = Episodes(store, {FLAGSHIP: {}}, simulate, limits, stop)
    assert resumed.check(FLAGSHIP, cell, 0, False) == "pass"
    assert len(attempts) == 1 and resumed.resumed == 1
    directory = EPISODES / FLAGSHIP / cell.identifier
    saved = store.read(directory, "000")
    assert saved and saved["cell_plan_sha256"] == "plan"
    (output_dir / saved["trace"]).unlink()
    assert resumed.check(FLAGSHIP, cell, 0, False) == "pass"
    assert len(attempts) == 2


def test_stop_rules(output_dir: Path) -> None:
    """Latch repeated exceptions and distinguish exactly 5 percent from more."""
    repeated = StopRules()
    for _ in range(19):
        assert repeated.record("same exception") is None
    assert repeated.record("same exception") == "repeated exception (20): same exception"
    rolling = StopRules()
    for index in range(200):
        error = f"error {index}" if index >= 190 else None
        assert rolling.record(error) is None
    assert rolling.record("new exception") == "exception rate 5.5% over 200 attempts"
    assert rolling.record() == rolling.reason

    def exception(_policy: str, _cell: Cell, _seed: int) -> EpisodeResult:
        raise RuntimeError("simulated repeat")

    stop = output_dir / "STOP.json"
    episodes = Episodes(
        EpisodeStore(output_dir, "x"), {FLAGSHIP: {}}, exception, RunLimits(time() + 10), stop
    )
    cell = Cell(test="T1", axis="grip", speed_m_s=2)
    for seed_index in range(20):
        assert episodes.check(FLAGSHIP, cell, seed_index, False) == "unavailable"
    assert not episodes.can_start()
    assert "RuntimeError: simulated repeat" in read_json(stop)["reason"]


def _budget_run(output_dir: Path, cutoff_s: int) -> tuple[list[int], list[float]]:
    output_dir.mkdir()
    attempts = []
    clock_s = 0.0

    def fake(policy: str, cell: Cell, seed: int) -> EpisodeResult:
        nonlocal clock_s
        clock_s += 1
        attempts.append(cell.speed_m_s)
        result = _result(policy, cell, seed)
        result.row["leg_hit"] = cell.grip < 0.3
        return result

    lines = [
        WorkLine(
            priority,
            FLAGSHIP,
            tuple(
                Cell(test="T1", axis="grip", speed_m_s=priority, grip=grip)
                for grip in (0.9, 0.7, 0.5, 0.1)
            ),
        )
        for priority in range(1, 6)
    ]
    lines.append(WorkLine(6, FLAGSHIP, lines[0].cells))
    episodes = Episodes(
        EpisodeStore(output_dir, "x"),
        {FLAGSHIP: {}},
        fake,
        RunLimits(cutoff_s),
        output_dir / "STOP.json",
    )
    stages = Stages(
        episodes,
        Node("node1", ("node1",), output_dir, 1),
        {FLAGSHIP: WIDE_RANGE},
        EdgeOptions(coarse_seeds=1, confirmation_seeds=2),
    )
    with patch("deep.jobs.s3_tests.episodes.time", side_effect=lambda: clock_s):
        stages.run(lines, 6)
    log = [json.loads(line) for line in stages.log_path.read_text().splitlines()]
    return [entry["priority"] for entry in log if entry["event"] == "done"], attempts


def test_priority_budget_and_node_split(output_dir: Path) -> None:
    """Exercise P1 through P6 in order and stop dispatching at the shared deadline."""
    priorities, attempts = _budget_run(output_dir / "all", 100)
    assert priorities == [1, 2, 3, 4, 5, 6]
    assert attempts == [speed for speed in range(1, 6) for _ in range(6)] + [1, 1]
    priorities, attempts = _budget_run(output_dir / "limited", 8)
    assert priorities == [1, 2] and attempts == [1] * 6 + [2] * 2
    queue = priority_queue([FLAGSHIP, "other"])
    assert sorted({line.priority for line in queue}) == [1, 2, 3, 4, 5, 6]
    nodes = ("node1", "node2", "node3")
    for priority in range(1, 7):
        split = [line for node in nodes for line in node_lines(queue, priority, nodes, node)]
        assert Counter(split) == Counter(line for line in queue if line.priority == priority)


def test_cpu_pilot_report(output_dir: Path) -> None:
    """Run the nine-policy pilot and validate reports, stage sizing and traces."""
    names = [entry["name"] for entry in read_json(MANIFEST)["drivers"]]
    ranges = dict.fromkeys(names, WIDE_RANGE)
    ranges[FLAGSHIP] = PolicyRange((-3, -3, -3), (7, 3, 3))
    policies = {
        name: {"contract": {"period_s": 0.02}, "md5": {"deploy.yaml": "md5"}} for name in names
    }
    geometry = dict.fromkeys(
        names,
        dict(
            height_m=0.354,
            front_distance_m=0.25,
            rear_distance_m=0.25,
            track_width_m=0.395,
            mass_kg=20,
        ),
    )
    queue = priority_queue(names)
    episodes = Episodes(
        EpisodeStore(output_dir, "x"),
        policies,
        _result,
        RunLimits(time() + 300),
        output_dir / "STOP.json",
    )
    report = run_pilot(episodes, queue, ranges, geometry, 4)
    saved = read_json(output_dir / "pilot_report.json")
    assert saved == report and saved["status"] == "pass"
    assert saved["eligible"] == saved["completed"] and saved["out_of_range"] > 0
    assert saved["eligible"] + saved["out_of_range"] == 594
    assert saved["exceptions"] == 0 and saved["episodes_per_minute"] > 0
    assert saved["new_attempts"] == saved["completed"] + 6 * len(names)
    assert saved["sensor_noise"] == "off"
    assert all(
        len(cells) == 3 and all(state is True for state in cells.values())
        for cells in saved["determinism"].values()
    )
    assert saved["simulated_seconds_per_hour"] > 0
    assert set(saved["tiers"]) == {"A", "B", "C"}
    assert all(
        0 < tier["projected_hours"]["4"] < tier["projected_hours"]["3"]
        for tier in saved["tiers"].values()
    )
    assert "| A |" in (output_dir / "pilot_report.md").read_text()


def _one_node(episodes: Episodes, status: Path, *, confirmation_seeds: int = 2) -> Stages:
    return Stages(
        episodes,
        Node("node1", ("node1",), status, 1),
        {FLAGSHIP: WIDE_RANGE},
        EdgeOptions(coarse_seeds=1, confirmation_seeds=confirmation_seeds),
    )


def test_action_timeouts_win_over_the_fall(output: Path) -> None:
    def timeout(policy: str, cell: Cell, seed: int) -> EpisodeResult:
        result = _result(policy, cell, seed)
        result.row["fall"] = True
        result.row["patch_timeout" if cell.test == "T4" else "stop_timeout"] = True
        return result

    store = EpisodeStore(output, "plan")
    episodes = Episodes(store, {FLAGSHIP: {}}, timeout, RunLimits(time() + 60), output / "STOP")
    for test in ("T4", "T2"):
        cell = Cell(test=test, axis="action", speed_m_s=2)
        assert episodes.check(FLAGSHIP, cell, 0, False) == "not_reached"
        row = store.read(EPISODES / FLAGSHIP / cell.identifier, "000")
        assert row["outcome"] == "not_reached" and not row["early_stopped"]
    assert episodes.rules.failures == 0


def test_resume_rechecks_line_artifacts_and_stage_markers(output: Path) -> None:
    cells = tuple(Cell(test="T1", axis="grip", speed_m_s=2, grip=grip) for grip in (0.8, 0.4))
    line = WorkLine(1, FLAGSHIP, cells)
    attempts = []

    def simulate(policy: str, cell: Cell, seed: int) -> EpisodeResult:
        attempts.append((cell, seed))
        return _result(policy, cell, seed)

    store = EpisodeStore(output, "plan")
    status = output / "old-job"
    first = Episodes(store, {FLAGSHIP: {}}, simulate, RunLimits(time() + 60), status / "STOP")
    assert _one_node(first, status).run([line], 1)
    assert len(attempts) == 4
    broken = []
    for cell, suffix in zip(cells, (".json", ".npz"), strict=True):
        directory = output / EPISODES / FLAGSHIP / cell.identifier
        broken.append(directory / f"001{suffix}")
    broken[0].unlink()
    broken[1].write_bytes(b"corrupt trace")
    new_status = output / "new-job"
    resumed = Episodes(store, {FLAGSHIP: {}}, simulate, first.limits, new_status / "STOP")
    assert _one_node(resumed, new_status).run([line], 1)
    assert attempts[4:] == [(cell, paired_seed("T1", 1)) for cell in cells[::-1]]
    for cell in cells:
        assert store.read(EPISODES / FLAGSHIP / cell.identifier, "001") is not None
    assert read_json(new_status / "incomplete.json") == {"lines": []}


def test_priority_retries_before_lower_stage_and_exits_incomplete(output: Path) -> None:
    cells = tuple(Cell(test="T1", axis="grip", speed_m_s=speed) for speed in (1, 2, 3))
    lines = [
        WorkLine(priority, FLAGSHIP, (cell,))
        for priority, cell in zip((1, 1, 2), cells, strict=True)
    ]
    attempts = []

    def simulate(policy: str, cell: Cell, seed: int) -> EpisodeResult:
        attempts.append(cell.speed_m_s)
        if cell == cells[1] or (cell == cells[0] and attempts.count(1) == 1):
            raise RuntimeError("synthetic failure")
        return _result(policy, cell, seed)

    episodes = Episodes(
        EpisodeStore(output, "plan"),
        {FLAGSHIP: {}},
        simulate,
        RunLimits(time() + 60),
        output / "STOP",
    )
    assert not _one_node(episodes, output, confirmation_seeds=1).run(lines, 2)
    assert attempts == [1, 1, 2, 2, 2, 3]
    assert read_json(output / "incomplete.json")["lines"] == [
        {
            "priority": 1,
            "line_id": lines[1].identifier,
            "episodes": [f"episodes/{FLAGSHIP}/{cells[1].identifier}/000"],
        }
    ]


def test_p6_appends_thirty_seeds_and_resumes_the_same_range(output: Path) -> None:
    cells = tuple(
        Cell(test="T1", axis="grip", speed_m_s=2, grip=grip) for grip in (1, 0.8, 0.6, 0.4)
    )
    main = WorkLine(1, FLAGSHIP, cells)
    extra = replace(main, priority=6)
    attempts = []

    def simulate(policy: str, cell: Cell, seed: int) -> EpisodeResult:
        attempts.append((cell, seed))
        result = _result(policy, cell, seed)
        result.row["fall"] = cell == cells[-1]
        return result

    store = EpisodeStore(output, "plan")
    limits = RunLimits(time() + 60)
    episodes = Episodes(store, {FLAGSHIP: {}}, simulate, limits, output / "STOP")
    for index in range(30):
        assert episodes.check(FLAGSHIP, cells[0], index, False) == "pass"
    assert _one_node(episodes, output / "before", confirmation_seeds=30).run([main, extra], 6)
    path = output / "lines" / "P6" / f"{extra.identifier}.json"
    assert read_json(path)["start_seed_index"] == 30
    assert [seed for cell, seed in attempts if cell == cells[0]] == [
        paired_seed("T1", index) for index in range(60)
    ]
    (output / EPISODES / FLAGSHIP / cells[0].identifier / "035.npz").unlink()
    attempts.clear()
    resumed = Episodes(store, {FLAGSHIP: {}}, simulate, limits, output / "STOP")
    assert _one_node(resumed, output / "after", confirmation_seeds=30).run([main, extra], 6)
    assert attempts == [(cells[0], paired_seed("T1", 35))]


def test_audit_quota_is_pooled_and_seeded(output: Path) -> None:
    lines = [
        WorkLine(priority, FLAGSHIP, (Cell(test="T1", axis="grip", speed_m_s=speed),))
        for priority, speed in enumerate(range(21), start=1)
    ]
    candidates = {line.identifier: [0] for line in lines}
    options = EdgeOptions(audit_seed=17)
    first = allocate_audits(lines[:8], candidates, {}, options)
    pooled = allocate_audits(lines[8:], candidates, first, options)
    audit = pooled[f"{FLAGSHIP}/T1"]
    assert len(audit["pruned"]) == 21 and len(audit["audited"]) == 3
    assert len(first[f"{FLAGSHIP}/T1"]["audited"]) == 1
    assert allocate_audits(lines[8:], candidates, first, options) == pooled
    assert allocate_audits(lines[8:], candidates, first, replace(options, audit_seed=18)) != pooled


def test_pilot_timeout_cached_throughput_and_trace_differences(output: Path) -> None:
    cells = tuple(Cell(test="T4", axis="seam", speed_m_s=speed) for speed in (2, 4, 6))
    queue = [WorkLine(1, FLAGSHIP, cells)]

    def simulate(policy: str, cell: Cell, seed: int) -> EpisodeResult:
        result = _result(policy, cell, seed)
        if cell == cells[0]:
            result.row["patch_timeout"] = result.row["fall"] = True
        if cell == cells[1] and seed != paired_seed("T4", 0):
            result.trace["motion"][0, 0] = -0.0
        return result

    store = EpisodeStore(output, "plan")
    limits = RunLimits(time() + 60, sensor_noise="envsuite")
    episodes = Episodes(store, {FLAGSHIP: {}}, simulate, limits, output / "STOP")
    ranges = {FLAGSHIP: WIDE_RANGE}
    initial = run_pilot(episodes, queue, ranges, {}, 1)
    assert initial["status"] == "failed" and initial["new_attempts"] == 9
    assert len(initial["action_timeouts"]) == 3 and not initial["failures"]
    assert initial["determinism"][FLAGSHIP] == {
        cells[0].identifier: True,
        cells[1].identifier: False,
        cells[2].identifier: True,
    }
    assert initial["sensor_noise"] == "envsuite"
    assert (
        "Trace determinism with sensor noise envsuite" in (output / "pilot_report.md").read_text()
    )
    saved = store.read(EPISODES / FLAGSHIP / cells[0].identifier, "000")
    assert saved["sensor_noise"] == "envsuite"
    cached = run_pilot(episodes, queue, ranges, {}, 1)
    assert cached["status"] == "failed" and cached["new_attempts"] == 0
    assert cached["episodes_per_minute"] == cached["simulated_seconds_per_hour"] == 0
    assert cached["failures"] == ["no new episode attempts"]


def test_manifest_without_flagship_drops_p1_and_t4_t5(output: Path) -> None:
    """The 8-policy param_iuac set (no flagship) keeps P2-P5 and has no P1 or T4 / T5."""
    names = [entry["name"] for entry in read_json(MANIFEST)["drivers"] if entry["name"] != FLAGSHIP]
    assert len(names) == 8
    queue = priority_queue(names)
    assert not [line for line in queue if line.priority == 1]
    assert {line.priority for line in queue} == {2, 3, 4, 5, 6}
    assert not [line for line in queue for cell in line.cells if cell.test in {"T4", "T5"}]
    ranges = {name: WIDE_RANGE for name in names}
    selected = pilot_cells(queue, ranges)
    assert Counter(policy for policy, _ in selected) == {name: 10 for name in names}


def run(output_dir: Path) -> list[tuple[str, str, str]]:
    """Run the synthetic job checks in the repository suite."""
    return run_checks(output_dir, globals()) + run_checks(output_dir, vars(provenance_checks))
