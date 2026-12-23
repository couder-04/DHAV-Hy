"""Execute priority stages with node barriers and resumable line decisions."""

import json
import os
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic, time

from deep.jobs.s3_tests.audits import allocate_audits
from deep.jobs.s3_tests.episodes import EPISODES, Episodes
from deep.jobs.s3_tests.planner import PRIORITIES, PolicyRange, WorkLine, node_lines
from deep.jobs.s3_tests.stop_rules import StopRules
from deep.jobs.s3_tests.storage import read_json, write_json
from deep.s3.edges import (
    DEFAULT_EDGE_OPTIONS,
    AllCellsEdgeSearch,
    EdgeOptions,
    EdgeSearch,
    EpisodeOutcome,
)
from deep.s3.harness.grid import Cell


@dataclass(frozen=True)
class Node:
    """One node's allocation, barrier path and participant list."""

    name: str
    names: tuple[str, ...]
    status_directory: Path
    workers: int


@dataclass
class LineEpisodes:
    """Track episode evidence and unresolved attempts for one sweep line."""

    policy: str
    artifacts: dict[str, str] = field(default_factory=dict)
    incomplete: list[str] = field(default_factory=list)


@dataclass
class LineWork:
    """Verified cached decisions or the current screening state for one line."""

    line: WorkLine
    cached: dict | None
    search: EdgeSearch
    episodes: LineEpisodes

    @property
    def candidates(self) -> list[int]:
        """Return the original pruned indices before expanding any surprises."""
        return self.cached["audit_candidates"] if self.cached else self.search.pruned


class Stages:
    """Keep a node within the global priority and stop conditions."""

    search_type: type[EdgeSearch] = EdgeSearch

    def __init__(
        self,
        episodes: Episodes,
        node: Node,
        ranges: dict[str, PolicyRange],
        options: EdgeOptions = DEFAULT_EDGE_OPTIONS,
        *,
        is_seed_parallel: bool = True,
    ) -> None:
        self.episodes, self.node, self.ranges, self.options = episodes, node, ranges, options
        # With one worker there is nothing to overlap, and prefetching would only run seeds
        # past a fall that the sequential check never reads.
        self.is_seed_parallel = is_seed_parallel and node.workers > 1
        self.seed_pool: ThreadPoolExecutor | None = None
        self.output = episodes.store.output_dir
        self.start_s = monotonic()
        self.finished = Event()
        self.previous_status_s = self.start_s
        self.next_ram_s = self.start_s
        self.log_path = self.output / f"stage_{node.name}.jsonl"
        self.current_priority = 0
        self._journal_count = 0
        self._extra_locks = [Lock() for _ in range(127)]

    def _edge_path(self, line: WorkLine) -> Path:
        return self.output / "lines" / f"P{line.priority}" / f"{line.identifier}.json"

    def _log(self, event: str, **values: object) -> None:
        elapsed_s = max(monotonic() - self.start_s, 1e-9)
        with self.log_path.open("a", encoding="utf-8") as log:
            log.write(
                json.dumps(
                    {
                        "event": event,
                        "time_s": time(),
                        "priority": self.current_priority,
                        "attempts": self.episodes.rules.attempts,
                        "failures": self.episodes.rules.failures,
                        "eps_per_min": self.episodes.rules.attempts * 60 / elapsed_s,
                        **values,
                    }
                )
                + "\n"
            )

    def _audit_run(self) -> None:
        journals = []
        for name in self.node.names:
            path = self.node.status_directory / f"{name}.attempts.json"
            if path.exists():
                journals.extend(read_json(path)["attempts"])
        rules = StopRules()
        for attempt in sorted(journals, key=lambda row: row["time_s"]):
            if rules.record(attempt["error"]):
                write_json(self.episodes.stop_file, {"reason": rules.reason})
                return

    def _publish_journal(self) -> None:
        journal_path = self.node.status_directory / f"{self.node.name}.attempts.json"
        with self.episodes.guard:
            if self._journal_count < len(self.episodes.journal):
                write_json(journal_path, {"attempts": self.episodes.journal})
                self._journal_count = len(self.episodes.journal)

    def monitor(self) -> None:
        """Publish cross-node exception observations, RAM and periodic progress."""
        while True:
            self._publish_journal()
            if self.node.name == self.node.names[0] and not self.episodes.stop_file.exists():
                self._audit_run()
            now_s = monotonic()
            if now_s >= self.next_ram_s:
                memory = Path("/proc/meminfo").read_text()
                available_kib = int(
                    next(
                        line.split()[1]
                        for line in memory.splitlines()
                        if line.startswith("MemAvailable:")
                    )
                )
                self._log("ram", available_kib=available_kib)
                self.next_ram_s = now_s + 60
            if now_s - self.previous_status_s >= 600:
                self._log("status")
                print(
                    f"{self.node.name} P{self.current_priority}: {self.episodes.rules.attempts} "
                    f"attempts, {self.episodes.rules.failures} exceptions",
                    flush=True,
                )
                self.previous_status_s = now_s
            if self.finished.wait(2):
                self._publish_journal()
                return

    def start_monitor(self) -> Thread:
        """Start monitoring before episode scheduling."""
        thread = Thread(target=self.monitor)
        thread.start()
        return thread

    def _read_line(self, path: Path, *, verify: bool = True) -> dict | None:
        try:
            row = read_json(path)
        except (FileNotFoundError, ValueError):
            return None
        if row.get("cell_plan_sha256") != self.episodes.store.plan_hash:
            raise ValueError(f"line has a different cell plan: {path}")
        if verify and ("artifacts" not in row or not self.episodes.store.matches(row["artifacts"])):
            return None
        return row

    def _write_line(self, line: WorkLine, report: dict) -> dict:
        row = {
            "policy": line.policy,
            "test": line.cells[0].test,
            "priority": line.priority,
            "line_id": line.identifier,
            "cell_plan_sha256": self.episodes.store.plan_hash,
            **report,
        }
        write_json(self._edge_path(line), row)
        return row

    def _prepare(self, line: WorkLine) -> LineWork:
        old = self._read_line(self._edge_path(line))
        cached = old if old and old["complete"] else None
        evidence = LineEpisodes(line.policy)
        search = self.search_type(
            line.cells,
            partial(self._check, evidence),
            self.ranges[line.policy].allows,
            self.options,
            prefetch=partial(self._prefetch, line.policy) if self.is_seed_parallel else None,
        )
        if cached is None:
            search.coarse_screen()
        return LineWork(line, cached, search, evidence)

    def _check(
        self,
        evidence: LineEpisodes,
        cell: Cell,
        seed_index: int,
        audit: bool = False,
    ) -> EpisodeOutcome:
        directory = EPISODES / evidence.policy / cell.identifier
        key = f"{seed_index:03d}"
        outcome = self.episodes.check(evidence.policy, cell, seed_index, audit, max_attempts=3)
        saved = self.episodes.store.artifacts(directory, key)
        if saved is not None:
            evidence.artifacts.update(saved)
        else:
            evidence.incomplete.append((directory / key).as_posix())
        return outcome

    def _prefetch(self, policy: str, cell: Cell, seed_count: int, is_audit: bool) -> None:
        """Run a cell's seeds side by side until the first non-passing one.

        Only the episode cache is filled: the sequential check then reads the same rows in
        seed order, so decisions and line reports match the one-seed-at-a-time search. Seeds
        not yet started after a non-passing seed are cancelled.
        """
        futures: list[Future] = [
            self.seed_pool.submit(
                self.episodes.check, policy, cell, seed_index, is_audit, max_attempts=1
            )
            for seed_index in range(seed_count)
        ]
        for index, future in enumerate(futures):
            if future.result() != "pass":
                for later in futures[index + 1 :]:
                    later.cancel()
                return

    def _finish(self, work: LineWork, audits: dict) -> dict:
        line, search = work.line, work.search
        selected = set(audits.get(f"{line.policy}/{line.cells[0].test}", {}).get("audited", []))
        indices = [index for index in work.candidates if line.cells[index].identifier in selected]
        if work.cached:
            if work.cached["audited"] == [line.cells[index].identifier for index in indices]:
                return work.cached
            search.coarse_screen()
        search.audit(indices)
        confirmed_index = search.confirm()
        return self._write_line(
            line,
            search.report(confirmed_index)
            | {
                "audit_candidates": search.pruned,
                "artifacts": work.episodes.artifacts,
                "incomplete_episodes": sorted(set(work.episodes.incomplete)),
                "complete": not work.episodes.incomplete,
                "out_of_range": [
                    line.cells[index].identifier
                    for index, state in search.coarse.items()
                    if state == "out_of_range"
                ],
            },
        )

    def _extra(self, line: WorkLine, original: WorkLine) -> dict:
        path = self._edge_path(line)
        previous = self._read_line(path, verify=False)
        report = self._read_line(self._edge_path(original))
        if not report or not report["complete"]:
            return {"line_id": line.identifier, "complete": False, "incomplete_episodes": []}
        index = report["hardest_confirmed_index"]
        skipped = {"second_neighbour_cell_id": None, "complete": True, "artifacts": {}}
        if report["edge_cell_id"] is None or index < 2:
            return self._write_line(line, skipped)
        cell = line.cells[index - 2]
        if not self.ranges[line.policy].allows(cell):
            return self._write_line(line, skipped)
        if previous and previous.get("second_neighbour_cell_id") == cell.identifier:
            cached = self._read_line(path)
            if cached and cached["complete"]:
                return cached
        lock = self._extra_locks[
            int(cell.identifier.rsplit("-", 1)[1], 16) % len(self._extra_locks)
        ]
        with lock:
            return self._extra_seeds(line, cell, previous)

    def _extra_seeds(self, line: WorkLine, cell: Cell, previous: dict | None) -> dict:
        directory = self.output / EPISODES / line.policy / cell.identifier
        start = None
        if previous and previous.get("second_neighbour_cell_id") == cell.identifier:
            start = previous["start_seed_index"]
        if start is None:
            indices = [int(path.name.split(".", 1)[0]) for path in directory.glob("*.receipt.json")]
            start = max(indices, default=-1) + 1
        report = {"second_neighbour_cell_id": cell.identifier, "start_seed_index": start}
        self._write_line(line, report | {"complete": False, "artifacts": {}})
        evidence = LineEpisodes(line.policy)
        outcomes = [
            self._check(evidence, cell, index)
            for index in range(start, start + self.options.confirmation_seeds)
        ]
        return self._write_line(
            line,
            report
            | {
                "outcomes": outcomes,
                "artifacts": evidence.artifacts,
                "incomplete_episodes": evidence.incomplete,
                "complete": not evidence.incomplete,
            },
        )

    def _audits(
        self, priority: int, lines: list[WorkLine], local: list[LineWork], prior: dict
    ) -> dict:
        directory = self.node.status_directory
        paths = {
            name: directory / f"P{priority}.{name}.candidates.json" for name in self.node.names
        }
        allocation = directory / f"P{priority}.audit.json"
        write_json(paths[self.node.name], {work.line.identifier: work.candidates for work in local})
        while not self.episodes.stop_file.exists():
            if allocation.exists():
                return read_json(allocation)
            if self.node.name == self.node.names[0] and all(
                path.exists() for path in paths.values()
            ):
                candidates = {}
                for path in paths.values():
                    candidates.update(read_json(path))
                audits = allocate_audits(lines, candidates, prior, self.options)
                write_json(allocation, audits)
                return audits
            self.finished.wait(0.25)
        return prior

    def _barrier(self, priority: int, incomplete: list[dict]) -> bool:
        marker = f"P{priority}."
        release = self.node.status_directory / f"P{priority}.release"
        self._publish_journal()
        write_json(
            self.node.status_directory / f"{marker}{self.node.name}", {"incomplete": incomplete}
        )
        while not self.episodes.stop_file.exists():
            if release.exists():
                return bool(read_json(release)["continue"])
            if self.node.name == self.node.names[0] and all(
                (self.node.status_directory / f"{marker}{name}").exists()
                for name in self.node.names
            ):
                self._audit_run()
                should_continue = self.episodes.can_start()
                write_json(release, {"continue": should_continue})
                return should_continue
            self.finished.wait(0.25)
        return False

    def run(self, queue: list[WorkLine], last_priority: int) -> bool:
        """Drain each priority before any node begins the next one."""
        originals = {(line.policy, line.cells): line for line in queue if line.priority != 6}
        audits: dict = {}
        incomplete: list[dict] = []
        with (
            ThreadPoolExecutor(self.node.workers) as pool,
            ThreadPoolExecutor(self.node.workers) as self.seed_pool,
        ):
            for priority in PRIORITIES[:last_priority]:
                if self.episodes.stop_file.exists():
                    break
                self.current_priority = priority
                self._log("start")
                shard = node_lines(queue, priority, self.node.names, self.node.name)
                if priority == 6:
                    reports = list(
                        pool.map(
                            lambda line: self._extra(line, originals[line.policy, line.cells]),
                            shard,
                        )
                    )
                else:
                    work = list(pool.map(self._prepare, shard))
                    lines = [line for line in queue if line.priority == priority]
                    audits = self._audits(priority, lines, work, audits)
                    reports = list(pool.map(partial(self._finish, audits=audits), work))
                pending = [
                    {
                        "priority": priority,
                        "line_id": report["line_id"],
                        "episodes": report.get("incomplete_episodes", []),
                    }
                    for report in reports
                    if not report["complete"]
                ]
                incomplete.extend(pending)
                self._log("done", complete_lines=len(shard) - len(pending), total_lines=len(shard))
                if not self._barrier(priority, pending):
                    break
        if self.node.name == self.node.names[0] and not self.episodes.stop_file.exists():
            self._audit_run()
        if self.node.name == self.node.names[0]:
            all_pending = []
            for priority in PRIORITIES[:last_priority]:
                for name in self.node.names:
                    path = self.node.status_directory / f"P{priority}.{name}"
                    if path.is_file():
                        all_pending.extend(read_json(path)["incomplete"])
            write_json(self.node.status_directory / "incomplete.json", {"lines": all_pending})
            incomplete = all_pending
        write_json(
            self.output / f"node_{self.node.name}.json",
            {
                "attempts": self.episodes.rules.attempts,
                "exceptions": self.episodes.rules.failures,
                "status": (
                    "stopped"
                    if self.episodes.stop_file.exists()
                    else ("incomplete" if incomplete else "finished")
                ),
                "incomplete": incomplete,
                "pid": os.getpid(),
                "elapsed_s": monotonic() - self.start_s,
                "errors": self.episodes.first_errors,
            },
        )
        return not incomplete and not self.episodes.stop_file.exists()


class AllCellsStages(Stages):
    """Stages whose lines run every in-range cell with the confirmation seeds."""

    search_type = AllCellsEdgeSearch
