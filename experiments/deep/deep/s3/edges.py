"""Coarse screening, pruning audits and edge confirmation."""

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from math import ceil
from random import Random
from typing import Literal

from deep.s3.harness.grid import Cell

CellOutcome = Literal["pass", "fail", "not_reached", "unavailable", "out_of_range"]
EpisodeOutcome = Literal["pass", "fail", "not_reached", "unavailable"]
EpisodeCheck = Callable[[Cell, int, bool], EpisodeOutcome]
# Runs a cell's first seeds ahead of the sequential check (cell, seed count, is audit). It only
# fills the episode cache, so every decision still reads the seeds in order.
EpisodePrefetch = Callable[[Cell, int, bool], None]


@dataclass(frozen=True)
class EdgeOptions:
    """Seed counts, audit fraction and confidence level for an edge."""

    coarse_seeds: int = 3
    confirmation_seeds: int = 30
    audit_fraction: float = 0.1
    confidence: float = 0.95
    audit_seed: int = 313


DEFAULT_EDGE_OPTIONS = EdgeOptions()


def zero_event_upper_bound(seed_count: int, confidence: float = 0.95) -> float:
    """Return the one-sided binomial upper bound after zero events."""
    return 1 - (1 - confidence) ** (1 / seed_count)


def all_easier_pass_index(
    outcomes: Mapping[int, str], cell_count: int, out_of_range: Collection[int] = ()
) -> int | None:
    """Return the D95 edge: the hardest cell whose easier in-range cells all passed.

    Parameters
    ----------
    outcomes
        Best known outcome per cell index, easy (0) to hard; a 30-seed
        confirmation outcome replaces the 3-seed coarse one.
    cell_count
        Number of cells on the line.
    out_of_range
        Indices the policy's declared command range excludes. They are
        skipped: they neither pass nor break the chain.

    Returns
    -------
    int or None
        Index of the edge cell, or None when the easiest in-range cell did
        not pass (D95: "no safe value"). A cell never run counts as not passed.
    """
    edge_index = None
    for index in range(cell_count):
        if index in out_of_range:
            continue
        if outcomes.get(index) != "pass":
            break
        edge_index = index
    return edge_index


def check_cell(
    cell: Cell,
    seed_count: int,
    run: EpisodeCheck,
    *,
    is_audit: bool = False,
    prefetch: EpisodePrefetch | None = None,
) -> EpisodeOutcome:
    """Stop evaluating a cell as soon as an unsafe or unavailable seed is seen."""
    if prefetch is not None:
        prefetch(cell, seed_count, is_audit)
    for seed_index in range(seed_count):
        outcome = run(cell, seed_index, is_audit)
        if outcome != "pass":
            return outcome
    return "pass"


class EdgeSearch:
    """Measure the passing and failing sides of one ordered policy line."""

    def __init__(
        self,
        line: Sequence[Cell],
        run: EpisodeCheck,
        in_range: Callable[[Cell], bool],
        options: EdgeOptions = DEFAULT_EDGE_OPTIONS,
        *,
        prefetch: EpisodePrefetch | None = None,
    ) -> None:
        self.line, self.run, self.options = line, run, options
        self.prefetch = prefetch
        self.coarse: dict[int, CellOutcome] = {
            index: "out_of_range" for index, cell in enumerate(line) if not in_range(cell)
        }
        self.confirmation: dict[int, EpisodeOutcome] = {}
        self.pruned: list[int] = []
        self.audited: list[int] = []
        self.surprises: list[int] = []

    def _check(self, cell: Cell, seed_count: int, *, is_audit: bool = False) -> EpisodeOutcome:
        return check_cell(cell, seed_count, self.run, is_audit=is_audit, prefetch=self.prefetch)

    def coarse_screen(self) -> None:
        """Screen easy to hard and collect the pruned tail for the shared audit."""
        failures = 0
        for index, cell in enumerate(self.line):
            if index in self.coarse:
                failures = 0
                continue
            if failures >= 2:
                self.pruned.append(index)
                continue
            self.coarse[index] = self._check(cell, self.options.coarse_seeds)
            failures = failures + 1 if self.coarse[index] == "fail" else 0

    def screen(self) -> None:
        """Screen and audit a standalone line."""
        self.coarse_screen()
        if self.pruned:
            requested = ceil(len(self.pruned) * self.options.audit_fraction)
            rng = Random(f"{self.options.audit_seed}:{self.line[0].identifier}")
            self.audit(rng.sample(self.pruned, requested))

    def audit(self, indices: Sequence[int]) -> None:
        """Screen the allocated pruned cells and expand a line on a surprise."""
        self.audited = sorted(indices)
        for index in self.audited:
            self.coarse[index] = self._check(
                self.line[index], self.options.coarse_seeds, is_audit=True
            )
            if self.coarse[index] == "pass":
                self.surprises.append(index)
        if self.surprises:
            for index in self.pruned:
                if index not in self.coarse:
                    self.coarse[index] = self._check(self.line[index], self.options.coarse_seeds)

    def _confirm(self, index: int) -> EpisodeOutcome:
        if index not in self.confirmation:
            self.confirmation[index] = self._check(
                self.line[index], self.options.confirmation_seeds
            )
        return self.confirmation[index]

    def confirm(self) -> int | None:
        """Confirm candidates from hardest to easiest across late failure reversals."""
        passing = sorted(
            (index for index, outcome in self.coarse.items() if outcome == "pass"),
            reverse=True,
        )
        hardest_pass = None
        has_failure = "fail" in self.coarse.values()
        for offset, index in enumerate(passing):
            outcome = self._confirm(index)
            has_failure |= outcome == "fail"
            if outcome != "pass":
                continue
            if hardest_pass is None:
                hardest_pass = index
            next_outcome = self.confirmation.get(index + 1, self.coarse.get(index + 1))
            if next_outcome == "fail":
                self._confirm_neighbour(passing[offset + 1 :])
                return index
            if not has_failure and offset >= 1:
                break
        return hardest_pass

    def _confirm_neighbour(self, easier: Sequence[int]) -> None:
        for index in easier:
            if self._confirm(index) in {"pass", "unavailable"}:
                break

    def report(self, confirmed_index: int | None) -> dict:
        """Return line decisions and certify an edge only against an adjacent failure."""
        edge = None
        outcomes = self.coarse | self.confirmation
        if confirmed_index is not None and outcomes.get(confirmed_index + 1) == "fail":
            edge = self.line[confirmed_index].identifier
        out_of_range = {index for index, state in self.coarse.items() if state == "out_of_range"}
        all_easier_index = all_easier_pass_index(outcomes, len(self.line), out_of_range)
        return {
            "cell_ids": [cell.identifier for cell in self.line],
            "coarse": self.coarse,
            "confirmation": self.confirmation,
            "pruned": [
                self.line[index].identifier for index in self.pruned if index not in self.coarse
            ],
            "audited": [self.line[index].identifier for index in self.audited],
            "audit_surprises": [self.line[index].identifier for index in self.surprises],
            "hardest_confirmed_index": confirmed_index,
            "edge_cell_id": edge,
            "edge_all_easier_pass": (
                self.line[all_easier_index].identifier if all_easier_index is not None else None
            ),
            "edge_all_easier_pass_index": all_easier_index,
            "zero_event_upper_bound": (
                zero_event_upper_bound(self.options.confirmation_seeds, self.options.confidence)
                if confirmed_index is not None
                else None
            ),
        }


class AllCellsEdgeSearch(EdgeSearch):
    """Run every in-range cell with the confirmation seeds (M0.11, D95).

    No pruning and no first-fail stop along the line. A cell still stops at
    its own first non-pass seed (``check_cell``). The coarse entry mirrors
    the confirmation so ``confirm`` and ``report`` read one map.
    """

    def coarse_screen(self) -> None:
        """Confirm every in-range cell, easy to hard."""
        for index in range(len(self.line)):
            if index not in self.coarse:
                self.coarse[index] = self._confirm(index)
