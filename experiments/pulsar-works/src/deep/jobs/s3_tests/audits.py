"""Allocate the pruning audit across all lines of each policy and test."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from math import ceil
from random import Random

from deep.jobs.s3_tests.planner import WorkLine
from deep.s3.edges import EdgeOptions


def allocate_audits(
    lines: Sequence[WorkLine],
    candidates: Mapping[str, list[int]],
    previous: dict,
    options: EdgeOptions,
) -> dict:
    """Add only the new cumulative quota as each priority becomes available."""
    groups: dict[tuple[str, str], set[str]] = defaultdict(set)
    for line in lines:
        groups[line.policy, line.cells[0].test].update(
            line.cells[index].identifier for index in candidates[line.identifier]
        )
    totals = previous.copy()
    for (policy, test), cells in groups.items():
        group = f"{policy}/{test}"
        prior = previous.get(group, {})
        seen = cells | set(prior.get("pruned", []))
        audited = set(prior.get("audited", []))
        count = ceil(len(seen) * options.audit_fraction) - len(audited)
        rng = Random(f"{options.audit_seed}:{group}:{lines[0].priority}")
        audited.update(rng.sample(sorted(cells - set(prior.get("pruned", []))), count))
        totals[group] = {"pruned": sorted(seen), "audited": sorted(audited)}
    return totals
