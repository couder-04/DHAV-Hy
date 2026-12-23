"""One registry of the planned Stage 2 experiments, read from the places that define them.

The places are rules.json with the graph-v2 task builder (deep.jobs.graph.build), the screen
job's arm list (deep.jobs.screen) and the round-1 plan of deep.training.experiments. Each
family module reads its source; nothing here copies a number by hand. Where two places spell one
arm differently, both spellings stay where they are used and the entry lists the other one under
`aliases`.
"""

from collections.abc import Iterable

from deep.experiments.experiment import SOURCES, Experiment


def _checked(experiments: Iterable[Experiment]) -> tuple[Experiment, ...]:
    entries = tuple(experiments)
    names = [entry.name for entry in entries]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"duplicate experiment names: {duplicates}")
    unknown_sources = sorted({entry.source for entry in entries} - set(SOURCES))
    if unknown_sources:
        raise ValueError(f"unknown experiment sources: {unknown_sources}")
    return entries


def build_registry() -> tuple[Experiment, ...]:
    """Read every family from its source and return the entries in family order."""
    # Imported here: the families read deep.training, which imports constants from two of them.
    from deep.experiments import (  # noqa: PLC0415
        controls,
        e1_arms,
        legacy_round1,
        round2,
        stress_l7,
        switches_l6,
    )

    return _checked(
        [
            *e1_arms.entries(),
            *controls.entries(),
            *switches_l6.entries(),
            *stress_l7.entries(),
            *legacy_round1.entries(),
            *round2.entries(),
        ]
    )


REGISTRY = build_registry()
EXPERIMENT_BY_NAME = {entry.name: entry for entry in REGISTRY}


def by_stage(stage: str) -> list[Experiment]:
    """Return the entries that test one stage, in registry order."""
    return [entry for entry in REGISTRY if entry.stage == stage]


def by_source(source: str) -> list[Experiment]:
    """Return the entries read from one source, in registry order."""
    if source not in SOURCES:
        raise ValueError(f"source {source!r}: one of {SOURCES}")
    return [entry for entry in REGISTRY if entry.source == source]
