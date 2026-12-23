"""Read rules.json and the graph-v2 task builder once for the families that come from the graph."""

from functools import lru_cache
from typing import Any

from deep.jobs.graph.adapters import REAL
from deep.jobs.graph.build import build
from deep.jobs.graph.rules_loader import load_rules

PLAN = "graph v2"  # deep.jobs.graph.build: "Return every graph v2 task for these rules and cards"


@lru_cache(maxsize=1)
def graph_rules() -> dict[str, Any]:
    """Return rules.json as the job loads it (checked, no override)."""
    return load_rules()


def is_task_wired(task_id: str) -> bool:
    """Return False when the graph adapter for this task id raises NotWired."""
    adapter = REAL.get(task_id)
    return adapter is not None and getattr(adapter, "__name__", "") != "not_wired"


@lru_cache(maxsize=1)
def graph_tasks() -> tuple[Any, ...]:
    """Return the tasks build() creates before GATE4 (later ones are spawned at run time)."""
    return tuple(build(graph_rules()))


def reference_aliases() -> dict[str, tuple[str, ...]]:
    """Map each rules.json arm to its other spellings in the screen and the round-1 job-1 plan.

    The round-1 plan (deep.experiments.e1_arms.NETS) maps its own names to trainer arch names; the
    screen uses the trainer arch names. An arm whose rules.json name differs from the arch name gets
    the arch name and the round-1 name as aliases.
    """
    # Imported here: e1_arms imports this module at its top.
    from deep.experiments.e1_arms import NETS  # noqa: PLC0415

    rules_arms = list(graph_rules()["arms"])
    aliases = {}
    for arm in rules_arms:
        round1_names = [name for name, arch in NETS.items() if arm in (name, arch)]
        if arm in NETS:
            round1_names.append(NETS[arm])
        aliases[arm] = tuple(sorted({name for name in round1_names if name != arm}))
    return aliases
