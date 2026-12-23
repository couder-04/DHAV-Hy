"""L7 stress inference: every E1 checkpoint of the GATE4 top arms scored per stress cell."""

from deep.experiments.experiment import Experiment
from deep.experiments.graph_source import graph_rules, is_task_wired
from deep.experiments.switches_l6 import TOP_ARMS


def entries() -> list[Experiment]:
    """Return one entry per L7 cell in rules.json order (inference only: no training budget)."""
    rules = graph_rules()
    stress = rules["l7"]
    seeds = range(int(rules["rounds"])) if stress.get("seeds", "all") == "all" else stress["seeds"]
    return [
        Experiment(
            name=f"L7[{cell}]",
            arm=TOP_ARMS,
            seeds=tuple(int(seed) for seed in seeds),
            variant=f"stress ({stress['mode']})",
            budget="inference on E1 checkpoints",
            stage="s2",
            plan_section="unknown",
            source="rules.json",
            is_wired=is_task_wired("L7"),
        )
        for cell in stress["cells"]
    ]
