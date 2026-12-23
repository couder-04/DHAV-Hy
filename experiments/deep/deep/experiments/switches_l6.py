"""L6 input switches on the GATE4 top arms (P6 spawns them at run time, so the arm is a rule)."""

from deep.experiments.experiment import Experiment
from deep.experiments.graph_source import graph_rules, is_task_wired

TOP_ARMS = "GATE4 top arms"  # rules.json l6_note: "top 2 arms per guess group (a rule, not a pick)"


def entries() -> list[Experiment]:
    """Return one entry per L6 switch in rules.json order."""
    rules = graph_rules()
    plan_section = rules["l6_note"].split(":")[0]  # "M12"
    return [
        Experiment(
            name=f"L6[{switch}]",
            arm=f"{TOP_ARMS} ({rules['l6']['top_per_group']} per group)",
            seeds=tuple(range(int(rules["rounds"]))),
            variant="switch",
            budget=f"updates {rules['updates']}",
            stage="s2",
            plan_section=plan_section,
            source="rules.json",
            is_wired=is_task_wired("L6"),
        )
        for switch in rules["l6"]["switches"]
    ]
