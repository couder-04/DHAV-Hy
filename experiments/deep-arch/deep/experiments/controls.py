"""Control runs of the graph: S1R smoke, S1A LR / bf16 branch, and the K1-K5 controls.

The variant and seed of each control are read from its adapter in deep.jobs.graph.gpu_runs (the
`train_config(ctx, arm, seed, variant)` calls), so they are not written twice.
"""

import ast
import inspect

from deep.experiments.experiment import Experiment
from deep.experiments.graph_source import (
    PLAN,
    graph_rules,
    graph_tasks,
    is_task_wired,
    reference_aliases,
)
from deep.jobs.graph.adapters import REAL
from deep.jobs.graph.training_runs import SMOKE_VARIANTS

CONTROL_IDS = ("S1R", "S1A", "K1", "K2", "K3", "K4", "K5")


def adapter_runs(task_id: str) -> list[tuple[int, str]]:
    """Return the literal (seed, variant) of every train_config call in one task adapter."""
    tree = ast.parse(inspect.getsource(REAL[task_id]))
    runs = []
    for node in ast.walk(tree):
        is_call = isinstance(node, ast.Call) and getattr(node.func, "id", "") == "train_config"
        if not is_call or len(node.args) < 4:
            continue
        seed_node, variant_node = node.args[2], node.args[3]
        if isinstance(seed_node, ast.Constant) and isinstance(variant_node, ast.Constant):
            runs.append((int(seed_node.value), str(variant_node.value)))
    return list(dict.fromkeys(runs))


def _budget(variant: str) -> str:
    rules = graph_rules()
    updates = rules["smoke_updates"] if variant in SMOKE_VARIANTS else rules["updates"]
    return f"updates {updates}"


def entries() -> list[Experiment]:
    """Return one entry per control task and variant, in graph order."""
    aliases = reference_aliases()
    result = []
    for task in graph_tasks():
        if task.id not in CONTROL_IDS:
            continue
        arm = task.arm or task.params.get("arm") or "none"
        for seed, variant in adapter_runs(task.id):
            result.append(
                Experiment(
                    name=f"{task.key}:{variant}",
                    arm=arm,
                    seeds=(seed,),
                    variant=variant,
                    budget=_budget(variant),
                    stage="s2",
                    plan_section=f"{PLAN} {task.id}",
                    source="rules.json",
                    is_wired=is_task_wired(task.id),
                    aliases=aliases.get(arm, ()),
                )
            )
    return result
