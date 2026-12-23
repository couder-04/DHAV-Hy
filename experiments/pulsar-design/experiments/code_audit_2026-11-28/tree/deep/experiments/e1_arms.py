"""E1 arm screen: the graph's E1 / EX runs, the screen job's arms and the round-1 job-1 net screen.

The arm lists of the screen job and of the round-1 job-1 plan live here; screen.py and
deep.training.experiments read them, so each list is written once.
"""

from deep.experiments.experiment import Experiment
from deep.experiments.graph_source import (
    PLAN,
    graph_rules,
    graph_tasks,
    is_task_wired,
    reference_aliases,
)
from deep.experiments.run_groups import budget_text, group_by_seed

# Screen job arms (deep.jobs.screen --arms default); the reference arm is "h1" here.
SCREEN_ARMS = "h1,tcn,mtgru,lru,tok,tcn_store,lru_wide,mtgru_spread,mlp5,attn_full"
SCREEN_SEEDS = 3  # screen --seeds default: complete seed rounds

# Job 1 screen arms of the round-1 plan (graph v2, M04): the reference H1_noH5, a baseline, the
# offline ceiling, and the candidates A-D, each mapped to its trainer arch name.
NETS = {
    "H1_noH5": "h1",
    "mlp5": "mlp5",
    "offline_ref": "attn_full",
    "A_tcn": "tcn",
    "A_tcn_store": "tcn_store",
    "B_mtgru": "mtgru",
    "B_mtgru_spread": "mtgru_spread",
    "C_lru": "lru",
    "C_lru_wide": "lru_wide",
    "D_tok": "tok",
}
ROLE = {
    "H1_noH5": "reference",
    "mlp5": "baseline",
    "offline_ref": "ceiling",
}  # the rest: "candidate"
H1_NET = {
    "hidden": [256, 128],
    "act": "elu",
    "fades_s": [1.0, 3.0],
}  # H1 core, no H2 / H5 (trainer h1)


def _graph_entries() -> list[Experiment]:
    rules = graph_rules()
    aliases = reference_aliases()
    seeds_by_family: dict[tuple[str, str, str], list[int]] = {}
    for task in graph_tasks():
        if task.id not in ("E1", "EX"):
            continue
        variant = task.params["variant"]
        tag = f"{task.arm}:c{task.params['frac']}" if variant == "curve" else task.arm
        seeds_by_family.setdefault((task.id, tag, variant), []).append(int(task.seed))
    entries = []
    for (task_id, tag, variant), seeds in seeds_by_family.items():
        arm = tag.split(":")[0]
        fraction_text = f" x share {tag.split(':c')[1]}" if variant == "curve" else ""
        entries.append(
            Experiment(
                name=f"{task_id}[{tag}]",
                arm=arm,
                seeds=tuple(sorted(seeds)),
                variant=variant,
                budget=f"updates {rules['updates']}{fraction_text}",
                stage="s2",
                plan_section=f"{PLAN} {task_id}",
                source="rules.json",
                is_wired=is_task_wired(task_id),
                aliases=aliases.get(arm, ()),
            )
        )
    return entries


def arch_aliases(arch: str) -> tuple[str, ...]:
    """Names of one trainer arch in rules.json and the round-1 plan."""
    rules_arms = graph_rules()["arms"]
    names = {name for name, value in NETS.items() if value == arch}
    names |= {name for name in rules_arms if name in names or name == arch}
    return tuple(sorted(names - {arch}))


def _screen_entries() -> list[Experiment]:
    return [
        Experiment(
            name=f"screen[{arch}]",
            arm=arch,
            seeds=tuple(range(SCREEN_SEEDS)),
            variant="screen",
            budget="trainer default (--updates N sets it)",
            stage="s2",
            plan_section="unknown",
            source="screen",
            is_wired=True,
            aliases=arch_aliases(arch),
        )
        for arch in SCREEN_ARMS.split(",")
    ]


def _round1_net_screen_entries() -> list[Experiment]:
    # Imported here: deep.training.experiments imports this module at its top.
    from deep.training import experiments  # noqa: PLC0415

    entries = []
    for group in group_by_seed(experiments.net_screen()):
        config = group.first_config
        entries.append(
            Experiment(
                name=f"round1:job1:{group.family_name}",
                arm=config["arch"],
                seeds=group.seeds,
                variant="curve" if "train_frac" in config else "net_screen",
                budget=budget_text(config["train"]),
                stage="s2",
                plan_section=f"{PLAN} E1",
                source="round1",
                is_wired=True,
                aliases=arch_aliases(config["arch"]),
            )
        )
    return entries


def entries() -> list[Experiment]:
    """Return the E1 family: graph E1 / EX runs, screen arms, round-1 job-1 net screen."""
    return _graph_entries() + _screen_entries() + _round1_net_screen_entries()
