"""Graph stage 3: the screen runs (E1, EX rounds, data-curve points), SC, N4, GATE4, P6, R.

The task table is kept as rows (ID, key, resource, scope, rule, then options), so Black is off
inside it.
"""

from deep.jobs.graph.builder import GraphBuilder
from deep.jobs.graph.rules_loader import family_of
from deep.jobs.graph.spawn import spawn_post_gate4
from deep.jobs.graph.task_model import key, score_key


def add_run_tasks(builder: GraphBuilder) -> None:
    """E1 per arm and round 0..S-1 (the comparison); EX rounds and curve points (idle only)."""
    rules, train_cost, round_count = builder.rules, builder.train_cost, builder.round_count
    updates = int(rules["updates"])
    extra_rounds = int(rules["ex"].get("rounds", 0))
    for arm in builder.arms:
        family_keys = [key("S1A", other) for other in rules["families"][family_of(rules, arm)]]
        # One options dict per arm, shared by its runs (as the graph always built it).
        base = dict(
            needs=[key("GATE2", arm), "GATE3", key("K3", arm)],
            after=["PK"] + family_keys,
            arm=arm,
            retries=1,
        )
        # fmt: off
        for seed in range(round_count):
            builder.add(
                "E1", key("E1", arm, f"s{seed}"), "gpu", "ARM",
                "fixed updates; checkpoint verified; output contract M25; N6 receipt",
                seed=seed, cost=train_cost(arm, updates), params={"variant": "e1"}, **base,
            )
        for seed in range(round_count, round_count + extra_rounds):
            builder.add(
                "EX", key("EX", arm, f"s{seed}"), "gpu", "NONE",
                "extra seed round (complete rounds only compare)",
                seed=seed, cost=train_cost(arm, updates), priority=-1,
                params={"variant": "ex", "round": seed}, **base,
            )
        for fraction in rules["ex"].get("curve", []):
            builder.add(
                "EX", key("EX", arm, f"c{fraction}", "s0"), "gpu", "NONE",
                "data-curve point (report only)", seed=0,
                cost=train_cost(arm, updates * float(fraction)), priority=-1,
                params={"variant": "curve", "frac": float(fraction)}, **base,
            )
        # fmt: on


def add_score_and_final_tasks(builder: GraphBuilder) -> None:
    """SC per run, N4, GATE4 per guess group, P6 (spawns the post-GATE4 work), R."""
    rules = builder.rules
    runs = [task for task in builder.tasks if task.id in ("E1", "EX")]
    # fmt: off
    for run in runs:
        builder.add(
            "SC", score_key(run.key), "cpu", "NONE",
            "per-cell tables; cells under 100 episodes marked insufficient",
            needs=[run.key], after=["C2", key("K4", run.arm)], arm=run.arm, seed=run.seed,
            params={"run": run.key, "variant": run.params["variant"]},
        )
    e1_keys = [run.key for run in runs if run.id == "E1"]
    builder.add(
        "N4", "N4", "cpu", "HEAD", "motor gain survives the fixed cap (paired-cap worlds)",
        needs=["XV"], after=e1_keys, params={"heads": ["motor"]},
    )
    e1_score_keys = [
        task.key for task in builder.tasks if task.id == "SC" and task.params["variant"] == "e1"
    ]
    for group in rules["guess_groups"]:
        builder.add(
            "GATE4", key("GATE4", group), "none", "NONE",
            "winner, tie set or INCOMPLETE; complete rounds; win rule; masks; theory-card check",
            needs=["WNULL", "N4"], after=e1_score_keys + ["K5"], group=group, cpus=0,
        )
    builder.add(
        "P6", "P6", "none", "NONE",
        "internal: plans L6, SC6, L7, GAIT, L8, L78B from GATE4 (rules.json rule)",
        after=[key("GATE4", group) for group in rules["guess_groups"]],
        spawn=spawn_post_gate4, cpus=0,
    )
    builder.add(
        "R", "R", "cpu", "NONE", "report written, also partial on the walltime signal",
        finally_=True, real_data=False,
    )
    # fmt: on
