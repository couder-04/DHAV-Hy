"""Post-GATE4 tasks: L6, SC6, L78B, L7, L8 and GAIT for the GATE4 top arms (P6 spawns them)."""

from deep.jobs.graph.builder import GraphBuilder
from deep.jobs.graph.context import GraphContext
from deep.jobs.graph.gates import top_arms
from deep.jobs.graph.task_model import Task, key, score_key


def spawn_post_gate4(ctx: GraphContext) -> list[Task]:
    """Return the post-GATE4 tasks for the GATE4 top arms.

    L6 [switch x arm x seed] -> SC6 -> L78B; L7 [checkpoint x cell]; L8 [checkpoint]; GAIT [arm].
    """
    rules = ctx.rules
    builder = GraphBuilder(rules, impl=getattr(ctx, "impl", {}) or {})
    round_count = builder.round_count
    updates = int(rules["updates"])
    l7_seeds = rules["l7"].get("seeds", "all")
    seeds = range(round_count) if l7_seeds == "all" else list(rules["l7"]["seeds"])
    # fmt: off
    for arm in top_arms(ctx):
        cost = builder.train_cost(arm, updates)
        for switch in rules["l6"]["switches"]:
            for seed in range(round_count):
                base_run = key("E1", arm, f"s{seed}")
                switch_run = builder.add(
                    "L6", key("L6", switch, arm, f"s{seed}"), "gpu", "ARM",
                    "same seeds and budget as the baseline",
                    needs=["P6"], arm=arm, seed=seed, cost=cost, retries=1, priority=0,
                    params={"variant": "switch", "switch": switch},
                )
                switch_score = builder.add(
                    "SC6", key("SC6", switch, arm, f"s{seed}"), "cpu", "NONE",
                    "same scoring and rule as SC",
                    needs=[switch_run.key], after=["C2"], arm=arm, seed=seed,
                    params={"run": switch_run.key, "base": base_run, "variant": "switch"},
                )
                builder.add(
                    "L78B", key("L78B", switch, arm, f"s{seed}"), "cpu", "ARM",
                    "as L7 and L8, for a variant that beat its base",
                    needs=[switch_score.key, "XV"], arm=arm, seed=seed,
                    params={"sc": switch_score.key, "base_sc": score_key(base_run)},
                )
        for seed in seeds:
            checkpoint_run = key("E1", arm, f"s{seed}")
            for cell in rules["l7"]["cells"]:
                builder.add(
                    "L7", key("L7", arm, f"s{seed}", cell), "gpu", "ARM",
                    "thresholds from rules.json, or report only",
                    needs=["P6", "XV", checkpoint_run], arm=arm, seed=seed, weight=0.25, cost=60.0,
                    params={"ckpt": checkpoint_run, "cell": cell},
                )
            builder.add(
                "L8", key("L8", arm, f"s{seed}"), "cpu", "ARM",
                "export max error 1e-4; exact determinism; N11 contract",
                needs=["P6", checkpoint_run], arm=arm, seed=seed, params={"ckpt": checkpoint_run},
            )
        builder.add(
            "GAIT", key("GAIT", arm), "gpu", "ARM",
            "held-out gait fit: gain drop within the rules share, or report only",
            needs=["P6", "SP"], arm=arm, seed=0, cost=cost, retries=1, params={"variant": "gait"},
        )
    # fmt: on
    return builder.tasks
