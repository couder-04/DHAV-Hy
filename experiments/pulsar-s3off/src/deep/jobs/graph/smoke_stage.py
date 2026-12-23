"""Graph stage 2: smoke runs and controls (S1R, S1A, K1-K5), packing (PK), AUD, GATE2, GATE3.

The task table is kept as rows (ID, key, resource, scope, rule, then options), so Black is off
inside it.
"""

from deep.jobs.graph.builder import GraphBuilder
from deep.jobs.graph.rules_loader import arms_with
from deep.jobs.graph.task_model import key


def add_smoke_tasks(builder: GraphBuilder) -> None:
    """S1R, S1A per arm, K1, K2, K3 per arm (each run on the smoke budget)."""
    rules, arms, train_cost = builder.rules, builder.arms, builder.train_cost
    res_keys = [key("RES", gpu) for gpu in builder.gpus]
    reference_arm = arms_with(rules, "reference")[0]
    smoke_updates = int(rules["smoke_updates"])
    lr_count = len(rules["lr"]["grid"])
    # fmt: off
    builder.add(
        "S1R", "S1R", "gpu", "ALL", "H1_noH5 finite; loss falls; same seed twice within 1e-3",
        needs=["GATE1"] + res_keys, arm=None, params={"arm": reference_arm},
        cost=train_cost(reference_arm, 2 * smoke_updates), retries=1,
    )
    for arm in arms:
        builder.add(
            "S1A", key("S1A", arm), "gpu", "ARM",
            "L3.1-L3.5; LR rule on val_fit; bf16 only if the branch matches fp32;"
            " parity 1e-4 (not offline_ref)",
            needs=["GATE1", key("C1A", arm)] + res_keys, after=["PK0"], arm=arm,
            cost=train_cost(arm, (lr_count + 1) * smoke_updates), retries=1,
        )
    for control_id in ("K1", "K2"):
        builder.add(
            control_id, control_id, "gpu", "HEAD" if control_id == "K1" else "ALL",
            "R2 > 0.95 per head (oracle input)" if control_id == "K1"
            else "gain over prior within 2 SE of 0 (shuffled labels)",
            needs=["S1R"], params={"arm": reference_arm},
            cost=train_cost(reference_arm, smoke_updates), retries=1,
        )
    for arm in arms:
        builder.add(
            "K3", key("K3", arm), "gpu", "ARM", "train loss near its floor (overfit 50 episodes)",
            needs=["S1R"] + ([key("S1A", arm)] if arm != reference_arm else []), arm=arm,
            cost=train_cost(arm, smoke_updates), retries=1,
        )
    # fmt: on


def add_gate_tasks(builder: GraphBuilder) -> None:
    """PK, AUD, GATE2 and K4 per arm, K5 on the offline_ref arm, GATE3."""
    rules, arms, train_cost = builder.rules, builder.arms, builder.train_cost
    reference_arm = arms_with(rules, "reference")[0]
    smoke_updates = int(rules["smoke_updates"])
    s1a_keys = [key("S1A", arm) for arm in arms]
    offline_arms = arms_with(rules, "offline_ref")
    offline_arm = offline_arms[0] if offline_arms else None
    is_k5_gate = bool(rules.get("k5_gates_e1"))
    # fmt: off
    builder.add(
        "PK", "PK", "gpu", "FALLBACK",
        "mix per arm; packed = alone within 1e-3 (fail: 1 process, 1 run per GPU)",
        needs=s1a_keys, exclusive=True,
        cost=lambda ctx: 3 * smoke_updates / min(ctx.ups(arm) for arm in arms),
    )
    builder.add(
        "AUD", "AUD", "cpu", "ARM",
        "supervised ticks and updates within 1 %; batch 8 episodes; H5 off (ALL if systemic)",
        needs=s1a_keys, cpus=1,
    )
    for arm in arms:
        builder.add(
            "GATE2", key("GATE2", arm), "none", "ARM",
            "arm passed S1A and AUD; minimum arm set still reachable",
            needs=[key("S1A", arm), "AUD"], arm=arm, cpus=0,
        )
        builder.add(
            "K4", key("K4", arm), "gpu", "NONE",
            "memory probe RMSE at 4 s and 8 s reported; no-pulse mu ~ 0, sigma ~ 1"
            " (crash or NaN: ARM)",
            needs=[key("S1A", arm)], arm=arm, cost=train_cost(arm, smoke_updates), retries=1,
        )
    builder.add(
        "K5", "K5", "gpu", "HEAD",
        "ceiling per head written; causal cue (ALL if no read head is learnable)",
        needs=[key("S1A", offline_arm)] if offline_arms else ["GATE1"], arm=offline_arm,
        params={"arm": offline_arm},
        cost=train_cost(offline_arm if offline_arms else reference_arm, rules["updates"]),
        retries=1,
    )
    builder.add(
        "GATE3", "GATE3", "none", "ALL", "K2 pass; K1 head masks; K3 arm masks"
        + ("; K5 ceiling masks" if is_k5_gate else " (K5 scores only, M09)"),
        needs=["K1", "K2"] + (["K5"] if is_k5_gate else []),
        after=[key("K3", arm) for arm in arms], cpus=0,
    )
    # fmt: on
