"""Gate adapters: GATE1-GATE4, AUD, L78B, P6 top arms, theory claims, R (the final report)."""

import json
import math
from typing import Any

import numpy as np

from deep.jobs.graph.context import GraphContext
from deep.jobs.graph.rules_loader import arms_with, rules_relative_path
from deep.jobs.graph.scoring import complete_rounds, group_gain, win_rule
from deep.jobs.graph.task_model import NotWired, Task, key
from deep.jobs.scheduling.call import Call

DEFAULT_RANK_ROLES = ["reference", "candidate", "baseline"]
N6_TOLERANCE = 0.01  # supervised ticks and updates within 1 % of the median
BATCH_EPISODES = 8
CLAIMS_HEADING = "## Machine-readable claims"
JSON_FENCE = "```json"


def gate(call: Call, task: Task) -> dict[str, Any]:
    """GATE1 / GATE3: pass once the needs are satisfied (the scheduler checked); record masks."""
    ctx = call.ctx
    return {
        "ok": True,
        "masks": {},
        "masks_file": str(ctx.out / "masks.json"),
        "masked": {kind: sorted(masked) for kind, masked in ctx.masks.items() if masked},
    }


def gate2(call: Call, task: Task) -> dict[str, Any]:
    """GATE2: the arm passed S1A and AUD, and the minimum arm set (M04) is still reachable."""
    ctx, minimum = call.ctx, call.ctx.rules["min_arm_set"]
    alive = [arm for arm in ctx.rules["arms"] if arm not in ctx.masks["arms"]]
    role = ctx.rules["arms"]
    shortfalls = [f"{arm} failed" for arm in minimum.get("required", []) if arm not in alive]
    if sum(role[arm] == "baseline" for arm in alive) < int(minimum.get("baselines", 1)):
        shortfalls.append("no baseline left")
    if sum(role[arm] == "candidate" for arm in alive) < int(minimum.get("candidates", 2)):
        shortfalls.append("fewer than the minimum candidates left")
    if shortfalls:
        return {"ok": False, "scope": "ALL", "min_arm_set": shortfalls}
    return {"ok": True, "alive": alive}


def gate3(call: Call, task: Task) -> dict[str, Any]:
    """GATE3: K2 passed; K1 head masks and K3 arm masks are in place (same record as GATE1)."""
    return gate(call, task)


def top_arms(ctx: GraphContext) -> list[str]:
    """Return the arms for L6 and the robustness work: each guess group's GATE4 top arms, joined.

    The order is the order the GATE4 tasks finished.
    """
    arms = []
    for task_key, result in ctx.results.items():
        if task_key.startswith("GATE4[") and ctx.state.get(task_key) == "PASS":
            for arm in result.get("top_arms", []):
                if arm not in arms:
                    arms.append(arm)
    return arms


def off_budget_fields(record: dict[str, Any], median: dict[str, float]) -> list[str]:
    """Return the N6 fields where one arm's S1A record leaves the shared budget."""
    bad = [
        name
        for name in median
        if median[name] > 0
        and abs(float(record.get(name) or 0) - median[name]) > N6_TOLERANCE * median[name]
    ]
    if int(record.get("batch_episodes") or 0) != BATCH_EPISODES:
        bad.append("batch_episodes")
    if record.get("h5"):
        bad.append("h5 on")
    return bad


def aud(call: Call, task: Task) -> dict[str, Any]:
    """AUD: N6 across arms (ticks and updates within 1 %, batch 8, H5 off).

    One arm off the budget fails in scope ARM, more than half in scope ALL.
    """
    ctx = call.ctx
    records = {
        arm: ctx.result(key("S1A", arm)).get("n6", {})
        for arm in ctx.rules["arms"]
        if ctx.state.get(key("S1A", arm)) == "PASS"
    }
    if not records:
        return {"ok": False, "scope": "ALL", "note": "no S1A passed"}
    median = {
        name: float(np.median([float(record.get(name) or 0) for record in records.values()]))
        for name in ("updates", "supervised_ticks")
    }
    off_arms = [arm for arm, record in records.items() if off_budget_fields(record, median)]
    if not off_arms:
        return {"ok": True, "median": median, "arms": sorted(records)}
    return {
        "ok": False,
        "scope": "ALL" if len(off_arms) > len(records) / 2 else "ARM",
        "arms": off_arms,
        "median": median,
    }


def arm_gains(
    ctx: GraphContext, ranked_arms: list[str], rounds: list[int], heads: list[str]
) -> dict[str, tuple[float, float]]:
    """Return {arm: (mean group gain over the rounds, SE)} for live arms scored in every round.

    The SE joins the mean squared head SE and the seed spread: sqrt((mean SE^2 + var) / rounds).
    """
    per_arm = {}
    for arm in ranked_arms:
        if arm in ctx.masks["arms"]:
            continue
        gains, ses = [], []
        for seed in rounds:
            score = ctx.result(key("SC", f"E1:{arm}/s{seed}")).get("score", {"cells": {}})
            gain, se = group_gain(score, heads)
            if gain is not None:
                gains.append(gain)
                ses.append(se or 0.0)
        if len(gains) == len(rounds):
            spread = float(np.var(gains, ddof=1)) if len(gains) > 1 else 0.0
            se_joint = math.sqrt((np.mean(np.square(ses)) + spread) / len(gains))
            per_arm[arm] = (float(np.mean(gains)), se_joint)
    return per_arm


def gate4(call: Call, task: Task) -> dict[str, Any]:
    """GATE4 per guess group: complete rounds 0..S-1, heads not masked, then the win rule."""
    ctx, group = call.ctx, task.group
    main_rounds = int(ctx.rules["rounds"])
    ranked_arms = arms_with(ctx.rules, *ctx.rules.get("rank_roles", DEFAULT_RANK_ROLES))
    rounds = [seed for seed in complete_rounds(ctx, ranked_arms) if seed < main_rounds]
    masked = set(ctx.masks["heads"]) | set(ctx.result("K5").get("ceiling_masks", []))
    group_heads = ctx.rules["guess_groups"][group]
    heads = [head for head in group_heads if head not in masked]
    base = {
        "group": group,
        "rounds": rounds,
        "heads": heads,
        "masked_heads": sorted(set(group_heads) & masked),
    }
    if len(rounds) < main_rounds or not heads:
        return {"ok": True, "verdict": "INCOMPLETE", "top_arms": [], **base}
    per_arm = arm_gains(ctx, ranked_arms, rounds, heads)
    z = float(ctx.result("WNULL").get("z", ctx.rules.get("win_z", 2.0)))
    verdict, winner, tie_set = win_rule(per_arm, z)
    top_count = int(ctx.rules["l6"].get("top_per_group", 2))
    top = sorted(per_arm, key=lambda arm: -per_arm[arm][0])[:top_count]
    claims = theory_claims(ctx)
    return {
        "ok": True,
        "verdict": verdict,
        "winner": winner,
        "tie_set": tie_set,
        "top_arms": top,
        "z": z,
        "per_arm": {arm: {"gain": gain, "se": se} for arm, (gain, se) in per_arm.items()},
        "theory": {arm: claims.get(arm, {}).get(group) for arm in tie_set},
        **base,
    }


def theory_claims(ctx: GraphContext) -> dict[str, dict[str, str]]:
    """Return {arm: {group: 'can' | 'partly' | 'cannot'}} from the theory cards' JSON block.

    The block is the first json fence after "## Machine-readable claims" in the file
    rules.theory_cards (design/stages/02-theory-cards.md); {} when any part is missing.
    """
    cards_path = ctx.rules.get("theory_cards")
    if not cards_path:
        return {}
    cards_path = rules_relative_path(ctx, cards_path)
    if not cards_path.exists():
        return {}
    text = cards_path.read_text()
    block_start = text.find(JSON_FENCE, text.find(CLAIMS_HEADING))
    if block_start < 0:
        return {}
    block_end = text.find("```", block_start + len(JSON_FENCE))
    try:
        return json.loads(text[block_start + len(JSON_FENCE) : block_end]).get("claims", {})
    except json.JSONDecodeError:
        return {}


def l78b(call: Call, task: Task) -> dict[str, Any]:
    """L78B: an L6 variant that beat its base would get L7 and L8 (not wired yet)."""
    ctx = call.ctx
    variant_score = ctx.result(task.params["sc"]).get("score")
    base_score = ctx.result(task.params["base_sc"]).get("score")
    if not variant_score or not base_score:
        return {"ok": True, "skipped": "no score for the variant or its base"}
    heads = [
        head
        for group_heads in ctx.rules["guess_groups"].values()
        for head in group_heads
        if head not in ctx.masks["heads"]
    ]
    variant_gain, _ = group_gain(variant_score, heads)
    base_gain, _ = group_gain(base_score, heads)
    if variant_gain is None or base_gain is None or variant_gain <= base_gain:
        return {
            "ok": True, "skipped": "did not beat its base", "gain": variant_gain,
            "base_gain": base_gain,
        }  # fmt: skip
    raise NotWired("L7/L8 on an L6 variant (stress inference, export) not wired")


def r_(call: Call, task: Task) -> dict[str, Any]:
    """R: write the final report (also partial after a stop)."""
    # final_report reads theory_claims from this module: a top-level import would be a cycle.
    from deep.jobs.report import final_report  # noqa: PLC0415

    return {"ok": True, **final_report.final(call.ctx)}
