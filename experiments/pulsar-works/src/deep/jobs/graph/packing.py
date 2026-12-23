"""PK0 / PK: the packing number, n identical smoke runs at once on one card."""

from concurrent.futures import ThreadPoolExecutor
from typing import Any

from deep.jobs.graph.context import GraphContext
from deep.jobs.graph.task_model import Task
from deep.jobs.graph.training_runs import train, train_config
from deep.jobs.scheduling.call import Call

PACK_TOLERANCE = 1e-3  # PK: packed final loss equals alone within this


def packing_number(ctx: GraphContext, total_ups: dict[int, float]) -> int:
    """Return the smallest run count beyond which total updates/s grows less than pack.min_gain."""
    run_counts = sorted(total_ups)
    pick = run_counts[0] if run_counts else 1
    min_gain = float(ctx.rules["pack"].get("min_gain", 0.05))
    for fewer, more in zip(run_counts, run_counts[1:], strict=False):
        if total_ups[more] >= total_ups[fewer] * (1 + min_gain):
            pick = more
        else:
            break
    return min(pick, int(ctx.rules["pack"].get("max_per_gpu", 8)))


def pk(call: Call, task: Task, variant: str = "pk") -> dict[str, Any]:
    """PK: n identical smoke runs at once on this card for n in pack.try; pick the packing number.

    Packed runs must equal the run alone within 1e-3 (final loss), else FALLBACK to 1 per card.
    """
    ctx = call.ctx
    arm = max(
        ctx.rules["arms"],
        key=lambda name: (
            ctx.rules["arm_cost"].get(name, 1.0) if name not in ctx.masks["arms"] else -1
        ),
    )
    config = train_config(ctx, arm, 0, variant)
    total_ups, alone_loss, is_equal = {}, None, True
    for run_count in ctx.rules["pack"]["try"]:
        if call.stop.is_set():
            break
        with ThreadPoolExecutor(run_count) as executor:
            runs = list(
                executor.map(
                    lambda index, count=run_count: train(call, config, f"n{count}_{index}"),
                    range(run_count),
                )
            )
        total_ups[run_count] = float(sum(float(done.get("ups") or 0) for _, done in runs))
        losses = [float(done["loss_last"]) for _, done in runs]
        if alone_loss is None:
            alone_loss = losses[0]
        is_equal &= all(abs(loss - alone_loss) <= PACK_TOLERANCE for loss in losses)
    if not is_equal:
        return {
            "ok": False, "scope": "FALLBACK", "fallback": {"pack": 1}, "pack": {"per_gpu": 1},
            "ups": total_ups,
        }  # fmt: skip
    pick = packing_number(ctx, total_ups)
    return {
        "ok": True,
        "pack": {"per_gpu": pick},
        "ups": total_ups,
        "arm": arm,
        "mode": "cuda streams",
    }


def pk0(call: Call, task: Task) -> dict[str, Any]:
    """PK0: the first packing number, on synthetic shapes."""
    return pk(call, task, "synthetic")
