"""Data adapters: DP packs or verifies, DRAW and D1 data checks, RES loads the pack per GPU.

The data packages are imported when the task runs, so building the graph does not load them.
"""

from pathlib import Path
from typing import Any

from deep.jobs.graph.task_model import NotWired, Task
from deep.jobs.scheduling.call import Call


def dp(call: Call, task: Task) -> dict[str, Any]:
    """DP: verify the pack when it exists, else pack train+val from --data and --split."""
    from deep.data import pack  # noqa: PLC0415 - loaded when DP runs

    ctx = call.ctx
    if (ctx.packed / "manifest.json").exists():
        pack.verify(ctx.packed)
        return {"ok": True, "mode": "verified", "dir": str(ctx.packed)}
    if ctx.split is None or not ctx.data:
        raise NotWired("DP needs --data raw folders and --split")
    manifest = pack.PackWriter(ctx.data, ctx.split, ctx.packed).write()
    return {
        "ok": True,
        "mode": "packed",
        "dir": str(ctx.packed),
        "files": len(manifest.get("files", {})),
    }


def data_checks(call: Call, source: str | Path | list[str], **options: object) -> dict[str, Any]:
    """Run the cleaning checks on one source; FAIL fails, masked heads become HEAD masks."""
    from deep.data import cleaning  # noqa: PLC0415 - loaded when DRAW / D1 run

    checks = cleaning.checks(source, **options)
    cleaning.write(checks, call.dir)
    verdict = cleaning.verdict(checks)
    heads = [
        mask.get("head")
        for mask in checks.get("masks", [])
        if isinstance(mask, dict) and mask.get("head")
    ]
    return {
        "ok": verdict != "FAIL",
        "verdict": verdict,
        "masks": {"heads": {head: head_mask_reason(call) for head in heads}},
        "checks": sorted(name for name in checks if not name.startswith("_")),
    }


def head_mask_reason(call: Call) -> str:
    """Return the reason text of a head mask this task sets."""
    return f"{call.task.key} head mask"


def draw(call: Call, task: Task) -> dict[str, Any]:
    """DRAW: checks on the raw collect folders (L2.1, N2 usable share, N3 no cross-split copies)."""
    if not call.ctx.data:
        raise NotWired("DRAW needs --data raw folders")
    split_json = str(call.ctx.split) if call.ctx.split else None
    return data_checks(call, call.ctx.data, split_json=split_json)


def d1(call: Call, task: Task) -> dict[str, Any]:
    """D1: checks on the packed view (L2.2-L2.7, clocks, tags, push counts)."""
    return data_checks(call, call.ctx.packed)


def res_(call: Call, task: Task) -> dict[str, Any]:
    """RES: load the pack on this card's workers (hashes checked); report what is resident."""
    if call.ctx.pool is None:
        raise NotWired("no GPU pool")
    info = call.ctx.pool.load(call.gpu)
    return {"ok": bool(info.get("ok", True)), **info}
