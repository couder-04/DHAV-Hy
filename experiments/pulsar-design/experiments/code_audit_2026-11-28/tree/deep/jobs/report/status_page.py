"""The live status page: status.html (refreshes itself), status/status.json and three figures."""

import html
import json
import time
from pathlib import Path
from typing import Any

from deep.jobs import telemetry
from deep.jobs.graph.context import GraphContext
from deep.jobs.graph.task_model import Task
from deep.jobs.report.table_values import (
    job_tasks,
    number_text,
    state_counts,
    task_note,
    write_json,
)

TIMELINE_ROWS = 2000  # telemetry rows the live timeline draws


def status_figures(
    ctx: GraphContext, status_dir: Path, gpu_use: dict, telemetry_rows: list
) -> list[str]:
    """Draw the graph, GPU timeline and GPU hours; a figure error becomes a line of the page."""
    # deep.s2.plots loads matplotlib: only the page needs it.
    from deep.s2 import plots  # noqa: PLC0415

    figures = []
    try:
        figures.append(plots.plot_job_graph(job_tasks(ctx), ctx.state, status_dir / "graph.png"))
        timeline_rows = telemetry_rows[-TIMELINE_ROWS:] or None
        figures.append(
            plots.plot_gpu_timeline(gpu_use, status_dir / "gpu_timeline.png", timeline_rows)
        )
        figures.append(plots.plot_gpu_hours(gpu_use, status_dir / "gpu_hours.png"))
    except Exception as error:  # the page still shows the tables
        figures.append(f"figure error: {error!r}")
    return figures


def status_record(ctx: GraphContext, progress: dict, telemetry_rows: list) -> dict[str, Any]:
    """Return status/status.json: time, elapsed, counts, progress, masks, packing, stop, telemetry."""
    scheduler = ctx.sched
    return {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": round(time.time() - ctx.t0, 1),
        "counts": state_counts(ctx),
        "progress": progress,
        "masks": ctx.masks,
        "pack": ctx.pack,
        "stop": scheduler.stop_reason if scheduler else None,
        "telemetry_last": telemetry_rows[-len(ctx.gpus) :] if telemetry_rows else [],
    }


def task_row(ctx: GraphContext, task: Task) -> str:
    """Return the table row of one task: key, resource, scope, state, seconds, note."""
    seconds = number_text((ctx.results.get(task.key) or {}).get("_s"))
    return (
        f"<tr class='{html.escape(ctx.state.get(task.key, ''))}'><td>{html.escape(task.key)}</td>"
        f"<td>{task.resource}</td><td>{task.scope}</td><td>{ctx.state.get(task.key)}</td>"
        f"<td>{seconds}</td><td>{html.escape(task_note(ctx, task.key))}</td></tr>"
    )


def write_status(ctx: GraphContext) -> Path:
    """Write the live page: counts, projected finish, masks, the graph by state, GPU use."""
    out = ctx.out
    status_dir = out / "status"
    status_dir.mkdir(parents=True, exist_ok=True)
    scheduler = ctx.sched
    progress = scheduler.progress() if scheduler else {}
    gpu_use = scheduler.gpu_use() if scheduler else {}
    telemetry_rows = telemetry.read(out / "telemetry.csv")
    figures = status_figures(ctx, status_dir, gpu_use, telemetry_rows)
    status = status_record(ctx, progress, telemetry_rows)
    write_json(status_dir / "status.json", status)
    rows = "".join(task_row(ctx, task) for task in job_tasks(ctx))
    images = "".join(
        f"<img src='status/{Path(figure).name}' style='max-width:100%'><br>"
        for figure in figures
        if figure.endswith(".png")
    )
    page = f"""<!doctype html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="30">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>S2 job status</title>
<style>body{{font:13px sans-serif;margin:16px;background:#fff;color:#111}} table{{border-collapse:collapse}}
td,th{{border:1px solid #ccc;padding:2px 6px;font-size:12px}} .PASS td:nth-child(4){{background:#cfe9dd}}
.FAIL td:nth-child(4){{background:#f6c9b5}} .RUNNING td:nth-child(4){{background:#cde7f6}}
.BLOCKED td:nth-child(4),.MASKED td:nth-child(4){{background:#f3d9e8}}</style></head><body>
<h1>S2 job 1: status</h1>
<p>{status['time']} · elapsed {status['elapsed_s'] / 3600:.2f} h · {' · '.join(f'{k} {v}' for k, v in status['counts'].items() if v)}
{' · STOP: ' + html.escape(str(status['stop'])) if status['stop'] else ''}</p>
<p>GPU work left {number_text(progress.get('gpu_work_left_s'))} s at solo speed · projected finish in
{number_text(progress.get('projected_finish_s'))} s · live updates/s {number_text(progress.get('ups'))} · packing {ctx.pack.get('per_gpu')}
per card</p>
<p>masks: {html.escape(json.dumps({k: sorted(v) for k, v in ctx.masks.items() if v}))}</p>
{images}
<table><tr><th>task</th><th>resource</th><th>scope</th><th>state</th><th>s</th><th>note</th></tr>{rows}</table>
<p>Numbers: status/status.json, state.json, masks.json, gpu_use.json, telemetry.csv, events.jsonl.</p>
</body></html>"""
    (out / "status.html").write_text(page)
    return out / "status.html"
