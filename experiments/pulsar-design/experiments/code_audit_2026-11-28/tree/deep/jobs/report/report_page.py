"""report/report.html: GATE4 table, every figure with its CSV and JSON, every task with its note."""

import html
import json
from pathlib import Path
from typing import Any

from deep.jobs.graph.context import GraphContext
from deep.jobs.report.table_values import task_note


def gate4_row(group_key: str, gate: dict[str, Any]) -> str:
    """Return the GATE4 table row of one guess group: verdict, winner, tie set, top arms, rounds."""
    cells = [group_key] + [
        str(gate.get(name)) for name in ("verdict", "winner", "tie_set", "top_arms", "rounds")
    ]
    return "<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in cells) + "</tr>"


def figure_entry(figure: str, report_dir: Path) -> str:
    """Return one figure with its CSV and JSON links, or the error line a figure left."""
    if not str(figure).endswith(".png"):
        return f"<p>{html.escape(str(figure))}</p>"
    relative = Path(figure).relative_to(report_dir)
    return (
        f"<figure><img src='{relative}' style='max-width:100%'><figcaption>{relative} · "
        f"<a href='{relative.with_suffix('.csv')}'>CSV</a> · "
        f"<a href='{relative.with_suffix('.json')}'>JSON</a></figcaption></figure>"
    )


def write_report_page(
    ctx: GraphContext, report_dir: Path, body: dict[str, Any], figures: list[str], tag: str
) -> None:
    """Write report/report.html from report.json's body, the figure list and the rounds tag."""
    gate4_rows = "".join(
        gate4_row(group_key, gate)
        for group_key, gate in sorted(body["gates"].items())
        if group_key.startswith("GATE4") and isinstance(gate, dict)
    )
    task_rows = "".join(
        f"<tr><td>{html.escape(task_key)}</td><td>{record['state']}</td>"
        f"<td>{html.escape(task_note(ctx, task_key))}</td></tr>"
        for task_key, record in body["tasks"].items()
    )
    images = [figure_entry(figure, report_dir) for figure in figures]
    gpu_use = body["gpu_use"]
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>S2 job report</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>body{{font:13px sans-serif;margin:16px;background:#fff;color:#111;max-width:1100px}}
table{{border-collapse:collapse}} td,th{{border:1px solid #ccc;padding:2px 6px;font-size:12px}}</style></head><body>
<h1>S2 job 1: report{' (PARTIAL: ' + html.escape(str(body['stop'])) + ')' if body['partial'] else ''}</h1>
<p>{body['time']} · {' · '.join(f'{k} {v}' for k, v in body['counts'].items() if v)} · {html.escape(tag)}</p>
<p>GPU: used {gpu_use.get('used_card_s', 0) / 3600:.2f} card-hours of {gpu_use.get('wall_card_s', 0) / 3600:.2f};
idle by cause {html.escape(json.dumps({k: round(v / 3600, 3) for k, v in gpu_use.get('idle_card_s', {}).items()}))}</p>
<h2>GATE4 per guess group</h2>
<table><tr><th>group</th><th>verdict</th><th>winner</th><th>tie set</th><th>top arms (L6)</th><th>rounds</th></tr>{gate4_rows}</table>
<p>The win rule here is the job's stand-in until the frozen rule is wired; the user chooses from this page.</p>
<h2>Figures</h2>{''.join(images)}
<h2>Every task</h2><table><tr><th>task</th><th>state</th><th>note</th></tr>{task_rows}</table>
<p>All numbers: report.json; masks.json, state.json, gpu_use.json, telemetry.csv, events.jsonl in the job folder.</p>
</body></html>"""
    (report_dir / "report.html").write_text(page)
