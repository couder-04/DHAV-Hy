"""Write the opt-in standard tables from the job's training inputs."""

from pathlib import Path
from typing import TYPE_CHECKING

from deep.standard_report.report import ReportOptions, report_source, write_report

if TYPE_CHECKING:
    from deep.jobs.graph.context import GraphContext


def write_graph_tables(ctx: "GraphContext") -> Path:
    """Write tables from the graph's raw input or pack and validation split."""
    if ctx.split is None:
        raise ValueError("The standard report requires --split")
    data = tuple(Path(folder) for folder in ctx.data) or (ctx.packed,)
    output = ctx.out / "report" / "standard"
    source = report_source(data, ctx.split)
    write_report(ctx.out, output, source, ReportOptions())
    return output


def write_screen_tables(pack: Path, split: Path, job_dir: Path) -> None:
    """Write tables from the screen's pack, split and job summary."""
    source = report_source((pack,), split)
    write_report(job_dir, job_dir / "report" / "standard", source, ReportOptions())
