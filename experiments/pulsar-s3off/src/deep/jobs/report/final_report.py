"""The final report of task R (contract E, test plan 22): report/report.html and report.json.

Every gate and test with its numbers, per-run curves, guess x arm heatmaps per cell, gain vs time
since the start, before / after the first event, calibration, memory-probe retention, ceilings, seed
spread, theory vs outcome, GPU timeline and GPU-hours used vs idle by cause. Every figure has its
CSV and JSON next to it (plots.jobs.write_figure_table). Also partial, after SIGTERM.

Comparisons use complete seed rounds only (scoring.complete_rounds); when none is complete the
figures say so and show what finished. Gains are in nats per tick.
"""

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from deep.jobs import telemetry
from deep.jobs.graph.context import GraphContext
from deep.jobs.graph.gates import theory_claims
from deep.jobs.graph.rules_loader import arms_with
from deep.jobs.graph.scoring import group_gain
from deep.jobs.graph.task_model import key, safe
from deep.jobs.graph.training_runs import metrics
from deep.jobs.report.report_page import write_report_page
from deep.jobs.report.score_tables import mean_of_finite, reading, scores_by_round
from deep.jobs.report.table_values import clean_result, job_tasks, state_counts, write_json

DEFAULT_RANK_ROLES = ["reference", "candidate", "baseline"]
DEFAULT_CURVE_IDS = ["E1", "EX", "L6", "GAIT", "K5", "S1R"]
CALIBRATION_FIELDS = ("cover1", "cover95", "slope", "intercept")


class FinalReport:
    """Builds the figures and report.json of one job, section by section, in report order."""

    def __init__(self, ctx: GraphContext) -> None:
        # deep.s2.plots loads matplotlib: only R needs it.
        from deep.s2 import plots  # noqa: PLC0415

        self.plots = plots
        self.ctx = ctx
        self.rules = ctx.rules
        self.report_dir = ctx.out / "report"
        (self.report_dir / "runs").mkdir(parents=True, exist_ok=True)
        self.groups = self.rules["guess_groups"]
        self.ranked_arms = arms_with(self.rules, *self.rules.get("rank_roles", DEFAULT_RANK_ROLES))
        self.all_arms = list(self.rules["arms"])
        self.scores, self.complete = scores_by_round(ctx, self.all_arms)
        all_rounds = sorted({seed for arm in self.scores for seed in self.scores[arm]})
        self.rounds_used = self.complete if self.complete else all_rounds
        if self.complete:
            self.tag = f"complete rounds {self.complete}"
        else:
            self.tag = f"NO complete round (shown: rounds {self.rounds_used})"
        self.masked_heads = set(ctx.masks["heads"]) | set(ctx.result("K5").get("ceiling_masks", []))
        self.figures = []

    def figure(self, name: str, draw: Callable[..., str], *args: object, **options: object) -> None:
        """Draw one figure; a broken figure becomes a line of the report, it never stops R."""
        try:
            self.figures.append(draw(*args, **options))
        except Exception as error:  # one broken figure never stops R
            self.figures.append(f"{name}: error {error!r}")

    def scores_of(self, arm: str) -> list[dict]:
        """Return the arm's scores over the rounds used (rounds it has no score for left out)."""
        arm_scores = self.scores.get(arm, {})
        return [arm_scores[seed] for seed in self.rounds_used if arm_scores.get(seed)]

    def add_run_curves(self) -> None:
        """Per-run training curves of the runs whose ID is in rules run_curves_for."""
        wanted_ids = tuple(self.rules.get("run_curves_for", DEFAULT_CURVE_IDS))
        run_dirs = self.ctx.sched.run_dirs.items() if self.ctx.sched else []
        for task_key, run_dir in sorted(run_dirs):
            if task_key.split("[")[0] not in wanted_ids:
                continue
            rows = metrics(run_dir)
            if rows:
                path = self.report_dir / "runs" / f"{safe(task_key)}.png"
                self.figure(task_key, self.plots.plot_run_curves, rows, path, title=task_key)

    def add_heatmaps(self) -> None:
        """Guess x arm heatmap per cell: mean gain over the rounds used."""
        cells = sorted(
            {
                cell
                for arm in self.scores
                for seed in self.scores[arm]
                for cell in self.scores[arm][seed]["cells"]
            }
        )
        for cell in cells:
            table = {}
            for arm in self.all_arms:
                if arm not in self.scores:
                    continue
                gains_by_guess = {}
                for score in self.scores_of(arm):
                    for guess, entry in score["cells"].get(cell, {}).items():
                        gains_by_guess.setdefault(guess, []).append(entry["gain"])
                table[arm] = {
                    guess: mean_of_finite(gains) for guess, gains in gains_by_guess.items()
                }
            if table:
                title = f"Gain over prior, cell '{cell}' (nats/tick), {self.tag}"
                path = self.report_dir / f"heat_{cell}.png"
                self.figure(f"heat_{cell}", self.plots.plot_guess_arm_heat, table, path, title)

    def group_series(self) -> tuple[dict, dict, dict, list | None]:
        """Return per guess group and arm: gain per time bin, (before, after), gain per round.

        Each value is the mean over the group's heads that are not masked. The last element is the
        time-bin edges in s (None when no run has a score).
        """
        series, before_after, seed_gains, edges_s = {}, {}, {}, None
        for group, heads in self.groups.items():
            live_heads = [head for head in heads if head not in self.masked_heads]
            for arm in self.all_arms:
                if arm not in self.scores:
                    continue
                bins, before, after, per_round = [], [], [], []
                for score in self.scores_of(arm):
                    edges_s = score["time"]["edges_s"]
                    rows = [score["time"][head] for head in live_heads if head in score["time"]]
                    if rows:
                        bin_count = len(edges_s) - 1
                        bins.append(
                            [mean_of_finite([row[i] for row in rows]) for i in range(bin_count)]
                        )
                    split = score["before_after"]
                    before.append(
                        mean_of_finite([split.get(h, {}).get("before") for h in live_heads])
                    )
                    after.append(
                        mean_of_finite([split.get(h, {}).get("after") for h in live_heads])
                    )
                    per_round.append(group_gain(score, live_heads)[0])
                if bins:
                    series.setdefault(group, {})[arm] = [
                        mean_of_finite([row[i] for row in bins]) for i in range(len(bins[0]))
                    ]
                before_after.setdefault(group, {})[arm] = (
                    mean_of_finite(before),
                    mean_of_finite(after),
                )
                seed_gains.setdefault(group, {})[arm] = per_round
        return series, before_after, seed_gains, edges_s

    def calibration_means(self) -> dict[str, dict[str, float | None]]:
        """Return {arm: mean cover1, cover95, slope, intercept over its guesses and rounds}."""
        means = {}
        for arm in self.all_arms:
            values = {name: [] for name in CALIBRATION_FIELDS}
            for score in self.scores_of(arm):
                for calibration in score["calib"].values():
                    for name in CALIBRATION_FIELDS:
                        if name in calibration:
                            values[name].append(calibration[name])
            if any(values.values()):
                means[arm] = {name: mean_of_finite(found) for name, found in values.items()}
        return means

    def add_group_figures(self) -> None:
        """Gain vs time, before / after the first event, seed spread, calibration."""
        series, before_after, seed_gains, edges_s = self.group_series()
        calibration = self.calibration_means()
        plots, report_dir = self.plots, self.report_dir
        if series and edges_s:
            path = report_dir / "gain_vs_time.png"
            self.figure("gain_vs_time", plots.plot_gain_vs_time, series, edges_s, path)
        if before_after:
            path = report_dir / "before_after.png"
            self.figure("before_after", plots.plot_before_after, before_after, path)
        if seed_gains:
            self.figure("seed_bars", plots.plot_seed_bars, seed_gains, report_dir / "seed_bars.png")
        if calibration:
            path = report_dir / "calibration.png"
            self.figure("calibration", plots.plot_calibration, calibration, path)

    def add_probe_and_ceilings(self) -> None:
        """Memory-probe retention (K4) and the ceilings (K5) with the best ranked arm per head."""
        ctx = self.ctx
        probe = {
            arm: ctx.result(key("K4", arm)).get("probe")
            for arm in self.all_arms
            if ctx.result(key("K4", arm)).get("probe")
        }
        if probe:
            path = self.report_dir / "probe_retention.png"
            self.figure("probe", self.plots.plot_probe_retention, probe, path)
        ceiling = ctx.result("K5").get("ceiling") or {}
        if not ceiling:
            return
        best = {}
        for arm in self.ranked_arms:
            for score in self.scores_of(arm):
                for head, entry in score["cells"].get("all", {}).items():
                    if head in ceiling and (head not in best or entry["gain"] > best[head]["gain"]):
                        best[head] = {"arm": arm, "gain": entry["gain"]}
        path = self.report_dir / "ceilings.png"
        self.figure("ceilings", self.plots.plot_ceilings, ceiling, best, path)

    def theory_rows(self) -> list[dict[str, Any]]:
        """Return theory vs outcome per ranked arm and guess group (test plan 19.2)."""
        claims = theory_claims(self.ctx)
        rows = []
        for group in self.groups:
            gate4 = self.ctx.result(key("GATE4", group))
            z = float(gate4.get("z", self.rules.get("win_z", 2.0)))
            for arm in self.ranked_arms:
                arm_gain = (gate4.get("per_arm") or {}).get(arm)
                theory = claims.get(arm, {}).get(group)
                if arm_gain is None:
                    outcome = "no data"
                else:
                    is_known = arm_gain["gain"] is not None and arm_gain["se"] is not None
                    does = is_known and arm_gain["gain"] > z * arm_gain["se"]
                    outcome = "does" if does else "does not"
                rows.append(
                    {
                        "arm": arm,
                        "group": group,
                        "theory": theory,
                        "outcome": outcome,
                        "reading": reading(theory, outcome),
                    }
                )
        return rows

    def add_gpu_figures(self) -> dict[str, Any]:
        """GPU timeline, GPU hours and the job graph; return gpu_use for report.json."""
        ctx, plots, report_dir = self.ctx, self.plots, self.report_dir
        gpu_use = ctx.sched.gpu_use() if ctx.sched else {}
        telemetry_rows = telemetry.read(ctx.out / "telemetry.csv")
        timeline_path = report_dir / "gpu_timeline.png"
        self.figure(
            "gpu_timeline", plots.plot_gpu_timeline, gpu_use, timeline_path, telemetry_rows or None
        )
        self.figure("gpu_hours", plots.plot_gpu_hours, gpu_use, report_dir / "gpu_hours.png")
        graph_path = report_dir / "graph.png"
        self.figure("graph", plots.plot_job_graph, job_tasks(ctx), ctx.state, graph_path)
        return gpu_use

    def report_body(self, gpu_use: dict[str, Any], theory_rows: list[dict]) -> dict[str, Any]:
        """Return report.json: times, counts, rounds, gates, masks, every task, theory, GPU use."""
        ctx = self.ctx
        gates = {
            task_key: clean_result(ctx.results.get(task_key))
            for task_key in ctx.state
            if task_key.startswith("GATE")
        }
        tasks = {
            task_key: {
                "state": ctx.state[task_key],
                **(clean_result(ctx.results.get(task_key)) or {}),
            }
            for task_key in ctx.state
        }
        figures = [
            (
                str(Path(figure).relative_to(self.report_dir))
                if str(figure).startswith(str(self.report_dir))
                else figure
            )
            for figure in self.figures
        ]
        return {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "partial": bool(getattr(ctx, "partial", False)),
            "stop": ctx.sched.stop_reason if ctx.sched else None,
            "counts": state_counts(ctx),
            "rules_sha256": self.rules.get("_sha256"),
            "complete_rounds": self.complete,
            "rounds_used": self.rounds_used,
            "gates": gates,
            "masks": ctx.masks,
            "pack": ctx.pack,
            "measured_ups": ctx.measured_ups,
            "tasks": tasks,
            "theory_vs_outcome": theory_rows,
            "gpu_use": {name: value for name, value in gpu_use.items() if name != "intervals"},
            "figures": figures,
        }

    def write(self) -> dict[str, Any]:
        """Draw every section, write report.json and report.html; return the R result."""
        self.add_run_curves()
        self.add_heatmaps()
        self.add_group_figures()
        self.add_probe_and_ceilings()
        theory_rows = self.theory_rows()
        if theory_rows:
            path = self.report_dir / "theory_vs_outcome.png"
            self.figure("theory", self.plots.plot_theory_vs_outcome, theory_rows, path)
        gpu_use = self.add_gpu_figures()
        body = self.report_body(gpu_use, theory_rows)
        write_json(self.report_dir / "report.json", body)
        write_report_page(self.ctx, self.report_dir, body, self.figures, self.tag)
        report_path = str(self.report_dir / "report.html")
        return {"report": report_path, "partial": body["partial"], "figures": len(self.figures)}


def final(ctx: GraphContext) -> dict[str, Any]:
    """Task R: write the whole report (also partial: ctx.partial after a stop)."""
    result = FinalReport(ctx).write()
    if ctx.rules.get("standard_report", False):
        from deep.jobs.report.standard_tables import write_graph_tables  # noqa: PLC0415

        result["standard_report"] = str(write_graph_tables(ctx))
    return result
