"""Check the one-node pilot and publish its measured tier projections."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np

from deep.jobs.s3_tests.episodes import EPISODES, Episodes, episode_outcome
from deep.jobs.s3_tests.planner import (
    PolicyRange,
    WorkLine,
    estimated_stage_hours,
    estimated_tier_sizes,
    pilot_cells,
)
from deep.jobs.s3_tests.storage import atomic_write, write_json
from deep.s3.harness.grid import Cell
from deep.s3.harness.timeline import Phase


def _checks(episodes: Episodes, policy: str, cell: Cell, seed_index: int, row: dict) -> list[str]:
    failures = []
    phases = {"stand", "hold", "test", "standstill"}
    if cell.speed_m_s:
        phases.add("run_up")
    if cell.test != "T2" and (cell.speed_m_s or cell.test in {"T8a", "T8c"}):
        phases.add("stop_ramp")
    if not phases <= row["phases"].keys():
        failures.append("missing phases")
    if row["off_terrain"]:
        failures.append("off terrain")
    if not any(
        window["phase"] == Phase.STANDSTILL
        and np.isclose(window["duration_s"], 10, rtol=0, atol=row.get("period_s", 0.02) + 1e-9)
        for window in row["standstill"]
    ):
        failures.append("missing 10 s standstill")
    stored = episodes.store.read(EPISODES / policy / cell.identifier, f"{seed_index:03d}")
    if not stored or not stored.get("trace"):
        failures.append("missing trace")
    else:
        with np.load(episodes.store.output_dir / stored["trace"]) as trace:
            if not all(np.isfinite(trace[key]).all() for key in trace.files):
                failures.append("nonfinite trace")
            elif set(trace["phase"]) != {int(Phase[name.upper()]) for name in row["phases"]}:
                failures.append("trace phase mismatch")
    return failures


def _determinism_cells(eligible: list[tuple[str, Cell]], policies: dict) -> list[tuple[str, Cell]]:
    selected = []
    for policy in policies:
        cells = [cell for name, cell in eligible if name == policy]
        count = min(3, len(cells))
        selected.extend((policy, cells[index * len(cells) // count]) for index in range(count))
    return selected


def _compare_traces(episodes: Episodes, policy: str, cell: Cell) -> bool | None:
    directory = EPISODES / policy / cell.identifier
    baseline = None
    identical = True
    for seed_index in range(3):
        row = episodes.store.read(directory, f"{seed_index:03d}")
        if row is None:
            return None
        with np.load(episodes.store.output_dir / row["trace"]) as trace:
            values = {
                name: (array.dtype, array.shape, array.tobytes()) for name, array in trace.items()
            }
        if baseline is None:
            baseline = values
        else:
            identical = identical and values == baseline
    return identical


def _markdown(report: dict) -> bytes:
    lines = [
        "# S3 pilot",
        "",
        f"Status **{report['status']}**",
        "",
        f"Completed {report['completed']} of {report['eligible']} executable cells. "
        f"{report['out_of_range']} recorded as out of range.",
        f"Exceptions {report['exceptions']}. Validation failures {len(report['failures'])}.",
        f"Test action timeouts {len(report.get('action_timeouts', []))}.",
        f"Measured {report['episodes_per_minute']:.2f} episodes/min and "
        f"{report['simulated_seconds_per_hour']:.0f} simulated seconds/hour.",
        "Projections use the slowest shard in each priority and equal per-worker "
        "rates on all nodes.",
        "",
        "| Tier | Estimated episodes | 3 nodes (h) | 4 nodes (h) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for tier, values in report["tiers"].items():
        hours = []
        for count, duration in values["projected_hours"].items():
            if duration is None:
                hours.append("Unavailable")
                continue
            fit = "fits" if values["fits_upper_budget"][count] else "over budget"
            hours.append(f"{duration:.2f} ({fit})")
        lines.append(f"| {tier} | {values['estimated_episodes']} | {' | '.join(hours)} |")
    lines.extend(
        [
            "",
            "## G0",
            "",
            "| Policy | h (m) | x_f (m) | x_r (m) | w (m) | Mass (kg) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    fields = ("height_m", "front_distance_m", "rear_distance_m", "track_width_m", "mass_kg")
    for policy, geometry in report["geometry"].items():
        measurements = " | ".join(f"{geometry[field]:.4f}" for field in fields)
        lines.append(f"| {policy} | {measurements} |")
    lines.extend(["", "## Policy exports", ""])
    for policy, entry in report["policies"].items():
        lines.extend(
            [
                f"- **{policy}** `{entry.get('export_dir')}` at `{entry.get('commit')}`",
                *(f"  - `{path}` MD5 `{digest}`" for path, digest in entry.get("md5", {}).items()),
                f"  - Contract `{entry.get('contract')}`",
            ]
        )
    if report["failures"]:
        lines.extend(["", "## Failed checks", ""])
        lines.extend(f"- {failure}" for failure in report["failures"])
    if report.get("action_timeouts"):
        lines.extend(["", "## Test action timeouts", ""])
        lines.extend(f"- {timeout}" for timeout in report["action_timeouts"])
    if "determinism" in report:
        lines.extend(["", f"## Trace determinism with sensor noise {report['sensor_noise']}", ""])
        for policy, cells in report["determinism"].items():
            labels = {True: "bit-identical", False: "different", None: "incomplete"}
            details = ", ".join(f"{cell}: {labels[state]}" for cell, state in cells.items())
            lines.append(f"- **{policy}** {details or 'no executable cells'}")
    elif "sensor_noise" in report:
        lines.extend(["", f"Sensor noise **{report['sensor_noise']}**"])
    return ("\n".join(lines) + "\n").encode()


def write_report(output: Path, report: dict) -> None:
    """Publish the machine-readable pilot report and its human-readable equivalent."""
    write_json(output / "pilot_report.json", report)
    atomic_write(output / "pilot_report.md", lambda stream: stream.write(_markdown(report)))


def _run_cells(
    episodes: Episodes,
    eligible: list[tuple[str, Cell]],
    comparison_cells: list[tuple[str, Cell]],
    workers: int,
) -> tuple[int, list[str], list[str]]:
    failures, action_timeouts = [], []
    completed = 0
    work = [(policy, cell, 0) for policy, cell in eligible]
    work.extend((policy, cell, seed) for policy, cell in comparison_cells for seed in (1, 2))
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(episodes.row, *episode) for episode in work]
        for (policy, cell, seed), future in zip(work, futures, strict=True):
            row = future.result()
            prefix = f"{policy}/{cell.identifier}/{seed:03d}"
            if row is None:
                failures.append(f"{prefix}: missing episode")
                continue
            completed += seed == 0
            failures.extend(
                f"{prefix}: {error}" for error in _checks(episodes, policy, cell, seed, row)
            )
            if episode_outcome(row) == "not_reached":
                for field in ("stop_timeout", "patch_timeout"):
                    if row.get(field):
                        action_timeouts.append(f"{prefix}: {field}")
    return completed, failures, action_timeouts


def run_pilot(
    episodes: Episodes,
    queue: list[WorkLine],
    ranges: dict[str, PolicyRange],
    geometry: dict[str, dict],
    workers: int,
) -> dict:
    """Run the pilot cells and compare three seeds on three cells per policy."""
    start_s = monotonic()
    previous_attempts = len(episodes.journal)
    previous_simulated_s = episodes.simulated_s
    selected = pilot_cells(queue, ranges)
    eligible = [(policy, cell) for policy, cell in selected if ranges[policy].allows(cell)]
    excluded = [
        {"policy": policy, "cell_id": cell.identifier}
        for policy, cell in selected
        if not ranges[policy].allows(cell)
    ]
    comparison_cells = _determinism_cells(eligible, ranges)
    completed, failures, action_timeouts = _run_cells(episodes, eligible, comparison_cells, workers)
    determinism: dict[str, dict[str, bool | None]] = {policy: {} for policy in ranges}
    for policy, cell in comparison_cells:
        determinism[policy][cell.identifier] = _compare_traces(episodes, policy, cell)
    for policy, cells in determinism.items():
        if len(cells) != 3:
            failures.append(f"{policy}: only {len(cells)} determinism cells")
        if None in cells.values():
            failures.append(f"{policy}: missing determinism traces")
    for policy in ranges:
        count = sum(name == policy for name, _ in eligible)
        if policy not in {line.policy for line in queue if line.priority == 1} and count < 10:
            failures.append(f"{policy}: only {count} executable pilot cells")
    elapsed_s = max(monotonic() - start_s, 1e-9)
    attempts = episodes.journal[previous_attempts:]
    exceptions = sum(attempt["error"] is not None for attempt in attempts)
    benchmark_s = 0.0
    if attempts:
        benchmark_s = max(
            max(attempt["time_s"] for attempt in attempts)
            - min(attempt["started_s"] for attempt in attempts),
            1e-9,
        )
    else:
        failures.append("no new episode attempts")
    rate = (len(attempts) - exceptions) * 60 / benchmark_s if benchmark_s else 0
    tiers = estimated_tier_sizes(queue, ranges)
    stage_hours = (
        {
            str(count): estimated_stage_hours(
                queue,
                ranges,
                tuple(f"node{index}" for index in range(1, count + 1)),
                workers,
                60 * min(workers, len(eligible)) / rate,
            )
            for count in (3, 4)
        }
        if rate
        else {}
    )
    for name, last_priority in (("A", 3), ("B", 4), ("C", 5)):
        targets = tiers[name]
        hours = {
            str(count): sum(stage_hours[str(count)][:last_priority]) if rate else None
            for count in (3, 4)
        }
        targets["projected_hours"] = hours
        targets["fits_upper_budget"] = {
            count: duration is not None and duration <= {"A": 6, "B": 10, "C": 15}[name]
            for count, duration in hours.items()
        }
    passed = not (failures or action_timeouts or exceptions) and completed == len(eligible)
    report = {
        "status": "pass" if passed else "failed",
        "eligible": len(eligible),
        "completed": completed,
        "out_of_range": len(excluded),
        "out_of_range_cells": excluded,
        "exceptions": exceptions,
        "new_attempts": len(attempts),
        "sensor_noise": episodes.limits.sensor_noise,
        "determinism": determinism,
        "errors": episodes.first_errors,
        "failures": failures,
        "action_timeouts": action_timeouts,
        "wall_s": elapsed_s,
        "episodes_per_minute": rate,
        "simulated_seconds_per_hour": (
            (episodes.simulated_s - previous_simulated_s) * 3600 / benchmark_s if benchmark_s else 0
        ),
        "policies": episodes.policies,
        "geometry": geometry,
        "tiers": tiers,
        "cell_plan_sha256": episodes.store.plan_hash,
    }
    write_report(episodes.store.output_dir, report)
    return report
