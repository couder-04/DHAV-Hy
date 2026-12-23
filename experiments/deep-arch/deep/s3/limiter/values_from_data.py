"""Measure B0 limiter values from local S3 summaries and partial job directories."""

import argparse
import csv
import json
import math
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from deep.s3.harness.timeline import Phase
from deep.s3.metrics.torque_margin import JOINT_GROUPS
from deep.s3.summary.episode_rows import EVENT_KINDS, episode_row

DEFAULT_SUMMARY = Path(__file__).resolve().parents[4] / "deep_work/data/s3_summary/episodes.csv"
FAILURES = (
    "fall", "leg_hit", "off_terrain", "stop_timeout", "patch_timeout", "early_stopped",
    "self_contact",
)
PEAKS = tuple(f"test.torque_margin.nominal.{group}.peak_ratio" for group in JOINT_GROUPS)


def _flag(value: object) -> bool:
    return str(value).lower() in ("true", "1", "1.0")


def _clean(row: dict) -> bool:
    return (
        row.get("outcome") == "pass"
        and not any(_flag(row.get(key)) for key in FAILURES)
        and not any(int(row.get(f"events_{key}") or 0) for key in EVENT_KINDS)
        and not int(row.get("self_contact_ticks") or 0)
    )


def _headroom(row: dict) -> float | None:
    if not _clean(row) or not all(row.get(key) not in (None, "") for key in PEAKS):
        return None
    peaks = [float(row[key]) for key in PEAKS]
    if not all(math.isfinite(peak) and peak >= 0 for peak in peaks):
        return None
    return 1.0 - max(peaks)


def _episode_key(row: dict) -> tuple[str, ...]:
    return tuple(str(row[name]) for name in ("policy", "cell_id", "seed"))


def _rows(path: Path) -> Iterator[dict]:
    if path.is_file() and path.suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as stream:
            yield from csv.DictReader(stream)
    elif path.is_dir():
        for summary in sorted(path.rglob("episodes.csv")):
            yield from _rows(summary)
        for episode in sorted(path.rglob("*.json")):
            row = json.loads(episode.read_text())
            if isinstance(row, dict) and "test" in row and "phases" in row:
                yield episode_row(row, None)


def _steady_rates(trace: dict) -> np.ndarray:
    """Select forward governor-rate changes after 0.5 s at a fixed target."""
    clock = trace["time_s"]
    output = trace["governed_vx_m_s"]
    target = trace["governor_target_vx_m_s"]
    if clock.ndim != 1 or output.shape != clock.shape or target.shape != clock.shape:
        raise ValueError("governor trace columns must be one-dimensional and aligned")
    if clock.size < 2:
        return np.empty(0)
    periods = np.diff(clock)
    if not np.isfinite(periods).all() or np.any(periods <= 0):
        raise ValueError("governor trace time must be finite and strictly increasing")
    if not np.isfinite(output).all() or not np.isfinite(target).all():
        raise ValueError("governor trace target and output must be finite")
    phase = trace.get("phase", np.full(clock.shape, Phase.TEST))
    if phase.shape != clock.shape:
        raise ValueError("governor trace phase must align with time")
    stable = np.r_[False, (np.diff(target) == 0) & (np.diff(phase) == 0)]
    last_change = np.maximum.accumulate(np.where(stable, -np.inf, clock))
    test = (phase[1:] == Phase.TEST) & (phase[:-1] == Phase.TEST)
    settled = (clock[:-1] - last_change[:-1] >= 0.5) & stable[1:]
    return (np.abs(np.diff(output)) / periods)[test & settled]


def _trace_values(path: Path) -> tuple[float | None, np.ndarray]:
    with np.load(path, allow_pickle=False) as trace:
        rate_fields = ("time_s", "governed_vx_m_s", "governor_target_vx_m_s")
        rates = np.empty(0)
        if all(name in trace for name in rate_fields):
            columns = {name: trace[name] for name in rate_fields}
            if "phase" in trace:
                columns["phase"] = trace["phase"]
            rates = _steady_rates(columns)
        headroom = None
        if {"nominal_torque_ratio", "phase", "fall", "leg_hit", "off_terrain"} <= set(trace.files):
            phase = trace["phase"]
            clean = all(not trace[name].any() for name in FAILURES if name in trace)
            if "self_contact_count" in trace:
                clean &= not trace["self_contact_count"].any()
            # A completed episode reaches ramp-down or settle after its test phase.
            if clean and np.any(phase > Phase.TEST) and np.any(phase == Phase.TEST):
                ratio = trace["nominal_torque_ratio"][phase == Phase.TEST]
                if np.isfinite(ratio).all() and np.all(ratio >= 0):
                    headroom = 1.0 - float(ratio.max())
        return headroom, rates


def measure(paths: list[Path]) -> dict:
    """Return measurements and counts. A null value means the source field was unavailable."""
    headrooms: dict = {}
    rates = []
    provenance = []
    visited_traces = set()
    for path in paths:
        count_before = len(headrooms)
        trace_count = 0
        rate_count = 0
        for row in _rows(path):
            value = _headroom(row)
            if value is not None:
                headrooms[_episode_key(row)] = value
        traces = sorted(path.rglob("*.npz")) if path.is_dir() else [path] if path.is_file() else []
        for trace in traces:
            if trace.suffix != ".npz" or trace.resolve() in visited_traces:
                continue
            visited_traces.add(trace.resolve())
            trace_count += 1
            value, samples = _trace_values(trace)
            if value is not None:
                # Prefer summary rows and use the paired episode identity for deduplication.
                metadata = trace.with_suffix(".json")
                if metadata.is_file():
                    row = json.loads(metadata.read_text())
                    if _clean(episode_row(row, None)):
                        headrooms.setdefault(_episode_key(row), value)
                elif path == trace:
                    headrooms[trace.resolve()] = value
            if samples.size:
                rates.append(samples)
                rate_count += samples.size
        provenance.append({
            "path": str(path.resolve()), "exists": path.exists(),
            "new_headroom_episodes": len(headrooms) - count_before,
            "trace_files": trace_count, "steady_governor_ticks": rate_count,
        })
    raw = float(np.quantile(list(headrooms.values()), 0.05, method="lower")) if headrooms else None
    rate = float(np.quantile(np.concatenate(rates), 0.99, method="higher")) if rates else None
    return {
        "torque_headroom_margin": max(0.0, raw) if raw is not None and raw < 1 else None,
        "governor_rate_deadband_m_s2": rate,
        "mirror": None,
        "provenance": {
            "sources": provenance,
            "Q17": {
                "rule": "Q05 (lower rank) of clean episode minima of 1 - nominal torque ratio "
                        "over test ticks and joints. The lower tail estimates available reserve "
                        "with a conservative rank. "
                        "The supported margin is nonnegative.",
                "episodes": len(headrooms), "quantile": 0.05, "unclipped_value": raw,
                "status": "measured" if raw is not None and raw < 1 else "unavailable",
            },
            "Q26": {
                "rule": "Q99 (upper rank) of |delta governed vx| / delta seconds in TEST after "
                        "0.5 s of constant governor target, retaining 99% of steady rate noise.",
                "ticks": sum(samples.size for samples in rates),
                "status": "measured" if rates else "unavailable",
                "quantile": 0.99, "settle_s": 0.5,
                "required_trace_fields": [
                    "time_s", "governed_vx_m_s", "governor_target_vx_m_s",
                ],
            },
        },
    }


def read_values(path: Path) -> dict:
    """Read an explicit measured-values artifact and validate its runtime fields."""
    values = json.loads(path.read_text())
    for name in ("torque_headroom_margin", "governor_rate_deadband_m_s2"):
        value = values[name]
        if value is None:
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{path}: invalid {name}")
        if name == "torque_headroom_margin" and value >= 1:
            raise ValueError(f"{path}: {name} must be less than 1")
    return values


def main() -> None:
    """Write the measured values and source provenance as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--partial", type=Path, action="append", default=[])
    parser.add_argument("--label-stats", type=Path, help="round-3 label_stats.csv, provenance only")
    parser.add_argument(
        "--robot-xml", type=Path, help="run a CPU mirror check with this evaluator XML"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    values = measure([args.summary, *args.partial])
    if args.label_stats is not None:
        rows = []
        if args.label_stats.is_file():
            with args.label_stats.open(newline="", encoding="utf-8") as stream:
                rows = [row for row in csv.DictReader(stream) if "torque_headroom" in row.values()]
        values["provenance"]["round3_labels"] = {
            "path": str(args.label_stats.resolve()), "rows": rows,
            "status": "available" if rows else "unavailable",
        }
    if args.robot_xml is not None:
        from deep.s3.limiter.mirror_check import mirror_check  # noqa: PLC0415

        values["mirror"] = mirror_check(args.robot_xml)
    args.output.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
