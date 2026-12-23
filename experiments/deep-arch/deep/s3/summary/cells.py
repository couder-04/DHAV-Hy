"""Per policy x cell aggregates and the line pass / fail re-check."""

import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable
from math import comb


def binomial_upper_bound(event_count: int, trial_count: int, confidence: float = 0.95) -> float:
    """Return the one-sided Clopper-Pearson upper bound on the event rate.

    For zero events this equals ``1 - (1 - confidence) ** (1 / trial_count)``
    (the S3 zero-event bound, 9.5 % at 30 seeds).
    """
    if trial_count <= 0:
        raise ValueError("trial_count must be positive")
    if event_count >= trial_count:
        return 1.0
    tail = 1 - confidence

    def cumulative(rate: float) -> float:
        return sum(
            comb(trial_count, count) * rate**count * (1 - rate) ** (trial_count - count)
            for count in range(event_count + 1)
        )

    lower, upper = event_count / trial_count, 1.0
    for _ in range(60):  # bisection: the cumulative probability falls as the rate rises
        middle = (lower + upper) / 2
        lower, upper = (middle, upper) if cumulative(middle) > tail else (lower, middle)
    return (lower + upper) / 2


def _cell_record(rows: list[dict]) -> dict:
    seeds = len(rows)
    failures = sum(row["outcome"] == "fail" for row in rows)
    first_parts = Counter(
        row["first_leg_hit_pairs"].split(";")[0].split(":")[0]
        for row in rows
        if row["first_leg_hit_pairs"]
    )
    event_times = [
        row["first_event_time_s"] for row in rows if row["first_event_time_s"] is not None
    ]
    errors = [
        row["test.tracking.vx_error_rms_m_s"]
        for row in rows
        if row.get("test.tracking.vx_error_rms_m_s") is not None
    ]
    record = {
        "policy": rows[0]["policy"],
        "test": rows[0]["test"],
        "cell_id": rows[0]["cell_id"],
        "priority": rows[0]["priority"],
        "seeds": seeds,
        "falls": sum(bool(row["fall"]) for row in rows),
        "leg_hits": sum(bool(row["leg_hit"]) for row in rows),
        "fails": failures,
        "outcomes": ";".join(
            f"{key}={value}"
            for key, value in sorted(Counter(row["outcome"] for row in rows).items())
        ),
        "fail_rate_upper_95": binomial_upper_bound(failures, seeds),
        "most_common_first_contact_part": first_parts.most_common(1)[0][0] if first_parts else None,
        "median_first_event_time_s": statistics.median(event_times) if event_times else None,
        "mean_test_vx_error_rms_m_s": statistics.fmean(errors) if errors else None,
    }
    if "self_contact" in rows[0]:
        record["self_contacts"] = sum(bool(row.get("self_contact")) for row in rows)
    return record


def cell_records(rows: Iterable[dict]) -> list[dict]:
    """Group episode rows by (policy, cell_id) and return one record per cell."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["policy"], row["cell_id"]].append(row)
    return [_cell_record(groups[key]) for key in sorted(groups)]


def cell_outcome(outcomes_by_seed: dict[int, str], seed_count: int) -> str:
    """Replay ``check_cell``: the first non-pass seed in order, else pass ("missing" if absent)."""
    for seed_index in range(seed_count):
        outcome = outcomes_by_seed.get(seed_index)
        if outcome is None:
            return "missing"
        if outcome != "pass":
            return outcome
    return "pass"


def check_lines(lines: Iterable[dict], rows: Iterable[dict], seed_counts: dict[str, int]) -> dict:
    """Recompute each line's coarse and confirmation outcomes from the episode rows.

    Parameters
    ----------
    lines
        Line JSONs (``policy``, ``cell_ids``, ``coarse``, ``confirmation``).
        P6 extra-seed lines (no ``coarse``) are skipped.
    rows
        episodes.csv rows (``policy``, ``cell_id``, ``seed_index``, ``outcome``).
    seed_counts
        ``{"coarse": 3, "confirmation": 30}`` from the plan's edge options.

    Returns
    -------
    dict
        Counts of matching, mismatching and missing decisions, and up to 20
        mismatch examples.
    """
    outcomes: dict[tuple[str, str], dict[int, str]] = defaultdict(dict)
    for row in rows:
        outcomes[row["policy"], row["cell_id"]][int(row["seed_index"])] = row["outcome"]
    counts, examples = Counter(), []
    for line in lines:
        for stage in ("coarse", "confirmation"):
            for index, recorded in line.get(stage, {}).items():
                if recorded == "out_of_range":
                    continue
                cell_id = line["cell_ids"][int(index)]
                recomputed = cell_outcome(outcomes[line["policy"], cell_id], seed_counts[stage])
                kind = (
                    "missing"
                    if recomputed == "missing"
                    else ("match" if recomputed == recorded else "mismatch")
                )
                counts[kind] += 1
                if kind == "mismatch" and len(examples) < 20:
                    examples.append([line["policy"], cell_id, stage, recorded, recomputed])
    return {
        **{kind: counts.get(kind, 0) for kind in ("match", "mismatch", "missing")},
        "examples": examples,
    }
