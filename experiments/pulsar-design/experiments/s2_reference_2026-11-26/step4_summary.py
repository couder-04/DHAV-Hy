"""Summarise the step 4 slice scores of all available screen runs into a few readable tables.

Reads out/step4/<run>/slices_score.csv and events_score.csv, averages each value over the seeds that exist,
and writes out/step4/summary_*.csv plus a printed digest. Analysis only (design session, 26 Nov 2026).
"""

import csv
import statistics
from collections import defaultdict
from pathlib import Path

STEP4_DIR = Path(__file__).resolve().parent / "out" / "step4"
ARM_ORDER = [
    "mlp5", "h1", "tcn", "tok", "mtgru", "mtgru_spread", "lru", "lru_wide", "tcn_store", "attn_full",
]
FOCUS_HEADS = [
    "vx", "slip_FL", "height", "slope", "side_slope", "grip", "motor", "rolling", "cmd_delay_ms",
    "obs_delay_ms", "payload", "stickiness", "tick_s", "use_FL_thigh", "contact_FL", "push_recent",
    "drop_recent",
]


def read_rows(file_name: str) -> list[dict]:
    """Return every row of one per-run CSV, over all run folders that have it."""
    rows = []
    for path in sorted(STEP4_DIR.glob(f"*_s[0-2]/{file_name}")):
        with path.open() as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def mean_over_seeds(rows: list[dict], key_fields: tuple[str, ...], value_field: str) -> dict:
    """Return {key: (mean over seeds, seed count)} for one numeric field."""
    grouped = defaultdict(list)
    for row in rows:
        value = row.get(value_field, "")
        if value not in ("", "nan"):
            grouped[tuple(row[field] for field in key_fields)].append(float(value))
    return {key: (statistics.mean(values), len(values)) for key, values in grouped.items()}


def write_table(file_name: str, header: list[str], table_rows: list[list]) -> None:
    """Write one summary CSV under out/step4/."""
    with (STEP4_DIR / file_name).open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(table_rows)


def overall_table(slice_rows: list[dict], split_name: str) -> list[list]:
    """Return head x arm mean gains (all ticks) for one split, with the seed count."""
    gains = mean_over_seeds(
        [row for row in slice_rows if row["split"] == split_name and row["family"] == "overall"],
        ("head", "arm"),
        "gain_nats",
    )
    heads = sorted({head for head, _ in gains})
    table = []
    for head in heads:
        cells = [gains.get((head, arm)) for arm in ARM_ORDER]
        table.append([head] + [f"{cell[0]:.3f}/{cell[1]}" if cell else "" for cell in cells])
    return table


def slice_table(slice_rows: list[dict], family_name: str) -> list[list]:
    """Return (head, slice) x arm mean gains on val_score for one slice family."""
    gains = mean_over_seeds(
        [row for row in slice_rows if row["split"] == "val_score" and row["family"] == family_name],
        ("head", "slice", "arm"),
        "gain_nats",
    )
    keys = sorted({(head, slice_name) for head, slice_name, _ in gains})
    table = []
    for head, slice_name in keys:
        cells = [gains.get((head, slice_name, arm)) for arm in ARM_ORDER]
        table.append([head, slice_name] + [f"{cell[0]:.3f}" if cell else "" for cell in cells])
    return table


def event_table(event_rows: list[dict]) -> list[list]:
    """Return (head, split) x arm mean detection rate / median delay / PR-AUC."""
    table = []
    for field in ("detection_rate", "median_delay_s", "pr_auc"):
        values = mean_over_seeds(event_rows, ("head", "split", "arm"), field)
        for head, split_name in sorted({(head, split) for head, split, _ in values}):
            cells = [values.get((head, split_name, arm)) for arm in ARM_ORDER]
            table.append([head, split_name, field] + [f"{cell[0]:.3f}" if cell else "" for cell in cells])
    return table


def main() -> None:
    """Write the summary tables and print the focus rows."""
    slice_rows = read_rows("slices_score.csv")
    event_rows = read_rows("events_score.csv")
    for split_name in ("val_score", "val_heldout"):
        table = overall_table(slice_rows, split_name)
        write_table(f"summary_overall_{split_name}.csv", ["head"] + ARM_ORDER, table)
        print(f"== overall gain, {split_name} (mean/seed count)")
        for row in table:
            if row[0] in FOCUS_HEADS:
                print(" | ".join([row[0].ljust(13)] + [cell.ljust(9) for cell in row[1:]]))
    for family_name in ("episode_time", "first_event", "grip_change", "fall"):
        table = slice_table(slice_rows, family_name)
        write_table(f"summary_{family_name}.csv", ["head", "slice"] + ARM_ORDER, table)
    write_table("summary_events.csv", ["head", "split", "measure"] + ARM_ORDER, event_table(event_rows))


if __name__ == "__main__":
    main()
