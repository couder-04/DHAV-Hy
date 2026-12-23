"""Build the compact JSON behind the Round 2 detailed-results pages of the Pulsar Pipeline page.

Reads the per-run report tables copied back from job 812964 / 813794
(experiments/s2_round2_2026-11-27/report/) and writes one meta JSON and one JSON per split with seed means and spreads.
Usage: python3 design/tools/r2_results_data.py <out_dir>
"""

import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

REPORT_DIR = Path(__file__).resolve().parents[1] / "experiments" / "s2_round2_2026-11-27" / "report"
SPLITS = ["val_score", "val_heldout", "val_score_stitched", "val_heldout_stitched"]
METRICS = ["gain_nats", "model_loss_nats", "prior_loss_nats", "r2", "coverage_1sigma", "pr_auc"]


def read_rows(path):
    with open(path) as file:
        return list(csv.DictReader(file))


def to_float(text):
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if value == value else None


def mean_and_spread(values):
    values = [value for value in values if value is not None]
    if not values:
        return None, None
    spread = statistics.stdev(values) if len(values) > 1 else 0.0
    return round(statistics.fmean(values), 4), round(spread, 4)


def run_folders():
    folders = sorted((REPORT_DIR / "runs").iterdir()) + sorted((REPORT_DIR / "fill_runs").iterdir())
    return [folder for folder in folders if (folder / "slices_score.csv").exists()]


def collect(folders):
    """Group every slice row, head gain row, event row and run row by arm."""
    slice_values = defaultdict(list)  # (split, arm, family, slice, head, metric) -> per-seed values
    calibration = defaultdict(list)  # (arm, head) -> per-seed c_k
    events = defaultdict(list)  # (split, arm, head, field) -> per-seed values
    runs = []
    for folder in folders:
        for row in read_rows(folder / "slices_score.csv"):
            for metric in METRICS:
                key = (row["split"], row["arm"], row["family"], row["slice"], row["head"], metric)
                slice_values[key].append(to_float(row[metric]))
        for row in read_rows(folder / "head_gains.csv"):
            calibration[(row["network"], row["head"])].append(to_float(row["calibration_c_k"]))
        for row in read_rows(folder / "events_score.csv"):
            for field in ("detection_rate", "median_delay_s", "pr_auc", "false_alarm_rate", "n_events"):
                events[(row["split"], row["arm"], row["head"], field)].append(to_float(row[field]))
        runs.extend(read_rows(folder / "runs.csv"))
    return slice_values, calibration, events, runs


def build(out_path):
    slice_values, calibration, events, runs = collect(run_folders())
    arms = sorted({key[1] for key in slice_values})
    heads = sorted({key[4] for key in slice_values})
    slices = sorted({(key[2], key[3]) for key in slice_values})
    table = {}
    for (split, arm, family, slice_name, head, metric), values in slice_values.items():
        mean, spread = mean_and_spread(values)
        table.setdefault(split, {}).setdefault(arm, {}).setdefault(f"{family}|{slice_name}", {}) \
            .setdefault(head, {})[metric] = [mean, spread]
    wins = defaultdict(lambda: [0, 0, 0])  # (arm, split, family) -> wins, losses, cells
    for row in read_rows(REPORT_DIR / "job" / "wins.csv"):
        cell = wins[(row["arm"], row["split"], row["family"])]
        cell[2] += 1
        if row["all_three_seeds_win"] == "True":
            cell[0] += 1
    # A loss = every seed's 95 % interval of (switch - base) lies above zero (worse), mirroring the win rule.
    seed_losses = defaultdict(list)
    for row in read_rows(REPORT_DIR / "job" / "pairwise.csv"):
        key = (row["arm"], row["split"], row["family"], row["head"], row["slice"])
        low = to_float(row["delta_nats_lo95"])
        seed_losses[key].append(low is not None and low > 0)
    for (arm, split, family, _head, _slice), flags in seed_losses.items():
        if len(flags) == 3 and all(flags):
            wins[(arm, split, family)][1] += 1
    data = {
        "arms": arms,
        "heads": heads,
        "slices": [f"{family}|{name}" for family, name in slices],
        "splits": SPLITS,
        "metrics": METRICS,
        "table": table,
        "calibration": {f"{arm}|{head}": mean_and_spread(values)
                        for (arm, head), values in calibration.items()},
        "events": {"|".join(key): mean_and_spread(values) for key, values in events.items()},
        "runs": runs,
        "wins": {"|".join(key): value for key, value in wins.items()},
    }
    write_files(data, Path(out_path))


def write_files(data, out_dir):
    """One meta file plus one dense file per split: [slice][head] -> 6 metric means + gain seed spread."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in data["splits"]:
        dense = {}
        for arm, by_slice in data["table"].get(split, {}).items():
            dense[arm] = [[cell_row(by_slice.get(name, {}).get(head), data["metrics"])
                           for head in data["heads"]] for name in data["slices"]]
        (out_dir / f"r2_{split}.json").write_text(json.dumps(dense, separators=(",", ":")))
    meta = {key: value for key, value in data.items() if key != "table"}
    (out_dir / "r2_meta.json").write_text(json.dumps(meta, separators=(",", ":")))


def cell_row(cell, metrics):
    if cell is None:
        return None
    return [cell.get(metric, [None, None])[0] for metric in metrics] + [cell["gain_nats"][1]]


if __name__ == "__main__":
    build(sys.argv[1])
