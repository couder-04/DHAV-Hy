"""Write the S2 round 2 dashboard's datasets (JSON {rows, meta}) from the copied report tables.

Run from this folder: python dashboard_data.py   (reads report/, collection/; writes dash_*.json)
Gains are nats per tick against the trainer prior (negative = better than the prior), mean over heads,
then over seeds. A 3-seed win / loss: the switch beats / loses to its own base by more than 2 bootstrap SE
on every one of seeds 0, 1, 2 (episode bootstrap, 1,000 draws, report/job/pairwise.csv).
"""

import csv
import glob
import json
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPLITS = ("val_score", "val_heldout", "val_score_stitched", "val_heldout_stitched")
CELLS = {
    "val_score_overall": ("val_score", "overall"),
    "val_heldout_overall": ("val_heldout", "overall"),
    "grip_change": ("val_score", "grip_change"),
    "seam_age": ("val_score_stitched", "seam_age"),
    "sequence_time": ("val_score_stitched", "sequence_time"),
}
LONG_RUN_ARMS = ("tcn_store_base", "tcn_base", "lru_base", "attn_full_K5")


def arm_parts(arm: str) -> tuple[str, str, str]:
    """Return (base network, tag, kind) of an arm name such as tcn_store_W3."""
    base, _, tag = arm.rpartition("_")
    kind = "base" if tag == "base" else "control" if tag.startswith("K") else "switch"
    return base, tag, kind


def arm_gains() -> list[dict]:
    gains = defaultdict(lambda: defaultdict(list))
    for path in glob.glob(str(HERE / "report/runs/*/slices_score.csv")):
        per_split = defaultdict(list)
        arm = None
        for row in csv.DictReader(open(path)):
            if row["family"] == "overall" and row["gain_nats"]:
                per_split[row["split"]].append(float(row["gain_nats"]))
                arm = row["arm"]
        for split, values in per_split.items():
            gains[arm][split].append(statistics.mean(values))
    rows = []
    for arm in sorted(gains):
        base, tag, kind = arm_parts(arm)
        row = dict(arm=arm, base=base, tag=tag, kind=kind, seeds=len(gains[arm]["val_score"]))
        row.update({split: round(statistics.mean(gains[arm][split]), 4) for split in SPLITS})
        rows.append(row)
    return rows


def switch_wins() -> list[dict]:
    seeds = defaultdict(dict)
    for row in csv.DictReader(open(HERE / "report/job/pairwise.csv")):
        if row["is_full"] == "True" and row["bootstrap_se_nats"]:
            key = (row["arm"], row["split"], row["family"], row["slice"], row["head"])
            seeds[key][int(row["seed"])] = (float(row["delta_nats"]), float(row["bootstrap_se_nats"]))
    tally = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
    for (arm, split, family, _, _), by_seed in seeds.items():
        if set(by_seed) != {0, 1, 2}:
            continue
        for name, (cell_split, cell_family) in CELLS.items():
            if (split, family) == (cell_split, cell_family):
                counts = tally[arm][name]
                counts[0] += all(delta < -2 * se for delta, se in by_seed.values())
                counts[1] += all(delta > 2 * se for delta, se in by_seed.values())
                counts[2] += 1
    rows = []
    for arm in sorted(tally):
        base, tag, kind = arm_parts(arm)
        row = dict(arm=arm, base=f"{base}_base", tag=tag, kind=kind)
        for name in CELLS:
            wins, losses, compared = tally[arm][name]
            row.update({f"{name}_wins": wins, f"{name}_losses": losses, f"{name}_n": compared})
        rows.append(row)
    return rows


def collection() -> list[dict]:
    rows = []
    for line in open(HERE / "collection/collection.jsonl"):
        record = json.loads(line)
        if "batch" in record:
            rows.append({key: record[key] for key in
                         ("batch", "workers", "exit_code", "wall_s", "episodes", "episodes_per_hour",
                          "total_episodes")})  # fmt: skip
    return rows


def runs() -> list[dict]:
    rows = []
    for row in csv.DictReader(open(HERE / "report/job/runs.csv")):
        base, tag, kind = arm_parts(row["network"])
        rows.append(dict(run=row["run"], arm=row["network"], base=base, tag=tag, kind=kind,
                         seed=int(row["seed"]), status=row["status"],
                         hours=round(float(row["elapsed_s"]) / 3600, 2),
                         updates_per_s=float(row["updates_per_s"]),
                         gpu_memory_gb=round(float(row["gpu_mem_mb"]) / 1024, 2),
                         final_val_fit=float(row["final_val_fit"])))  # fmt: skip
    return rows


def long_run() -> list[dict]:
    per = defaultdict(list)
    for row in csv.DictReader(open(HERE / "report/job/long_run_gain_blocks.csv")):
        arm = row["run"].removeprefix("long60_").rsplit("_s", 1)[0]
        if arm in LONG_RUN_ARMS and row["gain"]:
            per[(arm, row["block"])].append(float(row["gain"]))
    order = {"0-12": 0, "12-24": 1, "24-36": 2, "36-48": 3, "48-60": 4, "60-72": 5}
    rows = [dict(arm=arm, block=block, block_start_s=order.get(block, 9) * 12,
                 gain=round(statistics.mean(values), 4), cells=len(values))
            for (arm, block), values in per.items() if block in order]  # fmt: skip
    return sorted(rows, key=lambda row: (row["arm"], row["block_start_s"]))


def write(name: str, rows: list[dict], note: str) -> None:
    meta = [
        {"label": "dashboard_data.py", "value": Path(__file__).read_text(), "type": "code", "lang": "python"},
        {"label": "Input", "value": note},
    ]
    (HERE / f"dash_{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}))
    print(name, len(rows), "rows")


if __name__ == "__main__":
    write("arm_gains", arm_gains(), "report/runs/*/slices_score.csv (overall family, 4 splits)")
    write("switch_wins", switch_wins(), "report/job/pairwise.csv (2-SE rule on seeds 0-2)")
    write("collection", collection(), "collection/collection.jsonl (round 3 batches, job 812964)")
    write("runs", runs(), "report/job/runs.csv (96 main runs of job 812964)")
    write("long_run", long_run(), "report/job/long_run_gain_blocks.csv (60 s stitched val_score)")
