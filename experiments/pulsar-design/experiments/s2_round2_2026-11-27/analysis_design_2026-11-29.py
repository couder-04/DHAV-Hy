"""Design-session analysis of round 2 (29 Nov 2026): training stability, per-head gains, calibration, long runs.

Reads the copied report tables only. Prints plain tables for the round 3 design discussion.
"""

import csv
import statistics
from collections import defaultdict
from pathlib import Path

REPORT_DIR = Path(__file__).parent / "report"
BASES = ["tcn_store_base", "tcn_base", "lru_base", "attn_full_K5"]
TIME_CLASS = {  # D28 classes, draft assignment used on the S2 pages
    "A fast": ["vx", "vy", "vz", "height", "vx_com", "vy_com", "slip_FL", "slip_FR", "slip_RL", "slip_RR",
               "contact_FL", "contact_FR", "contact_RL", "contact_RR", "saturated"],
    "B slow state": ["slope", "side_slope", "sinkage", "rolling", "resistance", "stickiness"],
    "C constant often": ["grip", "motor", "cmd_delay_ms", "obs_delay_ms", "tick_s", "bus_sag"],
    "D constant rare": ["payload", "payload_z", "battery_r", "air_drag"],
    "E events": ["push_recent", "drop_recent"],
}


def read_rows(path: Path) -> list[dict]:
    with open(path) as file:
        return list(csv.DictReader(file))


def training_stability() -> None:
    print("\n== Training stability: best vs final val_fit (lower is better), best at update ==")
    rows = read_rows(REPORT_DIR / "job" / "runs.csv") + read_rows(REPORT_DIR / "fill" / "runs.csv")
    by_network = defaultdict(list)
    for row in rows:
        if row["status"] == "done" and row["final_val_fit"]:
            by_network[row["network"]].append(row)
    for network, runs in sorted(by_network.items()):
        final = [float(run["final_val_fit"]) for run in runs]
        best = [float(run["best_val_fit"]) for run in runs]
        best_at = [int(float(run["best_at_update"])) for run in runs]
        updates = int(float(runs[0]["updates"]))
        print(f"{network:16s} weights {runs[0]['weights']:>7s}  best {statistics.mean(best):+.3f}  "
              f"final {statistics.mean(final):+.3f}  gap {statistics.mean(final) - statistics.mean(best):+.3f}  "
              f"best at {statistics.mean(best_at) / updates:.0%} of {updates}  upd/s {runs[0]['updates_per_s']}")


def per_head_gains() -> dict:
    rows = read_rows(REPORT_DIR / "job" / "head_gains.csv")
    gains = defaultdict(lambda: defaultdict(list))
    calibration = defaultdict(lambda: defaultdict(list))
    for row in rows:
        gains[row["network"]][row["head"]].append(float(row["gain_nats"]))
        if row["calibration_c_k"]:
            calibration[row["network"]][row["head"]].append(float(row["calibration_c_k"]))
    return gains, calibration


def class_table(gains: dict) -> None:
    print("\n== Mean gain per time class (val_score, nats/tick, mean of seeds) ==")
    print(f"{'class':18s}" + "".join(f"{base:>16s}" for base in BASES))
    for time_class, heads in TIME_CLASS.items():
        cells = []
        for base in BASES:
            values = [statistics.mean(gains[base][head]) for head in heads if head in gains[base]]
            cells.append(f"{statistics.mean(values):+16.3f}" if values else f"{'-':>16s}")
        print(f"{time_class:18s}" + "".join(cells))


def head_winners(gains: dict) -> None:
    print("\n== Per head: best base, and its lead over the second (nats) ==")
    lead_count = defaultdict(int)
    near_prior = []
    for head in sorted(gains["tcn_store_base"]):
        means = {base: statistics.mean(gains[base][head]) for base in BASES[:3] if head in gains[base]}
        ranked = sorted(means.items(), key=lambda item: item[1])
        best, second = ranked[0], ranked[1]
        lead_count[best[0]] += 1
        if best[1] > -0.05:
            near_prior.append(head)
        if best[1] - second[1] < -0.10:
            print(f"  {head:18s} {best[0]:15s} {best[1]:+.3f}  lead {best[1] - second[1]:+.3f}")
    print("heads won per base:", dict(lead_count))
    print("heads at or near the prior for every base (gain > -0.05):", near_prior)


def calibration_table(calibration: dict) -> None:
    print("\n== Calibration c_k (1 = honest sigma; >1 over-sure), median over heads ==")
    for base in BASES:
        values = [statistics.mean(v) for v in calibration[base].values()]
        if values:
            print(f"{base:16s} median {statistics.median(values):.2f}  p90 {sorted(values)[int(0.9 * len(values))]:.2f}")


def long_runs() -> None:
    print("\n== Long 60 s runs: mean gain per 12 s block (all heads) ==")
    blocks = defaultdict(lambda: defaultdict(list))
    for row in read_rows(REPORT_DIR / "job" / "long_run_gain_blocks.csv"):
        network = row["run"].rsplit("_s", 1)[0]
        blocks[network][row["block"]].append(float(row["gain"]))
    for network in sorted(blocks):
        if not any(key in network for key in ("base", "K5", "W3", "W5b")):
            continue
        cells = "  ".join(f"{block} {statistics.mean(values):+.2f}" for block, values in blocks[network].items())
        print(f"{network:26s} {cells}")
    print("\n== Long runs: state norm p95 at 1 s vs last second ==")
    norms = defaultdict(dict)
    for row in read_rows(REPORT_DIR / "job" / "long_run_state_norm.csv"):
        norms[row["run"]][int(row["second"])] = float(row["p95"])
    grouped = defaultdict(list)
    for run, by_second in norms.items():
        last = max(by_second)
        grouped[run.rsplit("_s", 1)[0]].append((by_second.get(1, float("nan")), by_second[last], last))
    for network in sorted(grouped):
        if any(key in network for key in ("base", "K5")):
            first = statistics.mean(item[0] for item in grouped[network])
            final = statistics.mean(item[1] for item in grouped[network])
            print(f"{network:26s} p95 {first:8.2f} -> {final:8.2f} at {grouped[network][0][2]} s")


if __name__ == "__main__":
    training_stability()
    head_gain_table, calibration_values = per_head_gains()
    class_table(head_gain_table)
    head_winners(head_gain_table)
    calibration_table(calibration_values)
    long_runs()
