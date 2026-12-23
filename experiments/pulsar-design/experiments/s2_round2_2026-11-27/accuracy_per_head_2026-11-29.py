"""How accurate is every S2 guess, over all round 2 runs? (design session, 29 Nov 2026)

Reads report/runs/*/slices_score.csv (best-checkpoint step-4 scoring, overall slice) and the label stats.
Writes accuracy_per_head_2026-11-29.csv and prints a summary per head.
RMSE is estimated from R2 and the label's standard deviation: rmse ~ std * sqrt(1 - R2).
"""

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
CONTROL_TAGS = ("_K1_", "_K2_", "_K5_")


def label_std_by_head() -> dict[str, float]:
    with open(HERE / "report" / "data" / "label_stats.csv") as file:
        return {row["head"]: float(row["std"]) for row in csv.DictReader(file) if row["std"]}


def collect_scores() -> dict:
    scores = defaultdict(lambda: defaultdict(list))  # (split, head) -> metric -> [(config, value)]
    for score_file in sorted((HERE / "report" / "runs").glob("*/slices_score.csv")):
        run_name = score_file.parent.name
        if any(tag in run_name + "_" for tag in CONTROL_TAGS):
            continue
        config = run_name.rsplit("_s", 1)[0]
        with open(score_file) as file:
            for row in csv.DictReader(file):
                if row["family"] != "overall" or row["slice"] != "all":
                    continue
                if row["split"] not in ("val_score", "val_heldout"):
                    continue
                for metric in ("r2", "coverage_1sigma", "pr_auc"):
                    if row[metric]:
                        scores[(row["split"], row["head"])][metric].append((config, float(row[metric])))
    return scores


def main() -> None:
    label_std = label_std_by_head()
    scores = collect_scores()
    output_rows = []
    for (split, head), metrics in sorted(scores.items()):
        row = {"split": split, "head": head, "runs": 0}
        if "r2" in metrics:
            values = [value for _, value in metrics["r2"]]
            best_config, best_value = max(metrics["r2"], key=lambda item: item[1])
            median_r2 = statistics.median(values)
            row.update(
                runs=len(values), r2_median=median_r2, r2_best=best_value, best_config=best_config,
                r2_worst=min(values),
                rmse_median=label_std.get(head, math.nan) * math.sqrt(max(0.0, 1 - median_r2)),
                label_std=label_std.get(head, math.nan),
                coverage_1sigma_median=statistics.median(v for _, v in metrics["coverage_1sigma"]),
            )
        if "pr_auc" in metrics:
            values = [value for _, value in metrics["pr_auc"]]
            best_config, best_value = max(metrics["pr_auc"], key=lambda item: item[1])
            row.update(runs=len(values), pr_auc_median=statistics.median(values), pr_auc_best=best_value,
                       best_config=best_config)
        output_rows.append(row)
    fields = ["split", "head", "runs", "r2_median", "r2_best", "r2_worst", "best_config", "rmse_median",
              "label_std", "coverage_1sigma_median", "pr_auc_median", "pr_auc_best"]
    with open(HERE / "accuracy_per_head_2026-11-29.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)
    for split in ("val_score", "val_heldout"):
        print(f"\n== {split} ==")
        for row in output_rows:
            if row["split"] != split:
                continue
            if "r2_median" in row:
                print(f"{row['head']:16s} R2 med {row['r2_median']:+.2f} best {row['r2_best']:+.2f} ({row['best_config']})"
                      f"  rmse~{row['rmse_median']:.3g} (std {row['label_std']:.3g})  cov1s {row['coverage_1sigma_median']:.2f}")
            else:
                print(f"{row['head']:16s} PR-AUC med {row['pr_auc_median']:.2f} best {row['pr_auc_best']:.2f} ({row['best_config']})")


if __name__ == "__main__":
    main()
