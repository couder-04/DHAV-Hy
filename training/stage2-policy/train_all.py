"""Master script to train all Stage 2 Guesser models:
1. Multi-scale history (50 frames, combining raw 6, thinned 10, slow running averages)
2. Single-scale history depth 6 (for ablation)
3. Single-scale history depth 25 (for ablation)
4. Single-scale history depth 50 (for ablation)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import sys

RL_ROOT = Path(__file__).resolve().parent.parent
if str(RL_ROOT) not in sys.path:
    sys.path.insert(0, str(RL_ROOT))

from stage2.train import run_training
from stage2.constants import TARGET_NAMES, TARGET_GROUPS


def train_full_suite():
    data_dir = Path("/home/sai/Desktop/RL/stage2/data")
    train_path = data_dir / "train.npz"
    val_path = data_dir / "val.npz"
    ckpt_dir = Path("/home/sai/Desktop/RL/stage2/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    configs = [
        {
            "name": "multiscale",
            "mode": "multiscale",
            "history_len": 50,
            "layout": "step_major",
            "epochs": 25,
            "batch_size": 128,
            "lr": 1e-3,
        },
        {
            "name": "singlescale_depth6",
            "mode": "singlescale",
            "history_len": 6,
            "layout": "step_major",
            "epochs": 25,
            "batch_size": 128,
            "lr": 1e-3,
        },
        {
            "name": "singlescale_depth25",
            "mode": "singlescale",
            "history_len": 25,
            "layout": "step_major",
            "epochs": 25,
            "batch_size": 128,
            "lr": 1e-3,
        },
        {
            "name": "singlescale_depth50",
            "mode": "singlescale",
            "history_len": 50,
            "layout": "step_major",
            "epochs": 25,
            "batch_size": 128,
            "lr": 1e-3,
        },
    ]

    results = {}
    suite_start = time.time()

    for cfg in configs:
        print(f"\n=======================================================")
        print(f"Training Model: {cfg['name']} (mode={cfg['mode']}, history_len={cfg['history_len']})")
        print(f"=======================================================")

        res = run_training(
            data_path=train_path,
            val_data_path=val_path,
            output_dir=ckpt_dir,
            mode=cfg["mode"],
            history_len=cfg["history_len"],
            layout=cfg["layout"],
            epochs=cfg["epochs"],
            batch_size=cfg["batch_size"],
            lr=cfg["lr"],
            seed=42,
            tag=cfg["name"],
        )
        results[cfg["name"]] = res

    # Summary table
    print(f"\n=======================================================")
    print(f"TRAINING SUITE COMPLETED in {time.time() - suite_start:.1f}s")
    print(f"=======================================================")
    print(f"{'Model':<25} | {'Val NLL':<10} | {'Mean R^2':<10} | {'Mean RMSE':<10} | {'68% Cov':<10}")
    print("-" * 75)

    summary_records = {}
    for name, res in results.items():
        metrics = res["metrics"]
        val_nll = res["best_val_loss"]
        mean_r2 = sum(m["r2"] for m in metrics.values()) / len(metrics)
        mean_rmse = sum(m["rmse"] for m in metrics.values()) / len(metrics)
        mean_cov = sum(m["coverage_68"] for m in metrics.values()) / len(metrics)

        print(f"{name:<25} | {val_nll:<10.4f} | {mean_r2:<10.4f} | {mean_rmse:<10.4f} | {mean_cov:<9.1f}%")
        summary_records[name] = {
            "checkpoint": res["best_checkpoint_path"],
            "val_nll": val_nll,
            "mean_r2": mean_r2,
            "mean_rmse": mean_rmse,
            "mean_coverage_68": mean_cov,
        }

    with open(ckpt_dir / "training_suite_summary.json", "w") as f:
        json.dump(summary_records, f, indent=2)

    return results


if __name__ == "__main__":
    train_full_suite()
