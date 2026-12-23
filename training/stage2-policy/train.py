"""Training and Checkpointing Pipeline for Stage 2 Guesser using AdamW and Gaussian NLL Loss."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

import sys
RL_ROOT = Path(__file__).resolve().parent.parent
if str(RL_ROOT) not in sys.path:
    sys.path.insert(0, str(RL_ROOT))

from stage2.constants import (
    TARGET_NAMES,
    NUM_TARGETS,
    DEFAULT_MAX_HISTORY,
    TARGET_GROUPS,
)
from stage2.models import Stage2Guesser
from stage2.loss import GaussianNLLLoss, compute_metrics
from stage2.dataset import create_dataloaders, GuesserDataset


def train_one_epoch(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    layout: str,
    max_grad_norm: float = 1.0,
) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0

    for x_batch, y_batch in train_loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        mu, sigma, log_sigma = model(x_batch, layout=layout)
        loss = criterion(mu, sigma, y_batch, log_sigma=log_sigma)

        loss.backward()
        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        batch_size = x_batch.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / max(1, total_samples)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    val_loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    layout: str,
) -> tuple[float, dict[str, dict[str, float]], np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_samples = 0

    all_mu = []
    all_sigma = []
    all_targets = []

    for x_batch, y_batch in val_loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        mu, sigma, log_sigma = model(x_batch, layout=layout)
        loss = criterion(mu, sigma, y_batch, log_sigma=log_sigma)

        batch_size = x_batch.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        all_mu.append(mu.cpu().numpy())
        all_sigma.append(sigma.cpu().numpy())
        all_targets.append(y_batch.cpu().numpy())

    avg_loss = total_loss / max(1, total_samples)
    cat_mu = np.concatenate(all_mu, axis=0)
    cat_sigma = np.concatenate(all_sigma, axis=0)
    cat_targets = np.concatenate(all_targets, axis=0)

    metrics = compute_metrics(cat_mu, cat_sigma, cat_targets, target_names=TARGET_NAMES)
    return avg_loss, metrics, cat_mu, cat_sigma, cat_targets


def run_training(
    data_path: str | Path,
    val_data_path: str | Path | None = None,
    output_dir: str | Path = "/home/sai/Desktop/RL/stage2/checkpoints",
    mode: str = "multiscale",
    history_len: int = DEFAULT_MAX_HISTORY,
    layout: str = "step_major",
    epochs: int = 25,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    val_ratio: float = 0.2,
    seed: int = 42,
    device_name: str | None = None,
    tag: str = "",
) -> dict[str, Any]:
    """Runs end-to-end training and checkpoint saving for a Stage 2 Guesser model."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    if device_name is None:
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"--- Launching Stage 2 Guesser Training ---")
    print(f"Data Path: {data_path} (Val: {val_data_path or 'auto-split'})")
    print(f"Mode: {mode} | History Len: {history_len} | Layout: {layout} | Device: {device}")
    print(f"Epochs: {epochs} | Batch Size: {batch_size} | LR: {lr}")

    # Create dataloaders
    if val_data_path is not None:
        train_ds = GuesserDataset(file_path=data_path, history_len=history_len, layout=layout)
        val_ds = GuesserDataset(file_path=val_data_path, history_len=history_len, layout=layout)
        train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = torch.utils.data.DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    else:
        train_loader, val_loader = create_dataloaders(
            dataset=data_path,
            batch_size=batch_size,
            val_ratio=val_ratio,
            seed=seed,
            history_len=history_len,
            layout=layout,
        )
    print(f"Train samples: {len(train_loader.dataset)} | Val samples: {len(val_loader.dataset)}")

    # Initialize model
    model = Stage2Guesser(
        mode=mode,
        history_len=history_len,
        input_layout=layout,
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)
    criterion = GaussianNLLLoss(reduction="mean", target_reduction="sum")

    best_val_loss = float("inf")
    best_metrics = None
    save_prefix = f"guesser_{mode}_{history_len}" + (f"_{tag}" if tag else "")
    best_checkpoint_path = output_path / f"{save_prefix}_best.pt"

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        ep_start = time.time()
        train_loss = train_one_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            layout=layout,
        )
        val_loss, metrics, _, _, _ = evaluate(
            model=model,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
            layout=layout,
        )
        scheduler.step()

        # Summary metrics
        mean_r2 = np.mean([m["r2"] for m in metrics.values()])
        mean_rmse = np.mean([m["rmse"] for m in metrics.values()])
        mean_cov = np.mean([m["coverage_68"] for m in metrics.values()])

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            best_metrics = metrics
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "train_loss": train_loss,
                "metrics": metrics,
                "config": {
                    "mode": mode,
                    "history_len": history_len,
                    "layout": layout,
                    "lr": lr,
                    "batch_size": batch_size,
                    "target_names": TARGET_NAMES,
                },
            }
            torch.save(checkpoint, best_checkpoint_path)

        ep_duration = time.time() - ep_start
        print(
            f"Epoch {epoch:02d}/{epochs:02d} [{ep_duration:.1f}s] "
            f"Train NLL: {train_loss:.4f} | Val NLL: {val_loss:.4f} | "
            f"Mean R^2: {mean_r2:.4f} | Mean RMSE: {mean_rmse:.4f} | Mean 68% Cov: {mean_cov:.1f}%"
            f"{' [BEST SAVED]' if is_best else ''}"
        )

    total_time = time.time() - start_time
    print(f"Training completed in {total_time:.1f}s. Best Val NLL: {best_val_loss:.4f}")
    print(f"Best checkpoint saved to: {best_checkpoint_path}")

    # Save metrics JSON
    metrics_path = output_path / f"{save_prefix}_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(
            {
                "best_val_loss": best_val_loss,
                "mean_r2": float(np.mean([m["r2"] for m in best_metrics.values()])),
                "mean_rmse": float(np.mean([m["rmse"] for m in best_metrics.values()])),
                "mean_coverage_68": float(np.mean([m["coverage_68"] for m in best_metrics.values()])),
                "per_target_metrics": best_metrics,
                "config": {
                    "mode": mode,
                    "history_len": history_len,
                    "layout": layout,
                    "checkpoint_path": str(best_checkpoint_path),
                },
            },
            f,
            indent=2,
        )

    return {
        "best_checkpoint_path": str(best_checkpoint_path),
        "best_val_loss": best_val_loss,
        "metrics": best_metrics,
        "metrics_file": str(metrics_path),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Stage 2 Guesser Model")
    parser.add_argument("--data_path", type=str, required=True, help="Path to .npz or .pt dataset")
    parser.add_argument("--val_data_path", type=str, default=None, help="Optional separate path to val dataset")
    parser.add_argument("--output_dir", type=str, default="/home/sai/Desktop/RL/stage2/checkpoints")
    parser.add_argument("--mode", type=str, default="multiscale", choices=["multiscale", "singlescale"])
    parser.add_argument("--history_len", type=int, default=DEFAULT_MAX_HISTORY)
    parser.add_argument("--layout", type=str, default="step_major", choices=["step_major", "term_major"])
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--tag", type=str, default="")

    args = parser.parse_args()
    run_training(
        data_path=args.data_path,
        val_data_path=args.val_data_path,
        output_dir=args.output_dir,
        mode=args.mode,
        history_len=args.history_len,
        layout=args.layout,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        device_name=args.device,
        tag=args.tag,
    )
