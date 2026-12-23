"""Executable script for running the complete Stage 2 evaluation, ablation, and calibration pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import torch

from stage2.constants import (
    TARGET_NAMES,
    TARGET_GROUPS,
    SUPPORTED_HISTORY_DEPTHS,
    DEFAULT_MAX_HISTORY,
)
from stage2.dataset import GuesserDataset
from stage2.evaluate import (
    evaluate_checkpoint,
    evaluate_uncertainty_calibration,
    plot_calibration_curves,
    run_history_depth_ablation,
    generate_evaluation_report,
    generate_team_findings_table,
)
from stage2.models import Stage2Guesser


def main():
    root = Path("/home/sai/Desktop/RL/stage2")
    data_val = root / "data" / "val.npz"
    ckpt_dir = root / "checkpoints"

    multiscale_ckpt = ckpt_dir / "guesser_multiscale_50_multiscale_best.pt"
    ckpt_6 = ckpt_dir / "guesser_singlescale_6_singlescale_depth6_best.pt"
    ckpt_25 = ckpt_dir / "guesser_singlescale_25_singlescale_depth25_best.pt"
    ckpt_50 = ckpt_dir / "guesser_singlescale_50_singlescale_depth50_best.pt"

    device = "cpu"
    print("=" * 70)
    print("STAGE 2 EVALUATION & ABLATION PIPELINE")
    print("=" * 70)

    # 1. Evaluate Multi-Scale Best Model on Held-Out Validation Set
    print("\n[Step 1] Evaluating Primary Multi-Scale Model (50f) on held-out validation set...")
    val_results = evaluate_checkpoint(multiscale_ckpt, data_val, layout="step_major", device=device)
    print(f"  Overall Mean R^2: {val_results['mean_r2']:.4f}")
    print(f"  Overall Mean RMSE: {val_results['mean_rmse']:.4f}")
    print(f"  Overall Mean 68% Coverage: {val_results['mean_coverage_68']:.2f}%")

    # 2. History Depth Ablation Study (6 vs 25 vs 50 frames)
    print("\n[Step 2] Running History Depth Ablation (6, 25, 50 frames)...")
    ablation_ckpts = {
        6: ckpt_6,
        25: ckpt_25,
        50: ckpt_50,
    }
    models_dict = {}
    for d, p in ablation_ckpts.items():
        ckpt = torch.load(p, map_location=device)
        m = Stage2Guesser(mode="singlescale", history_len=d, input_layout="step_major")
        m.load_state_dict(ckpt["model_state_dict"])
        models_dict[d] = m

    ablation_results, best_history_layer = run_history_depth_ablation(
        depth_models=models_dict,
        test_data_path=data_val,
        layout="step_major",
        device=device,
        parsimony_threshold=0.015,
    )

    print("\nAblation Best History Layer Summary:")
    for name in TARGET_NAMES:
        print(f"  {name:16s} -> {best_history_layer[name]} (R^2: 6f={ablation_results[6]['per_target'][name]['r2']:.3f}, 25f={ablation_results[25]['per_target'][name]['r2']:.3f}, 50f={ablation_results[50]['per_target'][name]['r2']:.3f})")

    # 3. Uncertainty Calibration & Honesty Test
    print("\n[Step 3] Running Uncertainty Calibration Analysis...")
    cal_data = evaluate_uncertainty_calibration(
        mu=val_results["mu"],
        sigma=val_results["sigma"],
        target=val_results["targets"],
    )
    plot_path = root / "calibration_plot.png"
    plot_calibration_curves(cal_data, save_path=plot_path)

    print(f"  Mean Calibration Error (ECE): {cal_data['mean_ece'] * 100.0:.2f}%")
    print(f"  1-Sigma (68.3% target) Empirical Coverage: {cal_data['mean_curve'][cal_data['nominal_levels'].index(0.6827)] * 100.0:.2f}%")

    # 4. Generate Final Team Findings Table & Full Report
    print("\n[Step 4] Compiling Findings Table and Report...")
    report_path = root / "evaluation_report.md"
    generate_evaluation_report(
        eval_results=val_results,
        ablation_results=ablation_results,
        best_history=best_history_layer,
        calibration_data=cal_data,
        output_path=report_path,
    )

    table_md = generate_team_findings_table(val_results["per_target"], best_history_layer)
    print("\n--- TEAM FINDINGS TABLE ---")
    print(table_md)
    print("---------------------------")

    # Also save structured evaluation metrics JSON
    out_json = root / "evaluation_summary.json"
    summary_data = {
        "overall_mean_r2": val_results["mean_r2"],
        "overall_mean_rmse": val_results["mean_rmse"],
        "overall_mean_coverage_68": val_results["mean_coverage_68"],
        "mean_ece": cal_data["mean_ece"],
        "per_target_metrics": val_results["per_target"],
        "best_history_layer": best_history_layer,
        "ablation_r2": {
            d: {t: ablation_results[d]["per_target"][t]["r2"] for t in TARGET_NAMES}
            for d in [6, 25, 50]
        },
        "ablation_rmse": {
            d: {t: ablation_results[d]["per_target"][t]["rmse"] for t in TARGET_NAMES}
            for d in [6, 25, 50]
        },
        "calibration_curve": {
            "nominal_percent": cal_data["nominal_percents"],
            "empirical_percent": [v * 100.0 for v in cal_data["mean_curve"]],
        },
        "artifacts": {
            "report_path": str(report_path),
            "plot_path": str(plot_path),
        },
    }
    with open(out_json, "w") as f:
        json.dump(summary_data, f, indent=2)
    print(f"\nStructured evaluation summary saved to: {out_json}")


if __name__ == "__main__":
    main()
