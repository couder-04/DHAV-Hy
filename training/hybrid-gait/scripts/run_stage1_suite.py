#!/usr/bin/env python3
"""Run the full 23-scenario envsuite v1.2.2 suite (3 seeds) on each Stage 1 variant.

Each variant is evaluated independently on all 23 scenarios x 3 seeds (0, 1, 2)
with unchanged eval counts.
"""
import json
import os
import sys
import time
from pathlib import Path

import torch

torch.set_num_threads(1)

from envsuite.api import evaluate

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = REPO_ROOT / "dark/xterra_loco/mjlab/assets/dhav1w"
STAGE1_ROOT = REPO_ROOT / "hybrid_gait/runs/stage1_clamp_ablation"
CAND_ROOT = STAGE1_ROOT / "candidates"
EVAL_ROOT = STAGE1_ROOT / "eval_v122"

VARIANTS = [
    "F3v7_shipped",
    "F3v7_cap65",
    "B3s2_cap70",
    "B3s2_cap75",
    "B3s2_cap75_bmax50",
]


def main() -> None:
    os.environ["DHAV_ASSETS_DIR"] = str(ASSETS_DIR)
    workers = int(os.environ.get("STAGE1_WORKERS", "8"))
    only = sys.argv[1:] if len(sys.argv) > 1 else VARIANTS
    EVAL_ROOT.mkdir(parents=True, exist_ok=True)

    for name in only:
        out_dir = EVAL_ROOT / name
        res_file = out_dir / "results.json"
        if res_file.is_file():
            try:
                existing = json.loads(res_file.read_text(encoding="utf-8"))
                if existing.get("aggregate", {}).get("complete_suite") and len(existing.get("scenarios", {})) == 23:
                    print(f"[skip] {name}: already complete ({res_file})", flush=True)
                    continue
            except Exception:
                pass
        pol = CAND_ROOT / name / "final.pt"
        dep = CAND_ROOT / name / "deploy.yaml"
        t0 = time.monotonic()
        print(f"=== [start] {name} (suite=v1.2.2, episodes=3, workers={workers}) ===", flush=True)
        res = evaluate(
            str(pol),
            deploy=str(dep),
            out_dir=str(out_dir),
            suite="v1.2.2",
            episodes=3,
            seed=0,
            workers=workers,
            video=False,
            step_logs=False,
            plots="none",
            assets_dir=str(ASSETS_DIR),
            quiet=False,
        )
        dt = time.monotonic() - t0
        agg = res["aggregate"]
        sel = res["selection"]
        print(
            f"=== [done] {name} in {dt:.1f}s | scenarios={len(res['scenarios'])} "
            f"score={agg['score']} falls={agg['falls']} leg_col={agg.get('leg_collision_steps')} "
            f"robust={sel['robust_speed_mps']} top={sel['nominal_top_speed_mps']} "
            f"mrs={sel['max_reliable_speed_mps']} dash={sel['dash']} ===",
            flush=True,
        )


if __name__ == "__main__":
    main()
