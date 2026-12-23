"""Collect one DAgger round on CPUs only and save it as <work>/trajs_r<N>.pt (no GPU held while collecting).

Training then runs separately on a GPU: train_dagger --start-round N --rounds N+1 finds the cache and only trains.

    python -m fast_aux.collect_only --teacher T --student S --round 12 --work work --workers 90 --bump-teacher B
"""
import argparse
from pathlib import Path

import torch

from fast_aux.collector import collect_round


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--student", required=True)
    ap.add_argument("--bump-teacher", default="")
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--workers", type=int, default=90)
    ap.add_argument("--beta", type=float, default=0.15)
    a = ap.parse_args()
    out = Path(a.work) / f"trajs_r{a.round}.pt"
    if out.exists():
        raise SystemExit(f"{out} exists")
    tr = collect_round(a.teacher, student_pt=a.student, beta=a.beta, noise_std=0.02, round_idx=a.round + 1,
                       workers=a.workers, evalbox=True, farm_data=True, bump_teacher=a.bump_teacher)
    torch.save(tr, out)
    print(f"[collect_only] {len(tr)} trajectories, {sum(len(t['obs']) for t in tr):,} steps -> {out}", flush=True)


if __name__ == "__main__":
    main()
