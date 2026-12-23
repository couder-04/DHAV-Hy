"""S2 data for job 1 (build contract section A): split, pack, clean, analysis.

split.py    task SP: stable episode keys, world groups, held-out driver, val_fit / val_score, test as hashes only
pack.py     task DP: train + val as memory-mapped arrays with a SHA-256 manifest; test episodes sealed apart
clean.py    tasks DRAW, D1: data checks L2.1-L2.7, N2, N3, filters and head masks
analysis.py distributions, entropy, coverage, autocorrelation time, feature-target mutual information
"""
import sys
from pathlib import Path

_PIPE = str(Path(__file__).resolve().parents[1])
if _PIPE not in sys.path:                       # dataset, targets, worlds, sense live one folder up
    sys.path.insert(0, _PIPE)
