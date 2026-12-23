# Official Benchmark Package (Portable)

Self-contained MuJoCo benchmark suite for evaluating any `final.pt` + `deploy.yaml` policy across all conditions (realistic hardware-filtered, edge cases, Monte-Carlo random worlds, and extreme stress-only).

## 1. Setup on Any Machine
```bash
pip install -r requirements.txt
```

## 2. Run Full Realistic Benchmark (Recommended, 84 scenarios)
```bash
python3 run_benchmark.py \
  --policy /path/to/final.pt \
  --deploy /path/to/deploy.yaml \
  --out ./results/my_policy_realistic \
  --mode all --n-random 60 --workers 6 --include-uneven --realistic
```

## 3. Other Modes
- **Quick smoke test:** `--mode quick --n-random 10 --workers 4`
- **All unfiltered edge + random scenarios:** `--mode all --n-random 60 --workers 6 --include-uneven`
- **Extreme out-of-spec stress cases only:** `--mode all --n-random 60 --workers 6 --stress-only`

Outputs written to `--out`: `REPORT.md`, `summary.csv`, `results.json`.
