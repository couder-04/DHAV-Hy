# Official Benchmark Package (Portable)

Self-contained MuJoCo benchmark suite for evaluating any `final.pt` + `deploy.yaml` policy across all conditions (realistic hardware-filtered, edge cases, Monte-Carlo random worlds, and extreme stress-only).

## HIL / Pi path

Mac-only `python run_benchmark.py …` still works (including B1). On the Pi, use `ops_kit/hil/hil.py bench --suite ob-quick|ob-edges|ob-realistic|ob-stress|ob-all` — the physics world stays on the Mac; only the policy runs on the Pi. Day-plan closeout uses `official_min_1` / `--require-ob` / `--ob-pick` (Batch overlays never applied). B1 is Mac-only; the rig uses `pi_nominal`. See `ops_kit/hil/HIL_CMDS.md`.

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
