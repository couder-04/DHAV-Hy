# Stage 2 code check, 23 Nov (no simulator, no training)

`design/pipeline/tests/run_tests.py`, run with the repo's `.venv` Python: 12 of 12 checks pass (`test_results.json`).

The figures here are drawn from MADE-UP data (random frames, made-up predictions). They show the format of
every graph the pipeline draws, not results. Real graphs appear next to each collect and training run.

| Figure | Drawn by | Shows |
|---|---|---|
| worlds_draws.png | collect.py (plots.worlds) | every drawn world parameter, its range, its status (sim / approx / off) |
| worlds_rejection.png | collect.py | why draws were rejected (feasibility checks) |
| commands_coverage.png | collect.py | share of command segments near v_max(w), independent vs conditional commands |
| data_truths.png, data_speed.png, data_events.png | collect.py (plots.data) | truth distributions, speed reached vs asked, events per episode |
| train_curve.png | train.py (plots.run) | train and validation loss per epoch |
| r2_per_guess.png | train.py | R2 per amount with 95 % episode-bootstrap bars |
| coverage.png, calibration.png | train.py | is the spread honest (68 / 95 %), calibration curves |
| r2_by_slice.png | train.py | R2 by slice (errors on/off, soft ground, slope, grip, speed, event seen) |
| yes_no.png | train.py | ROC-AUC and PR-AUC against the base rate |
| mixing.png | train.py | partial correlation of each guess's error with true world values |
| permutation.png | train.py | layer test 2: NLL rise when a layer is shuffled |
| memory_profile.png | train.py (MLP runs) | layer test 3: which frame ages each guess reads |
| compare.png | experiments.py compare | win rule between two runs |

Found while checking (real, not made-up):
- 20.2 % of world draws are rejected, all by the grip-holds-slope check.
- The 20 % nominal share shows as a spike at each parameter's nominal value.
- Drawn soils give stickiness bounds up to about 15 N (the page said up to 7 N for the one clay case).
- Bekker on dry sand: sinkage 2.4 cm, c_r 0.28, mu 0.60 (matches w-soil).
- Independent commands: corr(vx, mu) = +0.009; coverage near the limit 58 / 70 / 78 % at v_max 8 / 5 / 3.
- Sizes: H1 core 344,996 weights (as on s2-net); H1 with H2 + H5 413,338; GRU 423,194; learned fades 413,458;
  MDN 346,415; cross-attention 14,274 (shared head, smaller than the 89 k estimate on s2-h1v).
