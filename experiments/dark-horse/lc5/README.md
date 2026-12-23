# lc5: round 6k stroke-and-frequency policy (DHAV-Hy)

Round 6k `sweep` track, variant lc5, iteration 800 (`DARK_STROKE 1.3`, `DARK_FSCALE 1.2`, no `DARK_ZDROP`), trained on
Kaggle (`dhav-rounds`, 3072 envs) warm from the track's best checkpoint at that point, which was lc4 (COM-drop-only),
itself warm from r8 k1000. The policy is stateful (CPG clock inside the TorchScript).

**One file is not unmodified.** `checkpoint/params/env.yaml` is r8's file with the gait block set to `freq_scale 1.2`,
`stroke 1.3`, `zdrop 0.0` (r8 predates those fields); the policy export was built from it. `policy/deploy.yaml` carries
the same values. Everything under `metrics/` is copied unmodified.

## Contents

| Path | What |
|---|---|
| `policy/` | exported TorchScript policy + deploy.yaml + agent.yaml (gait: freq_scale 1.2, stroke 1.3) |
| `checkpoint/model_800.pt`, `checkpoint/params/` | rsl_rl weights (optimizer state removed) and configs, see the note above |
| `video/dash_standing.mp4` | xfarm `dash_standing`, seed 0, follow camera |
| `metrics/kaggle_round6k/` | `checkpoints.csv` (all round 6k variants, every 100 iterations), `sweep_best.json` (the track's best, lc6 k1300), `sweep_lc5/` (lc5 evals) |
| `metrics/xfarm_dash_1ep/results.json` | xfarm v1.2.2, `dash_standing` only, 1 episode, seed 0 |

## Key numbers (read from the files above)

- Kaggle judge (standalone MuJoCo), k800: 100 m in 18.345 s, v 5.766 m/s, S 18.544. This is the best of lc5's 14 judged
  checkpoints; its neighbours are 19.0 to 20.1 s (k700 19.002, k900 20.091), so the figure is a peak, not a plateau.
- Standalone MuJoCo, `show_results.py --cmd 7 --headless`: 18.28 s for 100 m, no fall, max tilt 8 deg, but the robot ends
  4.87 m off the lane line after 168 m.
- xfarm v1.2.2 `dash_standing`, 1 episode, seed 0: score 1.596, **lane exit** after 52.9 m (10.28 s), lateral offset
  -2.497 m, mean vx 6.04 m/s, peak 6.29 m/s, yaw drift -2.05 deg, 0 falls. The 100 m is not completed.
- No full xfarm suite, gate or max-reliable-speed result for this policy is included. The standalone and xfarm dashes
  disagree; the cause is not found.

## Run it

```bash
python scripts/show_results.py --policy lc5/policy/final.pt --cmd 7
```
