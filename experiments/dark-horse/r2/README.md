# r2: round 2 rotary-gallop policy (DHAV-Hy)

Round 2 rotary track, variant r2, iteration 1000 (`DARK_L_TRACK_M 0.34`, `DARK_HIP_LIM 0.20`),
trained on Kaggle (`dhav-rounds` v1, 2026-11-07) warm from l1. The fastest dash so far; it does
NOT follow low commands (it was trained before the speed reward was capped), so it is not the
submission candidate. Every file under `metrics/` and `checkpoint/params/` is copied unmodified
from the run outputs; `SHA256SUMS` lists every file in this folder.

## Contents

| Path | What |
|---|---|
| `policy/` | exported TorchScript policy with the exact heading estimate and heading PI (yaw_i 0.25): the 19.50 s dash version |
| `policy_as_judged_on_kaggle/` | the export the Kaggle supervisor judged (body-gyro heading) |
| `checkpoint/model_1000.pt`, `checkpoint/params/` | rsl_rl training checkpoint and the run's env, agent and deploy configs |
| `metrics/kaggle_round2/progress.jsonl` | the whole round 2 log, every variant every 100 iterations |
| `metrics/kaggle_round2/rotary/best.json` | the supervisor's score of this checkpoint |
| `metrics/kaggle_round2/rotary/r2/eval/model_*` | r2 judged every 100 iterations (metrics, traces, collisions, exports) |
| `metrics/kaggle_round2/rotary/final/` | full final exam on Kaggle: 10 scenarios, dash at cmd 5, collisions |
| `metrics/local_sim2sim/r2/` | speed sweep cmd 1 to 7 and joint/motor limits (`limits_5.json`, `limits_7.json`), on the Kaggle export |
| `metrics/local_sim2sim/r2_eu/` | dash at cmd 5, 6, 7 with `policy/` (exact heading + PI) |
| `metrics/local_sim2sim/r2_pi/` | dash at cmd 5, 6, 7 with body-gyro heading + PI, and `heading_5.npz` |

## Key numbers (read from the files above)

- Dash at cmd 7 with `policy/`: 19.50 s in lane, 19.48 s along the path, lateral -6.8 m over 237 m, self-contact ticks 0, fell False.
- Dash at cmd 5 with `policy/`: 20.88 s in lane, lateral -5.8 m.
- Dash at cmd 5 as judged on Kaggle: 21.12 s in lane, lateral -56.3 m.
- Supervisor score S 20.918 at k1000: v 4.957 m/s, T(2.8) 0.56 s, contact 0.0 s.

Kaggle final exam (cmd 5):

| Scenario | v_end (m/s) | T to 2.8 m/s (s) | fell | self-contact ticks |
|---|---|---|---|---|
| nominal | 4.96 | 0.56 | False | 0 |
| 10kg_z10 | 4.74 | 0.56 | False | 0 |
| 10kg_z14 | 4.78 | 0.56 | False | 0 |
| grip_0.5 | 4.82 | 0.84 | False | 0 |
| grip_1.0 | 4.96 | 0.54 | False | 0 |
| push_left | 4.96 | 0.60 | False | 0 |
| push_right | 4.97 | 0.58 | False | 0 |
| uneven | 4.96 | 0.58 | False | 0 |
| go_at_spawn | 4.95 | 0.54 | False | 0 |
| armed | 4.89 | 0.14 | False | 0 |

Speed sweep (local, 2 kHz):

| cmd (m/s) | v_end (m/s) | internal contact (s) | track front / rear (m) |
|---|---|---|---|
| 1 | 3.77 | 0.000 | 0.357 / 0.339 |
| 2 | 3.93 | 0.000 | 0.362 / 0.340 |
| 3 | 3.60 | 0.000 | 0.336 / 0.317 |
| 4 | 4.66 | 0.000 | 0.331 / 0.339 |
| 5 | 4.92 | 0.000 | 0.321 / 0.323 |
| 5.5 | 5.06 | 0.000 | 0.315 / 0.316 |
| 6 | 5.20 | 0.000 | 0.309 / 0.313 |
| 6.5 | 5.32 | 0.000 | 0.303 / 0.312 |
| 7 | 5.35 | 0.000 | 0.296 / 0.307 |

## Run it

```bash
# standalone MuJoCo at 2 kHz (the evaluator's contract: 50 Hz policy, 16 joint outputs)
python scripts/sim2sim_mujoco_dhav1w.py --model xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml \
    --policy r2/policy/final.pt --cmd-vel 7 0 0 --go-at 1 --duration 25 --viewer
# with ground truth drawn in (needs the paths in scripts/show_results.py, or pass them):
python scripts/show_results.py --policy r2/policy/final.pt --cmd 7 --run r2/metrics/local_sim2sim/r2_eu/cmd_7
```

## Known limits

- Runs about 3.8 to 3.9 m/s at cmds 1 to 2 (see the sweep): the progress reward was uncapped in
  round 2. Round 3 (r6) fixed this at 0.09 m/s of top speed.
- The front-left wheel carries its load in its CPG swing window (gait probe), a gait fault
  inherited from earlier training.
- The policy is stateful (CPG clock inside the TorchScript module); `deploy.yaml` declares it.
- Armed-start numbers in these files (`armed` scenario, `t2.8_armed`) read 20 ms fast: trace
  times are float32 and 1.8 s was stored as 1.79999995. Fixed later in `scripts/launch_eval.py`;
  the files here are left as they were produced.

See `docs/technical_report.md` and `docs/launch_physics.md` for the method and all rounds.
