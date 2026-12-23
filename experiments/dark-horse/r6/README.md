# r6: round 3 rotary-gallop policy (DHAV-Hy)

Round 3 rotary track, variant r6, iteration 1100 (`DARK_GAIT_W 1.2`), trained on Kaggle
(`dhav-rounds` v2, 2026-11-07) warm from r2, with the speed reward capped at the command and an
overspeed penalty. Unlike r2 it follows low commands, at about 0.09 m/s less top speed: the current
submission candidate. Every file under `metrics/` and `checkpoint/params/` is copied unmodified from
the run outputs (Kaggle round 3 and the xfarm v1.2.2 evaluation); `SHA256SUMS` lists every file.

## Contents

| Path | What |
|---|---|
| `policy/` | exported TorchScript policy (stateful CPG, exact heading estimate, heading PI) as judged on Kaggle and xfarm |
| `checkpoint/model_1100.pt`, `checkpoint/params/` | rsl_rl training checkpoint and the run's env, agent and deploy configs |
| `metrics/kaggle_round3/progress.jsonl` | the whole round 3 log, every variant every 100 iterations |
| `metrics/kaggle_round3/rotary/best.json`, `rotary/r6/eval/model_*` | the supervisor's score, and r6 judged every 100 iterations |
| `metrics/kaggle_round3/rotary/final/` | final exam: 10 scenarios, dash at cmd 7, speed sweep and collisions at cmd 1 to 7 |
| `metrics/xfarm_v122/` | xfarm suite v1.2.2 evaluation (results, per-scenario table, details, plots, orgcheck); raw logs left out (352 MB) |

## Key numbers (read from the files above)

- Dash at cmd 7 (standalone MuJoCo, 2 kHz): 19.90 s in lane, 19.86 s along the path, lateral -17.8 m over 232 m, self-contact ticks 0, fell False.
- Supervisor score S 20.098 at k1100: v 5.23 m/s, T(2.8) 0.56 s, low commands {'2.0': 1.924, '3.5': 3.601}.
- xfarm v1.2.2: score 48.48, gate pass False (50 reasons), falls 43, mean rmse_vx 0.3144, nominal top speed 4.3179 m/s, max reliable speed 0.0, hardware load 1.2165.
- xfarm domain scores: speed 0.000, tracking 0.679, controllability 0.521, stability 0.892, efficiency 0.671, self_collision 0.000, robustness 0.446.
- xfarm dash runs: dash_standing seed 0: lane_exit, lateral -2.50 m, mean vx 5.62 m/s; dash_standing seed 1: lane_exit, lateral +2.52 m, mean vx 5.14 m/s; dash_standing seed 2: lane_exit, lateral -2.50 m, mean vx 5.46 m/s; dash_standing_payload seed 0: lane_exit, lateral +2.50 m, mean vx 4.96 m/s; dash_standing_payload seed 1: lane_exit, lateral -2.51 m, mean vx 5.35 m/s; dash_standing_payload seed 2: tilt, lateral +2.10 m, mean vx 5.51 m/s.

Speed sweep and clearance (standalone MuJoCo, 2 kHz, from `final/sweep_*` and `final/coll_*`):

| cmd (m/s) | v_end (m/s) | internal contact (s) | track front / rear (m) | wheel gap min (m) |
|---|---|---|---|---|
| 1 | 0.79 | 0.000 | 0.368 / 0.392 | 0.251 |
| 2 | 1.93 | 0.000 | 0.360 / 0.367 | 0.252 |
| 3 | 2.95 | 0.000 | 0.377 / 0.349 | 0.207 |
| 4 | 3.80 | 0.000 | 0.349 / 0.304 | 0.199 |
| 5 | 4.99 | 0.000 | 0.361 / 0.339 | 0.200 |
| 6 | 5.11 | 0.000 | 0.340 / 0.324 | 0.184 |
| 7 | 5.26 | 0.000 | 0.332 / 0.322 | 0.173 |

Kaggle final exam (cmd 7):

| Scenario | v_end (m/s) | T to 2.8 m/s (s) | fell | self-contact ticks |
|---|---|---|---|---|
| nominal | 5.25 | 0.56 | False | 0 |
| 10kg_z10 | 5.00 | 0.58 | False | 0 |
| 10kg_z14 | 5.01 | 0.58 | False | 0 |
| grip_0.5 | 5.11 | 0.84 | False | 0 |
| grip_1.0 | 5.26 | 0.54 | False | 0 |
| push_left | 5.24 | 0.58 | False | 0 |
| push_right | 5.25 | 0.56 | False | 0 |
| uneven | 5.23 | 0.56 | False | 0 |
| go_at_spawn | 5.25 | 0.62 | False | 0 |
| armed | 5.26 | 0.64 | False | 0 |

## Run it

```bash
python scripts/sim2sim_mujoco_dhav1w.py --model xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml \
    --policy r6/policy/final.pt --cmd-vel 7 0 0 --go-at 1 --duration 25 --viewer
# with ground truth drawn in:
python scripts/show_results.py --policy r6/policy/final.pt --cmd 7 --run r6/metrics/kaggle_round3/rotary/final
```

## Known limits

- xfarm gate fails: torque above 80 % of available for over 0.1 s at most forward commands from
  1.25 m/s (the gallop runs the calf motors at their limit); falls and self-collision on reverse
  (-0.75 to -1.5 m/s) and pure lateral commands, which were never trained; forward commands show
  0.0 s of self-collision. The xfarm dashes leave the 5 m lane near 24 m (heading drift 6 to 11
  deg), although in standalone MuJoCo the same policy holds the lane; the cause is not found yet.
- Tracking below 1.25 m/s misses xfarm's tolerance (cmd 1 runs 0.79 m/s), so its max reliable speed is 0.
- The front-left wheel carries its load in its CPG swing window at speed (gait probe).
- Armed-start numbers in the Kaggle files read 20 ms fast (float32 trace time; fixed later in
  `scripts/launch_eval.py`); the files are left as produced.

See `docs/technical_report.md` for the method and all rounds, and `r2/` for the round 2 policy.
