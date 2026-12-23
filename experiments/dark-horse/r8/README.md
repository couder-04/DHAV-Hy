# r8: round 4 rotary-gallop policy (DHAV-Hy)

Round 4 rotary track, variant r8, iteration 1000 (`DARK_GAIT_W 0.8`, gait reward weight loosened from r6's 1.2),
trained on Kaggle (`dhav-rounds` v3, 2026-11-07, 16:22 to 21:50 IST) warm from r6 k1100. Every file under
`metrics/` and `checkpoint/params/` is copied unmodified from the run outputs (Kaggle round 4 and the xfarm
v1.2.2 evaluation); `SHA256SUMS` lists every file. The policy is stateful (CPG clock inside the TorchScript).

## Contents

| Path | What |
|---|---|
| `policy/` | exported TorchScript policy + deploy.yaml + agent.yaml, byte-identical to what xfarm evaluated |
| `checkpoint/model_1000.pt`, `checkpoint/params/` | rsl_rl training checkpoint and the run's env, agent and deploy configs |
| `metrics/kaggle_round4/progress.jsonl` | the whole round 4 log, six variants (r7-r9, c7-c9) every 100 iterations |
| `metrics/kaggle_round4/rotary/best.json`, `rotary/r8/eval/model_*` | the supervisor's score, and r8 judged every 100 iterations |
| `metrics/kaggle_round4/rotary/final/` | final exam: 10 scenarios, dash at cmd 7, speed sweep and collisions at cmd 1 to 7 |
| `metrics/xfarm_v122/` | xfarm suite v1.2.2 evaluation (results, per-scenario table, details, plots, orgcheck); raw logs left out (347 MB). `job_result.json` is as xfarm wrote it (`eval_status` pending) |

## Key numbers (read from the files above)

- Dash at cmd 7 (standalone MuJoCo, 2 kHz): 19.28 s in lane; supervisor score S 19.778 at k1000: v 5.41 m/s, T(2.8) 0.54 s, low commands {'1.0': 0.685, '2.0': 1.959, '3.5': 3.424}.
- xfarm v1.2.2: score 49.423, 21 scenarios scored, falls 50, mean rmse_vx 0.3562, mean CoT 0.5884, leg-collision steps 2354.
- xfarm domain scores: speed 0.000, tracking 0.668, controllability 0.509, stability 0.871, efficiency 0.657, self_collision 0.000, robustness 0.434.
- xfarm gate FAIL (141 reasons; torque above 80% for over 0.1 s from about 1.25 m/s, falls on reverse and lateral commands), max reliable speed 0. In the xfarm dash only 1 of 6 runs crossed 100 m (2 lane exits, 3 falls at the start; see `metrics/xfarm_v122/eval/details`). The standalone dash and the xfarm dash disagree; the cause is not found.
- Known fault: the front-left wheel is loaded off its CPG gait schedule (probe at cmd 7: FL carries 0% of its stance load).

Speed sweep and clearance (standalone MuJoCo, 2 kHz, from `final/sweep_*` and `final/coll_*`):

| cmd (m/s) | v_end (m/s) | internal contact (s) | track front / rear (m) | wheel gap min (m) |
|---|---|---|---|---|
| 1 | 0.68 | 0.000 | 0.383 / 0.380 | 0.266 |
| 2 | 1.96 | 0.000 | 0.372 / 0.345 | 0.240 |
| 3 | 3.15 | 0.000 | 0.388 / 0.348 | 0.251 |
| 4 | 3.91 | 0.000 | 0.354 / 0.346 | 0.235 |
| 5 | 5.02 | 0.000 | 0.358 / 0.342 | 0.238 |
| 6 | 5.30 | 0.000 | 0.341 / 0.330 | 0.216 |
| 7 | 5.42 | 0.000 | 0.331 / 0.326 | 0.208 |

Kaggle final exam (cmd 7):

| Scenario | v_end (m/s) | T to 2.8 m/s (s) | fell | self-contact ticks |
|---|---|---|---|---|
| nominal | 5.42 | 0.54 | False | 0 |
| 10kg_z10 | 5.15 | 0.56 | False | 0 |
| 10kg_z14 | 5.19 | 0.56 | False | 0 |
| grip_0.5 | 5.29 | 0.80 | False | 0 |
| grip_1.0 | 5.47 | 0.48 | False | 0 |
| push_left | 5.42 | 0.54 | False | 0 |
| push_right | 5.42 | 0.54 | False | 0 |
| uneven | 5.41 | 0.54 | False | 0 |
| go_at_spawn | 5.42 | 0.50 | False | 0 |
| armed | 5.42 | 0.52 | False | 0 |

## Run it

```bash
python scripts/sim2sim_mujoco_dhav1w.py --model xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml \
    --policy r8/policy/final.pt --cmd-vel 7 0 0 --go-at 1 --duration 25 --viewer
# with ground truth drawn in:
python scripts/show_results.py --policy r8/policy/final.pt --cmd 7
```
