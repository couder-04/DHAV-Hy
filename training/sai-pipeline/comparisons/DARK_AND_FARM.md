# dark evaluator and farm scores

## 1. dark's evaluator (`scripts/eval_policy_dhav1w.py`, flat command sweep and terrain passes)

Run on a CPU, 12 s per command with the first 6 s discarded (flat), and 8 s per command with 2.5 s discarded (terrain), using `comparisons/deploy/deploy_stick6.5.yaml`. The numbers are the steady-state mean speeds the robot actually reached.

### Forward command: speed reached (m/s)

| Policy | cmd 1.0 | cmd 2.0 | cmd 3.0 | cmd 4.0 | cmd 5.0 | cmd 6.0 | cmd 6.5 | all alive |
|---|---|---|---|---|---|---|---|---|
| d2 (1,500 it) | 0.94 | 1.90 | 2.82 | 5.72 | 5.74 | 5.75 | 5.76 | yes |
| d2m (3,000 it) | 0.92 | 1.89 | 2.80 | 5.90 | 5.97 | 6.03 | 6.06 | yes |
| H100, it 1,142 | 0.92 | 1.91 | 2.71 | 5.86 | 5.92 | 5.99 | 6.02 | yes |
| H100, final (it 1,677) | 0.86 | 1.86 | 2.84 | 5.57 | 5.64 | 5.70 | 5.73 | yes |
| A100-run, it 1,839 | 0.96 | 1.90 | 2.70 | 5.81 | 5.89 | 5.97 | 6.01 | yes |

### Turn and sideways commands at a standstill: response reached

For each policy: the largest yaw rate it reached over commands of -2 to +2 rad/s (a policy that follows turn commands would reach about 2), and the largest sideways speed over commands of -1.5 to +1.5 m/s.

| Policy | max yaw rate reached (rad/s), commands up to 2.0 | max sideways speed reached (m/s), commands up to 1.5 | falls in these runs |
|---|---|---|---|
| d2 (1,500 it) | 0.01 | 0.00 | 0 |
| d2m (3,000 it) | 0.01 | 0.00 | 0 |
| H100, it 1,142 | 0.01 | 0.00 | 0 |
| H100, final (it 1,677) | 0.01 | 0.00 | 0 |
| A100-run, it 1,839 | 0.01 | 0.00 | 0 |

### Terrain: progress in 8 s and height climbed (stairs), by forward command

| Policy | uneven (6 cm bumps), progress at cmd 1 / 2 / 3 | stairs 8 cm, progress at 1 / 2 / 3 | stairs 8 cm, height climbed at 1 / 2 / 3 | stairs 12 cm, height climbed at 1 / 2 / 3 |
|---|---|---|---|---|
| d2 (1,500 it) | 7.3 / 14.6 / 20.8 | 1.1 / 1.1 / 1.1 m | 0.0 / 0.0 / 0.0 m | 0.1 / 0.0 / 0.0 m |
| d2m (3,000 it) | 7.1 / 14.5 / 20.9 | 1.1 / 1.1 / 1.2 m | 0.0 / 0.0 / 0.0 m | 0.0 / 0.1 / 0.1 m |
| H100, it 1,142 | 7.2 / 14.7 / 20.1 | 1.1 / 1.1 / 1.2 m | 0.0 / 0.0 / 0.0 m | 0.1 / 0.1 / 0.1 m |
| H100, final (it 1,677) | 6.8 / 14.4 / 21.3 | 1.1 / 1.3 / 1.2 m | 0.1 / 0.0 / 0.0 m | 0.1 / 0.1 / 0.1 m |
| A100-run, it 1,839 | 7.4 / 14.6 / 19.8 | 1.1 / 1.3 / 4.6 m | 0.0 / 0.0 / 1.4 m | 0.1 / 0.1 / 0.1 m |

## 2. Farm scores (the latest evaluation suite, v1.2.2, run on a CPU)

`farm_base` is the standard scenario set; the score is the mean of the scenario scores (0 to 100, higher is better), with falls counted across all trials. `farm_speed` is five courses (flat, grass, marble, bumps 5 cm and 10 cm) with a lane-keeping driver steering the robot; its own score is the mean 100 m time and **any fall or lane exit voids it**.

| Policy | farm_base score | farm_base falls | farm_speed course-set score | farm_speed falls | farm_speed score (mean 100 m time) |
|---|---|---|---|---|---|
| d2 (1,500 it) | 60.6 | 13 | 49.3 | 13 | **no score** (did not finish course_flat) |
| d2m (3,000 it) | 63.3 | 19 | 51.3 | 22 | **no score** (did not finish course_flat) |
| H100, it 1,142 | 59.7 | 14 | 53.7 | 18 | **no score** (fell on course_flat) |
| H100, final (it 1,677) | 59.4 | 17 | 56.4 | 18 | **no score** (did not finish course_flat) |
| A100-run, it 1,839 | 65.1 | 11 | 55.6 | 14 | **no score** (did not finish course_flat) |

### farm_speed courses (lane-keeping driver)

Each cell: scenario score, mean forward speed, how the run ended.

| Policy | course_flat | course_grass | course_marble | course_bumps_5cm | course_bumps_10cm |
|---|---|---|---|---|---|
| d2 (1,500 it) | 0.9, 5.61 m/s, lane_exit | 1.1, 3.60 m/s, lane_exit | 2.6, 5.89 m/s, lane_exit | 1.5, 3.10 m/s, lane_exit | 1.4, 2.67 m/s, lane_exit |
| d2m (3,000 it) | 0.9, 6.10 m/s, lane_exit | 1.4, 4.00 m/s, lane_exit | 1.8, 5.86 m/s, lane_exit | 1.1, 3.23 m/s, completed | 0.4, 2.66 m/s, tilt |
| H100, it 1,142 | 66.2, 6.12 m/s, completed | 66.0, 3.84 m/s, completed | 6.4, 6.16 m/s, lane_exit | 3.8, 3.15 m/s, lane_exit | 0.4, 2.37 m/s, trunk_contact |
| H100, final (it 1,677) | 2.0, 5.78 m/s, lane_exit | 66.4, 3.78 m/s, completed | 84.6, 5.94 m/s, completed | 60.1, 3.03 m/s, completed | 3.9, 2.53 m/s, tilt |
| A100-run, it 1,839 | 4.0, 6.03 m/s, lane_exit | 67.9, 4.00 m/s, completed | 1.9, 6.08 m/s, lane_exit | 4.8, 3.19 m/s, completed | 0.1, 2.36 m/s, tilt |

### farm_base scenarios (score)

| Policy | dash_standing | turn_at_speed | composite_60s | stress_push | stress_obstacle | stress_slope | stress_friction | stress_payload_mass | cmd_sweep_flat | top_speed_fine |
|---|---|---|---|---|---|---|---|---|---|---|
| d2 (1,500 it) | 3.1 | 32.6 | 84.7 | 42.7 | 42.8 | 69.7 | 84.3 | 84.9 | 58.6 | 40.3 |
| d2m (3,000 it) | 9.6 | 71.5 | 84.4 | 32.5 | 44.7 | 77.2 | 84.3 | 30.6 | 57.8 | 41.1 |
| H100, it 1,142 | 3.0 | 35.4 | 84.7 | 42.9 | 49.1 | 73.6 | 84.5 | 47.1 | 58.3 | 41.7 |
| H100, final (it 1,677) | 3.7 | 37.6 | 86.2 | 31.5 | 62.4 | 69.8 | 82.6 | 45.4 | 57.8 | 43.2 |
| A100-run, it 1,839 | 8.4 | 71.4 | 85.8 | 42.3 | 57.1 | 76.1 | 84.4 | 47.5 | 58.0 | 41.8 |

Scenario scores are from the suite's own scoring (`farm_base/scoring/scoring_v1.md` in `farm_suite/`). The suite also prints a gate result; it failed for every policy here. Single seed set per policy; the full result files (about 1.5 MB each) are not kept in git, only the summary in `comparisons/raw/farm_summary.json`.

