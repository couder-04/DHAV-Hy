# farm_base scoring, version 1

The score is the mean of the scenario scores, from 0 to 100, higher is better. This is the same as suite v1.2.2.

The two stress scenarios `stress_stairs` and `stress_drop` run and are reported, but aren't scored.

## Scenario scores

Each scenario's own score is computed in `envsuite/api.py`. For most scenarios:

    tracking   = exp(-(rmse_vx + rmse_vy + 0.5 * rmse_yaw))
    efficiency = 1 / (1 + cot)
    score      = 100 * progress * (1 - 0.5 * falls / trials) * (0.6 * tracking + 0.4 * efficiency)

For dash scenarios:

    completion = 1 if the trunk crossed 100 m, else 0.5 * progress
    speed      = min(1, avg_speed / 5.0)
    quality    = exp(-(rmse_vy + 0.5 * rmse_yaw + 2 * |yaw_drift_rad| + |lateral_offset| / 2.5))
    stop       = exp(-stop_time / 2)
    score      = 100 * completion * (1 - 0.5 * falls / trials) * (0.6 * speed + 0.25 * quality + 0.15 * stop)

Every scenario score is multiplied by `1 - 0.5 * min(1, leg_collision_s / 1.0)`.

## Farm score

```formula
score = mean(scenario_scores())
```
