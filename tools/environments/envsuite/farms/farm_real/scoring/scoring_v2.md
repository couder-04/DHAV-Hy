# farm_real scoring, version 2

`farm_real` asks: how well will this policy do on the real robot? The environments are existing scenarios, unchanged, chosen
because each one tests a gap between the simulator and the robot:

| Gap | Scenarios |
|---|---|
| Motor and gains | `stress_voltage`, `stress_kt`, `stress_kp` |
| Latency | `stress_cmd_delay`, `stress_obs_delay` |
| Ground and wheel contact | `stress_friction`, `stress_rolling`, `course_grass`, `course_marble` |
| Payload and pushes | `stress_payload_mass`, `stress_payload_com`, `dash_standing_payload`, `stress_push` |
| Surfaces | `stress_slope`, `stress_obstacle`, `terrain_sweep_uneven` |
| Mixed driving | `composite_60s`, `turn_at_speed` |

No physics parameter in this farm was written for it. Each scenario score is computed as in `farm_base` (see `envsuite/api.py`),
including the leg-collision penalty.

## Farm score

A real run ends at its first fall, so one bad scenario matters more than an average admits. The farm score is half the mean of the
scenario scores and half the worst one, from 0 to 100, higher is better:

```formula
score = 0.5 * mean(scenario_scores()) + 0.5 * min(scenario_scores())
```

The 50/50 split is a judgement, not a measurement. To change it, add `scoring_v3.md` with `xterra farm new-scoring farm_real`.
