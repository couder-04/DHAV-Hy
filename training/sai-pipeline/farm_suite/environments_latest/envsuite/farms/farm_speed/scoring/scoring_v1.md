# farm_speed scoring, version 1

The score is the average 100 m time across five courses, in seconds. **Lower is better.** Only speed counts.

| Course | Surface |
|---|---|
| `course_flat` | Flat ground |
| `course_grass` | Grass-like: friction 0.6, bumps up to 1.5 cm |
| `course_marble` | Marble-like: friction 0.4 |
| `course_bumps_5cm` | Random bumps up to 5 cm along the full 100 m |
| `course_bumps_10cm` | Random bumps up to 10 cm along the full 100 m |

- Each course commands full stick, the policy's own `vx_max`, from a standing start.
- A simulated driver steers to hold the lane's centre line, within the policy's yaw limit. A policy that can't yaw well gets slower or leaves the 5 m lane.
- A course's time is the mean of seeds 0, 1 and 2.
- A fall or an unfinished run on any seed of any course gives no score for the farm.
- All other environments run and are reported, but don't affect the score.

```formula
times = course_times("course_flat", "course_grass", "course_marble", "course_bumps_5cm", "course_bumps_10cm")
score = mean(times)
```
