# farm_speed scoring, version 2

Only speed counts. The score is in points, **higher is better**, and it is not capped: faster than the reference scores above 100,
slower scores below.

| Course | Surface |
|---|---|
| `course_flat` | Flat ground |
| `course_grass` | Grass-like: friction 0.6, bumps up to 1.5 cm |
| `course_marble` | Marble-like: friction 0.4 |
| `course_bumps_5cm` | Random bumps up to 5 cm along the full 100 m |
| `course_bumps_10cm` | Random bumps up to 10 cm along the full 100 m |

- Each course commands full stick, the policy's own `vx_max`, from a standing start, on seeds 0, 1 and 2. That is 15 runs.
- A simulated driver steers to hold the lane's centre line. A policy that can't yaw well gets slower or leaves the 5 m lane.
- **A run's points** are `100 * (100 m / its time) / 5.54`. A run at **5.54 m/s is 100 points** (100 m in 18.05 s). A run that falls or
  does not finish scores 0.
- A course's points are the mean of its 3 runs. The score is the mean of the 5 courses.
- A fall costs that run only: a policy that finishes 14 of 15 runs keeps 14/15 of its points. The leaderboard lists policies that
  finished all 15 runs first, ranked by score, then the others by runs finished.
- All other environments run and are reported, but don't affect the score.

The 5.54 m/s reference is a choice, not a measurement. To change it, add `scoring_v3.md` with `xterra farm new-scoring farm_speed`.

```formula
points = course_points(5.54, "course_flat", "course_grass", "course_marble", "course_bumps_5cm", "course_bumps_10cm")
finished = runs_finished("course_flat", "course_grass", "course_marble", "course_bumps_5cm", "course_bumps_10cm")
of = runs_total("course_flat", "course_grass", "course_marble", "course_bumps_5cm", "course_bumps_10cm")
score = mean(points)
```
