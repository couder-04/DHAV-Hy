# Data-driven training plan (2026-11-04, suite v1.2.2, 29 policies, 3 seeds)

## Where policies fail (points failing any gate check, of the total over 3 seeds)
| Scenario | gate_pass | stageA | HIM s3 mir | s2r_s11 | dmaster unc | dmaster canon |
|---|---|---|---|---|---|---|
| cmd_sweep_flat | 0/123 | 27 | 6 | 10 | 24 | 18 |
| terrain flat | 0/51 | 30 | 21 | 25 | 0 | 0 |
| terrain uneven | 1/51 | 29 | 31 | 32 | 25 | 18 |
| terrain stairs | 0/51 | 45 | 42 | 45 | 45 | 45 |
| top_speed_fine | 0/63 | 63 | 34 | 48 | 0 | 0 |
| dash | 0/6 | 6 | 6 | 6 | 2 | 0 |
| turn_at_speed | 0/9 | 9 | 9 | 9 | 6 | 6 |
| composite | 0/3 | 3 | 3 | 3 | 0 | 3 |
| stress_voltage | 3/12 | 12 | 3 | 6 | 3 | 3 |
| stress_push | 6/15 | 12 | 0 | 6 | 6 | 6 |
| stress_obstacle | 0/12 | 12 | 6 | 6 | 6 | 6 |

(All-point counts include out-of-range stress points, which are not gate points.)

- Aux-PPO `v2_gate_pass`: 1 gate failure of 125 points: torque at terrain_sweep_uneven vx 3.5. MRS 2.7, dash 41.3 s (own speed).
- Sai masters: clean top speed and dash (35.6-36.2 s), but stairs 45/51 and uneven.
- Stairs is the largest single block of failures for every policy but gate_pass.

## Environment gap
Training terrains: organisers = flat, rough, slope +-, drop; DRACO = flat, rough, perlin grass, waves, slope +-, obstacles.
**No mjlab training setup trains stairs**, yet the suite gates on `terrain_sweep_stairs`. mjlab ships generators that nobody uses:
BoxPyramidStairs, BoxInvertedPyramidStairs, BoxRandomStairs, BoxOpenStairs, BoxSteppingStones, BoxRandomGrid, BoxTiltedGrid, BoxNestedRings.
v3 terrain set: flat 0.15, rough 0.15, perlin grass 0.10, waves 0.05, slope +- 0.15, obstacles 0.10, stairs up + down 0.20, drop 0.10.

## Candidates (cheapest first)
| # | Candidate | Change | Targets | Cost |
|---|---|---|---|---|
| A | gate_pass + `commands.vx_max` 3.4 in deploy.yaml | 3.5 m/s leaves the gate points | first gate PASS | 20 min eval |
| B | Sai master as it is (10k DAgger) | none | baseline | GPU |
| C | Sai master + governor cap 38.5 | export only | speed under v1.2.2 | 20 min eval |
| D | PPO v3 | gate terms + realism + CaT + stairs | torque, self-collision, stairs | GPU 2-3 h |
| E | HIM s3 mirror fine-tune v3 | warm start | keeps robustness, adds stairs and speed | GPU 2-3 h |
| F | him_s2r_s11 fine-tune v3 | warm start | 2.91 m/s robust | GPU 2-3 h |
| G | RMA two-phase v3 + CPG in export | full 16k + phase 2 | above 3 m/s | GPU 8-12 h |
| H | Skating: DRACO overdrive + CPG | sweep reward + gates | above 3.44 m/s | GPU 8-12 h |

## Still needed
- Training curves from PARAM (value loss, explained variance = TD quality, KL, entropy, action std, fall rate by terrain) to choose warm starts and learning rates.
- v3: method plug-ins, skating gaits, stairs in the terrain set.
- Aux-PPO trains in its own MJX env: port its estimator + mirror loss as a v3 plug-in, or use it as a teacher.
