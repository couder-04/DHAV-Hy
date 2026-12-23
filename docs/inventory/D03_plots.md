# D03 plots — simulation environments

Figures for `D03_sim_environments_writeup.md`. Source: `figures_src/d01_d05.py`.

## 1. Suite growth and the plant change that breaks comparability

![Suite growth](figures/d03_suite_growth.png)

Environment count per envsuite version against the top speed the plant physically allows. The suite
grew from 10 to 23 environments (21 of them scored), but the v1.2.3 fork moved the legs onto the
measured P50 curve and the wheel to 14 N·m / 34 rad/s, dropping the ceiling from 3.44 to 2.90 m/s.
Scores either side of that line are not comparable.

**Measured** version-by-version. v1–v1.2.2 are in `environments/` (3–4 Nov); v1.2.3 is the
`sim2real-bench/` fork (`0b50094`, 6 Dec).

## 2. Domain-randomisation ranges

![DR ranges](figures/d03_dr_ranges.png)

The randomisation ranges for four profiles across five parameters. The two delay columns are the
important ones: they are **MODEL** throughout — assumed values that have never been calibrated against
the robot — and they differ by 3x between the mildest and harshest profile.

Where the documentation and the code disagree the code is shown (s2r nominal `gyro_walk` is 2e-5, not
the README's 0.0005; Aux-PPO supply voltage is 0.90–1.02, not the comment's 0.70–1.02).

## 3. The observation contract

![Observation frame](figures/d03_obs_frame.png)

The 60-value frame, term by term, and the 6-frame history stack that makes `OBS_DIM` = 360. This is the
contract every harness and every policy has to agree on: 50 Hz policy, 0.5 ms physics (40 steps per
action), 16 actions scaled (0.125, 0.25, 0.25, 5.0) with the wheel clipped to ±45 rad/s.

**From code** (`envsuite/contract.py`). Note the mismatch with D08: the shipped policy uses 10 frames
(600 values), so the two layouts do not interchange.

## 4. Terrain the scene wrappers build

![Terrain heights](figures/d03_terrain_heights.png)

Obstacle heights per scene wrapper against the brief's "uneven up to about 10 cm". `scene_uneven` is
833 buried spheres spanning 2.1–6.0 cm (mean 4.0 cm); the stairs scenes are 64 risers.

**From code.** Worth stating next to any terrain result: the organiser's evaluation has no stairs at
all — it is "sprint plus uneven terrain", 15° and 25° slopes, and a 10 kg payload.
