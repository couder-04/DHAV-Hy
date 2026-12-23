# Changelog

## farm_speed@3: the two farm_real additions

`farm_speed` release 3 adds `hard_stop_flat` and `cross_slope_5deg` (reported, not scored) on top of farm_speed@2, with
`scoring_v2.md` unchanged. The PR #6 merge had overwritten the sealed farm_speed@2 (points, higher is better) with a second
release 2 that used `scoring_v1.md`; release 2 is restored to its original seal and the added scenarios move to release 3.

## farm_speed@2: speed points

`farm_speed` now scores in points, higher is better, with no cap: a run at 5.54 m/s (100 m in 18.05 s) is 100 points, faster scores
more, slower less. A fall or non-finish scores 0 for that run only; a course is the mean of its 3 seeds, the score the mean of the 5
courses (`scoring_v2.md`). Results now keep every seed's outcome in `dash.seeds`, so partial runs score fairly; runs stored without
it still score (a course with a failed seed counts 0). `scoring_v1.md` and release 1 are unchanged. New formula functions:
`course_points`, `runs_finished`, `runs_total`.

## 1.2.2: suite v1.2.2

New default suite `v1.2.2`: the v1.2.1 scenarios unchanged (same environment
digests); one physics rule changes. `v1.2.1` and older are unchanged (frozen
manifests, same numbers with `--suite v1.2.1`).

- Wheel motor curve fix (`SuiteProfile.wheel_no_load_from_deploy`). Older
  suites set the wheel DC-motor no-load speed to the 40 rad/s hardware cap.
  But 40 rad/s is the speed the wheel really reaches; the zero-torque
  intercept of the motor curve is 45 rad/s (deploy `velocity_limit`, and the
  starter robot's wheel damping is derived from it:
  14 (1 - 40/45) = 0.2 + 0.0339 x 40). With the cap in the curve a free wheel
  stopped at 35.9 rad/s (3.09 m/s) instead of 40 rad/s (3.44 m/s), and at
  3 m/s only 1.79 N·m of drive torque was left instead of 3.14 N·m, so the
  torque gate (80 % for > 0.1 s) tripped in steady cruising.
  v1.2.2 keeps 45 rad/s in the wheel motor curve and in `tau_avail`; the
  40 rad/s cap still clips the wheel velocity targets, the overspeed check and
  the logged `velocity_limit_rads` (`sim.hw_speed_limit`). Legs unchanged.
- `manifest_v1_2_2.json`; suite aliases `1.2.2`, `v1_2_2`;
  `envsuite.ENV_IDS_V1_2_2` (= `ENV_IDS_V1_2_1`).
- Scores from v1.2.1 and v1.2.2 are not comparable (rank them separately).

## 1.2.1: suite v1.2.1

New default suite `v1.2.1`: the v1.2 scenarios and physics (same environment
digests) with new defaults. `v1.2`, `v1.1` and `v1` are unchanged (frozen
manifests, same numbers with `--suite v1.2`).

- `vx_max` default 5.0 m/s (RC full stick; provisional), was 3.0. Used only
  when neither the policy's deploy.yaml nor config.yaml sets one. v1.1 / v1.2
  keep 3.0 (`SuiteProfile.default_vx_max`); `envsuite.suites.DEFAULT_VX_MAX`
  is now the latest suite's 5.0 (`LEGACY_VX_MAX` = 3.0).
- Dash speed term `min(1, avg_speed / 5.0)`, tied to the `vx_max` default
  (`SuiteProfile.dash_ref_speed`); v1.1 / v1.2 keep 3.5.
- New `history_init` mode `standing` (the v1.2.1 default): H-1 nominal standing
  frames (default joint pos, zero velocities / actions / commands, gravity
  (0, 0, -1)) then the first real frame. deploy.yaml may declare
  `history_init: standing|current|zeros` (read by `Contract.from_deploy_yaml`).
- `manifest_v1_2_1.json`; suite aliases `1.2.1`, `v1_2_1`.
- `mjlab_adapter.ScheduleDriver(suite=...)`: RC scaling defaults to that
  suite's limits (else the latest suite containing the env).
- `config.example.yaml`: `commands.vx_max` 5.0, `history_init` documented.
- Two unscored stress scenarios in v1.2.1 only: `stress_stairs` (rise 0 /
  0.05 / 0.08 / 0.10 m, 0.20 m treads) and `stress_drop` (0 / 0.05 / 0.10 /
  0.20 / 2.0 m lip 3 m ahead). Reported as pass / falls, progress, tracking
  error and CoT in `selection.unscored_stress` and `results.csv`
  (`<env>_<field>`); excluded from the aggregate score, scenario scores,
  gate, selection, domain subscores and `simple_sum`
  (`envsuite.UNSCORED_ENV_IDS`). The 21 existing digests and scores are
  unchanged; the v1.2.1 `suite_digest` changes. v1.2 is unchanged.

## 1.2.0: suite v1.2

New default suite `v1.2` (21 scenarios); `v1` and `v1.1` unchanged (frozen
manifests, same numbers with `--suite`). Details: `docs/v1_2.md`.

- Scenarios: `cmd_sweep_flat`, `terrain_sweep_{flat,uneven,stairs}`,
  `top_speed_fine`, `dash_standing`, `dash_standing_payload` (10 kg at +14 cm),
  `turn_at_speed`, `composite_60s`, 12 `stress_*` axes (payload mass / COM,
  voltage, torque constant, Kp, command / observation delay, friction, push,
  rolling resistance, obstacles, slope).
- Seeds 0, 1, 2 by default (`--episodes`), per-seed sensor noise and initial
  joint offsets; first 1 s after each command change excluded from metrics.
- Falls at |roll| or |pitch| >= 70 deg.
- Per-step 50 Hz logs (`logs/*.npz`) and 10 plots (`[plots]` extra, `plot` subcommand).
  Per-body arrays cover the robot bodies only (the payload body is left out), and
  trials of different length are NaN-padded, so payload and no-payload trials share one file layout.
- Point metrics incl. CoT = E / (m g d) with the payload mass, torque
  saturation vs available torque, hardware-load inputs, support margin.
- `selection` block: gate, robust speed, MRS, degradation, dash, hardware load,
  tie-breaks, `rank_key`; domain subscores, raw metrics, per-scenario scores,
  `simple_sum`; `results.csv` / `scenarios.csv`.
- `envsuite.rewards`: the section-6 reward-term table (shared with training).
- Second-simulator check: stub (interface only).
- CLI: `--episodes`, `--workers`, `--no-step-logs`, `--plots`, `plot`.

## 1.1.0: suite v1.1

New default suite `v1.1` (16 scenarios). Suite `v1` is unchanged and still
runs with `--suite v1` / `evaluate(suite="v1")` (same manifest, same numbers).

- New scenarios: `dash_100m`, `dash_100m_grass` (friction 0.6, bumps ≤ 1.5 cm),
  `dash_100m_marble` (friction 0.4), `stand_push_250n`, `slopes_25deg`,
  `lateral_shuffle`.
- Dash metrics: time to 100 m, average and peak speed, speed-tracking error,
  yaw drift, lateral strafe, stop time and distance, lane exit, stall, falls.
- Hardware caps: torque 40 / 40 / 80 / 40 N·m and speed 19 / 19 / 9.5 / 40 rad/s
  (hip, thigh, knee, wheel), enforced each physics step, recorded per joint.
- 50 Hz policy rate is required.
- RC-style commands: stick fractions scaled by `vx_max` / `vy_max` / `wz_max`
  (explicit > deploy.yaml > config.yaml > defaults 3.0 / 0.5 / 1.0).
- Observation history filled with the current observation at reset
  (`history_init`: `current` | `zeros` | `deploy`).
- Leg–leg self-collision metric; v1.1 scores are reduced by up to 50 %.
- Terrain friction now applies (contact priority 2). In v1 the wheel friction
  0.8 won over the patches; v1 keeps that for reproducibility.
- `manifest_v1_1.json` (also covers the physics rules); `manifest_sha256` and
  `suite_version` in results.json are per suite.
- CLI: `--suite`, `--history-init`, `--deploy`, `--vx-max`, `--vy-max`, `--wz-max`.
- mjlab adapter: friction priority per suite, RC scaling and dash stop in `ScheduleDriver`.

## 1.0.0: suite v1

First release: 10 scenarios.
