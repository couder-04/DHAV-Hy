# D03 — Simulation environments, terrain & plant

The team evaluated policies in two plants that disagree. The first is the in-house envsuite reference suite (`environments/`, MuJoCo 3.10, 0.5 ms physics, 50 Hz policy), whose frozen suites v1 to v1.2.2 hold 10, 16, 21, 23 and 23 scenarios. The second is the organiser-physics clone `copykit/orgsim.py`, copied into six `*/sim/` folders. On 20 Nov only orgsim had predicted the organiser's board; envsuite never commands above 4.25 m/s and has no wheel rolling resistance (conv log p. 204). Around these two sit the sim2real drive world with its DR profiles (`sim2real_env/`), the Bekker-Wong soft-soil model `terra.py`, the MJX training env in `Aux-PPO/train/`, and Go1 envs for a different robot. Robot XML and scene wrappers are in D02 §5, the actuator law in D01, and harnesses and gates in D04.

## 1. What each package is and which copy is current

| Path | What it is | State | Current? |
|---|---|---|---|
| `environments/` | envsuite repo `energy-dust/environments`, package `dhav-envsuite` 1.2.2 (MIT; `mujoco==3.10.0`; Python 3.10–3.13). 180 files plus `.venv` (168 MB of the 181 MB). | HEAD `5dab05d` (15 Nov), clean; default suite v1.2.2 | Yes, for suites v1–v1.2.2 and the farms |
| `sim2real-bench/envsuite/` (D04) | Fork of envsuite without farms. Adds suite v1.2.3: the v1.2.2 scenarios on the measured plant (`plant.py`). | `0b50094` (6 Dec) | Newest envsuite plant; filed in D04 |
| `saipipeline1/farm_suite/environments_latest/` | 129 files, no git | All 129 match envsuite `e253026` (7 Nov); `bb80c53` matches 127 | Stale duplicate |
| `*/sim/copykit/` (6 copies) | orgsim plant, probes, gate course, fall-rate statistics | §1.1 | Yes; the board-matching plant |
| `sim2real_env/` (`energy-dust/sim2real_env`, 13 files) | Drive world with 25 tracks, s2r DR profiles, gate, `bench_std` | §1.2 | Stale checkout; newer files in `sim2real_bench/` (D04) |
| `Aux-PPO/train/env.py`, `terrain.py` | MJX/JAX GPU training env with its own terrain and DR | 20 Nov | Training only |
| `go1_velocity_rl/go1rl/env.py`, `wheeled_env.py` | Unitree Go1 gymnasium envs | 30 Oct | Different robot (D02 §6) |
| `deep/envs/`, `deep_arch/envs/` | One `s4/pyproject.toml` each | Identical | Not a simulation env (§12) |

### 1.1 Hash checks

`deep_arch/envs/` is byte-identical to `deep/envs/`: `diff -r` reports nothing, and `s4/pyproject.toml` hashes to `9d8290b7fb40` in both. It is the uv project "deep-s4-env" 0.1.0 (Python 3.12; torch 2.13.0, numpy 2.4.6, scipy 1.18.0, mjlab 1.5.3, rsl-rl-lib 5.4.0; no lock file).

Of the six `*/sim/` copies, five are the same bytes (10 files each): `dark/hybrid_gait/sim`, `dark/hybrid_gait/superspeed/sim`, `hybrid_gait/sim`, `part_train/sim` and `hybrid_gait_broken_lego_bricks/sim`. `dark/sf28_full/sim` diverges:

| File | Five copies | `dark/sf28_full/sim` |
|---|---|---|
| `copykit/orgsim.py` | `8df1acf9e11b` (18,946 B) | `c577e467f910` (19,042 B). The only change: `load_policy` wraps the runtime with `wrap_runtime_actuator`. |
| `copykit/actuator_curve.py` | absent | `b3eaa9e6d7ab` (5,482 B): `MeasuredLegActuatorWrapper`, mirrored P50 unless `LEG_ACTUATOR_MODEL=legacy` |
| `copykit/gate_course.py`, `probes.py`, `stats.py`, `__init__.py` | `00380268ef94`, `3c4d331e5c9b`, `a62dcee9534f`, empty | Same bytes |
| `eval_reset/` (`launch_guard`, `turnstop_guard`, `probes_reset`, `wrap`) | present | absent |
| `local.env.example` (setting names only, no secrets) | `84a1ffd3cdca` (848 B) | `54848956692c` (834 B), differs only in comments |

The 6 Dec commit "Follow the organiser's measured leg curve…" changed orgsim from `actuator_model="auto"` to `"p50"` in every copy (`dark` 2c0aeb7, `hybrid_gait` b467275, `part_train` 8b7055a, `hybrid_gait_broken_lego_bricks` c2783e0). The five copies get P50 from the patched kit `_actuator.py` (D01); sf28_full also adds its own wrapper.

| Other duplicate | SHA-256 prefix | Copies |
|---|---|---|
| `terra.py` (859 lines) | `ea6223bdcad9` | `sim2real_bench/`, `hybrid_gait_broken_lego_bricks/scripts/terra/`, `sim2real_env` origin/main |
| `s2r_plant.py`, `track_list.py` | `149f4bcc939c`, `e89e35a98824` | `sim2real_bench/`, `sim2real_env` origin/main |
| `terrain_hf.py` | `afc783d24b5c` ×64 (canonical `xfarm/xfarm/terrain_hf.py`), `b725412525da` ×10, `8a6b4ea28a7f` ×2 | 76 copies; the hashes differ only in the first docstring line |
| `manifest_v1*.json` (5 frozen) | `476791ed0205`, `d86564f0b8f7`, `c7cc5dc53bb4`, `c763fda22858`, `2bb613b6ca77` | Same bytes in `environments/` and `sim2real-bench/`; v1.2.3 reuses the v1.2.2 env digests |

### 1.2 The `sim2real_env` checkout is stale

The checkout is at `5574e6a` (5 Dec; local history 11d199b on 30 Nov, 3b2d3b8 on 2 Dec, then 5574e6a). origin/main has five 6 Dec commits that are not checked out (ef0884c … 11e4c18). They add `terra.py`, `s2r_plant.py`, `track_list.py`, `test_s2r_plant.py` and `test_s2r_slope_imu.py`, plus the `organiser` DR profile (`standard` with friction_scale 0.85–1.15 and rolling_scale 0.9–1.2) and a `neutral` profile. `res/`, which the README cites, is absent. Running it needs `S2R_RELEASE`, pointing to a kit that contains `sim/copykit` and `sim/local.env`.

## 2. The envsuite policy contract (`envsuite/contract.py`)

| Item | Value |
|---|---|
| Joints | FL, FR, RL, RR × (hip, thigh, calf, wheel); 16 actions |
| Default pose | front `[0, 0.65, −1.44, 0]`, rear `[0, 0.87, −1.37528, 0]`; spawn z 0.45 m; nominal trunk height 0.44049 m |
| Action | `q_target = default + scale·a`, scale per leg (0.125, 0.25, 0.25, 5.0); wheel target clipped to ±45 rad/s; raw action clip 100 |
| PD | kp 40/40/40/0; kd 1/1/1/0.5 (the wheel is velocity-damped) |
| Motor clip | `DCMotor`: effort and saturation 40/40/80/14 N·m; velocity limit 19.0315/19.0315/9.51575/45 rad/s. This is the D01 linear law applied to every joint. |
| Rate | `policy_dt` 0.02 s (50 Hz); physics 0.5 ms from `dhav1w.xml` (D02), so 40 physics steps per action |
| Frame (60 values) | velocity_commands 3; base_ang_vel 3 (×0.25); projected_gravity 3; joint_pos_rel 16 (wheels zeroed); joint_vel_rel 16 (×0.05); last_action 16; pose_commands 3 (always 0) |
| History | 6 frames, term-major, oldest first. `OBS_DIM` 360 (342 without pose); obs clip 100. |
| Reset fill | `standing`: 5 standing frames (all zero except gravity (0, 0, −1)), then the first real frame. `current`: the first frame repeated 6 times. `zeros`: zero fill. |

`from_deploy_yaml` reads `history_init` (`standing|current|zeros`) and `history_backfill_first_frame`, and rejects any layout other than `term_major_oldest_first`. The standing fill follows the organiser PDF: the dash starts from standing (conv log p. 83–84).

## 3. Suite versions and their physics rules (`envsuite/suites.py`, frozen `manifest_*.json`)

| Suite | Tag, date | Envs | suite_digest | Rules that change scores |
|---|---|---|---|---|
| v1 | v1.0.0 `b134ea9`, 3 Nov | 10 | `43392e293c9785a0` | deploy.yaml limits; vx_max 3.0; history from deploy.yaml. Friction priority 1, so the wheel's 0.8 beat the terrain value and the v1 low-friction pads did nothing. |
| v1.1 | v1.1.0 `6518bfe`, 3 Nov | 16 | `070653f5363c66b0` | hardware caps 40/40/80/40 N·m and 19/19/9.5/40 rad/s; priority 2; 50 Hz required; history `current`; leg collisions scale the score by `1 − 0.5·min(1, leg_collision_s/1.0)` |
| v1.2 | v1.2.0 `c55f6b8`, 3 Nov | 21 (all new) | `9df222d0860d250f` | tilt ≥ 70° (inclusive); sensor noise; init jitter ±0.02 rad; 3 seeds; selection rules (gate, MRS, robust speed) |
| v1.2.1 | v1.2.1 `bd8a903`, 4 Nov | 23 (21 scored) | `577a870b1a89f936` | history `standing`; vx_max 5.0; dash reference 5.0 m/s; adds unscored `stress_stairs` and `stress_drop` |
| v1.2.2 | v1.2.2 `6f6b09a` (PR #1), 4 Nov | 23 | `e472452595e9c2ba` | `wheel_no_load_from_deploy`: wheel no-load stays at the deploy value of 45 rad/s; wheel target capped at 40 rad/s |
| v1.2.3 (D04) | `sim2real-bench` `0b50094`, 6 Dec | 23 | `179008e4439f9c4b` | measured plant: P50 legs (38.71/77.42 N·m plateau, zero torque at 24.33/12.17 rad/s); wheel 14 N·m stall, 34 rad/s no-load. Scores are not comparable with v1.2.2. |

The conv tag list omits `v1.2.1-1` (`1d2963c`, 4 Nov, an eval-speed fix). The v1.2.2 wheel fix: under v1.2.1 the capped wheel curve stopped a free wheel at 35.9 rad/s (3.09 m/s), leaving 1.79 N·m at 3 m/s; v1.2.2 reaches 40 rad/s (3.44 m/s) with 3.14 N·m (damping check 14(1 − 40/45) = 0.2 + 0.0339·40). The real wheel no-load speed is 33–35 rad/s (D01), so v1.2.2 overstates wheel-only top speed by about 0.5 m/s (3.44 vs 2.9 m/s). Command limits resolve explicit, then deploy.yaml, then config.yaml, then the suite default. The README is stale: it gives `__version__` as "1.2.1" and calls v1.1 the default; the code says 1.2.2 and v1.2.2.

## 4. Scenario catalogue

`scenarios.py` sets pushes at 250 N × 0.1 s and the payload at 10 kg, +0.14 m. A fall is tilt > 70° (≥ 70° from v1.2), trunk below 0.15 m, trunk contact, or NaN. The organiser eval was "sprint + uneven terrain, no stairs", with 15° and 25° slopes and a 10 kg payload (`discord_summary.txt`; `review_meet.txt`). Stairs are therefore not tested, but the chat log has no explicit team decision to deprioritise them.

### 4.1 v1 (10 scenarios) and the v1.1 additions (6), `envsuite/scenarios.py`

| Scenario | Parameters |
|---|---|
| `flat_speed_sweep` | 2 s stand, then 0.5→5.0 m/s in 0.5 m/s steps, 4 s each (1.5 s settle); 42 s |
| `flat_tracking` | 11 segments of 4 s plus a 3 s stop: forward 1.0; 2.0 with yaw ±0.5; lateral ±0.5; spin ±1.0; diagonal 1.5/0.3; fast arc 3.0/0.3; reverse 0.5; 44 s |
| `rough_5cm`, `rough_10cm` | `rough_patch` seeds 505/510, 40 m × 6 m strip at x = 3–43, 0.2 m lattice; cruise 2.0 m/s, 28 s; finish 43 m |
| `steps_10cm` | 0.10 m rises, 18 treads; 1.5 m/s, 30 s; finish 33.2 m |
| `slopes_15deg` | 5°, 10°, 15° up and down, 2.5 m plateau; 1.5 m/s, 35 s; finish 41.5 m |
| `push_recovery` | 3 m/s for 15 s, then a 2.0/0.4 arc for 6 s; eight pushes at t = 6, 8.5 … 23.5 s (lateral, forward, back, diagonal, and lateral while turning); 26 s |
| `payload_shift` | 10 kg at +0.14 m: centre, ±7 cm x, ±7 cm y, front-right; 6 trials × 11 s |
| `low_friction` | μ 0.5 (x = 4–19 m), 0.4 (19–34), 0.3 (34–49), otherwise 1.0; 2 m/s with ±0.3 S-turns; finish 49 m |
| `mixed_course` | 100 m: rough 5 cm (seed 1105) at 5–20 m, 10° hill from 24 m, steps at 41 m, rough 10 cm (seed 1110) at 55–70 m; pushes at x = 52, 78, 88 m; 3 m/s |
| `dash_100m` (v1.1) | lane half-width 2.5 m, run-out to 130 m; 1 s stand, RC 1.0 × vx_max, 6 s stop; stall if < 0.5 m in 5 s after 10 s; `max_go_s` 100 |
| `dash_100m_grass`, `dash_100m_marble` (v1.1) | grass: μ 0.6 with bumps ≤ 1.5 cm (seed 2100, 0.25 m cell). Marble: μ 0.4. |
| `stand_push_250n` (v1.1) | standing; ±y pushes at t = 2, 4.5, 7, 9.5 s; 13 s |
| `slopes_25deg` (v1.1) | 10°, 20°, 25° up and down; 1.5 m/s; finish 39 m |
| `lateral_shuffle` (v1.1) | RC: vy ±1.0; vy ±0.5 with yaw ±0.5; vx 0.3 with vy ±1; four 1.5 s flicks; stop; 27 s |

### 4.2 v1.2 (21 scenarios, replacing all v1/v1.1 scenarios), `envsuite/scenarios_v12.py`

Nominal ground friction is (1.0, 0.02, 0.0). The nine scored scenarios:
- `cmd_sweep_flat`: 41 commands of 8 s (12 forward 0.25–3.0, 6 back to −1.5, 8 lateral to ±1.0, 6 yaw ±0.5/1.0/1.5, 4 forward+yaw, 2 fast+yaw, 2 diagonal, 1 stand).
- `terrain_sweep_{flat,uneven,stairs}`: 17 speeds from 0.25 to 4.25 m/s, 6 s each. Uneven has 10 cm bumps (seed 1201); stairs have 10 cm rises on 1 m treads, 3 up and 3 down, repeated 6×.
- `top_speed_fine`: 2.0–4.0 m/s in 0.1 steps (1 s stand, 2 s at half speed, 10 s hold); gives the MRS (maximum reliable speed). `dash_standing` and `dash_standing_payload` (10 kg at +0.14 m) run at the MRS; `turn_at_speed` runs at 80 % of MRS with a 0.2 Hz sine yaw of amplitude 0.5/1.0/1.5 for 20 s.
- `composite_60s` (finish 105 m): holds at 0.5, 1, 2, 2.5 and 3 m/s, then a 2 m/s cruise; dv push of 1.1 m/s at 19 s; 10 kg added at 24 s; μ 0.3 patch at x = 60–75 m; five 10 cm obstacles at x = 85–98 m.

The 12 stress axes run at a fixed 2.0 m/s, 10 s per point; "training range" is the suite's own label.

| Axis | Points | Training range |
|---|---|---|
| `stress_payload_mass` | 0, 5, 10, 15, 20 kg | −1 to +12 kg |
| `stress_payload_com` | 8 offsets | ±7 cm horizontal; −3 to +14 cm vertical |
| `stress_voltage` / `stress_kt` / `stress_kp` | 1.0–0.7 / 1.0–0.7 / 1.0–0.6 | 0.85–1.05 / 0.9–1.1 / 0.9–1.1 |
| `stress_cmd_delay` (MODEL) | 0, 10, 20, 40, 60 ms (wheels get half) | legs 0–40 ms, wheels 0–20 ms |
| `stress_obs_delay` (MODEL) | 0, 20, 40 ms | 0–20 ms |
| `stress_friction` | 1.0, 0.6, 0.3, 0.15, 0.08 | 0.04–1.5 |
| `stress_push` | dv 0, 0.75, 1.1, 1.5, 2.0 m/s at t = 3, 5.5, 8 s | up to 1.2 m/s |
| `stress_rolling` | Crr 0, 0.03, 0.06, 0.1 (× r 0.086) | 0.006–0.058 |
| `stress_obstacle` / `stress_slope` | 0–0.15 m blocks (1 m long, every 4 m) / 0–25° | 2–10 cm / 0–25° |

v1.2.1 adds two unscored scenarios. `stress_stairs` has rises of 0/0.05/0.08/0.10 m on 0.20 m treads (64 steps); `stress_drop` has a 0/0.05/0.10/0.20/2.0 m lip 3 m ahead. A point passes if the robot survives and gets at least 1 m past the stair or lip. Two farm-only scenarios are in `scenarios_xterra.py`: `hard_stop_flat` (3.0 m/s, then a step to zero for 4 s with no settle window; 11 s) and `cross_slope_5deg` (a 40 m strip tilted 5°, left side high; 2 m/s).

### 4.3 Farms (`envsuite/farms/`)

| Farm | Release | Envs | Scoring |
|---|---|---|---|
| `farm_base` | 1 | 23 (= v1.2.2) | `scoring_v1.md` |
| `farm_real` | 3 (release 2 had 18) | 24: 12 stress axes, `composite_60s`, `dash_standing_payload`, `terrain_sweep_uneven`, `turn_at_speed`, `steps_10cm`, `low_friction`, `lateral_shuffle`, `stand_push_250n`, `course_grass`, `course_marble`, `cross_slope_5deg`, `hard_stop_flat` | `scoring_v2.md`: half mean, half worst case |
| `farm_speed` | 3 (release 2 had 28) | 30: v1.2.2 plus `course_flat`, `course_bumps_5cm` (seed 3105), `course_bumps_10cm` (seed 3110), `course_grass`, `course_marble`, `cross_slope_5deg`, `hard_stop_flat` | points = 100 × (100 m / time) / 5.54; a fall scores 0 |

Each release pins suite v1.2.2, per-env digests, a scoring SHA-256 and a seal. Each `env.yaml` either `uses:` an existing env or defines a `course:` (title, friction, bumps_m, cell_m, seed) built from the dash, with a human-like driver.

## 5. Terrain generators

| Generator | Where | What it builds |
|---|---|---|
| `envsuite/terrain.py` | `environments/` | `Box`, `HField`, `Terrain.digest()`. `rough_patch` draws uniform heights on a 0.2 m lattice, resamples bilinearly at 0.05 m, quantises to 5 mm and ramps 1 m at each end. Also `profile_hfield`, `slope_profile`, `step_boxes` and `cross_slope_hfield` (the last only in `environments/`). A scalar friction becomes `[f, 0.005, 0.0001]`; `scenarios.py` places heightfields at z −0.003. |
| `copykit/gate_course.py` | `*/sim/` | Gate seeds from 100. Five 26 m patches: μ 0.35–1.1, bumps 1.0/1.5/2.0 cm on a 0.25 m lattice. Obstacles 5–10 cm high, 0.3–0.6 m long, 0.4–1.5 m wide, every 8–16 m. |
| `drive_world_s2r.py` | `sim2real_env/` | 25 tracks; lane half-width 2.0 m; finish 100 m (§5.1) |
| `random_tracks.py` | `sim2real_env/` | 10 tracks from `BASE_SEED` 20261202: 110–140 m, rough ≤ 10 cm, 24–38 m sprint corridors, 8–15° ramps on half, μ 0.45–1.00 |
| `Aux-PPO/train/terrain.py` | training | One heightfield, 0.05 m cells, 60 m × 10 m tiles, 5 types × 10 levels: rough 0.6→5 cm; steps 3→12 cm; bumps 4→10 cm; slopes 2→10° (capped at 0.8 m); field 0.4→2 cm noise plus 20–80 obstacles of 3→10 cm. The docstring says 8 m tiles and a 4 m start pad; the code (10.0, 2.0) is in force. |
| `terrain_hf.py`, `terrain_set.py` | `xfarm/xfarm/` (D09) | mjlab sub-terrains as heightfields. Box terrains cost 10,954 geoms, and a 10 cm step at 0.2 m scale is a 27° one-cell ramp. `terrain_set: v3`, after stairs caused 42–45 of 51 failure points: stairs up/down 0.10 each (2→10 cm, 1 m tread); fine stairs 0.05; random stairs 0.05; obstacles 0.10; Perlin grass ≤ 6 cm 0.05; waves, random grid, tilted grid, curbs 0.05 each |
| `terra.py` | `sim2real_bench/` (D04) | Deformable soil (§5.2) |

### 5.1 Drive-world tracks (`sim2real_env/drive_world_s2r.py`)

| # | Track | Contents |
|---|---|---|
| 0–2 | flat, slippery, rough | Slippery: 20 × 5 m segments with μ 0.08/0.12/0.15 at 30 % probability, else 0.25–0.9, plus 1 cm bumps. Rough: 10 m blocks with bumps ≤ 5 cm. |
| 3–5 | field course, obstacles, temple | `field_ground(0)` from gate_course; obstacle course with a 9° banked section; temple stairs, then a mixed ramp and stair descent |
| 6–8 | drag strip, hills, pitch | 300 m strip; hills with amplitude 0.2→0.8 m, 12 m period and twist; football pitch of 10 × 10 m cells, 1.5 cm bumps and mounds, μ 0.35–0.5 at 30 % probability, else 0.7–0.9 |
| 9–12 | marble hall, washboard, slalom, gusts | Marble: μ 0.30 floor, 0.12 tiles, 1.1 strips. Washboard: ripple 1.2→0.35 m, depth 1→2.5 cm. Slalom: 8 cones. Gusts: 35–130 N. |
| 13–14 | ramp 15, ramp 25 | ramps of 15° and 25°, with a 5 m platform |
| 15–24 | rand 01–10 | from `random_tracks.py` |

origin/main `track_list.py` adds five TERRA soft-ground tracks (soft turf, wet grass, dry sand, mud, mixed soft) at y = 280–320 m; they are not in the checkout.

### 5.2 Deformable soil (`terra.py`, `ea6223bdcad9`)

Bekker-Wong pressure-sinkage, Janosi-Hanamoto shear and Rankine bulldozing act on the wheels through `mjcb_passive`. Ruts are kept in a 256 × 256 grid at 0.015 m (3.84 m square), and soft areas are `SoftPatch(x0, x1, y0, y1, preset, z_surf=0.05)`. Many values are tagged `[GUESSED/TUNED]` in the code and none comes from soil tests, so all are unverified.

| Preset | n | k_c | k_phi | c (Pa) | φ (°) | K (m) | Other |
|---|---|---|---|---|---|---|---|
| `firm_turf` | 0.70 | 30,000 | 1.8e6 | 10,000 | 26 | 0.010 | K_e 1e6, R 1.35e5, k_res 0.60 |
| `wet_grass` | 0.60 | 18,000 | 8e5 | 4,000 | 18 | 0.015 | μ_surf 0.38, c_bulldoze 0.18, k_res 0.72 |
| `dry_sand` | 1.05 | 1,000 | 1.05e6 | 800 | 33 | 0.010 | ρ 1600, c_bulldoze 0.20 |
| `mud` | 0.50 | 3,500 | 1.1e5 | 4,800 | 14 | 0.015 | ρ 1750 |
| `foam` | 1.00 | 0 | 1.4e6 | 0 | 37 | 0.010 | purely elastic (K_e = k_phi) |
| `marble` | — | — | — | — | — | — | rigid, μ_surf 0.15, no soil force |

## 6. The plants

| Plant | Physics and actuator | Ground and disturbances | Status |
|---|---|---|---|
| envsuite `sim.py` | MuJoCo 3.10, 0.5 ms physics, 50 Hz policy. PD plus DC-motor clip with the hardware caps (§3). `_hw_ctrlrange` overrides the MJCF ctrlrange. | Friction priority 2; rolling friction is 1e-4 by default and 0 on v1.2 nominal ground. Payload box half-size (0.10, 0.08, 0.05). Command delay is exact to the physics step; observation delay is rounded to whole policy steps. A dv push is a force m·dv/0.1 s held for 0.1 s. | `docs/v1_2.md` calls the push an "instantaneous trunk velocity change"; the code (force held for 0.1 s) is in force. |
| `copykit/orgsim.py` | The organiser starter kit, imported from a read-only shadow (`ORG_STARTER`, `ORG_TOOL_PKG`, `ORG_ROBOT_TAG`, `ORG_SHADOW`). `actuator_model="p50"` since 6 Dec. | Additions: time-varying segments and a lane driver; `xfrc_applied` pushes; payload anywhere in the base frame; friction patches, heightfields and obstacle boxes (condim 6, friction `[μ, 0.02, 0.01]`, priority 2). Fall at tilt > 70°. Policy state is not reset between rollouts unless `DARK_ORG_RESET=1`. | `calibrate` compares against the organiser script at 3/5/7 m/s. Only orgsim predicted the board (17 Nov: 6.54 m/s, 0 falls in 39 runs; conv log p. 204). |
| `sim2real_env/s2r.py` | DR layer over the kit rollout (§7). origin/main `s2r_plant.py`: mirrored P50 legs; linear wheel with 14 N·m stall and 34 rad/s no-load (33–35 measured, D01). | 25 tracks (§5.1); `gate_s2r.py` runs 21 runs per profile per seed | Known gaps listed in its README: no tyre model, no solref/solimp randomisation, no terrain randomisation |
| Aux-PPO `env.py` | MJX/JAX, 5 ms physics, decimation 4 (50 Hz). "Official DC-motor law on all 16 joints" (not P50). `HISTORY_LEN` 10, unlike the suite's 6. | Tiles (§5) and DR (§7); 750-step (15 s) episodes; flat env 25 % of the time | README claims "Rank #1", MRS 3.2 m/s and a v1.2.2 gate PASS. The chat asks for the "Rank #1" wording to be fixed (conv log p. 198). |

Why the two plants disagree: probes.py has defaulted to the "org" engine since 14 Nov, because the team suite "has no wheel rolling resistance and reads ~0.8 m/s fast at top speed". envsuite measures robust speed at a fixed 2.0 m/s and its sweeps stop at 4.25 m/s. The board commands 6–8 m/s, and envsuite mis-predicted it on 10, 13 and 17 Nov (conv log p. 204). **Wheel no-load speed differs by source:** 45 rad/s in the contract, 40 rad/s as the v1.2.2 cap, 34 rad/s in v1.2.3 and `s2r_plant.py`. `mjlab_adapter.py` matches heights within 5 mm, but it does not inject payloads and uses its own timestep and actuators.

## 7. Domain-randomisation and stress ranges

Every delay in this section is MODEL: simulated, assumed, and not calibrated on the robot. That covers `act_delay_ms`, `obs_delay_ms`, jitter, `stress_cmd_delay`, `stress_obs_delay` and Aux-PPO lag. No REAL (Pi-measured) part and no RIG part enters any environment here. The s2r profiles in the checkout (`sim2real_env/s2r.py`) are `off`, `realistic`, `standard`, `nominal`, `combined`, `delay_x` and `hard`. Rolling scale is relative to the kit's 0.01; battery drop is over 60 s.

| Parameter | nominal | realistic | combined | hard |
|---|---|---|---|---|
| act_delay_ms / jitter (MODEL) | 0–20 / 2 | 2–10 / 1 | 2–30 / 2 | 0–30 / 4 |
| obs_delay_ms (MODEL) | 0–10 | 1–6 | 1–12 | 0–20 |
| gyro noise / bias / walk | 0.01 / ±0.02 / 2e-5 | 0.005 / ±0.006 / 2e-5 | 0.01 / ±0.02 / 2e-5 | 0.02 / ±0.04 / 1e-3 |
| tilt bias (°) | ±2 | ±1 | ±2 | ±4 |
| jpos noise / quant; jvel noise | 0.001 / 0.0005; 0.05 | 0.0005 / 0.0002; 0.04 | 0.001 / 0.0005; 0.05 | 0.003 / 0.001; 0.15 |
| obs dropout | 0.01 | 0.003 | 0.01 | 0.03 |
| motor strength | 0.85–1.05 | 0.97–1.03 per joint, 0.92–1.04 global | 0.85–1.05 | 0.80–1.05 |
| kp / kd scale | 0.9–1.1 / 0.9–1.1 | 0.97–1.03 / 0.95–1.05 | 0.9–1.1 / 0.9–1.1 | 0.85–1.15 / 0.85–1.15 |
| leg damping / friction | 0–0.3 / 0–0.3 | 0–0.03 / 0–0.2 | 0–0.3 / 0–0.3 | 0–0.6 / 0–0.6 |
| wheel damping / friction | 0–0.05 / 0–0.1 | 0–0.01 / 0–0.06 | 0–0.05 / 0–0.1 | 0–0.10 / 0–0.2 |
| friction / rolling scale | 0.85–1.10 / 0.5–1.5 | 0.85–1.10 / 0.6–1.4 | 0.85–1.10 / 0.5–1.5 | 0.70–1.10 / 0.5–2.5 |
| battery drop; mass; COM | 0–0.10; ±1.5 kg; ±2 cm | 0–0.08; ±1.0 kg; ±1.5 cm | 0–0.10; ±1.5 kg; ±5 cm | 0–0.15; ±2.5 kg; ±3 cm |

`combined` also randomises the wheel solref time constant (0.01–0.03). `standard` is `realistic` plus act_delay 4–14 ms (jitter 2), obs_delay 2–8 ms (jitter 2), dropout 0.01 in bursts of 2, and 2 ms loop jitter. `delay_x` sets all faults neutral and adds act_delay 20–45 ms (jitter 5), obs_delay 10–25 ms (jitter 4), dropout 0.04 in bursts of 3, and 3 ms loop jitter. The `realistic` values (29 Nov) are provisional, not measured on hardware. The README table gives nominal gyro_walk 0.0005, but the code and the README's "Changes 28 Nov" section say 2e-5; the code is in force.

| Source | Ranges |
|---|---|
| envsuite v1.2 | Gaussian sensor noise std: ang_vel 0.02, projected gravity 0.01, joint_pos 0.003, joint_vel 0.05; init jitter ±0.02 rad; stress axes in §4.2 |
| Aux-PPO `constants.py` | Ground: friction 0.3–1.0; patch depth 0–0.5 on 2 m cells; Crr 0–0.08 (none 30 % of the time); wheel solref 0.01–0.04. Motor strength 0.80–1.05; payload 0–10 kg; COM ±0.07 x/y, 0–0.14 z. Pushes 100–250 N lateral and ±100 N in x, for 0.1 s every 250–500 steps. Lag (MODEL) 0/1/2/3 steps (0/20/40/60 ms) with probability 0.35/0.35/0.20/0.10. Supply 0.90–1.02 and R_int 0.02–0.05 Ω (the `EnvState` comments say 0.70–1.02 and 0.04–0.10; the constants are in force). 20 % of envs run nominal. |
| Organiser spec (`xTerra_organiser.txt`) | ~10 cm obstacles; 10 kg payload with COM ±7 cm x/y and +14 cm z; 250 N × 0.1 s push; 70° safety trip; standing start; football-field ground, "friction cannot be assumed". Surface grass or marble depending on rain, with some slope such as 25° (conv log p. 48). |

## 8. Measured, assumed and missing

| Item | Status |
|---|---|
| Robot mass, joint limits, gains, 50 Hz rate | from the organiser kit (D02); the suites copy them |
| Leg P50 curve, wheel 14 N·m / 33–35 rad/s | measured by the organiser (D01). Used by orgsim (6 Dec), v1.2.3 and `s2r_plant.py`; not by envsuite ≤ v1.2.2 or Aux-PPO. |
| Ground friction and rolling resistance | assumed. envsuite nominal rolling is 0; the kit uses 0.01; orgsim patches use 0.02/0.01. |
| Soil presets, s2r ranges, stress training ranges | assumed or tuned (`[GUESSED/TUNED]`, "provisional") |
| Delays and jitter in every profile | MODEL assumptions; no REAL or RIG part |
| Tyre model, contact solref/solimp randomisation, terrain randomisation in s2r | missing (s2r README) |
| Second simulator in envsuite | stub (`docs/v1_2.md`) |

## 9. Version history

| Date | Event |
|---|---|
| 30–31 Oct | Go1 envs (`go1rl/env.py`, `unified_slip_env.py`) |
| 3 Nov | envsuite v1.0.0, v1.1.0 (64 tests pass), v1.2.0 (116 tests pass) (conv log p. 24–99) |
| 4 Nov | v1.2.1 (standing history, unscored stairs/drop), v1.2.1-1, v1.2.2 wheel fix; `xfarm` `terrain_set` v3 (ecc1a62, 6cff79f) |
| 7–15 Nov | farms (`e253026`), `farm_real` (`d638586`), `farm_speed` releases 2–3; `real_companies_environments` index of 57 external envs (`445839c`) |
| 14 Nov | probes.py switches its default engine to orgsim |
| 18 Nov | grass/soft-ground DR asked for in three domains: speed (flat, sand, grass, mud), uneven terrain and slope, stairs and drop (conv log p. 196) |
| 20 Nov | envsuite found to test a different task than the board (conv log p. 204); Aux-PPO env |
| 30 Nov – 5 Dec | `sim2real_env` drive world and s2r profiles |
| 6 Dec | orgsim → `p50` in every `sim/`; `terra.py`, `s2r_plant.py`, TERRA tracks (sim2real_env origin/main, `sim2real_bench`); envsuite v1.2.3 |

## 10. Go1 environments (a different robot, D02 §6)

`Go1VelocityEnv` (`go1rl/env.py`) uses the menagerie `scene.xml` with a 50 Hz policy over 500 Hz physics, commands vx 0.25–0.85, vy ±0.2 and yaw ±0.6, pushes of 20–55 N, and 12 s episodes. `Go1WheeledEnv` (`wheeled_env.py`) uses `models/go1_wheeled_scene.xml` with 16 actuators, holds the legs at kp 250, and takes a wheels-only action of 4 values with an observation of 14; target vx is 0.8, and it terminates when height < 0.18 m or upright < 0.55. `unified_slip_env.py` has 6 copies under `submit/code/go1rl/` and Kaggle packs. The conv log says the push force was cleared every step at line 408 (conv log p. 3–4). In this copy line 408 does zero `xfrc_applied`, but lines 410–422 re-apply the push while it is active, so the claim does not hold for this file; which config produced the identical push/no-push results was not checked. None of these envs is DHAV1w, and their results do not transfer.

## 11. Consequences

- **Rank with orgsim and P50, not envsuite ≤ v1.2.2.** envsuite ≤ v1.2.2 commands at most 4.25 m/s, has no wheel rolling resistance, and overstates wheel-only top speed (3.44 vs 2.9 m/s).
- **Which envsuite to use.** For stress coverage, use v1.2.3 (`sim2real-bench`) or the farms with the measured plant. v1.2.2 scores cannot be compared with v1.2.3.
- **Keep the five identical `sim/` copies in sync from one source.** `dark/sf28_full/sim` carries its own leg wrapper and lacks `eval_reset/`; record which copy produced each number.
- **Check out `sim2real_env` origin/main before using it.** Otherwise `terra.py`, the measured plant and the soft-ground tracks are missing. Until then, use `sim2real_bench/`.
- **Soil, friction, rolling and delay parameters are all assumptions.** Treat soft-ground results as relative. Delay DR is MODEL only and must be calibrated against the robot before it gates a policy.
- **History fill must match deploy.yaml.** The standing fill (v1.2.1+) and Aux-PPO's 10-frame history differ from the 6-frame contract.
- **Stairs coverage.** Organiser eval has no stairs. Stairs and drop are unscored from v1.2.1 and absent from Aux-PPO's tile types, but still weigh in `terrain_set` v3.

## 12. Corrections to D03 membership

| Entry | Problem | Moved to |
|---|---|---|
| `deep/envs/`, `deep_arch/envs/` | Not simulation envs: one identical `s4/pyproject.toml` (uv dependency manifest, `9d8290b7fb40`) | D18 |
| `saipipeline1/farm_suite/environments_latest/` | Stale duplicate of `environments/` at `e253026` | D10 (archive); keep a pointer here |
| `envsuite/api.py`, `contract.py`, `suites.py`, `scenarios_v12.py`, `terrain.py` (conv) | Exist; path is `environments/envsuite/…` | D03 (path fix) |
| `energy-dust/environments` (conv) | Is `environments/` (origin URL) | D03 (path fix) |
| `xfarm/terrain_set.py`, `terrain_hf.py` (conv) | Exist at `xfarm/xfarm/` (76 `terrain_hf` copies, 3 hashes); training-side | D19, with a cross-reference here |
| `unified_slip_env.py` (conv) | Exists only under `submit/code/go1rl/` and Kaggle packs; Go1 | D03 (Go1 note) |
| `go1_velocity_rl/go1rl/env.py`, `wheeled_env.py` | Different robot | D03, flagged Go1 (D02 §6) |
| `Aux-PPO/train/env.py`, `terrain.py` | Training env with rewards | D03 + D19 (dual) |
| `*/sim/eval_reset/`, `sim2real_env/gate_s2r.py`, `bench_std.py` | Eval harness code | D04 cross-reference |
| `sim2real_bench/terra.py`, `hybrid_gait_broken_lego_bricks/scripts/terra/terra.py` | Deformable-soil model filed only in D04 | Add to D03 |
| `sim2real-bench/envsuite/` | Suite v1.2.3 (measured plant), filed only in D04 | Add to D03 as cross-reference |
| `environments/real_companies_environments/`, `external_catalog.yaml` | Index of 57 external envs, not ours | D15 |
| `environments/tests/` | Suite tests | D16 |
