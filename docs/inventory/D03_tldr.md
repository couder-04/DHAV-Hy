# D03 TLDR — Sim environments, terrain & plant

Source: `D03_sim_environments_writeup.md`. Main caveat: envsuite ≤ v1.2.2 tests a different task than the organiser board (commands ≤ 4.25 m/s, no wheel rolling resistance, wheel 40–45 rad/s instead of 34), and only the orgsim clone in `*/sim/copykit/` predicted the board (conv log p. 204). Soil, friction and delay parameters are all assumptions.

## Packages and which is current

| Path | What | Current? |
|---|---|---|
| `environments/` | envsuite 1.2.2, MuJoCo 3.10.0; HEAD `5dab05d` (15 Nov); default suite v1.2.2 | Yes (v1–v1.2.2, farms) |
| `sim2real-bench/envsuite/` (D04) | Fork; suite v1.2.3 = v1.2.2 scenarios on the measured plant (`0b50094`, 6 Dec) | Newest plant |
| `saipipeline1/farm_suite/environments_latest/` | Snapshot of envsuite `e253026` (129/129 files) | Stale duplicate |
| `*/sim/copykit/` | orgsim plant, probes, gate course, stats | Yes; board-matching |
| `sim2real_env/` | Drive world (25 tracks), s2r DR profiles, gate | Stale checkout `5574e6a`; five 6 Dec commits on origin/main not checked out |
| `Aux-PPO/train/` | MJX training env, its own terrain and DR | Training only |
| `go1_velocity_rl/go1rl/` | Go1 envs | Different robot |
| `deep/envs/`, `deep_arch/envs/` | One `s4/pyproject.toml` each | Not a sim env |

## Hash checks

| Check | Result |
|---|---|
| `deep_arch/envs/` vs `deep/envs/` | Byte-identical (`9d8290b7fb40`); uv manifest: mjlab 1.5.3, rsl-rl-lib 5.4.0, torch 2.13.0 |
| Five `sim/` copies (`dark/hybrid_gait`, `dark/hybrid_gait/superspeed`, `hybrid_gait`, `part_train`, `hybrid_gait_broken_lego_bricks`) | Same bytes; orgsim `8df1acf9e11b` |
| `dark/sf28_full/sim` | Diverges: orgsim `c577e467f910` wraps P50 legs; adds `actuator_curve.py`; no `eval_reset/` |
| `terra.py` | `ea6223bdcad9` ×3 (`sim2real_bench/`, `scripts/terra/`, sim2real_env origin/main) |
| `s2r_plant.py`, `track_list.py` | `149f4bcc939c`, `e89e35a98824`; same in `sim2real_bench/` and origin/main |
| `terrain_hf.py` | 76 copies, 3 hashes differing only in the docstring |
| Frozen manifests v1–v1.2.2 | Same bytes in `environments/` and `sim2real-bench/` |

On 6 Dec every `sim/` copy switched orgsim from `actuator_model="auto"` to `"p50"`.

## Contract (`envsuite/contract.py`)

| Item | Value |
|---|---|
| Rate | 50 Hz policy; 0.5 ms physics (40 steps per action) |
| Action | 16 values, FL/FR/RL/RR × hip/thigh/calf/wheel. Scale (0.125, 0.25, 0.25, 5.0); wheel clipped to ±45 rad/s. |
| PD | kp 40/40/40/0; kd 1/1/1/0.5 |
| Motor | DC clip; effort 40/40/80/14 N·m; velocity limit 19.0315/19.0315/9.51575/45 rad/s |
| Frame | 60 values: cmd 3, ang_vel 3 (×0.25), gravity 3, jpos 16 (wheels zeroed), jvel 16 (×0.05), last action 16, pose 3 (zero) |
| History | 6 frames, term-major, oldest first; `OBS_DIM` 360 |
| Reset fill | `standing` (5 standing frames, then the first real one), `current` (first frame ×6), `zeros` |

## Suites

| Suite | Tag, date | Envs | Key rule |
|---|---|---|---|
| v1 | `b134ea9`, 3 Nov | 10 | priority 1: the wheel's μ 0.8 won, so low-friction pads did nothing |
| v1.1 | `6518bfe`, 3 Nov | 16 | caps 40/40/80/40 N·m and 19/19/9.5/40 rad/s; leg-collision penalty |
| v1.2 | `c55f6b8`, 3 Nov | 21 (all new) | tilt ≥ 70°; sensor noise; 3 seeds; gate, MRS, robust speed |
| v1.2.1 | `bd8a903`, 4 Nov | 23 (21 scored) | standing history; vx_max 5.0; unscored stairs and drop |
| v1.2.2 | `6f6b09a`, 4 Nov | 23 | wheel no-load 45, cap 40 rad/s (3.44 m/s; was 35.9 rad/s, 3.09 m/s) |
| v1.2.3 (D04) | `0b50094`, 6 Dec | 23 | P50 legs; wheel 14 N·m / 34 rad/s (2.9 m/s); not comparable with v1.2.2 |

## Scenarios

| Group | Contents |
|---|---|
| v1 | flat speed sweep (0.5→5.0 m/s), flat tracking, rough 5/10 cm, steps 10 cm, slopes 15°, push recovery (8 × 250 N × 0.1 s), payload shift (10 kg, ±7 cm), low friction (μ 0.5/0.4/0.3), 100 m mixed course |
| v1.1 adds | `dash_100m` (plus grass μ 0.6 with bumps ≤ 1.5 cm, and marble μ 0.4), `stand_push_250n`, `slopes_25deg`, `lateral_shuffle` |
| v1.2 scored (9) | `cmd_sweep_flat` (41 commands); 3 terrain sweeps (0.25–4.25 m/s); `top_speed_fine` (2.0–4.0 m/s, gives the MRS); 2 dashes at the MRS; `turn_at_speed`; `composite_60s` |
| v1.2 stress (12, at 2.0 m/s) | payload 0–20 kg; COM; voltage 1.0–0.7; kt; kp; cmd delay 0–60 ms (MODEL); obs delay 0–40 ms (MODEL); friction 1.0–0.08; push dv 0–2.0 m/s; rolling Crr 0–0.1; obstacle 0–0.15 m; slope 0–25° |
| Farm-only | `hard_stop_flat` (3.0 m/s to 0), `cross_slope_5deg` |
| Farms | `farm_base` 23; `farm_real` 24 (half mean, half worst case); `farm_speed` 30 (points = 100 × (100 m / time) / 5.54) |

The organiser eval has no stairs: "sprint + uneven terrain", 15° and 25° slopes, 10 kg payload.

## Terrain generators

| Generator | Builds |
|---|---|
| `envsuite/terrain.py` | `rough_patch` (0.2 m lattice, 5 mm steps), slope and step profiles, cross-slope heightfield |
| `copykit/gate_course.py` | 5 × 26 m patches (μ 0.35–1.1, 1.0–2.0 cm bumps); 5–10 cm obstacles every 8–16 m |
| `drive_world_s2r.py` | 25 tracks: slippery, rough, pitch, marble hall, washboard, hills, ramps 15° and 25°, 10 random |
| Aux-PPO `terrain.py` | 60 × 10 m tiles; 5 types × 10 levels (rough up to 5 cm, steps up to 12 cm, slopes up to 10°) |
| `xfarm/xfarm/terrain_set.py` | v3: stairs 0.10 + 0.10 + 0.05 + 0.05, obstacles, Perlin grass ≤ 6 cm, waves, grids, curbs |
| `terra.py` | Bekker-Wong soil: `firm_turf`, `wet_grass`, `dry_sand`, `mud`, `foam`, `marble`; 256 × 256 rut grid at 0.015 m; values `[GUESSED/TUNED]` |

## Plants

| Plant | Actuator | Note |
|---|---|---|
| envsuite `sim.py` | Linear DC law with hardware caps | Rolling friction 0 on nominal ground; dv push applied as a force over 0.1 s (the docs say instantaneous; the code is in force) |
| `orgsim.py` | Kit physics, `p50` since 6 Dec | Adds patches, heightfields, pushes, payload; 17 Nov: 6.54 m/s, 0 falls in 39 runs |
| `s2r_plant.py` | P50 legs; wheel 14 N·m / 34 rad/s | Not in the `sim2real_env` checkout |
| Aux-PPO | DC law on all 16 joints; 5 ms physics; history 10 | Training only |

## DR ranges (delays are MODEL; no REAL or RIG part)

| Parameter | s2r nominal | s2r realistic | s2r hard | Aux-PPO |
|---|---|---|---|---|
| act delay (MODEL) | 0–20 ms | 2–10 ms | 0–30 ms | lag 0–60 ms (steps 0–3) |
| obs delay (MODEL) | 0–10 ms | 1–6 ms | 0–20 ms | — |
| motor strength | 0.85–1.05 | 0.97–1.03 | 0.80–1.05 | 0.80–1.05 |
| friction | ×0.85–1.10 | ×0.85–1.10 | ×0.70–1.10 | 0.3–1.0 |
| mass / payload | ±1.5 kg | ±1.0 kg | ±2.5 kg | 0–10 kg |

Conflicts, with the code in force each time:

| Item | Docs or comment | Code |
|---|---|---|
| s2r nominal gyro_walk | README table: 0.0005 | 2e-5 |
| Aux-PPO supply voltage | comment: 0.70–1.02 | 0.90–1.02 |
| Aux-PPO R_int | comment: 0.04–0.10 Ω | 0.02–0.05 Ω |
| Aux-PPO tiles | docstring: 8 m tiles, 4 m start pad | 10 m tiles, 2 m pad |

## Corrections to D03 membership

| Entry | Problem | Moved to |
|---|---|---|
| `deep/envs/`, `deep_arch/envs/` | Dependency manifest, not a sim env | D18 |
| `saipipeline1/farm_suite/environments_latest/` | Stale duplicate of envsuite `e253026` | D10 |
| `xfarm/terrain_set.py`, `terrain_hf.py` (conv) | At `xfarm/xfarm/`; training-side | D19 (cross-ref) |
| `Aux-PPO/train/env.py`, `terrain.py` | Training env | D03 + D19 |
| `*/sim/eval_reset/`, `gate_s2r.py`, `bench_std.py` | Harness code | D04 cross-ref |
| `sim2real_bench/terra.py`, `scripts/terra/terra.py` | Soil model only in D04 | Add to D03 |
| `sim2real-bench/envsuite/` | v1.2.3 only in D04 | Add as cross-ref |
| `environments/real_companies_environments/` | Index of 57 external envs | D15 |
| `environments/tests/` | Tests | D16 |
| conv `envsuite/*`, `energy-dust/environments`, `unified_slip_env.py` | Exist; path fixes (Go1 for the last) | D03 |
