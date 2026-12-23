# Stage 3 experiments plan (27 Nov 2026, draft; nothing run, nothing coded)

Design: `03-s3-design.md`. Code goes in `deep/s3/` (implementer + Codex, `deep/STYLE.md`); outputs never in the repo.

## Code layout proposed for `deep/s3/`
| File | One job |
|---|---|
| `physics_limits.py` | pure functions: S2 bounds -> caps (speed, accel, brake, turn incl. roll-over, slope, stop distance); torch + numpy |
| `robot_geometry.py` | frozen dataclass: mass, h, track, l_f, l_r, wheel radius (from the robot file, checked by test) |
| `sweep_plan.py` | the 9 sweeps of brief_s3_physics_sweeps.md as cell lists |
| `sweep_runner.py` | one episode: accelerate, hold, test action; records the brief's columns (reuses deep/data/collection) |
| `sweep_summary.py` | per cell fall rate + Clopper-Pearson bound; formula limit vs first failing cell; tracking error |
| `terrain_table.py` | safe-speed table per terrain class from sweeps |
| `governor.py` | clamp, rate limit, hysteresis, reopen rule (step 5; later) |
| `risk_head.py` | p_fall(belief, u) (step 4; later, needs S2 round 3) |
Tests: monotone in grip, every cap <= motor, formula numbers (7.7 m/s2 lift, 5.5 m/s2 roll-over, 23.8 N s), one-episode smoke.

## Experiments
| ID | What | Needs | Size | Where |
|---|---|---|---|---|
| S3-E1 pilot | sweeps 1-9, 3 seeds, superspeed driver only | physics_limits, sweep code | ~1,800 eps | Kaggle (4 sessions x ~4 h) or one param CPU job |
| S3-E2 full | sweeps 1-9, 30 seeds, superspeed + dark | E1 clean | ~17,500 eps | param CPU (~12 h on one node at ~25 eps/min); Kaggle would need ~36 h over 4 sessions |
| S3-E3 table | stairs / bumps / drop safe-speed table | E2 | from E2 | laptop analysis |
| S3-E4 calibration | conformal k per S3 head on held-out drivers | interim S2 predictions | offline | laptop / param CPU |
| S3-E5 risk head | p_fall(belief, u) offline on S2 data | round 3 fall labels | small GPU | later |
| S3-E6 governor replay | governor on recorded stick + S2 belief traces: flicker, lag, caps | E1-E4 | offline | laptop |

## Kaggle notes
- Private notebooks only, the user's token; ~0.5 episodes per core-minute measured (23 Nov), 4 cores, 12 h per session.
- The drivers (superspeed, dark) are team code: uploading them to Kaggle needs the user's OK first.

## One job (user, 27 Nov): E1 + E2 in one CPU node job on param (default param_iuac, pulsar_runs; user picks by availability)
- One SLURM job, 48 cores (44 workers, as the S2 collection): stage A = E1 pilot (~1,800 eps), gate (no errors,
  no off_terrain, every cell has rows, falls look like falls), then stage B = E2 full (~17,500 eps) in the same job.
- Time estimate: S2 collection ran ~25 eps/min per 48-core node with 12 s episodes; these are 8 s, so ~30-35 eps/min:
  E1 ~1 h, E2 ~9-10 h. If the measured leg curve is on, up to ~3x slower (24 Nov fall test). Wall time ask: 24 h.
- Memory: one MuJoCo worker is small (S2 collection ran 44 workers on a normal node); no high-memory node needed.
- Kaggle not needed for S3-E1/E2.
- Other option (user, 28 Nov): garuda (mech_cpu, PBS, qsub only). Nodes have 64 threads, so ~40 % faster per node;
  but glibc 2.17 needs the PRoot fallback used for the S2 collection (node4), and the PBS job-name / scene-file
  fixes of 24 Nov apply. Never on the login node.
