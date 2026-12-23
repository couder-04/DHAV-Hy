# D06 TLDR — HIL stack & run outputs

Source: `D06_hil_stack_writeup.md`. No full ladder ever ran on a Pi. The only real-Pi scored set (5 Dec) used the old
250-case ladder with one seed and realism, load-sim and gate off. It predates the uncommitted 20 ms command-to-motor
floor now in force, and part of it shared the Pi with a second brain.

## What is here

| Entry | Size | Content |
|---|---|---|
| `ops_kit/hil/` (current: HEAD `bf6a910`, 6 Dec 08:27, + 11 uncommitted files, +857/−237) | 96 files, 4.2 MB, 14,831 lines | 32 modules + `__init__.py`, `hil_farm.sh`, `factors.yaml`, README, `HIL_CMDS.md`, 11 docs, 3 scripts, 34 test modules; 26 commits (HIL: 3 Dec 1, 4 Dec 3, 5 Dec 14, 6 Dec 6) |
| Tests, 6 Dec | 328 collected | 326 pass, 2 fail (202 s: `test_g6_delay_is_a_model_fixed_delay`, `test_merged_world_matches_reference_when_flags_are_off`), both from the 20 ms floor. Docs claim 310, the 5 Dec plan 309 |
| `runs/` | 8,577 files, 34 MB | No results |
| `runs/hil/jobs/std_hold_5_s0.json` | 1 | Spec of the 5 Dec 01:48 Mac-brain `std/hold_5` (MODEL_B `1eab865abf86`, 127.0.0.1:47012/47013) |
| `runs/hil_bench/` | 13 dirs, 8,572 job JSONs | Specs only: no reports, timing or `.npz` |
| `runs/hil_farm/.brains/` | 3 logs | Mac rehearsal brains A/B/C |
| `runs/hil_runtime/final_threads.json` | 1 | = `ops_kit/runs/dhav_hy_rarl/MODEL_B/final_threads.json` (`2a6181f02d94`) |
| `_whatsapp_xterra_extract/hil_bench_results/` | 3,582 files, 355 MB | Byte copy of `ops_kit/runs/dhav_hy_rarl/MODEL_{A,B}` (minus `STAGE_DONE`, `.DS_Store`). `MODEL_A/MODEL_A/` (80 MB) is an older partial copy: stages 4–5 hold 1 job each, no report, `STAGE_DONE` dated 6 Dec 07:20 |
| Source zips | 3 | `..._all_stages_results.zip` 2,610 files, 275,487,783 B, `5266a5d98bd1`; `MODEL_A.zip` 1,946, `cb8b3d104990`; `MODEL_B_stage1_noyaw.zip` 45, `78d62bedbe0c` |

## Rig and wire protocol v4

Mac = body (0.5 ms physics, 200 Hz / 5 ms motor frame). Pi = `onboard.py` on its own 50 Hz / 20 ms clock. UDP with
no queue: the newest packet wins.

| Item | Value |
|---|---|
| Links / ports | cable 10.42.0.1 ↔ 10.42.0.2; farm `bridge100` DHCP 192.168.2.x; fallback `xterra.local`; Pi `:47010`, Mac `:47011`; lanes 47011/47021/47031 |
| Pi | Cortex-A72 at 1800 MHz, Python 3.14.8, torch `2.15.0+cu132` (SIGILL at ≥ 2 threads) |
| Stock-board factor | 1.17 × MHz/1500 = ×1.40, assumed; only in the end-of-run report. Packets carry raw `compute_ms` |
| SENSORS (after a 10 B `<BBII` header, like all packets) | `<ddB16f16f4f3f`, 173 B; every 5 ms (wall) or every tick (sim) |
| TARGETS | `<Ifdd16f3fBB`, 102 B + optional `dwell_ms`/`max_temp_c`/`pad_bits`; every 20 ms |
| RADIO / HANDSHAKE | `<6fB` 25 B / `<64sBB` 66 B (`policy_sha256`, `threads`, `load_sim` 0/1/2), `run_id=0` |
| Flags, checks | `FLAG_SIM_CLOCK=1`, `FLAG_TICK_REQ=2`, `FLAG_WANT_DWELL=4`; `SO_TIMESTAMPNS`/`SO_TIMESTAMP`; `check_execution` refuses a missing handshake or a sha/threads/load_sim mismatch |
| Watchdogs | 0.1 s without sensors: stop replying; 0.5 s without radio: 0 0 0, stance, `ACT_DAMP` |

## Programs and modes

| Program | Role | Defaults |
|---|---|---|
| `hil.py` | `list`, `factors`, `runtime`, `run`, `bench`, `merge`, `cockpit` | ladder driver |
| `s2r_hil.py` | drive world, 30 tracks: `list`, `run`, `bench`, `cockpit`, `replay` | `--pi 10.42.0.2`; bench `--suite full --profiles organiser --seeds 0,1,2,3,4` |
| `body.py` + `envworld.py` | envsuite, `MeasuredPlant` v1.2.3, `deploy.yaml` actuator block ignored | `--obs-delay-ms 4 --bus-delay-ms 2 --delay-from pi` |
| `official_hil.py` | `HardwareActuator` + `_grade_rollout`; sim clock only | — |
| `onboard.py` (Pi) | brain, handshake, watchdogs, `--load-sim hw` daemons | `--threads 1` |
| `hil_farm.sh` | `find`, `bringup`, `brains`, `run`, `stop` | A 192.168.2.12:47011, B 192.168.2.13:47021 |

The plant is P50 legs and a 14 N·m wheel at 34 rad/s (33–35); plant flags and derates are in D01. `--clock sim`
runs in lock-step. `--clock wall` re-anchors after a 50 ms stall and runs rough tracks at 0.75–0.9× real time
(about 0.8 ms per step); wall-clock official runs are refused. Module sizes in lines: `s2r_hil.py` 1853, `hil.py`
1285, `catalog.py` 1083, `hil_factors.py` 876, `official_hil.py` 752, `onboard.py` 726, `scoring.py` 678,
`pacing.py` 677, `body.py` 599, `runtime.py` 499. Docs: `HIL_MASTER.md` 2754, `HIL_USER_HANDBOOK.md` 1013,
`HIL_SIM2REAL_ASSUMPTIONS.md` 317, `HIL_FULL_PIPELINE_AUDIT.md` 216 (31 findings).

```
--delay-from pi     applied = max(dwell, compute) + bus_delay (+ act_lag)       default
--delay-from fixed  applied = --fixed-delay-ms (10)                              MODEL only
--delay-from rtt    applied = max(round_trip, compute + bus_delay)               pre-Dec rule; RIG applied
reply wait (sim clock): 0.3 s pi/fixed, 0.1 s rtt; --rig-mode subtract applies REAL + MODEL only
```

## Realism, lag conflict, assumptions

EVAL: grass, 3 s settle, crr 0.116, kp/thermal derate, act jitter 2 ms, encoder 0.012 rad, `dq` at 40 Hz, AHRS
0.5/0.05, IMU 50 Hz, gyro vib 0.20, accel vib 1.50, CAN skew 2.5 ms / drop 0.0005, RC 18 ± 6 ms / drop 0.004 /
11-bit. Training lag: `LAG_PROBS=(0.40,0.35,0.20,0.05)` (mean 18), `SUBLAG_PROBS=(0.40,0.30,0.20,0.10)` (mean 5),
`LAG_MAX_MS` 75; `(latency_ms−30)/30`. Ablation: delays off +1.82 m/s; 20 ms act_lag −2.05 m/s and +4.9 s per 100 m.

| Source | Eval controller lag | State |
|---|---|---|
| A3 / `HIL_MASTER.md` | +20 ms | doc |
| `7e8e83d` (6 Dec 07:04), README | 17 ms ("1313 of 2140 jobs above 30 ms") | committed |
| uncommitted `physical_limits.py` | `COMMAND_TO_MOTOR_MS = 20`; `max(requested, 20 − (CAN + 2.5))` ≥ 15.5 ms | **in force**; all runs predate it (MODEL ≈ 4.4 ms) |

| A1 CAN | A2 motor frame | A3 act lag | A4 sensor age | A5 brake | A6 ground |
|---|---|---|---|---|---|
| 2 ms (1–4) | 5 ms latch, 0–5 ms wait | +20 ms (mean 18, ceiling 75) | +4 ms (0–8) | `mirror` | terra soft |

Unnumbered assumptions: thermal 60 % / tau 5 s, kp floor 0.2, BMS 0.85 (≈0.83), wheel balance 0.2 N·m. The registry
has 93 factors (62 modelled, 4 refused; timing 12, sensing 23, actuation 30, dynamics 11, contact 9, link 5,
onboard 1, simulator 2). Product rule: motor × voltage ≥ 0.72. Pushes: 150–250 N vs 270 N.

## Ladder and scoring

| Ladder | Cases | Jobs |
|---|---|---|
| Current | 7/14/39/50/14/16/74 = 214 (funnel 298 → 263 → 222 → 214; 48 removed, 64 stress, 31 unscored) | 2140 + 1 = 2141; 736.8 min (≈12.3 h), ≈4.1 h on 3 boards |
| Earlier ("2501-job ladder") | 8/15/39/63/15/32/78 = 250 | **2501** |

| Rule | Value |
|---|---|
| Run pass | `scorer_pass ∧ hil_valid ∧ no_self_collision ∧ ¬torque_dwell_fail` |
| Stage pass | fixed ≥ 0.9; Wilson lower bound ≥ 0.8 if ≥ 16 random runs |
| RERUN NEEDED | rig fault, error, > max(3, ⌈5 %⌉) exclusions, RIG reached the robot. Exit codes 0/1/3/2 |
| Rescore | `1b0aba6` (6 Dec 02:25) after the bench, which used `8067171` |

## `runs/` contents

| Item | Detail |
|---|---|
| `hil_bench` 5 Dec | `002110` 4 jobs (127.0.0.1), `003535` 8 jobs (10.42.0.2), submission `43eb9758ef52`: dry or interrupted, unknown |
| `hil_bench` 6 Dec | `003559` empty; `003642` 2140 jobs, FINAL_V3 `7b07433f99f5` on 10.42.0.2; `014350`–`014359` 70/140/390/500/140/160/740, plus `014402` and `032003` (2140 each, std 470 / env 100) as 127.0.0.1 dry runs |
| Threads gate (MODEL_B) | REAL compute p50 11.41 / p99 15.45 ms, stock p99 21.69, "over" (SAFE < 12 ms); 2 and 4 threads SIGILL; viewer RIG load inside (`xterra_live: true`) |
| Farm brains (Mac) | A 0.68/4.57/33.75 (6734 ticks, 4 over), B 0.78/6.16/47.42 (4035, 7), C 1.68/16.54/218.22 (2985, 14). 2 brains: `5.8 = REAL 1.3 (1.2 + 0.1) + MODEL 4.5 + RIG 0.0`, FAIL 1/7; 3 brains: `9.7 = REAL 5.2 (3.7 + 1.5) + MODEL 4.5 + RIG 0.0`. Mac time is RIG, and it **reached** the robot |

## 5 Dec real-Pi bench (RARL MODEL_A `18a6666aa28e`, MODEL_B `1eab865abf86`)

Settings: Pi 10.42.0.2, delay from pi, sim clock, bus 2.0, act_lag 0, threads 1, realism/load-sim/gate off, seed 0;
508 timing JSONs, max 63.3 °C. A 02:37–03:53, B 03:54–06:21, A stages 4–5 rerun 06:30–07:41. Applied = REAL + MODEL:

| Stage | A | A applied mean | B | B applied mean |
|---|---|---|---|---|
| 1 smoke | 1/8 | 12.6 = REAL 8.2 (7.9+0.3) + MODEL 4.4 | 1/8 | 12.6 = REAL 8.2 + MODEL 4.4 |
| 2 core | 2/10 | 12.2 = 7.7 + 4.5 | 1/10 | 12.0 = 7.5 + 4.5 |
| 3 command | 27/39 | 13.1 = 8.6 + 4.5 | 27/39 | 13.1 = 8.5 + 4.5 |
| 4 plant | **PASS 58/62** | 12.5 = 7.8 + 4.6 | **PASS 58/62** | 12.5 = 8.1 + 4.4 |
| 5 tracks | 0/15 | 12.0 = 7.5 + 4.6 | 0/15 | 11.9 = 7.4 + 4.5 |
| 6 gate6 | 11/32 | 14.4 = 9.0 + 5.4 | 14/32 | 13.5 = 9.3 + 4.2 |
| 7 organiser | 58/77 | 13.0 = 8.4 + 4.6 | 49/77 | 13.3 = 8.7 + 4.7 |
| noyaw (`0ed05369`) | — | — | 1/8 | 12.9 = 8.5 + 4.4 |

RIG is 0.0 in every row (RIG p99 1.1–6.7 ms measured, not applied); dropped 0; slow ticks all Pi compute. Totals:
A 157/243, B 150/243. Stage 5: 30/30 self-collision. Stage 7: A 11 FALL + 8 SELF-CONTACT, B 19 SELF-CONTACT + 9
FALL. Over-20 ms: A 11,062 = compute 7,290 + I/O 822 + MODEL 2,950 + RIG 0; B 10,564 = 5,320 + 2,129 + 3,115 + 0.

| Missed by the report's RIG | Effect |
|---|---|
| Second brain on the Pi, 07:05–07:14 (noyaw, end of A stage 4, start of A stage 5) | RIG inside REAL **reached** the robot; rerun |
| `--load-sim off` | REAL optimistic (not RIG) |
| Raw 1800 MHz timing | ×1.40 not applied |
| xterra-live during threads sweeps (A 11.22/15.17, stock 21.30) | Gate "over", bypassed with `--gate off` |

## Outside the listed paths (`ops_kit/runs/`)

| Run | Result and latency |
|---|---|
| 3 Dec `timing90` (`30d4af60de99`, 90 s, 4,372 ticks, RTF 0.63) | `20.26 = REAL 15.78 (compute 15.33/18.10/28.62 + I/O 0.39/0.63/1.70) + MODEL 4.48 + RIG 0.00`; RIG 0.94/1.62/78.86 not applied; over 20 ms 2183 (compute 174, I/O 9, model 2000); slow 29; self-collided |
| 4 Dec finalists (23 × 5) | A `candidate_A_v30_ppo_it030` **31/105** (official markdown 19/115 after a Pi reboot), B `candidate_B_v27_r1` **27/105** (29/115); dash 0/5, ramp 0/10, steered dash 1/5 (25.56 / 26.90 s); falls 25 / 18, self-collision runs 12 / 5. Dash `12.3 = REAL 7.8 / 8.0 + MODEL 4.4 + RIG 0.0`, rig-free. Quiet board A 6.18/6.51, B 6.01/6.32 (stock 9.13 / 8.88); placeholder 45 rad/s wheel |
| 2 Dec `body.py` | Lump only: compute 15.555–20.806 median, round trip 19.291–74.225 (REAL + RIG, no split); not rig-free |
| Other | `hil_cockpit/` 12 sessions (3–5 Dec); V4_B1 REAL compute p50 32.43 / p99 34.26 with xterra-live (D07), the nearest file to the docs' "~33.4 ms" |

## Conv topics

| Topic | Evidence |
|---|---|
| Real Pi only 2–5 Dec (p. 252) | Confirmed; 6 Dec runs are Mac-only |
| Quiet board vs viewer | 5.7–6.2 / 6.3–7.8 (anchors 5.853/7.173, 5.719/7.824) vs 11.22 / 15.17 ms: the viewer adds RIG inside REAL |
| 2501-job ladder, 30-min soak | Plans only; a 90 s hold stood in |
| "Pi unreachable" (21 Nov p. 228, 22 Nov p. 236) | M4-based 2.7–4.3 ms estimate; stale (knowledge file line 893); "~3–5 ms" model-card claim unsupported |
| Missing | three-board farm run, MODEL calibration, load-sim hw + realism eval run, braking / soft-ground data |

## Membership corrections

| Entry | Moved to |
|---|---|
| `ops_kit/runs/{dhav_hy_rarl,finalists_20261204,hil,hil_cockpit,hil_finish_hw,hil_runtime}/`, zip, `reports/` | Add to D06 |
| `ops_kit/runs/{pi_os_budget,policy_pi_bench3}/` | D07 |
| `hil_bench_results/`, `runs/hil_runtime/final_threads.json` | D06 duplicates |
| Plant modules; `ops_kit/hil/tests/`; HIL spec and plans | D01; D16; D12 |
