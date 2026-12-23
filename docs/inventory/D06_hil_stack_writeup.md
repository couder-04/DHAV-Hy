# D06 — HIL stack & run outputs

The hardware-in-the-loop (HIL) rig uses the Mac as the robot's body (MuJoCo physics, sensors, motors, radio) and a
real Raspberry Pi 4B as its onboard computer, joined by Ethernet. The current code is the `ops_kit/hil/` working
tree: git HEAD `bf6a910` (6 Dec 08:27) plus 11 uncommitted files. `ROOT/runs/` holds only job specs. The only real-Pi
scored result set in this division is `_whatsapp_xterra_extract/hil_bench_results/`, a byte copy of
`ops_kit/runs/dhav_hy_rarl/`. Main caveat: no full ladder has run on a Pi. The 5 Dec bench used the older 250-case
ladder (one job per case; realism, simulated robot load and compute gate all off), and the uncommitted code now
forces a 20 ms command-to-motor delay that no recorded run had.

## 1. What is here and which copy is current

| Entry | Files / size | Content and status |
|---|---|---|
| `ops_kit/hil/` | 96 files excl. `__pycache__`, 4.2 MB | 32 modules + `__init__.py`, `hil_farm.sh`, `factors.yaml`, README, `HIL_CMDS.md`, 11 docs (+PDF, PNG, `rig_diagram.py`), 3 scripts, 34 test modules; 14,831 lines of `.py/.sh/.yaml/.md`. Current code |
| `runs/` | 8,577 files, 34 MB | The four subdirectories below; no results anywhere |
| `runs/hil/jobs/std_hold_5_s0.json` | 1 | Spec for `std/hold_5`, profile off, Pi 127.0.0.1:47012/47013, MODEL_B (sha `1eab865abf86`). Matches the 5 Dec 01:48 Mac-brain run (`ops_kit/runs/dhav_hy_rarl/MODEL_B_hold5_local.log`) |
| `runs/hil_bench/` | 13 dirs, 8,572 job JSONs | `<stamp>_jobs/*.json` written by `hil.py bench` before running; no reports, timing or `.npz` (§6) |
| `runs/hil_farm/.brains/` | 3 logs | Lanes A/B/C: Mac-local rehearsal brains, not a Pi (§6) |
| `runs/hil_runtime/final_threads.json` | 1 | MODEL_B threads sweep; same bytes (`2a6181f02d94`) as `ops_kit/runs/dhav_hy_rarl/MODEL_B/final_threads.json` |
| `_whatsapp_xterra_extract/hil_bench_results/` | 3,582 files, 355 MB | `DHAV_Hy_RARL_MODEL_AB_all_stages/` 268 MB, `MODEL_A/MODEL_A/` 80 MB, `MODEL_B_stage1_noyaw/` 6.7 MB. Real Pi results (§7) |
| Source zips (`ops_kit/runs/dhav_hy_rarl/`) | 3 | `DHAV_Hy_RARL_MODEL_AB_all_stages_results.zip` (2,610 files, 275,487,783 B, sha `5266a5d98bd1`), `MODEL_A.zip` (1,946, `cb8b3d104990`), `MODEL_B_stage1_noyaw.zip` (45, `78d62bedbe0c`) |
| ops_kit git | 26 commits | HIL commits: 3 Dec 1, 4 Dec 3, 5 Dec 14, 6 Dec 6. Uncommitted: 11 files, +857/−237 (`HIL_MASTER.md`, `HIL_USER_HANDBOOK.md`, `factor_sets.py`, `hil.py`, `official_hil.py`, `physical_limits.py`, `realism.py`, `s2r_hil.py`, 3 tests) |
| `ops_kit/hil/tests/` on the working tree (6 Dec) | 328 collected | 326 passed, 2 failed (202 s): `test_hil_cli.py::test_g6_delay_is_a_model_fixed_delay` (g6-S cases are now all stress) and `test_track_merge.py::test_merged_world_matches_reference_when_flags_are_off`, both caused by the uncommitted 20 ms floor (§3). The docs claim 310 passed, the 5 Dec plan 309 |

Byte checks: `DHAV_Hy_RARL_MODEL_AB_all_stages/{MODEL_A,MODEL_B}` matches `ops_kit/runs/dhav_hy_rarl/MODEL_{A,B}`
except for the `STAGE_DONE` and `.DS_Store` files. `MODEL_B_stage1_noyaw/` matches `.../MODEL_B/stage1_noyaw` plus
`bench_B_noyaw.log`. `MODEL_A/MODEL_A/` is an older partial copy: stages 1–3, 6 and 7 are identical, but stages 4–5
hold one job's result each and no report, despite `STAGE_DONE` markers dated 6 Dec 07:20.

## 2. Architecture, protocol and programs

Neither side waits for the other. The Mac steps physics every 0.5 ms and applies targets on a 200 Hz (5 ms) motor
frame. The Pi runs `onboard.py` on its own 50 Hz (20 ms) clock and replies with the newest command, over UDP with no
queue (each receiver keeps only the newest packet). The cable joins Mac 10.42.0.1 and Pi 10.42.0.2; the farm uses
macOS `bridge100` (DHCP 192.168.2.x), with a hotspot at `xterra.local` as fallback. The Pi listens on `:47010`, and
targets return on `:47011` (farm lanes 47011/47021/47031).

The Pi is a Cortex-A72 at 1800 MHz with Python 3.14.8 (bench logs) and torch `2.15.0+cu132`, which crashes with
SIGILL at 2 or more threads. `onboard.py` estimates a stock 1500 MHz board as 1.17 (`+cu` wheel) × MHz/1500 = ×1.40.
That factor is an assumption and appears only in the end-of-run report: packets carry raw `compute_ms`, so every
applied delay below is raw 1800 MHz timing.

Every packet in wire protocol v4 (`wire.py`) starts with a 10 B `<BBII` header:

| Packet | Body format | Size | When |
|---|---|---|---|
| SENSORS (Mac→Pi) | `<ddB16f16f4f3f` | 173 B | every 5 ms (wall clock) or every tick (sim clock) |
| TARGETS (Pi→Mac) | `<Ifdd16f3fBB` + optional `dwell_ms`/`max_temp_c`/`pad_bits` tail | 102 B | every 20 ms |
| RADIO | `<6fB` | 25 B | radio commands |
| HANDSHAKE | `<64sBB`: `policy_sha256`, `threads`, `load_sim` (off 0 / hw 1 / auto 2) | 66 B | `run_id=0`, which never primes policy state |
| Flags, stamps, checks | `FLAG_SIM_CLOCK=1`, `FLAG_TICK_REQ=2`, `FLAG_WANT_DWELL=4`; kernel receive stamps (`SO_TIMESTAMPNS` Linux, `SO_TIMESTAMP` macOS); `check_execution` refuses a missing v4 handshake or a sha / `threads` / `load_sim` mismatch | — | Pi watchdogs: 0.1 s without sensors stops replies; 0.5 s without radio gives command 0 0 0, stance, `ACT_DAMP` |

| Program | Runs on | Role / subcommands | Defaults |
|---|---|---|---|
| `hil.py` | Mac | `list`, `factors`, `runtime` (pi/estimate/run), `run`, `bench`, `merge`, `cockpit` | ladder driver |
| `s2r_hil.py` | Mac | drive world (30 tracks): `list`, `run`, `bench`, `cockpit`, `replay` | `--pi 10.42.0.2`; bench `--suite full --profiles organiser --seeds 0,1,2,3,4` → `ops_kit/runs/hil_bench` |
| `body.py` + `envworld.py` | Mac | envsuite world, `MeasuredPlant` v1.2.3; ignores the `deploy.yaml` actuator block | `--obs-delay-ms 4 --bus-delay-ms 2 --delay-from pi` |
| `official_hil.py` | Mac | official `HardwareActuator` + `rollout_engine._grade_rollout`; sim clock only | — |
| `onboard.py` | Pi | 50 Hz brain, handshake, watchdogs, optional `--load-sim hw` CAN/IMU/RC daemons | `--threads 1` |
| `hil_farm.sh` | Mac | `find`, `bringup`, `brains`, `run`, `stop`; `cockpit.py`/`mac_pad.py`/`rclink.py` drive live (11-bit RC) | lanes A 192.168.2.12:47011, B 192.168.2.13:47021 |

The s2r profiles are off, neutral, realistic, standard, organiser, nominal, combined, delay_x and hard. All worlds
use P50 legs and a 14 N·m wheel capped at 34 rad/s (accepted range 33–35); the plant flags (`--drive-model`,
`--wheel-model`, `--brake-model mirror|plateau|brk60`) and the derate layers are covered in D01. `--clock sim` runs
in lock-step (the default headless, and always used for `s2r_hil auto`). `--clock wall` serves the viewer or a stick
and re-anchors after a 50 ms stall; at about 0.8 ms of physics per step, rough tracks run at 0.75–0.9× real time.
A wall-clock official run is refused.

Delay: the default `--rig-mode subtract` gives the simulated robot REAL + MODEL and only measures RIG.

```
--delay-from pi     applied = max(dwell, compute) + bus_delay (+ act_lag)       default
--delay-from fixed  applied = --fixed-delay-ms (10)                              MODEL only
--delay-from rtt    applied = max(round_trip, compute + bus_delay)               pre-Dec rule; RIG applied
reply wait under the sim clock: 0.3 s (pi, fixed), 0.1 s (rtt)                   pacing.REPLY_WAIT_S
```

Slow and over-20 ms ticks are charged to the part furthest above its own median.

## 3. Realism, delay flags, assumptions A1–A6

`realism.py` has two presets, `OFF` and `EVAL`. EVAL adds grass, a 3 s settle, crr 0.116, kp and thermal derate,
act jitter (nominal 2 ms), encoder 0.012 rad, `dq` from the encoder at 40 Hz, AHRS kp 0.5 / ki 0.05, IMU cutoff
50 Hz, gyro vibration 0.20, accel vibration 1.50, CAN skew 2.5 ms and drop 0.0005, and RC 18 ms ± 6 ms with drop
0.004 and 11-bit frames. Training randomised the lag with `LAG_PROBS=(0.40,0.35,0.20,0.05)` (mean 18 ms),
`SUBLAG_PROBS=(0.40,0.30,0.20,0.10)` (mean 5 ms) and `LAG_MAX_MS` 75, and the policy normalises latency as
`(latency_ms−30)/30`. An ablation in `HIL_MASTER.md` (about line 2301, `nominal` profile) found that turning MODEL
delays off adds 1.82 m/s of peak speed, and that 20 ms of act_lag alone costs 2.05 m/s and 4.9 s over 100 m on
`dash100_steer`.

| Source | Eval controller lag | State |
|---|---|---|
| `HIL_SIM2REAL_ASSUMPTIONS.md` A3, `HIL_MASTER.md` ledger | +20 ms | doc |
| commit `7e8e83d` (6 Dec 07:04), README | 17 ms ("1313 of 2140 jobs above 30 ms" once the 2.5 ms frame wait was counted) | committed |
| uncommitted `physical_limits.py` | `COMMAND_TO_MOTOR_MS = 20` ("team, 6 Dec 2026"); `controller_lag_ms = max(requested, 20 − (CAN + 2.5))` ≥ 15.5 ms; EVAL `act_lag_ms` 0.0, so the floor supplies it | **in force**, every preset and world |

All measured runs predate the floor. They applied MODEL ≈ 4.4 ms with controller lag 0, so they cannot be repeated
as recorded, and a rerun adds at least 15.5 ms of MODEL delay.

| # | Assumption (`HIL_SIM2REAL_ASSUMPTIONS.md`) | Value |
|---|---|---|
| A1 | CAN command write | 2 ms (randomised 1–4) |
| A2 | Motor frame latch | 5 ms, so a 0–5 ms wait |
| A3 | Actuation lag (eval) | +20 ms (trained mean 18, ceiling 75); conflict above |
| A4 | Sensor age | +4 ms (randomised 0–8) |
| A5 / A6 | Brake quadrant / ground | `mirror` (D01) / terra soft ground |
| — | Unnumbered | thermal 60 % / tau 5 s; kp floor 0.2; BMS floor 0.85 (≈0.83); wheel balance 0.2 N·m; the `realistic` profile; the eval sensing stack |

The factor registry has 93 factors (62 modelled, not measured; 4 refused): timing 12, sensing 23, actuation 30,
dynamics 11, contact 9, link 5, onboard 1, simulator 2. A product rule requires motor × voltage ≥ 0.72. Pushes are
150–250 N in `factors.yaml` but 270 N in `HIL_MASTER.md` §11.2. Every MODEL value is unverified until calibrated.

## 4. Module map (`ops_kit/hil/`, lines)

| Area | Modules |
|---|---|
| Entry points | `s2r_hil.py` 1853, `hil.py` 1285, `official_hil.py` 752, `onboard.py` 726 (Pi), `body.py` 599, `cockpit.py` 363, `hil_farm.sh` 274 |
| Cases, factors, scoring | `catalog.py` 1083, `hil_factors.py` 876, `scoring.py` 678, `organizer_parity.py` 326, `randomize.py` 296, `job_build.py` 147, `factor_sets.py` 130, `factors.yaml` 112, `factor_registry.py` 102, `gates.py` 75 |
| Timing, link, worlds, input | `pacing.py` 677, `runtime.py` 499, `sensors.py` 418, `envworld.py` 343, `wire.py` 275, `realism.py` 252, `controller.py` 217, `surfaces.py` 166, `rz_adapter.py` 148, `mac_pad.py` 109, `rclink.py` 106, `world_events.py` 81, `session_log.py` 49 |
| Plant limits (D01) | `envelope.py` 505, `physical_limits.py` 438, `hardware_limits.py` 239, `hwload.py` 92 |
| Docs | `HIL_MASTER.md` 2754, `HIL_USER_HANDBOOK.md` 1013, `RPI4_COMMANDS.md` 476, `HIL_PIPELINE_FROM_SCRATCH.md` 428, `PART_A` 383, `PART_B` 364, `HIL_SIM2REAL_ASSUMPTIONS.md` 317, README 298, `HIL_CMDS.md` 242, `HIL_FULL_PIPELINE_AUDIT.md` 216 (31 findings), `DONE.md` 199, `HIL_SETUP.md` 165, `ORGANIZER_PARITY.md` 94 |
| Scripts / tests | `lrun.sh` 41, `deploy_finish_to_pi.sh` 44, `official_parity.py` 88; `tests/` 34 modules (D16) |

## 5. Ladder and scoring

The case funnel goes from 298 raw cases to 263, then 222 (`everything`), then 214 scored. Of the cuts, 48 were
removed, 64 are stress and 31 are unscored (8 of those inside the 214). envsuite scores 158 cases, official 25.

| Ladder | Cases: smoke / core / command / plant / tracks / gate6 / organiser | Jobs |
|---|---|---|
| Current | 7 / 14 / 39 / 50 / 14 / 16 / 74 = 214 | × 10 sets = 2140, + `official_min_1` = 2141; 736.8 min (≈12.3 h) on one board, ≈4.1 h on three |
| Earlier (the chat's "2501-job ladder", knowledge file line 160) | 8 / 15 / 39 / 63 / 15 / 32 / 78 = 250 | × 10 + 1 = **2501** |

A run passes on `scorer_pass ∧ hil_valid ∧ no_self_collision ∧ ¬torque_dwell_fail`. A stage passes when the
fixed-run rate is ≥ 0.9 and, with ≥ 16 random runs, the Wilson lower bound is ≥ 0.8. It is RERUN NEEDED on an
unresolved rig fault, an error, more than max(3, ⌈5 % of jobs⌉) exclusions, or a run where RIG reached the robot.
Harness ERROR, rig fault (rerun up to 2), RIG reaching the robot, source or handshake mismatch and injected delay
never count as FAIL. Exit codes: 0 PASS/NOT SCORED, 1 FAIL, 3 RERUN NEEDED, 2 usage. Scoring was rewritten on 6 Dec
02:25 (`1b0aba6`, "keep unrealistic cases out of the verdict"); the 5 Dec bench used `8067171` (5 Dec 00:15).

## 6. What `runs/` contains

| `runs/hil_bench/` stamp | Jobs | Policy (sha) | Pi | Content |
|---|---:|---|---|---|
| `20261205_002110` / `_003535` | 4 / 8 | `dark/submission/final.pt` (`43eb9758ef52`) | 127.0.0.1 / 10.42.0.2 | std; 2 cases × 3 seeds / 8 cases |
| `20261206_003559` | 0 | — | — | empty |
| `20261206_003642` | 2140 | `light-matter/FINAL_V3_ORIG_STAIR_V2_BUNDLE/policy/final.pt` (`7b07433f99f5`) | 10.42.0.2 | realism off 210 / eval 1930; organiser 1980 / realistic 40 / combined 120; fixed delay 160 |
| `20261206_014350`–`014359`; `014402`, `032003` | 70/140/390/500/140/160/740; 2140 each | submission | 127.0.0.1 | per-stage and full-ladder dry runs; `032003` has std 470 / env 100 (env copies replaced by std) |

The files cannot tell whether the two 5 Dec sets were dry runs or interrupted runs.

| Other `runs/` file | Content (latency split) |
|---|---|
| `hil_runtime/final_threads.json` (MODEL_B gate, deploy `16690f74bcf8`, 2026-12-04T20:25:14Z) | SAFE needs p99 < 0.60 × 20 = 12 ms; fresh for 24 h with the same sha. 1 thread, REAL compute only: p50 11.41 / p99 15.45 ms, ×1.40 stock p99 21.69, verdict "over". 2 and 4 threads: "no report (SIGILL or crash)"; note "no safe thread count". Ran with `xterra_live: true` and `load_sim hw`, so viewer RIG load is inside the compute. Its prediction: REAL 15.45 + MODEL 4.5 (CAN 2.0 + motor frame 2.5) + RIG 0, Pi I/O not measured |
| `hil_farm/.brains/` lanes A, B (2 brains, 6 Dec) | Mac brains (Python 3.12.13, torch 2.15.0, policy `7b07433f99f5`, `--load-sim off`, fairness warning). "Pi time per tick" compute median/p99/max: A 0.68/4.57/33.75 ms (6734 ticks, 4 over 20 ms), B 0.78/6.16/47.42 (4035, 7). Merged, as quoted in `HIL_FULL_PIPELINE_AUDIT.md` §4: `applied mean 5.8 ms = REAL 1.3 (compute 1.2 + Pi I/O 0.1) + MODEL 4.5 + RIG 0.0`, FAIL 1/7 |
| `hil_farm/.brains/` lane C (3 brains, 6 Dec 00:32) | compute 1.68/16.54/218.22 (2985 ticks, 14 over), wake-up p99 9.00. Merged (audit §4): `9.7 = REAL 5.2 (3.7 + 1.5) + MODEL 4.5 (CAN 2.0 + motor frame 2.5) + RIG 0.0`, RIG p99 16–61 ms not applied, 57–284 slow ticks per run |

The merged reports themselves are not in the workspace. In the farm runs, "REAL" is Mac brain time, which is RIG for
the robot, and with 3 brains the starved brain's time was applied, so RIG reached the simulated robot. These
rehearsals test sharding, ports, merge and exit codes, never the policy.

## 7. Real Pi results: RARL MODEL_A / MODEL_B ladder bench (5 Dec)

The source is `_whatsapp_xterra_extract/hil_bench_results/`, identical to `ops_kit/runs/dhav_hy_rarl/`.

| Item | Value |
|---|---|
| Policies | `policies/dhav_hy_rarl/MODEL_A/final.pt` (`18a6666aa28e`) and MODEL_B (`1eab865abf86`), deploy `16690f74bcf8`. MODEL_B on disk is now `0ed053695381`; only the noyaw run used it |
| Rig settings | Pi 10.42.0.2, `--delay-from pi`, sim clock, bus 2.0 ms, act_lag 0, threads 1; realism off, `--load-sim off`, `--gate off` |
| Jobs | One per case at seed 0, old 250-case ladder; profile organiser, except stage 6 (hard 12, delay_x 12, realistic 4, neutral 4; now stress or removed) |
| Health | 508 timing JSONs, all valid; Pi max temperature 63.3 °C |
| Timeline (`bench_both.log`, IST) | MODEL_A 02:37–03:53 (stages 4–5 NO_REPORT); MODEL_B 03:54–06:21; `bench_A_45` reran A stages 4–5, 06:30–07:41 |

The latency columns come from each stage's `report.md`. Every report says RIG (Ethernet + Mac) was measured and not
applied, RIG reached the robot "no", dropped ticks 0, and all slow ticks were Pi compute (rig 0).

| Stage | A pass (jobs) | A: applied mean (ms); RIG p99; slow | B pass | B: applied mean; RIG p99; slow |
|---|---|---|---|---|
| 1 smoke | FAIL 1/8 (8) | 12.6 = REAL 8.2 (7.9+0.3) + MODEL 4.4 (2.0+2.4); 1.3; 7 | FAIL 1/8 | 12.6 = REAL 8.2 (8.0+0.3) + MODEL 4.4; 1.4; 7 |
| 2 core | FAIL 2/10 (15) | 12.2 = REAL 7.7 (7.4+0.2) + MODEL 4.5 (2.0+2.5); 1.8; 34 | FAIL 1/10 | 12.0 = REAL 7.5 (7.2+0.2) + MODEL 4.5; 1.8; 20 |
| 3 command | FAIL 27/39 (39) | 13.1 = REAL 8.6 (8.3+0.3) + MODEL 4.5; 1.2; 43 | FAIL 27/39 | 13.1 = REAL 8.5 (8.3+0.3) + MODEL 4.5; 1.3; 43 |
| 4 plant | **PASS 58/62** (63; 0.935) | 12.5 = REAL 7.8 (7.6+0.2) + MODEL 4.6 (2.0+2.6); 5.0; 26 | **PASS 58/62** | 12.5 = REAL 8.1 (7.8+0.3) + MODEL 4.4; 2.0; 30 |
| 5 tracks | FAIL 0/15 (15) | 12.0 = REAL 7.5 (7.2+0.3) + MODEL 4.6 (2.0+2.6); 6.7; 34 | FAIL 0/15 | 11.9 = REAL 7.4 (7.1+0.4) + MODEL 4.5; 2.1; 85 |
| 6 gate6 | FAIL 11/32 (32) | 14.4 = REAL 9.0 (8.7+0.3) + MODEL 5.4 (2.0+3.4); 1.2; 63 | FAIL 14/32 | 13.5 = REAL 9.3 (8.7+0.6) + MODEL 4.2 (2.0+2.2); 1.4; 49 |
| 7 organiser | FAIL 58/77 (78; 0.753) | 13.0 = REAL 8.4 (8.0+0.4) + MODEL 4.6 (2.0+2.6); 1.1; 46 | FAIL 49/77 (0.636) | 13.3 = REAL 8.7 (8.2+0.5) + MODEL 4.7 (2.0+2.7); 4.9; 53 |
| 1 noyaw (`0ed05369`) | — | — | FAIL 1/8 | 12.9 = REAL 8.5 (8.3+0.2) + MODEL 4.4 (2.0+2.4); 4.8; 4 |

Totals: MODEL_A 157/243 scored (250 jobs); MODEL_B 150/243 (250 jobs, plus 8 noyaw). All 30 stage-5 failures are
`bench_fail;self_collision`. Stage 7 failures: MODEL_A 11 FALL and 8 SELF-CONTACT; MODEL_B 19 SELF-CONTACT and
9 FALL. Stage 4's PASS includes cases that are now stress (payload 15/20 kg, push 300 N, μ 0.1/0.2).

Over-20 ms ticks (sum of per-run `over_budget_ticks`, `report.json`): MODEL_A 11,062 of 192,512 = Pi compute 7,290
+ Pi I/O 822 + MODEL 2,950 + RIG 0 (stage 2 has 5,210; its run `temple_1` 2,504 = compute 2,500 + I/O 4). MODEL_B
10,564 of 192,599 = compute 5,320 + I/O 2,129 + MODEL 3,115 + RIG 0. MODEL is the motor-frame wait (stages 2, 4, 6).

The reports' RIG figure covers only Ethernet + Mac, and misses four things:

1. **A second brain shared the Pi.** `bench_B_noyaw.log` (07:05:34–07:14:52) started a second brain (cpu 1,
   :47012/:47013) while MODEL_A's rerun brain was live on :47010 ("existing onboard pids: 17147"). The noyaw run, the
   last ~3 min of A stage 4 and the first ~6 min of A stage 5 shared the board. That RIG load sits inside REAL
   compute and reached the simulated robot, so those runs understate the policies and need a rerun.
2. **`--load-sim off`.** The robot's CAN/IMU/RC load was absent, so REAL compute is optimistic (not RIG).
3. **Raw 1800 MHz `+cu132` timing.** The ×1.40 stock factor was not applied.
4. **xterra-live and the gate.** xterra-live was frozen with SIGSTOP during the benches, but it ran during both
   threads sweeps: MODEL_A p50 11.22 / p99 15.17 ms, stock 21.30, "over" (the Pi-side copy is stamped 2026-10-12
   because the Pi clock was wrong). `--gate off` bypassed the gate.

## 8. HIL outputs outside the listed paths (`ops_kit/runs/`)

**3 Dec acceptance (`hil_finish_hw/`).** Checks: hold5, inject, link_dead, refuse_inject, timing90, bench_stairs.
`timing90.log` ran `hold_5` on track 6 for 90 s (organiser seed 0, Pi 10.42.0.2, policy `30d4af60de99` with
`dark/submission/deploy.yaml` `16690f74`; today's submission file is `43eb9758ef52`). 4,372 ticks at a real-time
factor of 0.63. The `[hil] latency` block (median / p99 / max):

```
applied 20.00 / 23.50 / 33.50, mean 20.26 = REAL 15.78 (compute 15.33/18.10/28.62 + Pi I/O 0.39/0.63/1.70)
  + MODEL 4.48 (CAN 2.00 + act-lag 0 + motor frame 2.47/4.95/5.00) + RIG 0.00
RIG Ethernet + Mac 0.94 / 1.62 / 78.86: measured, not applied. Sensor age 3.6 ± 2.0 (MODEL, before the Pi).
Slow 29 (Pi compute 29). Over 20 ms: 2183 (Pi compute 174, Pi I/O 9, robot model 2000). Dropped 0.
```

The tool says no RIG reached the simulated robot; whether the viewer ran on the Pi is not recorded. Compute p99 18.1
ms is the chat's "3 Dec hold". The run self-collided (60 contacts, RR_calf/RR_hip, from 5.1 s) and ended at x 296.4
of 300 m.

**4 Dec finalists (`finalists_20261204/`, 522 files, 69 MB; summarised in D05 §7.7).** `s2r_hil.py bench --suite
full --profiles organiser --seeds 0,1,2,3,4` ran 23 cases × 5 seeds for A `candidate_A_v30_ppo_it030` and B
`candidate_B_v27_r1` (`9912f2083044`).

| Item | A | B |
|---|---|---|
| Pass (rolls excluded); official markdown | **31/105**; 19/115 (41 runs lost to a Pi reboot, redone, scored from step logs) | **27/105**; 29/115 |
| `dash100`; `dash100_steer` | 0/5; 1/5 (25.56 s) | 0/5; 1/5 (26.90 s) |
| `ramp25_stand`, `ramp25_hold` | 0/5 each, falls after ~1.5 s | 0/5 each, falls after ~1.1 s |
| Falls / self-collision runs | 25 / 12 | 18 / 5 |
| Seed-0 dash latency | `12.3 = REAL 7.8 (compute ~7.4 + I/O ~0.4) + MODEL 4.4 + RIG 0.0`; RIG p99 ~1.6 | `12.3 = REAL 8.0 (7.6 + 0.4) + MODEL 4.4 + RIG 0.0`; RIG p99 1.5 |
| RIG reached robot | 0 of 41 redone runs | 0 of 115 ("rig-free" column); ramp runs had 1–2 over-20 ms ticks each, Pi compute or Pi I/O |
| Quiet-board REAL compute (`latency_check.txt`, daemons on, 2,000 calls) | p50 6.18 / p99 6.51 / max 6.59 ms; stock p99 9.13 (×1.40) | 6.01 / 6.32 / 6.59; stock 8.88 |

The `latency_check.txt` figures are the chat's "quiet board". The bench used the 14 N·m / 45 rad/s placeholder wheel,
not today's 34 rad/s plant, and Isaac was not run.

**2 Dec `body.py` runs (`hil/`).** They predate the latency split. `report.json` gives a lump `compute_ms` (REAL)
and `round_trip_ms` (REAL + RIG, no split available). lan-flat_cruise: compute 15.555/15.935/16.246, round trip
19.291/20.714/32.422. pi-terrain_sweep_flat: compute 20.806/28.247/31.446, round trip 74.225/139.382/151.436. No
delay mode is recorded, and the pre-split round-trip rule applied RIG, so these runs are not rig-free.

`hil_cockpit/` holds 12 sessions (3–5 Dec). `hil_runtime/V4_B1_laneA_threads.json` (D07): V4_B1 REAL compute p50
32.43 / p99 34.26 ms with xterra-live up, the closest file to the docs' "~33.4 ms per tick" (source run not found).

## 9. Conv topics: measured, assumed, missing

| Topic (conv log) | Workspace evidence |
|---|---|
| HIL on a real Pi only 2–5 Dec (p. 252) | Confirmed: body.py 2 Dec, acceptance 3 Dec, finalists 4 Dec, RARL bench 5 Dec. Everything from 6 Dec is Mac rehearsals or dry runs |
| Quiet board vs viewer (p. 252) | Quiet: p50 5.7–6.2 / p99 6.3–7.8 ms (`latency_check.txt` + knowledge-file anchors 5.853/7.173 and 5.719/7.824). With xterra-live: MODEL_A 11.22/15.17. The difference is RIG load inside REAL; only REAL with the viewer frozen or absent judges a policy |
| 3 Dec hold; 4 Dec finalists | §8. Both exist as files, and both fail (self-collision; dash and ramp 0) |
| 2501-job ladder; 30-min soak | Plans. No full ladder ran on a Pi (5 Dec was 250 one-seed jobs per model), the 2141-job ladder exists only as job specs, and a 90 s hold stood in for the soak (knowledge file lines 95–96) |
| "Pi unreachable, estimate only" | Chat 21 Nov (p. 228) and 22 Nov (p. 236): ssh to `xterra.local` failed, so an M4-based estimate of 2.7–4.3 ms mean was used. Knowledge file line 893 calls it stale; line 895 calls the model card's "~3–5 ms on Pi 4" unsupported |
| Still missing (no file) | A real three-board farm run (ssh to the farm boards is refused; macOS Local Network must be granted for `python@3.12`); robot calibration of MODEL (CAN, motor frame, controller, sensor age); any run with both `--load-sim hw` and realism eval; braking and soft-ground data; the real robot's computer model |

## 10. Consequences

- Judge a policy only by Pi REAL compute with the viewer frozen or absent, `--load-sim hw` on and the ×1.40 stock
  factor stated. No 5 Dec stage meets all three.
- Rerun the MODEL_B noyaw run and MODEL_A stages 4–5 (bench_A_45) before using them: a second brain shared the Pi.
- The 5 Dec verdicts are not readiness verdicts: old ladder, one seed, realism off, gate off, pre-`1b0aba6`
  scoring, and stages 4 and 6 count cases that are now stress. The dominant failure is self-collision.
- Every recorded MODEL figure (~4.4 ms) is below the uncommitted 20 ms floor now in force. Commit or revert
  `physical_limits.py` before the next run, and fix the 2 failing tests.
- `runs/hil_bench/` is not evidence of a run; the 2141-job ladder never ran on a Pi. MODEL_B was replaced
  (`1eab865abf86` → `0ed053695381`) after its runs. Threads reports print "fastest safe" beside "over"; trust the
  verdict.

## 11. Corrections to D06 membership

| Entry | Problem | Moved to |
|---|---|---|
| `ops_kit/runs/{dhav_hy_rarl,finalists_20261204,hil,hil_cockpit,hil_finish_hw,hil_runtime}/`, `finalists_A_vs_B_report.zip`, `reports/` | HIL outputs filed under D05's `ops_kit/runs/`; `dhav_hy_rarl/` is the source of `hil_bench_results/` | Add to D06 (agrees with D05 §12) |
| `ops_kit/runs/{pi_os_budget,policy_pi_bench3}/` | Pi-only timing | D07 |
| `_whatsapp_xterra_extract/hil_bench_results/` | Byte copy of `ops_kit/runs/dhav_hy_rarl/MODEL_{A,B}`; `MODEL_A/MODEL_A/` is an older partial copy | D06 (duplicate); bundle in D17 |
| `runs/hil_runtime/final_threads.json` | Same bytes as `ops_kit/runs/dhav_hy_rarl/MODEL_B/final_threads.json` | D06 (duplicate) |
| `runs/`, `runs/hil_bench/` | Job specs only, no results | D06 (label as specs) |
| `ops_kit/hil/{envelope,hardware_limits,physical_limits,hwload}.py`; `ops_kit/hil/tests/` | Plant and derate models; test suite | D01; D16 (reference) |
| `ops_kit/docs/superpowers/{specs/2026-12-02-pi-onboard-hil-design.md, plans/2026-12-02-pi-onboard-hil.md, plans/2026-12-05-hil-plant-all-modes.md}` | HIL design records | D12 (reference) |
