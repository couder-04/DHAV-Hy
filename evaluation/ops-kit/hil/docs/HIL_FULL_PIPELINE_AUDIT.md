# HIL full pipeline audit (5–6 Dec 2026)

What this covers: every link a policy passes through on the rig, in all three worlds (`drive`, `envsuite`,
`official`) and all seven stages, checked against the measured robot. Each row has one verdict:

- **matches**: the code does what the real robot does, and a test or a closed-loop run shows it.
- **assumption**: a number the rig cannot measure. It is a MODEL value until someone measures it on the robot.
- **opt-in**: off by default, only runs when asked for by name, and the report says so.
- **gap**: still wrong or still unchecked. The row says where.

Rule used throughout: a finding was fixed in the same session it was found, with a test. Nothing here is a
"to do later" unless the row says **gap**.

```
Mac  s2r_hil.py / body.py / official_hil.py        Pi  onboard.py
     world, sensors, command        --47010-->         observation, policy, 16 targets
     newest targets                 <--47011--
hil.py bench builds the jobs, scoring.py scores each run, hil.py merge joins the lanes of a farm
```

## 1. What was wrong, and what was done

Found in this audit. "Before" is what a bench run did until 5 Dec.

| # | Finding | Before | Now | Checked by |
|---|---|---|---|---|
| 1 | Drive-world wheels | no-load speed from the 45 rad/s `deploy.yaml` placeholder | measured 34 rad/s, absolute (33-35 allowed), not scaled by voltage | `test_envelope.py` |
| 2 | envsuite motor | linear DC law from `deploy.yaml` | measured P50 legs + 14 N.m / 34 rad/s wheel (`envsuite/plant.py`, suite v1.2.3) | `sim2real-bench/tests/test_plant.py` |
| 3 | Bundle `s2r_bench` wheels | 45 rad/s unless the profile said otherwise | 34 rad/s by default | `s2r_bench/test_plant.py` |
| 4 | envsuite scoring | every envsuite run scored FAIL: the scorer read a key the report never had | the suite's own pass rule (`envworld.summary()["pass"]`) | `test_scoring.py` |
| 5 | Official backend | never ran from `hil.py bench`: an import error, scored as a policy FAIL | runs; a run the harness cannot finish is an ERROR | `test_official_hil.py`, closed loop |
| 6 | Official backend plant | ran the `deploy.yaml` DC law when a case named no motor keys | always the package's `HardwareActuator` | `test_official_hil.py` |
| 7 | Official backend summary | creep, speed and yaw ratios hard-coded; wrong fall rule; no battery sag | the package's own summary and grading, same numbers as the package | `scripts/official_parity.py` (7 scenarios agree) |
| 8 | Slopes, all three worlds | the Pi was sent a level IMU on a slope, and the body was pitched level to gravity and dropped | the floor is the slope, the body stands on it, the IMU reads the slope (`sensors.imu_quat`) | `test_sensors.py`, `test_official_hil.py` |
| 9 | Harness errors | counted as policy failures | void, like a rig fault: out of every rate, verdict RERUN NEEDED | `test_scoring.py` |
| 10 | `MUJOCO_GL=egl` leak | importing the package broke every later subprocess on macOS ("link dead") | environment restored after the import | `test_official_hil.py` |
| 11 | Wall-clock official mode | unpaced: rig time in the applied delay | refused; the official world is sim clock only | `test_official_hil.py` |
| 12 | Self-collision label | any failed check was reported as a self-collision | only the self-collision record counts | `test_scoring.py` |
| 13 | Robot mass in the score | 32.9 kg: the 10 kg payload box counted while switched off | the mass the robot had during the run (22.0-22.9 kg bare) | `test_scoring.py`, `test_hil_cli.py` |
| 14 | Torque-dwell rule | documented as part of `pass`, never ran in a bench (only computed when logging) | runs every control step in all three worlds | `test_scoring.py`, closed loop |
| 15 | Torque-dwell arithmetic | torque over the limit on the driving side: a wheel coasting at its no-load speed read 100 % | torque over the larger limit at that speed (`gate_score.py`'s rule) | `test_world_events.py` |
| 16 | Standstill on a ramp (`std/ramp25_stand`) | "never below 0.0 m/s for 1.5 s": 1 mm/s backwards failed, rolling forward passed | distance crept within 0.25 m (the organisers' standstill limit) | `test_scoring.py` |
| 17 | Grip on a slope | surface patches and single wheels below tan(slope), where nothing can stand | no ground or wheel patch below 1.3 x tan(slope) on a sloped world | `test_world_events.py`, closed loop |
| 18 | Smoke gate | a no-op; exit code 0 whatever happened | runs `stage1_smoke` first; exit code is the verdict (0 PASS, 1 FAIL, 3 RERUN, 2 usage) | `test_hil_cli.py` |
| 19 | `--batch`, `--set` | accepted, changed nothing | each job carries its factor set; the plan reaches the physics | `test_hil_cli.py`, `test_hil_factors_part_b.py` |
| 20 | g6 action delay | `model_fixed_delay_ms` read by nobody | becomes the MODEL fixed delay of the run | `test_hil_cli.py` |
| 21 | `load_sim` handshake | a string compare that refused good runs | compared as "is the onboard load running" | `test_wire.py` |
| 22 | Bare envsuite env id | ran one trial of several | every trial is its own case | `test_catalog.py` |
| 23 | Farm merge | two lanes of three could report PASS | refused; `--partial` merges as RERUN NEEDED and says which lanes are missing | `test_hil_cli.py` |
| 24 | Farm script | lanes shared ports; wrong timing hint; no merged verdict | one port pair per lane, local lanes for rehearsal, merged verdict and exit code | farm rehearsal, 3 lanes |
| 25 | Farm brains | waited a fixed 2-3 s for a brain to load its policy, then gave up on the rest; `run` started anyway and two lanes of three came back void | waits until the brain says it is listening (up to 60 s), starts every lane, and `run` stops with exit 2 when a lane has no brain | farm rehearsal: `run` without brains exits 2 |
| 26 | Farm ssh | `pkill -f onboard.py` over ssh also matches the shell that carries the command | matched as `[o]nboard.py` | read; not run on a board yet (no ssh into the two boards) |

Found 6 Dec, after the farm went to two boards:

| # | Finding | Before | Now | Checked by |
|---|---|---|---|---|
| 27 | Stage 3 after `sim2real_bench` gained the stick sweep | `bench_std.py` got the 24 `ev_*` and the 2 diag holds; the catalog removed the `env/` copies as duplicates, and stage 3, which names the `env/` ids, fell from 39 to 13 (ladder 188, `catalog.py check` failed) | a stage runs the kept copy of a removed duplicate (`catalog._kept_twin`); `evsweep` / `diag` follow it. Ladder 214 again, the same 2140 jobs and 736.8 min | new `test_catalog_stages.py` test, `catalog.py check` |
| 28 | Mass in the drive world's log (`sim2real_bench` and bundle `drive_world_s2r.py`) | `body_subtreemass`, which counts the compiled-in 10 kg payload box even when it is off: 32.9 kg | the sum of the robot's `body_mass` during the run: 22.018 kg bare | standalone run, npz `mass` |
| 29 | `sim2real_bench` standalone runs | its sim2real profiles drove the motors with `deploy.yaml`'s linear law (45 rad/s wheel); only HIL had the measured plant | P50 legs + 14 N.m / 34 rad/s wheel on every sim2real profile (`s2r_plant.py`, `--plant` / `S2R_PLANT`, default `p50`). Profile off keeps the organisers' arithmetic as a parity mode. HIL is unchanged (it runs its own plant) | `test_s2r_plant.py`; V3 at a 5 m/s command: wheel peak 30.9 rad/s (p50) against 35.5 (legacy) |
| 30 | Reaching the boards | Cursor's shell gets "No route to host" (macOS Local Network); lane defaults pointed at 10.42.0.2-4, which no board has now | `scripts/lrun.sh` runs a command as a launchd job (not blocked) and passes its output and exit code back; `hil_farm.sh find` lists the boards; two lanes default to 192.168.2.12 / .13; `mac_setup_pi.sh <ip> <user> <alias>` makes `xterra-pi-a` / `-b` | `lrun.sh`: exit codes pass through; `find` printed both boards |
| 31 | Test harness | `local_pi` waited a fixed 2 s for its brain, so a busy Mac lost the first sensor packets and the bit-for-bit track test failed in a full run; that test's reference log predates the two self-contact columns; `HIL_SETUP.md` said the exit code is always 0 | the fixture waits until the brain says it is listening (up to 60 s); the test compares the 62 physics columns bit for bit and requires the self-contact columns to be zero; the doc gives the verdict exit codes | full `ops_kit/hil/tests`: 310 passed |

Finding 14 changes verdicts: a run that passed its scorer but held a joint above 80 % of its torque for more
than 0.1 s now fails in the drive world and the envsuite. `pass_std2` in each row keeps the scorer's verdict
without that rule, so the two can be compared. In the official world the rule is measured and shown, not applied:
that mode's verdict is the organisers' package's, and the package has no torque rule.

## 2. Unrealistic and purely mathematical cases

`physical_limits.py` holds the limits (`hil.py list --limits` prints them with their sources). A case or a
factor value outside them is a **stress** run: it loads only with `--allow-stress`, and its report says
"STRESS / DIAGNOSTIC, not a readiness verdict".

| Kind | Count | What happened to it |
|---|---|---|
| Removed: ideal worlds and second copies of another case | 48 | gone from the catalog (`hil.py list --removed` names each with its reason); 26 are the `env/` stick-sweep and diag copies of `std/` cases, and stage 3 runs the `std/` ones |
| Stress: outside what the robot can meet | 64 | suites `stress` (55) and `ob-stress` (9) only |
| Unscored: stairs and drops | 31 | run and reported, in no pass rate |
| Scored | drive ladder 214, envsuite 157, official 25 | every scored suite holds only these |

Why the 64 are stress: s2r profiles `hard` (12) and `delay_x` (12); the official hardware filter (9); slippery
tracks and floors below mu 0.30 (10); payload 15-20 kg or 20 cm high (7); pushes above 250 N or 25 N.s (4);
simulated delay 40-60 ms (3); side slope 15 deg, kp x0.6, obstacle 15 cm, drops 20 cm and 2 m, gusts, mixed
soft ground (7).

Checks that stop a mathematical case from being scored:

- a job is built only if its case, its s2r profile and its resolved factors are inside the limits (`_job_checks`);
- the MODEL delay checked is the sum the run applies: CAN write + controller lag + sensor age (+ fixed delay);
- profiles `off` and `neutral` are "ideal" (no delay spread, no noise, no parameter error) and never give a verdict;
- `sim_timestep` and `solver_iterations` are simulator settings and are refused as robot factors;
- a factor the world does not model is listed under `not_applied` in the job file, not silently dropped;
- on a slope the floor cannot be slicker than a slope can be (finding 17);
- a standstill is judged by distance, not by the sign of a speed (finding 16);
- the torque rule divides by the motor's size at that speed, not by a number that goes to zero (finding 15).

Left as they are, on purpose:

- Commands of 5, 7 and 11 m/s against a rolling ceiling of 34 rad/s x 0.086 m = 2.92 m/s. These are the
  organisers' commands. Above the ceiling the wheel law brakes (back-EMF), so more speed has to come from the
  legs. All three worlds use the same wheel law.
- `std/ev_*` (the stick sweep, 24 cases) is scored on survival only: no fall. It does not check tracking.
- The organiser profile adds a 250 N push to plain hold cases. That is the organisers' event schedule.

## 3. Link by link

| Link | Where | What "correct" means | Verdict |
|---|---|---|---|
| Official bench plant | `official_bench_package/official_contract.py` `HardwareActuator` | P50 legs, wheel no-load from `wheel_wmax`, default 34 | matches |
| Drive-world legs | `envelope.py` `apply_drive`, default `p50` | measured P50 curve, x2 gear on the calf | matches |
| Drive-world wheels | `envelope.py` `apply_wheel`, `WheelNoLoad` | 14 N.m stall, 34 rad/s absolute; same clip as the package | matches |
| Drive-world brake | `envelope.py`, default `mirror` | braking follows the drive curve | assumption: the braking side was never measured. `plateau`, `brk60` are opt-in |
| envsuite motor | `sim2real-bench/envsuite/plant.py` `MeasuredPlant` | P50 legs, wheel 34; `deploy.yaml` actuator block ignored | matches (suite v1.2.3) |
| Bundle s2r wheels | `s2r_bench/s2r.py` | wheel no-load 34 by default | matches |
| Legacy plant | `--drive-model official`, `--wheel-model legacy` | old linear law, named `legacy` in the report | opt-in |
| Organizer parity table | `organizer_parity.py` `WHEEL_NO_LOAD = 45` | records their published constant; no scored path uses it as the motor | matches |
| `deploy.yaml` | `policy/deploy.yaml` | the policy's file, checksummed; not the plant | matches, unchanged |
| Supply voltage, motor strength | `envelope.py`, `hil_factors.py` | scale torque only, never the wheel no-load speed | matches |
| Observation | `controller.py` | sizes and history layout from the policy's own `deploy.yaml` (`resolve_history_layout`) | matches (`test_controller.py`) |
| Gravity the policy sees | `controller.py:168`, `sensors.imu_quat` | derived on the Pi from the quaternion it is sent; on a slope that quaternion carries the slope | matches |
| Onboard safety | `onboard.py` `SENSOR_TIMEOUT = 0.1`, `RADIO_TIMEOUT = 0.5` | no sensors for 0.1 s: send nothing. No command for 0.5 s: command 0 0 0 | matches (`test_onboard_loop.py`) |
| Torch threads | `controller.py`, `runtime.py` | default 1; aarch64 `+cu*` at 2 or more threads is refused | matches |
| Pi timing path | `rpi4/latency_check.py`, `hil.py runtime pi` | writes `<stem>_threads.json`; the farm copies one per board | matches on a Pi deployed from `b422e2f` or later |
| Tick budget | `pacing.py`, report "slow ticks" | 20 ms tick; a slower policy is the policy's result | matches. The Pi's time is REAL |
| CAN write, motor frame | `--bus-delay-ms 2`, 5 ms motor frame | applied to every target | assumption: MODEL, not measured on the robot |
| Controller lag, sensor age | `--act-lag-ms`, `obs_delay_ms` | applied when the profile or factor asks | assumption: MODEL |
| Case timing keys | case `cmd_delay_ms`, `obs_delay_ms`, `drop_p`, `loop_rate` | replaced on the rig by REAL Pi time + the MODEL link; listed in `timing_notes` | matches |
| Latency split | `pacing.latency_breakdown`, every report | REAL + MODEL + RIG, and whether RIG reached the robot | matches (`test_latency_breakdown.py`) |
| Sim clock | `SimClockDriver`, `--clock sim` | Ethernet and Mac stalls never enter the applied delay | matches. `--clock wall` is opt-in and marked not rig-free |
| Command source | `body.py`, `s2r_hil.py` | a radio / stick mismatch makes the run invalid | matches |
| Handshake | `wire.check_execution` | policy hash, threads, onboard load must be the job's | matches (`test_wire.py`) |
| Sensor profiles | `sensors.py` | `standard` default; profiles change noise only, not the plant | matches (`test_sensors.py`) |
| Slope | `organizer_parity.apply_slope_gravity`, `sensors.imu_quat` | tilted gravity over the floor, body on the floor, IMU reads the slope, fall tilt from gravity | matches in all three worlds |
| Surfaces | `surfaces.py` | grass 0.55-0.80, marble 0.30-0.45; wet marble is stress | matches |
| Soft ground (`terra`) | `sim2real_bench` terra parameters | sinkage and drag of sand and mud | assumption: the parameters were chosen, not measured |
| Payload, push | `world_events.py`, `physical_limits.py` | up to 10 kg within 7 cm / 14 cm; up to 250 N for 0.1 s | matches |
| Scoring, drive | `scoring.py` + `bench_std`, `gate_s2r`, `battery`, `om` | scorer verdict, HIL validity, self-collision, torque rule; rig faults and errors void | matches |
| Scoring, envsuite | `scoring.py` + `envworld.summary()` | the suite's pass rule, self-collision, torque rule | matches |
| Scoring, official | `official_hil.py` + `rollout_engine._grade_rollout` | the package's verdict, unchanged | matches (`scripts/official_parity.py`) |
| Verdict | `scoring.verdict`, `hil.py` | fixed pass rate, Wilson bound on random episodes, rig-fault budget; exit code is the verdict | matches |
| Stages | `hil.py list` | 7 / 14 / 39 / 50 / 14 / 16 / 74 = 214 on the ladder, each with its factor batch | matches (`test_catalog_stages.py`) |
| Factor sets | `factor_sets.py`, `job_build.py` | 50 sets, all inside the limits; 214 x 10 = 2140 ladder jobs, 0 stress | matches |
| Farm | `hil_farm.sh`, `hil.py bench --shard`, `hil.py merge` | disjoint lanes, one merged verdict, refuses a missing lane | matches (2 and 3 local lanes). **gap**: not yet run on the two boards; both refuse the Mac's ssh keys until `mac_setup_pi.sh` is run with the board user's password |
| Mac to Pi | UDP to the Pi's address | the Python that runs the bench may use the local network | **gap** from an app's shell: macOS denies it Local Network access. Terminal.app with `python@3.12` granted, or `scripts/lrun.sh` (finding 30), reaches the boards. A run started without access is a rig fault, not a result |
| In-process benches | `sim2real_bench/`, bundle `s2r_bench/s2r_rollout.py` | geometric ramps; gravity stays world-down; the body quaternion is the IMU | matches (`sim2real_bench/test_s2r_slope_imu.py`): a body on a 15 deg ramp reads 15 deg, and these files never assign `opt.gravity`. The rig's `imu_quat` correction is for tilted-gravity slopes and is not applied here. Logged mass and the standalone plant are findings 28 and 29. `--profile off` is the organisers' ideal world, kept as a parity mode |

## 4. Latency seen while checking

Every number below is a **rehearsal with the brain running on this Mac**, not on a Pi. REAL here is the Mac's
compute time and is not the robot's. On the Pi 4 the same policy takes about 33.4 ms per tick (measured
separately on the board).

```
drive, stage1_smoke, 7 runs:  applied mean 5.3 ms = REAL 0.8 (compute 0.8 + Pi I/O 0.1) + MODEL 4.5 + RIG 0.0
drive, 25 deg ramp, 2 runs:   applied mean 7.3 ms = REAL 2.9 (compute 2.8 + Pi I/O 0.1) + MODEL 4.4 (CAN 2.0 + motor frame 2.4) + RIG 0.0
envsuite, 3 runs:             applied mean 5.6 ms = REAL 2.6 (compute 2.5 + Pi I/O 0.1) + MODEL 3.1 + RIG 0.0
official, 3 runs:             applied mean 5.2 ms = REAL 1.3 (compute 1.2 + Pi I/O 0.1) + MODEL 3.9 + RIG 0.0
RIG (loopback + Mac) p99 0.6-2.2 ms: measured, not applied. RIG reached the robot: no. Dropped ticks: 0.
```

The three-lane farm rehearsal (three brains and three worlds on this one Mac, `stage1_smoke`, split 3 / 2 / 2):

```
all 7 runs:  applied mean 9.7 ms = REAL 5.2 (compute 3.7 + Pi I/O 1.5) + MODEL 4.5 (CAN 2.0 + motor frame 2.5) + RIG 0.0
lane 0/3:    applied mean 10.8 ms = REAL 6.3 (compute 4.1 + Pi I/O 2.1) + MODEL 4.5 + RIG 0.0
lane 1/3:    applied mean 8.9 ms = REAL 4.3 (compute 3.4 + Pi I/O 0.9) + MODEL 4.6 + RIG 0.0
lane 2/3:    applied mean 9.0 ms = REAL 4.5 (compute 3.4 + Pi I/O 1.1) + MODEL 4.5 + RIG 0.0
RIG (loopback + Mac) p99 16-61 ms: measured, not applied. RIG reached the robot: no. Dropped ticks: 0.
Slow ticks 57-284 per run, all counted as brain compute.
```

The two-lane rehearsal (two brains and two worlds, `stage1_smoke`, split 4 / 3, 6 Dec):

```
all 7 runs:  applied mean 5.8 ms = REAL 1.3 (compute 1.2 + Pi I/O 0.1) + MODEL 4.5 + RIG 0.0
lane 0/2:    applied mean 5.6 ms = REAL 1.1 (compute 1.0 + Pi I/O 0.1) + MODEL 4.5 + RIG 0.0
lane 1/2:    applied mean 6.1 ms = REAL 1.6 (compute 1.5 + Pi I/O 0.1) + MODEL 4.5 + RIG 0.0
per run MODEL 4.4-4.5 (CAN 2.0 + motor frame 2.4-2.5); RIG (loopback + Mac) p99 0.8-2.5 ms: measured, not applied.
RIG reached the robot: no. Dropped ticks: 0. Slow ticks 7-46 per run, all brain compute (rig 0).
merged verdict FAIL (exit 1), 1 of 7 passed: the same as a single brain.
```

With three lanes, the slow ticks are the six processes sharing this Mac's cores: the brain is starved, and because the brain's
own time is REAL, it does reach the simulated robot. On the real farm each brain has its own board, so this does
not happen there. It is why a rehearsal's pass rate (0 of 7 here) is not a result about the policy: the
rehearsal checks sharding, ports, the merge and the exit code, and nothing else.

MODEL (CAN write 2 ms, motor frame, controller lag, sensor age) is assumed robot hardware until it is
calibrated on the robot.

## 5. How to re-check

```bash
cd ops_kit/hil
PY=../../.mujoco-venv/bin/python
$PY hil.py list                      # suites and counts
$PY hil.py list --removed            # the 48 removed cases, with reasons
$PY hil.py list --limits             # the physical limits and where each comes from
../../.mujoco-venv/bin/pytest tests -q
$PY scripts/official_parity.py --policy <final.pt> --pi <pi> --world '{"slope_deg": 10}'   # rig vs package
```

Farm rehearsal without boards (two brains on this Mac):

```bash
export LANES="A:127.0.0.1:47111:47110 B:127.0.0.1:47121:47120" GATE=off
bash hil_farm.sh brains <policy> && bash hil_farm.sh run <policy> stage1_smoke 0 none; bash hil_farm.sh stop
unset LANES GATE
# <policy> is relative to the xTerra folder. A rehearsal checks the farm; its timing is this Mac's, not a Pi's.
```

## 6. Out of this audit

- Training ranges and the shipped policy are not part of the test rig.
- The Pi compute time of the current policy (33.4 ms against a 20 ms tick) is a result about the policy.
