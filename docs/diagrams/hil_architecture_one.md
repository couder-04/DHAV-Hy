# HIL architecture, one diagram

This note explains `diagrams/hil_architecture_one.drawio`. The drawing puts the whole hardware-in-the-loop bench on one page: the Mac is the body and the world, the Raspberry Pi 4 is the onboard computer, and they exchange the newest UDP packet. Neither side waits for the other. A scored verdict needs a real Pi.

Read the page from top to bottom.

1. Operator and campaign
2. Mac body and world, UDP wire, and Pi onboard computer
3. The 20 ms control period
4. Latency applied to the simulated robot
5. Ladder, farm, and verdict
6. Live path, suites, and modules

Physics stays on the Mac. The Pi runs the policy. The control period is 20 ms (50 Hz). The motor and sensor frame is 5 ms (200 Hz). The physics step is 0.5 ms.

## Colors and arrows

| Color | Meaning |
|---|---|
| Blue | Compute path |
| Green | Policy or verdict |
| Purple | Stored data |
| Yellow | Gate or delay |
| Red | Refuse or safety |
| Gray | Optional or screening |

Solid arrows are the live loop. Dashed arrows are gates or load.

## Operator and campaign

The operator starts from a policy: `final.pt` plus `deploy.yaml`. `hil.py` is the entry point. Its commands are list, factors, run, bench, merge, cockpit, runtime, and preflight. `hil_farm.sh` finds the boards, brings them up, starts the brains, runs the shards, and stops them.

Three checks sit beside that path:

- Runtime gate. A threads sweep marks the policy SAFE when p99 compute is under 12 ms, which is 0.60 of the 20 ms period. The report stays fresh for 24 h.
- `preflight.py` checks the handshake, the policy, the thread count, and the code SHA.
- The emulator screen (`emulate.py` / `ab_emu.py`) is a screen only. It never produces a verdict. Timing cards store compute per policy and I/O per board, and they feed that screen.

## Mac — body and world

`catalog.py` holds the 214 ladder cases across 7 stages. Factors come from `hil_factors`, `factor_sets` 1–50, and a registry of 93 factors. `job_build.py` joins a case with a factor set. Precedence is: case, then `--with`, then set / realism / profile, then Sobol, then defaults. `physical_limits.py` refuses a job the robot cannot meet.

Three worlds build the same plant:

| World | Entry | Notes |
|---|---|---|
| Drive | `s2r_hil.py` | sim2real bench tracks |
| Envsuite | `body.py` + `envworld.py` | MeasuredPlant |
| Official | `official_hil.py` | sim clock, `pi_nominal` |

MuJoCo steps physics at 0.5 ms. `pacing.py` chooses sim lock-step or wall clock. The plant is P50 legs and a 14 N·m wheel at 34 rad/s, with ground from `surfaces.py`.

Motors latch the newest targets on the 5 ms frame. Sensors come from `sensors.py`: noise, age, and HardwareIO. Radio and stick come from `rclink.py`, `mac_pad.py`, and the cockpit.

Delay apply puts REAL + MODEL on the simulated robot. RIG is subtracted by default.

`realism` is off or eval. Eval adds a 3 s settle, a command-to-motor floor of 20 ms, 2 ms actuation jitter, encoder noise of 0.012 rad, CAN skew, AHRS, and RC delay of 18 ± 6 ms.

Plant limits cover the brake mirror / plateau / brk60, kp derate outside the 0.9 soft limit, thermal derate toward 60%, self-collision as a fail, and grass rolling resistance Crr 0.116.

Viewer and logs write the steps CSV, timing JSON, latency CSV, and `report.json`.

## UDP wire v4

The wire sits between the Mac and the Pi. Packets have a 10-byte header.

| Packet | Direction | Size |
|---|---|---|
| SENSORS | Mac → Pi `:47010` | 173 B |
| RADIO | Mac → Pi `:47010` | 25 B |
| TARGETS | Pi → Mac | 102 B, plus an optional dwell / temp / pad tail |
| HANDSHAKE | both sides | 66 B: policy SHA, threads, `load_sim` |

TARGETS return to the Mac on `:47011` for lane A, `:47021` for lane B, and `:47031` for lane C.

Only the newest packet is kept. Nothing is queued, and a lost packet is not resent. Flags are sim clock (`FLAG_SIM_CLOCK=1`), tick request (`FLAG_TICK_REQ=2`), want dwell (`FLAG_WANT_DWELL=4`), and want brain (`FLAG_WANT_BRAIN=8`).

On the drawing, sensors leave the Mac for SENSORS + RADIO. The newest packet goes to `onboard.py`. The 16 targets leave `final.pt` as TARGETS, and the Mac latches them onto the motors.

## Pi 4 — onboard computer

`onboard.py` keeps its own 50 Hz clock, a 20 ms budget, and one torch thread. On aarch64 with `+cu` wheels, the thread count must stay at 1, or the process dies with SIGILL.

`controller.py` builds the observation from command, gyro, projected gravity, joints, and the last action, then keeps a history. `final.pt` scales and clips the actions into 16 targets. Legs are position targets. Wheels are velocity targets.

`hwload.py` is the cache load: motors and IMU at 200 Hz, RC at 50 Hz. Watchdogs stop replies after 0.1 s without sensors, and a missing command for 0.5 s gives `ACT_DAMP`.

The USB stick (`/dev/input/js0`) is optional and used only by the cockpit. The tick log records compute, wake, and prep, staged in `/dev/shm`. Health covers CPU temperature, frequency, and undervolt. Handshake `run_id` 0 never primes policy state.

One tick is: newest sensors, observation, history, policy, 16 targets. The sim clock steps only on `FLAG_TICK_REQ`. The wall clock free-runs at 50 Hz.

Boards A and B have 8 GB. Board C has 4 GB. Each listens on `:47010`. The farm uses bridge100 DHCP on `192.168.2.x`. One board uses `10.42.0.1` ↔ `10.42.0.2`. The fallback name is `xterra.local`.

If a reply is late, the motors hold the previous targets. A dropped tick leaves the old command in place.

## 20 ms control period

One period walks left to right:

1. Physics at 0.5 ms: ground, plant, and events.
2. Sensors: noise, HardwareIO, and age.
3. UDP out: SENSORS every 5 ms, RADIO every 20 ms.
4. Pi tick: observation, history, policy, clip.
5. UDP back: 16 targets plus dwell.
6. Apply delay: REAL + MODEL.
7. Motor frame: latch on the next 5 ms boundary.
8. Actuators: PD, drive curve, derate.
9. Score step: fall at 70°, self-contact, torque.

Actuators feed the next physics step. The sim clock waits up to 0.3 s (0.1 s for `--delay-from rtt`), and that wait is not applied to the robot. The wall clock re-anchors after a 50 ms stall and includes rig time.

## Latency applied to the simulated robot

A latency report is split into three parts. MODEL delays are assumptions until they are calibrated on the robot.

| Part | What it is | Applied? |
|---|---|---|
| REAL | Pi compute, plus wake-up and I/O from sensor packet in to reply. Measured on the Pi. The robot has this too. | Yes |
| MODEL | CAN write (`--bus-delay-ms`, default 2 ms), motor-controller cycle (`--act-lag-ms`), wait for the next 5 ms frame, fixed delay (`--delay-from fixed`), and profile sensor age (`obs_delay_ms`, default 4 ms). The command-to-motor floor is 20 ms via `physical_limits.controller_lag_ms`. | Yes |
| RIG | Ethernet hop and Mac scheduling (round trip minus Pi time), Mac physics stalls, SD-card logging or ping, wall-clock mode, replies the rig held or lost, and viewer load. | Measured, not applied |

| Mode | Delay |
|---|---|
| `--delay-from pi` | Default. `max(dwell, compute)` + bus delay + actuation lag. |
| `--delay-from fixed` | MODEL only, default 10 ms. A longer Pi compute plus bus delay still wins. |
| `--delay-from rtt` | Applies RIG: `max(round trip, compute + bus)`. If RIG reaches the simulated robot, the run understates the policy and must be rerun. |

Default `--rig-mode subtract` applies REAL + MODEL. Slow ticks, and ticks over 20 ms, are charged to the part furthest above its own median.

## Ladder, farm, and verdict

The ladder has 214 cases in 7 stages.

| Stage | Cases |
|---|---|
| 1 smoke | 7 |
| 2 core | 14 |
| 3 command | 39 |
| 4 plant | 50 |
| 5 tracks | 14 |
| 6 gate6 | 16 |
| 7 organiser | 74 |

214 cases × 10 factor sets = 2140, plus `official_min_1`, for a day plan of 2141. The rpi45 sample is 308 jobs: A 103, B 103, C 102. Batches cover sets 1–10, 11–20, 21–30, 31–40, and 41–50.

Stage-1 smoke runs once, on lane 0, before the shards. Lanes A, B, and C then run their shards in parallel:

| Lane | Shard | Mac port | Pi port |
|---|---|---|---|
| A | 0/3 | `:47011` | `:47010` |
| B | 1/3 | `:47021` | `:47010` |
| C | 2/3 | `:47031` | `:47010` |

`lanes.py` holds the lane lock, stamp, resume, and jobs-file hash. `hil.py merge` requires the same jobs hash, policy, code, and rig. A local rehearsal uses a Mac brain and checks sharding only.

A run passes when the scorer passes, the run is `hil_valid`, there is no self-collision, and torque dwell did not fail. A stage passes when the fixed-run rate is at least 0.9, and the Wilson lower bound is at least 0.8 when random N is at least 16.

RERUN NEEDED covers an unresolved rig fault, an ERROR, too many exclusions, or RIG reaching the robot. These are never counted as FAIL: harness ERROR, a rig fault retried up to 2 times, a handshake or source mismatch, and injected delay.

Exit codes: 0 PASS or not scored, 1 FAIL, 2 usage, 3 RERUN NEEDED. Stairs and drops are reported and stay outside the pass rate.

## Live path, suites, and modules

The cockpit is `hil.py cockpit` under `mjpython`, then `cockpit.py`, then the viewer. The Xbox pad is on the Pi, or `mac_pad` on the Mac. Session logs go under `runs/hil_cockpit`. The cockpit uses the wall clock and is not a scored run.

Suites: drive stages 1–7, everything (222), es (157) / es-quick (15), ob-quick (20), ob-realistic (25), ob-edges (25). Stress runs only with `--allow-stress`.

Modules on the page:

- Entry: `hil.py`, `s2r_hil.py`, `official_hil.py`, `body.py`, `onboard.py`, `cockpit.py`, `hil_farm.sh`.
- Cases: `catalog`, `hil_factors`, `factor_sets`, `factor_registry`, `job_build`, `randomize`, `gates`.
- Timing and worlds: `pacing`, `runtime`, `sensors`, `envworld`, `wire`, `realism`, `controller`, `surfaces`, `rclink`, `world_events`, `rz_adapter`, `mac_pad`, `session_log`.
- Plant: `envelope`, `physical_limits`, `hardware_limits`, `hwload`, `organizer_parity`.
- Farm: `lanes`, `preflight`, `scoring`, `emulate`, `ab_emu`.

The six-page version of the same architecture is `diagrams/hil_architecture_full.drawio`.
