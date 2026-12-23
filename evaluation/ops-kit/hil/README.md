# Pi as the robot's onboard computer (real-time hardware-in-the-loop)

> Start here if you are scoring a policy: [docs/HIL_USER_HANDBOOK.md](docs/HIL_USER_HANDBOOK.md).
> Three-Pi 45-minute sample (`rpi45`): [docs/THREE_PI_MANUAL.md](docs/THREE_PI_MANUAL.md).
> Everything in one place — rig, the Pi farm (two boards today), every mode, all seven stages, all 50 factor sets, the metric
> shortlisting and every sim2real assumption: [docs/HIL_MASTER.md](docs/HIL_MASTER.md).
> Benches, suites, the Pi farm and exit codes: [HIL_CMDS.md](HIL_CMDS.md). What was checked against the
> real robot on 5 Dec 2026, link by link, and what stays an assumption:
> [docs/HIL_FULL_PIPELINE_AUDIT.md](docs/HIL_FULL_PIPELINE_AUDIT.md).

The Raspberry Pi does **only what the xTerra robot's onboard computer does**: every 20 ms, on its own clock, it
takes the newest sensor readings, builds the observation, runs the policy and sends 16 motor targets. The Mac is the
robot's body and world: real-time physics of a **sim2real-bench** environment, the motors, the sensors (with the
policy's training noise), the pilot's command and the viewer. Neither waits for the other.

```
MAC  body.py                                          PI  onboard.py
sim2real-bench world, physics in real time             50 Hz, own clock, never waits
  every 5 ms: noisy SENSORS ─────── UDP :47010 ──────►   newest sensors → obs + history → final.pt
  applies the NEWEST targets ◄───── UDP :47011 ───────   → 16 targets (scaled, offset, clipped)
  every 20 ms: the scenario's command as the "radio" ─►   (or a USB stick plugged into the Pi)
MuJoCo window, timing report
```

| file | runs on | what |
|---|---|---|
| `onboard.py` | Pi | the onboard loop; safety: no sensors 0.1 s → stops sending, no command 0.5 s → repo stance pose (`ACT_DAMP`), `run_id=0` handshake never primes policy state |
| `controller.py` | Pi | one tick: raw sensors → observation → policy → targets (`reset_policy_state=False` by default, matching real hardware & `DARK_ORG_RESET=0`) |
| `hwload.py` | Pi | the robot's other onboard daemons (200 Hz motor + IMU, 50 Hz RC) running next to the policy, so `compute_ms` includes their L2 cache contention |
| `body.py` | Mac | physics, delayed 200 Hz sensors (`--obs-delay-ms 4`), 200 Hz motor-loop target latch (`--bus-delay-ms 2`), radio, viewer, report |
| `pacing.py` | both | `PaceClock` (lag re-anchor), `SimClockDriver` (sim-clock HIL + 200 Hz motor-loop latch + `loop_jitter_ms` + additive `pipeline_ms`; delay timed on the Pi by default, `--delay-from`), `LinkMonitor` (opt-in `--link-ping` 1 Hz ping log, one long-lived `ping` child; off by default) |
| `envworld.py` | Mac | a sim2real-bench environment stepped one physics step at a time, plus `settle()` (gravity sag before t = 0) |
| `sensors.py` | Mac | sensor noise (`standard` default) + burst frame drops + `HardwareIO` (encoder homing offsets, CAN skew and frame drops, encoder-differenced velocity, accelerometer-fused AHRS, impact vibration) |
| `surfaces.py` | Mac | the eval-day ground: `marble`, `wet_marble`, `grass`, `damp_grass`, with patchy grip |
| `rclink.py` | Mac | the pilot's 2.4 GHz link at up to 100 m: latency, 11-bit channels, dropout bursts |
| `realism.py` | both | the `--realism off\|eval` preset that switches the whole eval-day stack on at once, and the trained actuation-delay distribution (`LAG_PROBS`) the `--act-lag-ms` default comes from |
| `envelope.py` | Mac | the leg **braking** envelope `curves.yaml` never measured: `mirror` (default) \| `plateau` \| `brk60`, wrapped around the organisers' measured drive curve |
| `hardware_limits.py` | Mac | the three things the organisers say happen on the robot but their evaluator does not simulate: joint-limit kp derating, torque-duration derating, and self-collision scoring |
| `organizer_parity.py` | Mac | brief / dhav1w_constants / CRR / 70° fall / deploy-vs-constants gate — everything `dark/organizer_material` points at |
| `docs/ORGANIZER_PARITY.md` | — | checklist: each organiser claim → HIL flag / report field / test |
| `wire.py` | both | the packets (v3: `t_sim`, `flags`, `t_sim_echo`, `act_mode`, `Radio.mode`) |

## Run it for any policy

Combined `hil.py` setup (Mac body / Pi brain, first session, day plan):
[`docs/HIL_SETUP.md`](docs/HIL_SETUP.md). How to score a policy and read the result:
[`docs/HIL_USER_HANDBOOK.md`](docs/HIL_USER_HANDBOOK.md). Day-to-day commands: [`HIL_CMDS.md`](HIL_CMDS.md).  
Full Pi cheat sheet (sync, latency, legacy `s2r_hil` / `body`):
[`docs/RPI4_COMMANDS.md`](docs/RPI4_COMMANDS.md). Use **Terminal.app** for anything that talks to the Pi over LAN.

A policy is a TorchScript `final.pt` with its `deploy.yaml` next to it. Mac and Pi must be on the same network
(the A36 hotspot, or better an Ethernet cable).

**1. Copy the code and the policy to the Pi** (Mac, in the `xTerra` folder; give each policy its own name):

```bash
bash ops_kit/rpi4/push_to_pi.sh                       # code (ops_kit/, organisers' scripts, dark/submission)
ssh xterra-pi 'mkdir -p ~/xterra/policies/my_policy'
rsync -az path/to/final.pt path/to/deploy.yaml xterra-pi:xterra/policies/my_policy/
```

**2. Start the onboard computer on the Pi** (keep this window open):

```bash
ssh xterra-pi '. ~/.xterra_env && cd ~/xterra/ops_kit/hil && python onboard.py --policy ~/xterra/policies/my_policy/final.pt'
```

It prints `listening on 0.0.0.0:47010`, then one status line per second once the body connects.

**3. Start the body on the Mac** (second window, `xTerra` folder):

```bash
.mujoco-venv/bin/mjpython ops_kit/hil/body.py --policy path/to/final.pt --scenario terrain_sweep_flat --pi xterra.local
```

`--policy` on the Mac must be the same policy (it gives the noise ranges and limits). A MuJoCo window shows the
robot; the run ends when the scenario ends, the robot falls, or you close the window. Then both sides print a
report; the Mac also saves `runs/hil/<scenario>-<time>/report.json` and `timing.csv`.

For the submission: `--policy dark/submission/final.pt` on the Mac and `~/xterra/dark/submission/final.pt` on the Pi.

## Scenarios

```bash
.mujoco-venv/bin/python ops_kit/hil/body.py --policy dark/submission/final.pt --list
```

Built-in: `flat_cruise`, `ripples`, `curbs`, `push`. Suite environments: `terrain_sweep_flat`, `terrain_sweep_uneven`,
`terrain_sweep_stairs`, `top_speed_fine`, `dash_standing`, `dash_standing_payload`, `turn_at_speed`,
`composite_60s`, `stress_*` (payload, voltage, kt, kp, friction, push, rolling, obstacle, slope, stairs, drop, ...).
Pick one trial with `env_id:trial_name`. The command each scenario scripts goes to the Pi as the radio.

## Useful flags (body.py)

| flag | meaning |
|---|---|
| `--realism off\|eval` | `off` (default) is the baseline; `eval` adds the eval-day hardware stack described below |
| `--act-lag-ms 20` | the motor controller's own cycle, added on top of the measured round trip (`eval` default; `0` under `off`) |
| `--act-lag-mode fixed\|sampled` | `sampled` draws the lag per episode from the trained `LAG_PROBS` instead of using `--act-lag-ms` |
| `--kp-derate` | a joint outside the 0.9 soft limit goes compliant (`s2r_hil.py` only; always measured, applied only when asked) |
| `--thermal-derate` / `--thermal-tau-s 5` | peak torque decays toward the 60 % continuous rating (`s2r_hil.py` only) |
| `--drive-model p50\|official\|derated` | measured P50 (default) \| dhav1w DC \| 60%/85% derated DC (`s2r_hil.py`) |
| `--wheel-model official\|derated` | 14 Nm / 45 rad/s placeholder \| curves.yaml derated_all (`s2r_hil.py`) |
| `--crr 0.116` | the run's **total** wheel rolling resistance (evaluator grass default; 0 = off). The wheels already carry MuJoCo rolling friction 0.01 = Crr 0.116 at r 0.086, so this tops that up and never stacks on it |
| `--act-jitter-ms 2` | per-policy-step wobble on the actuation delay |
| `--ramp-deg 25` | a slope: gravity is tilted over the floor, the robot stands on the floor, the IMU reads the slope, a fall is measured from gravity, and no patch of floor is slicker than 1.3 x tan(slope) (cases `ramp25_stand` / `ramp25_hold`; suite `organizer`). `ramp25_stand` is judged by distance crept (0.25 m) |
| `--constants check` | warn when deploy.yaml diverges from dhav1w_constants (final eval uses those) |
| `--sensor-profile standard\|clean\|train\|nominal\|realistic\|hard` | sensor imperfections (default `standard`, matching `s2r_hil.py`, seed `0`) |
| `--clock auto\|sim\|wall` | `sim` (lock-step per 20 ms sim interval; default headless) or `wall` (default with viewer/stick) |
| `--lag-reanchor-ms 50` | re-anchor wall-clock pacer if physics lags by >50 ms (never bursts physics to catch up) |
| `--cmd-source radio\|stick` | expected command source; run is marked `INVALID` on any mismatch (`--no-radio` / `--stick` implies `stick`) |
| `--encoder-bias 0.01` | constant per-joint encoder offset per run, up to ±0.01 rad |
| `--cmd-vel 1 0 0` | a fixed command instead of the scenario's schedule |
| `--no-radio` | send no command: a USB stick on the Pi drives (onboard.py reads `/dev/input/js0`) |
| `--duration 20` | stop after 20 s of sim time |
| `--headless` | no window (works with plain `python`) |

onboard.py: `--threads N` (torch threads, default 1; rejects `threads > 1` on `aarch64` `+cu*` wheels to prevent `SIGILL`),
`--cmd-mode auto|radio|stick`, `--clock auto|wall|sim`, `--cpu N` (per-thread CPU affinity), `--rt-priority N` (`SCHED_FIFO`),
the joystick flags of `rpi4/pi_live.py` (`--vx-axis`, ...), `--log onboard_ticks.csv` (per-tick compute time, sensor age,
`t_sim`, CPU temp/freq, undervolt, `pi_dwell_ms`). The log and the 1 Hz status line are written by a background
thread, and with `--log-ram auto` (default) the CSV is written to `/dev/shm` during the run and copied to the `--log`
path on exit (`--log-ram off` writes it in place). An SD-card write can block for tens of ms (once 2.2 s) while the
kernel flushes the file, and in the control thread that wait used to become actuation delay. If `onboard.py` runs
detached, send its stdout to `/dev/shm` too (`nohup python onboard.py ... > /dev/shm/onboard.out 2>&1 &`).

No ping runs during a run unless asked: `--link-ping` (on `onboard.py`, `s2r_hil.py` and `body.py`) adds the 1 Hz
`*.ping.csv` link log from one long-lived `ping` child. The handshake and the rx-gap watchdog already catch a dead
link, and every extra process on either machine is one more thing that can preempt the loop.

## Reading the report

- **Pi compute ms**: how long the policy took on the Pi. The robot's budget is 20 ms; `over 20 ms` counts ticks that
  missed it. This is the number that matters for the real robot.
- **round trip ms**: sensors leave the Mac → targets come back. Compute + network. On Wi-Fi this is mostly network;
  the real robot has no network in this path, so judge compute separately. The latency breakdown (below) reports the
  part that is not the Pi as RIG and says whether any of it reached the simulated robot.
- **sensor arrival → reply ms** (`pi_dwell_ms`): the same path measured on the Pi alone, from the kernel's arrival
  stamp on the sensor packet to the targets leaving. In sim-clock mode this, not the round trip, sets the actuation
  delay (below).
- **steps on stale targets**: physics steps that ran with targets older than one policy period (the Pi was late or
  a packet was lost). On the robot the motor drivers would do the same: hold the old targets.
- **physics behind real time**: the Mac itself could not keep up (not the Pi's fault).
- **world**: termination (`timeout`/`completed` = survived), distance, max tilt, progress (mean forward speed ÷
  commanded).

## sim2real_bench (every track and condition)

`s2r_hil.py` runs the bench's own world (`sim2real_bench`: the 13 tracks, the bench cases, the physics faults) with the Pi computing the actions and the Mac stepping physics. Non-compute hardware transport delays stay **on**: the profile's `obs_delay_ms` / `obs_jitter_ms` (CAN encoder + IMU age) and `loop_jitter_ms` are preserved, and real Pi compute latency + `--bus-delay-ms` (default 2 ms CAN write floor) latches on the robot's 200 Hz (`5.0 ms`) low-level motor loop. On `aarch64`, `onboard.py` also conservatively scales reported `compute_ms` to stock 1500 MHz `+cpu` Pi 4B timing if it detects `+cu*` wheels or `arm_boost` (>1500 MHz).

```bash
.mujoco-venv/bin/python ops_kit/hil/s2r_hil.py list --policy dark/submission/final.pt
```

On the Pi, same as above (`onboard.py` already running). Then, on the Mac, one case with the window:

```bash
.mujoco-venv/bin/mjpython ops_kit/hil/s2r_hil.py run --policy dark/submission/final.pt --case hold_5 --profile standard --pi 10.42.0.2 --view
```

A whole suite, headless, writes a report under `ops_kit/runs/hil_bench/`:

```bash
.mujoco-venv/bin/python ops_kit/hil/s2r_hil.py bench --policy dark/submission/final.pt --suite full --profiles standard --pi 10.42.0.2
```

Suites: `quick`, `standard`, `stairs`, `full`. Profiles: `off`, `realistic`, `standard`, `nominal`, `combined`, `delay_x`, `hard`. `bench` forwards the whole eval-day stack below to each case, `--brake-model` included.

With `--view` the run has no time cap (it ends on a fall or when the window is closed) and the window shows judged metrics (cmd vs body, roll/pitch vs the 70° cut, distance, falls/self-col, Pi compute/temp). Camera: `--cam chase` (default), `orbit`, `free`; F6 cycles them. **`--clock auto` always uses sim-clock** so Mac/Ethernet never enter the robot delay (the Mac may wait in wall time; that wait is not applied). Live free-drive: `s2r_hil.py cockpit` (Xbox on the Mac, Y/X change track, session log under `ops_kit/runs/hil_cockpit/`). Default profile is **`organiser`** (mirror brake on legs+wheels, randomised 250 N × 0.1 s push / payload draws in bench). It no longer puts the robot on grass: ask for that with `--surface organiser`.

Every `run` writes a per-step CSV (actual velocities, the command the Pi used and where it came from, roll / pitch / yaw, Pi compute, round trip, real-time factor): next to `--log` as `*_steps.csv`, else `ops_kit/runs/hil/<case>_<time>_steps.csv`; `--csv ''` turns it off.

Real-time factor & sim-clock mode: the bench's physics (0.5 ms steps, Newton solver, elliptic friction, 48 height fields) costs about 0.8 ms per step once the robot is moving on rough tracks, so `pitch_full` / `rough_full` run at roughly 0.75-0.9x real time headless and less with the window. Headless runs (`--clock auto` → `sim`) therefore step in **sim-clock lock-step**: every 20 ms of sim time triggers one Pi policy step, targets apply after the Pi's measured latency converted into 0.5 ms physics steps, and Pi compute overruns skip missed 20 ms sim slots, so slow Mac physics cannot mask Pi latency or stretch sensor intervals. Live driving (`--view` or `--stick` → `wall`) keeps smooth wall-clock pacing.

Where that latency is measured (`--delay-from`, on `run`, `bench` and `body.py`):

- `pi` (default): `max(dwell, compute) + bus_delay`, where dwell is the Pi's own sensor-arrival-to-reply time
  (`Targets.dwell_ms`, kernel receive stamp). Anything the Pi itself does late, such as a slow policy step or a
  stalled loop, still counts. The Mac's scheduling stalls (20-37 ms seen on macOS) and the Ethernet hop do not exist
  on the robot, so they never enter the applied delay. The Mac asks for dwell with `FLAG_WANT_DWELL`. An older
  `onboard.py` that ignores the bit still gets `compute + bus_delay` only (no Mac RTT); redeploy for full Pi I/O.
- `fixed` (`--fixed-delay-ms 10`): every command lands that long after its sensor frame, motor frame included, so no
  measured timing reaches the robot at all. Only a Pi compute + bus delay longer than it pushes a command later (the
  robot could not beat its own compute either). Use it to ask "does this policy fail without any rig timing?".
- `rtt`: `max(round_trip, compute + bus_delay)` from the Mac's clock, which is how the rig worked before Dec 2026.

In sim-clock mode the Mac now waits up to 300 ms for a reply (`pi`, `fixed`; 100 ms with `rtt`). The sim clock is
paused while it waits, so a reply held up by a Mac stall costs the simulated robot nothing; before, anything past
100 ms dropped the tick and the robot kept its old command for 20 ms. A reply that still turns up late is used to
say why the tick dropped: the Pi's own time under the wait means the rig held it, over it means the Pi was late.

### Latency breakdown (every run)

Each run splits every tick's applied delay (sensor frame to command at the motor) into parts and labels them:
**REAL** (measured on the Pi, and the robot has it too: policy compute, Pi wake-up + I/O), **MODEL** (robot hardware
the rig cannot measure, assumed: CAN write, controller cycle, the wait for the next 5 ms motor frame, a fixed delay,
the profile's sensor age) and **RIG** (only this bench has it: the Ethernet hop and the Mac, i.e. round trip minus
the Pi's own time). It ends with a verdict on whether any RIG part reached the simulated robot.

```
[hil]   REAL   Pi compute (policy inference)          5.41 / 6.10 / 9.80
[hil]   REAL   Pi wake-up + I/O (packet in -> reply)   0.60 / 1.20 / 2.70
[hil]   MODEL  CAN command write (--bus-delay-ms)      2.00   assumed
[hil]   MODEL  wait for the next 200 Hz motor frame    2.47 / 4.95 / 5.00
[hil]   =      applied to the simulated robot          10.00 / 15.00 / 15.00   mean 10.40 = REAL 6.10 + MODEL 4.30 + RIG 0.00
[hil]   RIG    Ethernet + Mac (round trip - Pi time)   0.90 / 3.20 / 30.10   measured, NOT applied
[hil]   slower than usual (>= 5 ms over the median): 3 ticks, by Pi compute 3
[hil]   -> no rig latency reached the simulated robot: ...
```

(values illustrative). "Slower than usual" ticks and ticks over the 20 ms policy period are each put down to the part
furthest above its own median, so a late tick reads as "Pi compute", "Pi I/O", "robot model" or "RIG". Where it goes:
`latency` in the `--timing` JSON (`run`), the `latency:` line under each `[run]` and a "Latency per run" table
(`bench`, which also flags failed runs that had rig latency in them), `pi.latency` in `report.json` (`body.py`), and a
per-tick trace for comparing with timings measured on the robot: `*_latency.csv` next to the steps CSV (`run`),
`<report>_traces/` (`bench`), `latency.csv` (`body.py`). Wall-clock mode says plainly that the rig is in its delay.
On the Pi, the `onboard.py` report and tick CSV split its own time into socket wake-up, loop prep and compute.

## Eval-day realism (`--realism eval`)

The default (`--realism off`) is the trustworthy baseline: the Pi's real compute latency, the 200 Hz motor-loop
target latch, the profile's sensor delays and noise, and nothing more, so numbers stay comparable with the bench's
own. `--realism eval` additionally models what the bench cannot know about, from `imp.txt` and ordinary hardware
practice. None of it is measured on the real robot (teams get no remote access, `imp.txt` line 47), so treat it as
a deliberately pessimistic stand-in, not a calibration.

```bash
.mujoco-venv/bin/python ops_kit/hil/body.py --policy dark/submission/final.pt --scenario dash_standing \
    --realism eval --surface wet_marble --pi 10.42.0.2 --headless
```

- **ground** (`--surface grass|damp_grass|marble|wet_marble|organiser`): absolute sliding friction, rolling
  resistance and contact softness for the two surfaces the organisers named (`imp.txt` line 16), each ground geom
  and each wheel drawn separately so grip is patchy and one side pulls. Composes under the s2r profile's own
  scales. **Only `--surface` chooses the ground**: no profile switches a surface on by itself (`--surface
  organiser` is the grass-on-flat/field/dash lanes). Grass rolls at Crr 0.07–0.14, the organisers' own range
  (`mk9/constants.py`); it used to sit at 0.29–0.52, soft-sand drag with nothing measured behind it.
- **the command-to-torque pipeline** (`--act-lag-ms`, `--act-lag-mode fixed|sampled`): the round trip measures
  this rig's transport, not the robot's actuation path — on hardware the command still waits for the motor
  controller's next cycle after it arrives, so this term is **additive**:
  `eff = max(dwell, compute) + bus_delay + act_lag` (`--delay-from rtt`: `max(round_trip, compute + bus_delay) + act_lag`).
  **Compulsory in every mode and world**: a command reaches the motor no sooner than 20 ms after the Pi sends it,
  so `act_lag` is raised until CAN write + motor frame (about 2.5 ms) + `act_lag` is at least 20 ms (15.5 ms with
  CAN 2; `physical_limits.controller_lag_ms`). A fixed delay stands for CAN + frame. A larger `--act-lag-ms` is kept.
  The profile's drawn sensor age is clipped so command + sensor stays within 30 ms, the team's cap (the policy's
  trained delay range; the organisers set none: `imp.txt` line 42). For reference, `mk9/constants.py`
  `LAG_PROBS` draws 0-3 whole policy steps, `SUBLAG_PROBS` 0-3 motor sub-steps, so 0-75 ms with a 23 ms mean, and the hardware descriptor
  normalises latency as `(latency_ms - 30) / 30`. `--act-lag-mode sampled` draws per episode from `LAG_PROBS`
  instead, for sweeps (a 0 ms draw still waits the minimum). This is the single most expensive item in the stack: on `dash100_steer` with everything
  else off, 20 ms costs 2.05 m/s of peak speed and 4.9 s over 100 m, consistent with `SIM2REAL_ASSUMPTIONS.md` §4.
- **standing start** (`--settle-s 3`): holds the repo stance under the low-level PD before `t = 0`, so the legs
  start at their real sag (about 0.19 rad on the knees) instead of the exact spawn angles. Three seconds, not one,
  because the policy runs its own standstill calibration on the way up (`YawKit2` needs 2-3 s of stillness for the
  gyro bias and IMU tilt, `PayloadCap` 1.5 s); a shorter settle launches an uncalibrated policy.
- **joint limits** (`--kp-derate`, `s2r_hil.py` only): the organisers describe the robot's own safety feature —
  "if the robot has reached a joint limit, it will derate the joint (reduce it's kp) until it goes back into normal
  working zone" — and confirm "I am not simulating this yet". The normal working zone is theirs too:
  `dhav1w_constants.py` sets `soft_joint_pos_limit_factor: 0.9`. Outside it, kp eases to 0.2 at the hard stop; kd is
  never touched, because the joint goes compliant, not undamped. **Excursions are recorded on every run whether or
  not the derate is applied**, so the measurement stays independent of the intervention — a derate that softens a
  joint already on its stop can be what strands it there.
- **torque duration** (`--thermal-derate`, `--thermal-tau-s`, `s2r_hil.py` only): "I hope you guys are taking into
  account that an actuator cannot hold peak torque for long in your sim2real gap". Peak is the measured P50
  plateau; the continuous rating is not published, so this uses the repo's own 60 % thermal assumption from
  `curves.yaml`'s `derated` profile, with an I²t state per joint. The time constant is the one number nobody
  states — it is a flag, and its default is an assumption, not a measurement.
- **self-collision** (always on, both drivers): "even if it falls once / self collides once, it'a s fail". Any
  contact between two non-world bodies is counted, with the body pair and peak normal force, matching how the
  organisers' own leaderboard report presents it. `bench` scores it with the bench's own rule
  (`bench_std.check_self_collision`, std-2): one contact before the run is cut (fall, lane exit) fails the case.
  The timing JSON's `self_collision` block is the whole-run record, kept for logs from before std-2.
- **leg braking** (`--brake-model mirror|plateau|brk60`, `s2r_hil.py` only): the drive side is already the
  organisers' measured P50 envelope (`copykit/actuator_curve.py` wraps it by default: 38.71 Nm plateau to about
  10 rad/s, 16.76 Nm at 19 rad/s, knee doubled, wheels 14 Nm). Braking was never measured, so `curves.yaml` offers
  three assumptions and the rig takes the most pessimistic by default: `mirror` reuses the drooping drive curve,
  `plateau` holds braking flat at 38.71 Nm, `brk60` flat at 60 % of it. The model replaces the braking cap rather
  than combining with it, so a pessimistic choice really is pessimistic.
- **the motor bus** (`--encoder-zero-bias`, `--can-skew-ms`, `--can-drop-prob`): a per-joint homing offset fixed at
  power-up, a per-bus-group sampling skew so the 16 motors do not latch together, and the occasional missing reply.
- **joint velocity** (`--dq-from-encoder`, `--dq-filter-hz`): differenced from quantised encoder counts and
  low-passed, not read out of the simulator, so it lags and carries quantisation ripple.
- **attitude** (`--ahrs-kp`, `--ahrs-ki`, `--imu-cutoff-hz`, `--gyro-vib`, `--accel-vib`): a complementary filter
  fusing gyro and accelerometer (`imp.txt` line 37). Because an accelerometer reads `a_linear - g`, a hard launch
  or a hard stop tilts its idea of "down" and the estimate follows part way, which the bench never shows.
- **the pilot's link** (`--rc-link`, `--rc-latency-ms`, `--rc-jitter-ms`, `--rc-bits`, `--rc-drop`): frame + RF
  latency, 11-bit channels (so stick centre is never exactly a standstill command), and dropout bursts that grow
  with distance downrange. A burst simply stops transmitting, which hands over to the onboard RC-loss stance path
  (`imp.txt` line 24); those packets are counted as `rc_loss_packets` and do not invalidate the run.
- **the busy Pi** (`--load-sim hw|auto|off`, on `onboard.py` and `latency_check.py`): the 200 Hz motor and IMU
  daemons and the RC parser running next to the policy, contending for the Pi's single 1 MB L2 cache. On by
  default (`auto` = on when the process really is on a Linux ARM board), because it changes only how honest
  `compute_ms` is, never how the robot behaves.
- **history at start** (`--history-init zeros|current` on `onboard.py`): both answers to the still-open question of
  how the observation history is initialised (`imp.txt` lines 6-7); `auto` follows the policy's `deploy.yaml`.

## Notes

- The Pi warms the policy up before it starts (TorchScript's first calls take about a second each) and restores initial policy state so episode 1 starts cold; subsequent runs preserve TorchScript internal buffers by default (`--reset-policy-per-run` opt-in), matching real hardware and `DARK_ORG_RESET=0`.
- Non-compute hardware delays (`obs_delay_ms`, `loop_jitter_ms`, `--bus-delay-ms` + 200 Hz motor-loop latching, `--act-lag-ms`) remain active alongside real Pi inference latency.
- Tests: `.mujoco-venv/bin/python -m pytest ops_kit/hil/tests` on the Mac; on the Pi
  `cd ~/xterra && python -m pytest ops_kit/hil/tests/test_wire.py ops_kit/hil/tests/test_onboard_loop.py`.
- Design: `ops_kit/docs/superpowers/specs/2026-12-02-pi-onboard-hil-design.md`.
