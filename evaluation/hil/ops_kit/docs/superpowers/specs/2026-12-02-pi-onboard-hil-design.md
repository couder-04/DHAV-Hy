# Pi as the robot's onboard computer (real-time hardware-in-the-loop)

Date: 2026-12-02. Status: draft for approval.

## Intent

Make the Raspberry Pi 4 do **only what the xTerra robot's onboard computer will do**, nothing more: take sensor
readings, build the observation, run the policy, send motor targets, on its own 50 Hz clock. The Mac plays the
robot's body (physics, motor drivers) and the world (scenarios, viewer).

Why: the real robot's computer is an RPi 4B running the policy at 50 Hz over a 200 Hz motor loop, with joint states
and a filtered IMU as inputs and an RC controller for commands (`imp.txt`). Today `pi_live.py` runs physics,
policy and rendering all on the Pi, so it does not behave like the robot's computer. With this split, a policy that
is too slow, a deployment bug, or a timing problem shows up the way it would on the robot: as late actions and a
stumbling robot.

## Goals

1. Pi program (`onboard.py`) that matches the robot's onboard role: sensors in, 16 motor targets out, at 50 Hz on its
   own clock, with no MuJoCo and no access to anything the robot does not sense.
2. Mac program (`body.py`) that runs physics in real time at the robot's 200 Hz motor-loop rate, applies the latest
   targets it has received (holding the previous ones when the Pi is late), and shows the robot in a viewer.
3. A timing report for each run: Pi compute time per tick, ticks over the 20 ms budget, sensor-to-target delay,
   network round trip, and how many motor-loop steps ran on stale targets.
4. Works with any exported policy that has a `final.pt` and a `deploy.yaml` next to it.
5. Same scenarios as the organisers' sim2sim (scene, payload, friction, pushes), so results are comparable.

## Non-goals

- No lockstep mode (the user chose real time only, approach A).
- Not a replacement for `pi_live.py`; that stays for its other uses.
- No real motor drivers, CAN or serial; the "wire" is the network.
- No rendering on the Pi.

## Anti-goals (would be a failure even if it runs)

- The Pi reading anything the robot cannot sense: base linear velocity, contacts, height, sim time, terrain.
- The Mac waiting for the Pi, slowing physics down, or replaying a late action as if it were on time.
- The Pi's observation differing from the one the organisers' sim2sim builds for the same sensor readings.

## Constraints

- Pi: 4 GB Pi 4, Ubuntu 26.10, Python 3.14, venv `~/xterra-venv` (numpy, torch, pyyaml; MuJoCo is installed but
  `onboard.py` must not import it). Reached as `ssh xterra-pi` (`xterra.local`).
- Mac: M4, the xTerra `.mujoco-venv` with MuJoCo and the organisers' `dark/scripts`.
- Rates from `deploy.yaml`: `sim_dt: 0.005` (200 Hz), `policy_dt: 0.02` (50 Hz).
- Network today is the A36 phone hotspot (Wi-Fi, jittery). An Ethernet cable Mac to Pi is closer to the robot's
  wired sensors. Both must work; the report separates network delay from compute so either can be judged.

## Approaches considered

- **A. Real time (chosen).** Mac physics runs at wall-clock speed and streams sensors; the Pi ticks every 20 ms on its
  own clock with the newest sensors; the Mac applies targets when they arrive and holds the last ones otherwise.
  Chosen because it is the only one where timing behaves like the robot.
- B. Lockstep (Mac waits for every Pi answer). Reproduces sim2sim exactly but hides every timing problem. Rejected.
- C. A with a lockstep switch. Rejected by the user in favour of A alone. (The observation-equivalence test below
  covers correctness without a lockstep mode.)

## Design

```
MAC  body.py                                         PI  onboard.py
200 Hz physics + motor PD (real time)                 50 Hz own clock (absolute schedule, no drift)
  each 5 ms: send SENSORS ──────── UDP ────────────►    each tick: take newest SENSORS (drop older)
  apply newest TARGETS (hold last if none) ◄─ UDP ──      build obs + history → final.pt → targets
viewer (MuJoCo window), scenarios, timing report        command: USB stick on the Pi, else "virtual radio"
virtual radio (scripted / keyboard command) ── UDP ──►  from the Mac
```

### What crosses the wire (the robot's sensor and motor interface)

- **SENSORS (Mac → Pi, 200 Hz):** header (protocol version, sequence number, Mac send time), 16 joint positions,
  16 joint velocities, IMU orientation quaternion, IMU angular velocity (body frame). These are the robot's raw sensor
  readings. Projected gravity, relative joint positions, scaling and clipping are computed **on the Pi**, as the
  onboard code would.
- **TARGETS (Pi → Mac, 50 Hz):** header, sequence number of the SENSORS packet they were computed from, Pi compute
  time, 16 targets (leg joints: position targets; wheels: velocity targets), already scaled, offset and clipped as
  `deploy.yaml` says. That is what the onboard computer hands to the motor drivers.
- **RADIO (Mac → Pi, 50 Hz, only when no USB stick is on the Pi):** vx, vy, wz (plus the pose command for policies
  that take one). Stands in for the RC receiver.
- Fixed-size little-endian binary packets over UDP. Lost packets are not resent (newest wins), as on a real bus.

### Pi: `onboard.py`

- Loads `final.pt` (TorchScript) and `deploy.yaml`; single torch thread.
- Observation, history layout, history backfill, estimator reset, action-to-target mapping and clips follow the
  organisers' `sim2sim_mujoco_dhav1w.py` exactly. Shared logic is reused where it does not need MuJoCo; anything
  copied gets the equivalence test below.
- Loop: absolute 20 ms schedule. Each tick: drain the socket and keep the newest SENSORS; read the command (stick or
  radio); run the policy; send TARGETS. If a tick overruns, it starts the next one immediately and counts the miss;
  it never runs two ticks back to back to "catch up".
- Safety, like a robot: no SENSORS for 100 ms → stop sending (Mac holds last targets); no command for 0.5 s →
  command 0 0 0 (as `pi_live.py` does for a lost stick).
- Writes a per-tick log (compute ms, sensor age at use, misses) and prints a one-line summary each second.
- Runs from the Mac with `ssh xterra-pi '. ~/.xterra_env && python ~/xterra/ops_kit/hil/onboard.py --policy ...'`.

### Mac: `body.py`

- Builds the model, scene and scenario through the organisers' `build_context` (same flags as sim2sim: scene,
  payload, friction, pushes), so the world matches the benchmark.
- Real-time loop at `sim_dt`: step physics with the same PD / actuator model sim2sim uses, send SENSORS, apply the
  newest TARGETS received. Paced to the wall clock; if the Mac itself falls behind real time it reports that
  (physics lag is a Mac problem, not a Pi one, and must not be confused with it).
- Native MuJoCo viewer window on the Mac.
- Virtual radio: a scripted command profile (e.g. the benchmark's command for the chosen scenario) or keys.
- Timing report at the end and in a CSV: Pi compute time (median, p99, max, ticks over 20 ms), sensor-to-target age,
  network round trip, motor-loop steps that ran on targets older than one policy tick, plus survival / distance so a
  run can be judged at a glance.

### Files

`ops_kit/hil/onboard.py`, `ops_kit/hil/body.py`, `ops_kit/hil/wire.py` (packet formats, shared by both),
`ops_kit/hil/README.md`, tests under `ops_kit/hil/tests/`. `push_to_pi.sh` already copies `ops_kit/` to the Pi.

### How we know it works

1. **Observation equivalence (test):** record sensor readings from a sim2sim run, feed them to the Pi's observation
   builder, and check its observations and targets match sim2sim's for the same frames (to float tolerance).
2. **Wire test:** packets round-trip exactly; a dropped or reordered packet is handled (newest wins).
3. **End to end:** `dark/submission/final.pt`, flat ground, 1 m/s forward for 30 s, default (training) noise:
   the robot walks in the Mac viewer with the Pi in the loop, and the report shows the Pi's compute time against the 20 ms budget.

## Calls made by me (correct any)

- Pi computes projected gravity and all obs processing from raw quaternion + gyro (that is the onboard job).
- No IMU filter on the Pi for now: the robot's IMU is "filtered", but the filter is not specified and sim2sim uses
  clean values. The Pi gets one clearly marked hook where a filter can go once its details are known.
- **Sensor noise is ON by default, added by the Mac** (noise belongs to the sensors, not to the onboard computer).
  The policies were trained on noisy observations, so clean sensors would be less realistic than training.
  - Default: the policy's own training noise, read from its `deploy.yaml` (`observations[*].noise`, uniform, in raw
    sensor units, fresh each packet): gyro ±0.2 rad/s, joint position ±0.01 rad, joint velocity ±0.5 rad/s. The
    gravity term's ±0.05 is applied as a small random tilt of the IMU orientation (about ±2.9°), since the Pi
    computes gravity itself from the quaternion. Each policy brings its own ranges, so this is automatic per policy.
  - Encoder calibration offset (`biased: true` on `joint_pos_rel`): a constant per-joint offset drawn once per run;
    size is a flag, since `deploy.yaml` does not record the training range.
  - Optional `--sensor-profile nominal|hard`: the more realistic sensor model already in
    `dark/sf28_full/bench/s2r.py` (gyro bias and drift, IMU mounting tilt, encoder quantisation, dropped frames),
    with its simulated delays switched off, because in this setup the delays are real.
  - `--sensor-profile clean` turns all noise off (for comparing with plain sim2sim).
  - Wheel position slots: the Pi feeds literal zeros, per the deploy contract (training saw noise there; the
    policy is trained robust to that).
- UDP, binary, newest-wins; no TCP (TCP's resend-and-wait is not how a sensor bus behaves).
- Startup: until the first TARGETS arrive, the Mac holds the `deploy.yaml` default stance (legs at
  `default_joint_pos`, wheels at 0), like motor drivers powered up before the policy starts.
- Each packet carries a run id; when the Mac starts a new run (or a scenario resets), the Pi sees the new id and
  clears its observation history and the policy's internal state, as a robot does on a fresh start.
- Addressing: the Mac sends to `xterra.local` on a fixed port; the Pi replies to whoever sent the SENSORS. Ports are
  flags.
- Stateful policies (routers, gait switches inside the TorchScript) need nothing special: the Pi loads and calls them
  the same way sim2sim does.
- Command: USB stick on the Pi if present (reusing `pi_live.py`'s mapping), otherwise the Mac's virtual radio.

## Left to the builder

Packet field layout and struct format, CLI flag names, log format, how much of sim2sim is imported versus copied
(subject to the equivalence test), viewer camera.
