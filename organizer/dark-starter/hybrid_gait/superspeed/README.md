# Wheeled quadruped: superspeed composite (fast + sprint + lateral + stair in one file)

One TorchScript policy (`final/final.pt`) for a 16-joint wheeled quadruped. It holds four networks, plus the
hand-written switching that picks between them, all inside the file. It needs nothing but its own `deploy.yaml`
(declared forward range -0.5 to 11 m/s). It reaches **9.09 m/s** and runs **100 m in 13.5-13.6 s** from standing.
The previous best single-gait file (`F3v13`, the fast network here) did 15.84-16.18 s.

| Network | Drives the robot when | Folder |
|---|---|---|
| Fast (`F3v13`) | the default: standing, normal driving up to 7.5 m/s, braking, payload, rough ground, pushes | `policies/fast/` |
| Sprint (`t27_gallop_s5_9plus/model_999`) | forward command above 7.5 m/s, clean flat ground, no payload, already above 5 m/s | `policies/sprint/` |
| Lateral | slow strafing (below 2 m/s forward) or turning in place (below 0.5 m/s) | `policies/lateral/` |
| Stair | blocked by a step it cannot climb, or going down stairs; at 1.2 m/s at most | `policies/stair/` |

Each folder has its own README on how that network works and how it was trained.
**`policies/sprint/README.md` explains how the 9+ m/s gait was found and trained:** the physics behind the old
7.5 m/s plateau, the 5-stage imitation-then-RL pipeline, every reward term, and the measured biomechanics.
This README covers the switching that puts the four networks together.

All results are from the organisers' physics (their starter-kit simulator code, MuJoCo, 0.5 ms step), deterministic.

**Clip** (not included in this repository; record it with the command below): a 100 m dash from standing, full command, hands-off: 100 m in 13.57 s, peak 9.06 m/s, no fall.
The overlay shows when the sprint network takes over (about 3 s) and when the fast network takes back the stop after
the line. To record it again: `MUJOCO_GL=egl $PY scripts/record_dash.py --out dash_100m.mp4`.

**To submit:** the repository's top-level `submission/` (`../../submission/` from here) has `final.pt`, `deploy.yaml`, `agent.yaml`, `final_weights.pt` (state dict of the whole module)
and `MODEL_CARD.md`. Its `final.pt` is identical to `final/final.pt`.

## Try it yourself

```bash
cp sim/local.env.example sim/local.env      # fill in: python, the organisers' starter kit, their tool package
./drive.sh                                  # viewer + gamepad/keyboard, flat track, full stick = 11 m/s
./drive.sh --track 4                        # start on the obstacle course (go slowly there, see Limits)
./drive.sh policies/sprint/final.pt         # drive one of the parts on its own
VMAX=8 ./drive.sh                           # gentler top speed on the stick
./drive.sh --test --track 0 --test-vx 11 --test-s 16 --test-steer --js none   # headless run with a steering driver
```

The world has six 100 m tracks side by side: 0 flat, 1 slippery (friction patches down to 0.08), 2 rough (bumps up
to 5 cm), 3 field course, 4 obstacle course, 5 temple stairs. The HUD shows the command, body speed, lap timer, tilt,
and the session's top speed.

| Control | Gamepad | Keyboard |
|---|---|---|
| Forward / back | left stick up/down (squared curve, full up = 11 m/s) | arrows up/down |
| Strafe | left stick left/right | arrows left/right |
| Turn | right stick | `,` `.` |
| Stop | let go | Backspace (Delete zeroes strafe and turn) |
| Next / previous track | Y / X | Page Up / Page Down |
| Back to the start (after a fall) | B | Home |
| Slow mode (max 2 m/s) | hold A | |

## Results

Full verification (`results/verify_v3/verify_summary.json`; 245 runs, no reset between runs). It is compared with the first
composite (v1: same four networks, first version of the switch; `results/verify_v1/`) and the fast network alone.

| Test | v3 (this file) | v1 composite | Fast network alone (`F3v13`) |
|---|---|---|---|
| Driven 100 m from standing, full stick, 6 runs | **13.50-13.60 s** (median 13.57) | 13.86-14.12 s | 15.84-16.18 s |
| Peak / sustained speed in those dashes | 9.09 / 8.24-8.32 m/s | 9.09 / 7.88-8.04 m/s | 7.52 / 6.64-6.82 m/s |
| Falls / lane exits in those dashes | 0/6, 0/6 (max lane offset 1.08 m) | 0/6, 0/6 (2.05 m) | 0/6, 0/6 |
| Organisers' battery, 47 commands up to 11 m/s | 0 falls, top speed 7.45 m/s | 0 falls, 6.80 m/s | 0 falls (40 runs up to 7.5) |
| Standing pushes 250 N / 0.1 s, empty and 10 kg | 0 of 78 falls, max pitch 7.4 deg | 0 of 78, 8.4 deg | 0 of 78, 8.4 deg |
| Command switches (7 to 0, 7 to 3, 3 to 7, turns, stop-go; 0 and 10 kg) | 0 of 30 falls, max pitch 8.9 deg | 0 of 30, 10.9 deg | 0 of 30, 10.9 deg |
| Stops from 3 and 6 m/s, 0 and 10 kg | 0 of 4 falls | 0 of 4 | 0 of 4 |
| Field course dashes (friction, bumps, obstacles, pushes, payload), 40 runs | 0 falls, 2 lane exits, stop median 3.11 m | 0 falls, 2 exits, 1.43 m | |
| Field course standing, 40 runs | 0 falls, creep median 0.13 m | 0 falls, 0.32 m | |
| Self-collision steps, all runs | 0 | 0 | 0 |

The battery's 7.45 m/s is its own speed figure over its fixed runs. The 9.09 m/s peak comes from the 100 m dash.

Scripted switch and braking cases (`scripts/probe.py`, `results/probe_v3/probe_v3.txt`):

| Case | v3 | v1 |
|---|---|---|
| 43 cases: dashes with stops at 4-15 s, partial releases, cruise-then-sprint, stick drift, turns, strafe/spin then forward | 0 falls | 4 of 14 stops from 8-9 m/s fell |
| Sprint engages with a sideways stick leak of 0.06 / 0.12 / 0.2 | yes, at 2.6-2.8 s; 100 m in 13.46-13.56 s | only below 0.10; at 0.12 or more it never arms (100 m about 16 s) |
| Sprint engages after a strafe, a spin or a stop | yes | no (locked out until reset) |
| Hands-off 100 m, full stick / 7 m/s: sideways offset at the finish | +1.0 m / -4.0 m | -3.9 m / -6.9 m |
| Strafe, then straight full stick: peak roll / pitch | 9.4 / 4.9 deg | 29 / 23 deg |
| 10 kg payload, 3 placements x 3 cases | 0 of 9 falls, sprint never engages (top 5.5-5.7 m/s) | |

Multi-track world, headless, full stick with a steering driver: flat 100 m in 14.94 s with a 9.09 m/s top speed and no fall
(longer than the dash above because the driver steers). Slippery, rough and field course: no fall, about 25 s, 5.3-5.6 m/s.

## How the switching works

Everything below runs inside `final/final.pt` at 50 Hz, on the standard 360-value observation (6 frames of command,
gyro, gravity, joint positions, joint velocities, last action). Nothing privileged is used: speed, payload and
terrain are all estimated from the joints and the IMU. Four layers, outermost first:

```
stick command ─► 1 Steady (command shaping, heading hold, standstill hold)
                  └─► 2 Stair switch ──── stair net
                        └─► 3 Lateral switch ── lateral net
                              └─► 4 Afterburner router ── fast net (default)
                                                     └─ sprint net (above 7.5 m/s)
```

Each layer runs its inner networks every step. When it switches, it crossfades their actions linearly over a few steps. Each net
always sees **its own** previous actions in its last-action input, even in frames where another net was driving.
A net taking over therefore never sees an action history it did not produce. All state resets when the last-action input
is all zeros (start of an episode), so back-to-back runs without an external reset behave the same as fresh ones.

### 4. Afterburner router (fast ↔ sprint), `tactics/afterburner_router.py`

This layer decides when the 9 m/s gallop takes over from the 7.5 m/s trot. The gallop was trained only for straight, clean, unloaded
sprinting, so it must engage only there, and never be handed a stop.

**Blind estimates** (exponential averages with alpha 0.04, about 0.5 s, from the newest frame):
- Speed `v_ema`: max over the four legs of the wheel-contact speed from leg kinematics,
  `R·dq_wheel + L1·cos(q_thigh)·dq_thigh + L2·cos(q_thigh+q_calf)·(dq_thigh+dq_calf)` (R 0.086, L1 0.25, L2 0.221 m).
  Wheel speed alone saturates near 3.4 m/s; the leg terms see the stance sweep. It reads low at speed (5.55 when
  the body does 6.3 m/s) and high at mid speed.
- Leg height `h_ema` (mean leg forward kinematics) and knee bend `qc_ema`: a crouched, loaded gait has lower values.
- Knee torque `tauc_ema` from the PD law on the previous action: 6.8 N·m empty, 8.7 with 5 kg, 10-10.8 with 10 kg.
- Roughness: RMS of pitch rate `wy_rms`, and of the gravity components `gx_rms`, `gy_rms`.

**Payload latch.** The knee torque is judged only while truly standing still: all three command axes near zero and `v_ema < 0.3` for
1.5 s. Then `payload = tauc_ema > 8.2 N·m`, decided again at every such stand. v1 judged it whenever the forward command was
below 0.2. Strafing, spinning and braking all load the knees, so after the first one v1 latched "payload" and
locked the sprint out for the rest of the run. That was the main reason the sprint never engaged when driven live.

**Arming** (all must hold for 8 steps in a row):
`cmd_vx > 7.5`, `|cmd_vy| < 0.10`, `|cmd_wz| < 0.45`, `v_ema >= 5.0`, no payload, `h_ema > 0.335`,
`qc_ema > 0.070`, `wy_rms < 1.15`, `gx_rms < 0.046`, `gy_rms < 0.100`, `|g_x|, |g_y| < 0.14`, `|w_z| < 1.5 rad/s`.
The switch then happens at the first calm-pose step: `|g_x|, |g_y| < 0.05`, `|w_x| < 0.8`, `|w_y| < 1.0`, `|cmd_wz| < 0.15`.
Measured separation, from v1's tuning runs:
- With 10 kg the fast net reaches `v_ema` 5.01 at most, its leg height stays at or below 0.325 (under the 0.335 gate), and the payload latch is set.
- Rough and obstacle field courses stay below 5.25, with `wy_rms` 1.20-1.38 and `gx_rms` 0.048-0.058 (over the gates).

In v3's 9 payload probes the sprint never engaged. In v3 the sprint takes over at about 3 s from standing,
against about 5 s in v1 (whose threshold was `v_ema >= 5.55`).

**Disarming**: at once when the effective forward command drops to 7.5 or below, `|cmd_vy| >= 0.10` or
`|cmd_wz| >= 0.60`. It also disarms after 5 bad IMU steps in a row once engaged for 1 s: `v_ema < 4.8`, `|g_x|` or `|g_y| >= 0.45`, or
`|w_z| >= 3 rad/s`.

**Crossfade**: the action is `(1-w)·a_fast + w·a_sprint`. `w` rises 0.125 per step (0.16 s) and falls 0.10 per step (0.2 s).
The fast net is fed at most 7.5 m/s. Its own built-in command remap (×1.2 above 4 m/s, capped at 6.8) and its own
heading hold are inside `policies/fast/final.pt`. The router switches that heading hold off (`yaw_k = yaw_i = 0`), because layer 1
holds heading for every net.

**Braking.** Letting go of the stick at 8-9 m/s used to hand the fast net a zero command at full speed. It rolled
47-72 deg and fell 4 of 14 times. Releases to 5-8 m/s never fell. Holding the sprint through the stop was worse
(6 of 14), because it was never trained to stop. Now, when the stick drops while the sprint is driving or the robot is above
`v_ema` 4.0, the forward command both nets see jumps to at most 4.0 m/s and then falls at 4 m/s² to the stick. Increases pass
straight through, and both nets get a 6-frame history of this ramped command. Stops from 9 m/s now take 7.3-7.5 m, with 0 falls
and at most 13.8 deg roll after the release.

### 3. Lateral switch (forward nets ↔ lateral net), `tactics/lateral_switch.py`

- The lateral net drives when `(|vy| > 0.15 and |vx| < 2)` or `(|wz| > 0.15 and |vx| < 0.5)`.
- It is entered only when a speed bound (the commanded |vx|, decaying at 3 m/s²) and the wheel rim speed are both below 1.5 m/s.
- After entry there is a 0.3 s hold, and a 0.2 s crossfade both ways.
- The lateral net is wrapped: it rebuilds its own 25-frame history from the 6-frame input, and its damping is
  compensated to the composite's PD gains.

### 2. Stair switch (all of the above ↔ stair net), `tactics/stair_switch.py`

- **Terrain probe:** blind leg forward kinematics in a gravity-aligned frame. `d_fr` is the lowest front wheel height minus the lowest rear wheel height, and `d_lr` is the same left minus right.
- **Enters stair mode** when the forward command is above 0.3 and `d_fr > 0.07` for 30 steps (front lifted against a
  step). It also enters going down when `d_fr < -0.07` (`down_on 0.07`). Re-entry within 3 s needs only 5 steps.
- **In stair mode** the command is clamped to 1.2 m/s forward, 0.3 m/s sideways and 0.8 rad/s turn. The fast side gets the same command, so it is
  ready at hand-back.
- **Leaves stair mode** when `|d_fr|` and `|d_lr|` are both below 0.03 and the body is level, for 15 steps. Crossfade 5 steps.

### 1. Steady (outer command stage), `tactics/steady.py`

These fixes come from driving it live: drift, a jolt after strafing, and creep while standing. On the newest stick command, each step:

1. **Turn dead band.** `|wz| < 0.05` is set to 0, which treats it as stick noise.
2. **Sideways cut.** Above 2 m/s forward, `vy` is set to 0. Neither forward net can strafe. A thumb slightly off vertical
   on full stick gives 0.1-0.4 sideways, which in v1 kept the sprint from arming.
3. **Heading hold for every net.** It runs while the driver is not steering, the robot is moving, or the robot was told to move in the last 3 s.
   - It integrates the world yaw rate `-(w_y·g_y + w_z·g_z) / max(g_y² + g_z², 0.25)` into a heading error `psi`.
   - It commands `wz = clamp(-2·psi - 0.5·∫psi, ±0.3)`.
   - The limit is ±0.12 at low speed: below 0.5 m/s forward, with the wheels below 1.5 m/s and the speed estimate below 1.0. That way the correction never wakes the lateral net.
   - Steering resets `psi`, so the new heading is kept. A stop command resets the integral.
4. **Launch limit after strafing or spinning.** If the last 1 s had a lateral-style command, the forward command rises
   from 1 m/s at 3 m/s² instead of jumping. The lateral net hands back with the body still sliding sideways. A
   full-stick jump there rolled 29 deg; with the limit it rolls 9 deg.
5. **Standstill wheel hold.** After 0.5 s of zero stick with wheels below 0.5 m/s, the wheel actions fade to zero
   (velocity target 0), so the robot does not creep.

The shaped command is written into all six command frames of the input, so every inner net sees a consistent history.

All parameters are in `final/router_params.json` and `final/steady_params.json`. Parameters not mentioned above are
switched off.

## Rebuild it

The build is deterministic. Rebuilding from this folder gives an identical policy: the actions match exactly over 400 test
steps, and `deploy.yaml` is the same.

```bash
source sim/local.env
$PY tactics/afterburner_router.py --sprint policies/sprint --out build \
    --params "$(cat final/router_params.json)"        # router, then lateral and stair layers -> build/combined
$PY tactics/steady.py --inner build/combined --out build/final \
    --params "$(cat final/steady_params.json)"        # outer stage -> build/final/final.pt
```

The router script runs the lateral and stair wrappers itself, from `policies/lateral` and `policies/stair`. If
`EXPORT_CHECK` names the exporter's contract-check script (part of the private training package), each step also runs it.
`scripts/probe.py --policy build/final/final.pt` repeats the switch and braking cases.

## Limits (measured, not fixed)

- **Stop turn.** The robot turns 10-45 deg as it comes to a stop from speed. This is the fast network's own
  stopping behaviour, also in v1 and in the fast network alone. Correcting the heading during the stop and turning back through the
  lateral net did not remove it.
- **Longer stops.** Stops from above 4 m/s are ramped. The field-course stop median is 3.1 m (v1 1.4 m), and the 7 to 0 m/s
  stop in the switch test is 4.0 m (v1 2.8 m).
- **Switch-in roll.** The hand-over to the sprint adds a short 12-22 deg roll on top of the sprint's own about 9 deg.
  Hip targets differ most between the two nets. A separate wheel fade, slower leg fade, action matching and a ramped sprint command did not help.
- **Obstacle track.** At full stick the robot falls on track 4 within the first 14 m. v1 and the fast network alone fall at the same spot.
  Drive that track slowly.
- **Hands-off drift.** At 7 m/s it still drifts about 4 m sideways over 100 m. This comes from heading-estimate error and sideways slip.
- **Payload.** With a payload the sprint stays off, by design, so the top speed is 5.5-5.7 m/s.

## Folder layout

| Path | What |
|---|---|
| `../../submission/` (top level) | the files to hand in: `final.pt`, `deploy.yaml`, `agent.yaml`, `final_weights.pt`, `MODEL_CARD.md` |
| `final/` | the composite: `final.pt`, `deploy.yaml`, `agent.yaml`, `router_params.json`, `steady_params.json` |
| `policies/fast/`, `sprint/`, `lateral/`, `stair/` | the four networks, each with its own `final.pt`, `deploy.yaml` and README |
| `tactics/` | the switching layers (builders that wrap the networks into one TorchScript file) |
| `training/` | sprint trainer, reference gait generator, per-stage run settings (`training/README.md`) |
| `scripts/drive_world.py`, `drive.sh` | live and headless driving in the six-track world |
| `scripts/probe.py` | scripted switch and braking cases (`PROBE_PAYLOAD="m,x,y,z"` adds a payload) |
| `sim/` | thin wrappers around the organisers' physics (`local.env.example` lists what to point them at) |
| `results/` | verification summaries (v3, v1) and the probe table |
