# Wheeled quadruped: fast + lateral + stair policies in one file

One TorchScript policy (`submission/final.pt`) for a 16-joint wheeled quadruped. It combines three networks, each
used where it is best, and a hand-written switch, all inside the file. It needs nothing but its own `deploy.yaml`.

| Network | Drives the robot when | Folder |
|---|---|---|
| Fast | normal driving, the 100 m dash (default) | `policies/fast/` |
| Lateral | slow strafing or turning in place | `policies/lateral/` |
| Stair | blocked by a step it cannot climb, or going down stairs; at 1.2 m/s at most | `policies/stair/` |

Each folder has its own README on how that network works and how it was trained.
All results below are from the organisers' physics (their starter-kit simulator code, MuJoCo), deterministic, mostly one run per row.

## Try it yourself

```bash
cp sim/local.env.example sim/local.env      # fill in: python, the organisers' starter kit, their tool package
./drive.sh                                  # viewer + gamepad/keyboard, flat track, full stick = 7.5 m/s
./drive.sh --track 5                        # start on the temple stairs
./drive.sh policies/stair/final.pt          # drive one of the parts on its own
VMAX=3 ./drive.sh                           # gentler top speed on the stick
./drive.sh --test --track 5 --test-vx 7.5 --test-s 200 --test-steer --js none   # headless run with a steering driver
```

The world has six 100 m tracks side by side: 0 flat, 1 slippery (friction patches down to 0.08), 2 rough (bumps up to 5 cm),
3 field course, 4 obstacle course, 5 temple. The temple is 7 flights of 18 steps up (9-13 cm risers, about 15 m climb),
then ramps and stair flights back down.

`--js none` keeps a connected gamepad out of the headless run. Use `--js /dev/input/jsN` if your pad is not js0.

The HUD shows the command, body speed, position, friction, the active network (fast / lateral / stair), lap timer and tilt.

| Control | Gamepad | Keyboard |
|---|---|---|
| Forward / back | left stick up/down | arrows up/down |
| Strafe | left stick left/right | arrows left/right |
| Turn | right stick | `,` `.` |
| Stop | let go | Backspace (Delete zeroes strafe and turn) |
| Next / previous track | Y / X | Page Up / Page Down |
| Back to the start (after a fall) | B | Home |
| Slow mode (max 2 m/s) | hold A | |

## Results

### Speed (flat, `submission/final.pt`, no reset between runs)

| Test | Result |
|---|---|
| Driven 100 m from standing, full stick, 6 runs | **15.92-16.26 s**, 0 falls, 0 lane exits |
| Peak / sustained speed | **7.51 m/s** peak, 6.63-6.84 m/s sustained |
| Organisers' 39-run battery | 0 falls, top speed 6.557 m/s |
| Standing pushes 250 N / 0.1 s, empty and 12 random 10 kg placements | 0 of 78 falls, max pitch 6.1 deg |
| Command switches | 0 of 30 falls, max pitch 11 deg, 7 to 0 m/s stop in 2.7 m |
| Stops from 3 and 6 m/s, 0 and 10 kg | 0 of 4 falls |
| Driven 100 m with 10 kg (fast policy alone) | 20.86 / 21.24 s, 0 falls |

The stair switch never fired in any of these runs. The battery and push numbers are identical to the fast policy alone.
Raw summary: `results/verify_submission/`.

### Lateral movement (flat, 10 s, mean from 4 s)

| Command | Achieved | Fast policy alone |
|---|---|---|
| Strafe vy +0.5 / -0.5 m/s | **+0.47 / -0.45 m/s** | 0.00 m/s |
| Turn in place wz +0.5 / -0.5 rad/s | +0.28 / -0.31 rad/s | |

### Stairs (10 steps, 0.30 m treads, flat top; command held from t = 1 s)

| Risers | Command | Result |
|---|---|---|
| 8 cm | 3.0 and 7.5 m/s | climbs, stair mode on partway up, **off at the top edge**, back to 7.4 m/s on top |
| 12 cm | 1.2 and 3.0 m/s | fast policy gets stuck at the first step, stair mode takes over, climbs, off at the top edge |
| 15 cm | 3.0 m/s | climbs, off at the top edge |
| 10 and 12 cm | 7.5 m/s | **falls**: hits the first step at about 5 m/s and flips within 0.2 s, before any switch can act |

"Off at the top edge": the last step ends at x = 9.0 m and stair mode ended at x = 9.37-9.46 m in every run,
i.e. as soon as the rear wheels were up.

Climbing results were measured on both builds (with and without the descent trigger) with the same switch points.
The 12 cm / 3.0 m/s run later rolled off the side of the 6 m wide test platform at x = 35 m: no steering, the heading had
turned during the climb.

For comparison, the fast policy alone gets stuck at the foot of 12 cm stairs at 1.2 and 3.0 m/s and falls at 7.5 m/s.

### Full tracks (driver model steering to the lane centre, 7.5 m/s command)

| Track | Result |
|---|---|
| Flat, rough, slippery, field course | finished (17.4 / 25.5 / 25.7 / 24.3 s from a standing start 1.5 m behind the line), stair mode never on |
| Temple (126 steps up, then ramps and flights down) | **finished, 130.5 m in 116 s, no fall**: stair mode on at each flight, off on each landing and at the summit |
| Obstacle course | falls at x = 57 m; the fast policy alone falls at the same place |

For scale: the stair policy alone, steered at 1.2 m/s, takes 130 s on the temple.

## How the switch works (`tactics/stair_switch.py`)

1. **All three networks run every step**, so whichever one takes over is already warm. Each sees its own previous
   actions, and the output crossfades over 0.1 s (stair) or 0.2 s (lateral).
2. **Blind terrain probe.** From the joint angles and the gravity direction (both in the observation), forward
   kinematics gives each wheel's height in a gravity-aligned frame. The probe compares the lowest front wheel with the
   lowest rear wheel, and the lowest left wheel with the lowest right. Using the lowest of each pair ignores a leg in swing.
   On flat ground the front-rear difference is 0.000 +- 0.002 m; on or against stairs it is 0.12-0.48 m.
3. **Into stair mode:** forward command above 0.3 m/s and the front more than 7 cm above the rear for 0.6 s in a row, i.e.
   pressed up against a step without getting over it. The same with the front more than 7 cm below the rear (stairs or
   ramps down). If stair mode ended less than 3 s ago (a landing between flights), 0.1 s is enough.
   A faster trigger was tried and rejected: it did not prevent the 7.5 m/s falls, and it fired falsely on a flat dash.
4. **In stair mode** the stair network gets vx capped to 1.2 m/s (a 7.5 m/s command becomes 1.2), vy and wz clamped to
   its own range. The fast network keeps running with the same 1.2 m/s command, so its speed reference is about 1.2 m/s at
   handback instead of having wound up to 7.5.
5. **Out of stair mode** as soon as all four wheels are on one level plane (front-rear and left-right within 3 cm), body
   tilt is under 6 deg, and both hold for 0.3 s.
6. **Damping correction.** The stair and lateral networks were trained with different joint damping than the submission's
   `deploy.yaml`. Their leg targets get a velocity term and their wheel targets are rescaled, so they feel the damping they
   were trained with: legs `a' = a - (kd_own - kd_file) / (kp * scale) * dq`, wheels `v' = dq + kd_own / kd_file * (v* - dq)`.
   The corrected stair network climbs 12 and 15 cm stairs the same as the original under its own gains.

Checks: with stair mode off, the output is bit-identical to fast + lateral alone. The kinematics match the simulator's
wheel positions to 5e-8 m. The neutralised file matches the scripted module exactly. Build the file again with:

```bash
python tactics/lateral_switch.py --sub policies/fast --lat policies/lateral --out candidates/F3v11_lat
python tactics/stair_switch.py --base candidates/F3v11_lat --stair policies/stair --out my_build --params '{"down_on": 0.07}'
```

`candidates/F3v11_lat_stair/` is the same file without the descent trigger (stair mode only on climbs). On the temple
it climbs everything but then falls on the third descent, with the fast network driving.

## Limits

- **Blind.** It only notices a stair by touching it. At 7.5 m/s, risers of 10 cm or more make it flip on impact. Slow
  down before big steps. 8 cm steps are fine at full speed.
- **Torque.** At full speed at least one joint is above 80 % of its torque limit for most of the dash (about 17 of 17 s).
- **Not tested:** payload on stairs, pushes on stairs, low friction on stairs, stairs narrower than 4 m, side slopes in stair mode.
- **Descent trigger cost:** steep ramps down also switch to stair mode and are taken at 1.2 m/s.
- **Hands-off driving drifts** (the fast policy alone: -1.3 m empty, lane exit with 10 kg over 100 m). Steer.
- One deterministic simulator, mostly one run per row.

## Folder

```
../submission/    final.pt, final_weights.pt, deploy.yaml, agent.yaml, MODEL_CARD.md   the combined policy
policies/        fast/, lateral/, stair/: the three networks as standalone exports, each with a README
candidates/      F3v11_lat (fast + lateral), F3v11_lat_stair (climb trigger only), F3v11_lat_stair_desc (= submission),
                 and earlier files (F3v7, F3v7_cap5, F3v9_vkp_w09, F3v9_lat)
tactics/         stair_switch.py and lateral_switch.py (the builders), handwritten_layer.py (fast policy layer, F3v7 era)
drive.sh         live driving; scripts/drive_world.py is the world and viewer
scripts/         probe_stairs.py, probe_world.py (the stair and track tests above) and the earlier pipeline scripts
sim/             wrapper around the organisers' simulator code (no simulator of its own), probes, local.env.example
tests/           unit tests of the hand-written layer
results/         verify_submission/ (this file's verification), RECORD_F3v7_F3v9.md (the earlier record), older notes
```

Not included: the organisers' starter kit and robot model (theirs), and the training code and checkpoints.
`final_weights.pt` is the state dict of the whole combined module (all three networks plus the switch buffers, about
1.0 M parameters).
